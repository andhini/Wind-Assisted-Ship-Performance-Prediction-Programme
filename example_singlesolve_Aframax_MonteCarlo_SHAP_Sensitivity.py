# ============================================================
#   GRID-TRAINED RANDOM FOREST  +  MONTE CARLO TEST SET  +  SHAP  +  SOBOL
#   (revised: unphysical-solve rejection, median/spread test, neighbour cleaning)
#
#   1. TRAINING SET : VPP solved at every node of the GRID wind-probability grid
#                     and of the IMO wind-data grid (union of both, duplicates removed).
#   2. MC POINTS    : N_TEST Monte Carlo wind points BETWEEN the grid nodes; MC_TRAIN_FRAC of them
#                     join the grid nodes in the TRAINING set, the rest is the held-out TEST set.
#                     RF, SHAP (background = training rows, explained = test rows) and Sobol
#                     (bounds from training rows) all use this same model.
#   3. CLEANING     : (a) solver rejects unphysical solves        [FIX 1]
#                     (b) repeats -> median, drop nodes whose
#                         repeats disagree                        [FIX 2]
#                     (c) spatial neighbour outlier removal on
#                         the pooled train+test points            [FIX 3]
#   4. SHAP, 5. SOBOL as before.
#
# NEW settings to edit (Ctrl+F):
#   BHP_CALM, Y_REFERENCE, Y_MIN, Y_MAX, BHP_MIN_FRAC     (fix 1)
#   COEF_REF_SCALE, COEF_FLOOR_FRAC                       (fix 1)
#   SPREAD_TOL, MIN_VALID_REPS, REPS_TRAIN, REPS_TEST     (fix 2)
#   NN_K, NN_NMAD, NN_MAD_FLOOR                           (fix 3)
#
# Sign convention: BHP change is NEGATIVE for a reduction (more negative = better).
# ============================================================

import os
from collections import Counter
import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
from math import radians
from multiprocessing import Pool, cpu_count
from scipy.stats import qmc
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol

from VPP_WAShip import stationary_VPP as VPP, plot3D
from Aframax import *
from wind_probability import *

# ------------------------------------------------------------
# USER SETTINGS
# ------------------------------------------------------------
SEED = 42
NUM_CPUS = None              # None = all cores minus one
SHIP_SPEED_KTS = 9.0
LOADING = "ballast"
KTS_TO_MS = 1 / 1.9438452
PROP_SPEED = 72              # in RPM
PITCH_DIAMETER_RATIO = 0.588 # P/D, unitless
FIX_PITCH = False            # True = solver retries keep the nominal pitch

# ---- IMO wind grid (define in kts, converted to m/s to match wind_probability) ----
IMO_CSV = None
IMO_CSV_TWS_UNIT = "kts"     # "kts" or "ms"
IMO_TWS_KTS = []             # EDIT to your IMO table
IMO_TWA_DEG = []
INCLUDE_GRID = True
INCLUDE_IMO = False

# ---- Training (grid) solves ----
REPS_TRAIN = 3               # FIX 2: >= 3 so the median/spread test is meaningful
FIRST_ATTEMPT_ONLY = True

# ---- Monte Carlo test set ----
N_TEST = 12000               # TOTAL Monte Carlo points solved; increase it if you need more training data
MC_TRAIN_FRAC = 0.7          # share of the (cleaned) MC points that join the grid nodes for training;
                             # the rest is held out as the test set
TEST_SAMPLER = "uniform"     # "uniform" or "sobol_qmc"
MC_EXTEND_HALF_BIN = True    # extend the MC box by half a wind-grid step on each side, so every
                             # probability bin owns an equal-area cell (needed for unbiased weighting)
N_BOOT = 1000                # bootstrap resamples for the CI of the probability-weighted saving
REPS_TEST = 2                # FIX 2: >= 2 so the spread test works on test points too
TEST_BATCH_ID = 999
TRAIN_BATCH_ID = 777

# ---- FIX 1: physical-validity filters ----
# Calm-water (no-sail, no-wind) BHP at SHIP_SPEED_KTS, in the SAME units as the solver's
# output index 0. EDIT THIS. If None, the calm-based floor is skipped and Y_REFERENCE
# falls back to the wind-specific no-sail BHP.
BHP_CALM = None
BHP_MIN_FRAC = 0.05          # reject if no-sail BHP < 5% of BHP_CALM (needs BHP_CALM)
Y_REFERENCE = "wind"         # "calm": y = dBHP / BHP_CALM   (bounded, recommended)
                             # "wind": y = dBHP / no-sail BHP at that wind point
Y_MIN, Y_MAX = -100.0, 30.0  # a saving cannot exceed 100%; big increases = failed sail solve
# Typical |value| per channel for the 14 solver outputs (list/array of 14), used to floor
# the denominator of the coefficient changes. None = no floor (only the 1e-12 guard).
COEF_REF_SCALE = None
COEF_FLOOR_FRAC = 0.02

# ---- FIX 2: repeat-run convergence test ----
SPREAD_TOL = 3.0             # max (max-min) of y over repeats, in percentage points
MIN_VALID_REPS = 2           # need at least this many valid repeats (capped at reps)

# ---- FIX 3: neighbour outlier removal (pooled train + test) ----
CLEAN_BY_NEIGHBOURS = True
NN_K = 6
NN_NMAD = 5
NN_MAD_FLOOR = 1.0           # percentage points

# ---- Random Forest ----
RF_TREES = 300
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_LEAF = 1

# ---- Input cleaning / Sobol box ----
WINSOR_PCT = (0.5, 99.5)

# ---- SHAP ----
SHAP_BG = 500
SHAP_SAMPLES = 2000

# ---- Sobol ----
N_SOBOL = 16384
CALC_SECOND_ORDER = True

Training = True
TrainingDat = SHIP_SPEED_KTS+"kts_"+LOADING

Filepath = os.path.abspath(__file__)
Trainingdir = os.path.join(os.path.dirname(Filepath), "Montecarlo_SHAP_Sobol_results_new") + os.sep
os.makedirs(Trainingdir, exist_ok=True)

FEATURE_NAMES = [r"$\varepsilon C_{X,A}$", r"$\varepsilon C_{Y,A}$",
                 r"$\varepsilon C_{MX,A}$", r"$\varepsilon C_{MZ,A}$",
                 r"$\varepsilon C_{X,H}$", r"$\varepsilon C_{Y,H}$",
                 r"$\varepsilon C_{MX,H}$", r"$\varepsilon C_{MZ,H}$",
                 r"$\varepsilon C_{X,R}$", r"$\varepsilon C_{Y,R}$",
                 r"$\varepsilon C_{MX,R}$", r"$\varepsilon C_{MZ,R}$"]
SHORT_NAMES = ["CX_A", "CY_A", "CMX_A", "CMZ_A",
               "CX_H", "CY_H", "CMX_H", "CMZ_H",
               "CX_R", "CY_R", "CMX_R", "CMZ_R"]

BASE_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]


def get_num_workers():
    avail = cpu_count()
    n = (avail - 1) if NUM_CPUS is None else min(int(NUM_CPUS), avail)
    return max(1, n)


# ------------------------------------------------------------
# WIND GRIDS
# ------------------------------------------------------------
def load_grid_nodes():
    d = distribution()
    TWA_bins, TWS_bins = np.asarray(d.WA, float), np.asarray(d.WS, float)
    TWAs = np.repeat(TWA_bins, len(TWS_bins))
    TWSs = np.tile(TWS_bins, len(TWA_bins))
    return TWAs, TWSs


def load_imo_nodes():
    if IMO_CSV is not None:
        df = pd.read_csv(IMO_CSV)
        TWA_all, TWS_all = df["TWA"].to_numpy(float), df["TWS"].to_numpy(float)
        if IMO_CSV_TWS_UNIT == "kts":
            TWS_all = TWS_all * KTS_TO_MS
    else:
        TWA = np.asarray(IMO_TWA_DEG, float)
        TWS = np.asarray(IMO_TWS_KTS, float) * KTS_TO_MS
        TWA_all, TWS_all = np.repeat(TWA, len(TWS)), np.tile(TWS, len(TWA))
    TWA_all = np.where(TWA_all > 180, TWA_all - 360, TWA_all)
    TWA_all = np.where(TWA_all <= -180, TWA_all + 360, TWA_all)
    return TWA_all, TWS_all


def build_training_nodes():
    A, S, src = [], [], []
    if INCLUDE_GRID:
        a, s = load_grid_nodes()
        A.append(a); S.append(s); src += ["GRID"] * len(a)
    if INCLUDE_IMO:
        a, s = load_imo_nodes()
        A.append(a); S.append(s); src += ["IMO"] * len(a)
    A, S, src = np.concatenate(A), np.concatenate(S), np.array(src)
    _, uniq = np.unique(np.round(np.column_stack([A, S]), 6), axis=0, return_index=True)
    uniq = np.sort(uniq)
    return A[uniq], S[uniq], src[uniq]


def sample_test_points(n, twa_range, tws_range, rng):
    if TEST_SAMPLER == "sobol_qmc":
        u = qmc.Sobol(d=2, scramble=True, seed=int(rng.integers(1 << 31))).random(n)
    else:
        u = rng.random((n, 2))
    twa = twa_range[0] + u[:, 0] * (twa_range[1] - twa_range[0])
    twa = np.where(twa > 180, twa - 360, twa)          # wrap into (-180, 180]
    tws = tws_range[0] + u[:, 1] * (tws_range[1] - tws_range[0])
    return twa, tws


# ------------------------------------------------------------
# VPP SOLVER  (FIX 1: physical-validity checks)
# Returns (result, n_it, reason, (BHP_nosail, BHP_sail, y_pct)). result is None when the solve is rejected;
# reason then says why ("nonconv", "nonfinite", "bhp_nonpositive", "bhp_nosail_below_floor", "y_out_of_range", "zero_baseline").
# ------------------------------------------------------------
def _b(o):
    """BHP (output index 0) of a solver output, NaN if unavailable."""
    try:
        return float(o[0])
    except Exception:
        return float("nan")


def VPP_4DOF_solver(Us_input, TWA, TWS, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    rps = PROP_SPEED / 60.
    PD = PITCH_DIAMETER_RATIO
    D = 7.3
    pitch = PD * D

    init_beta = -1.
    init_heel = -0.1
    init_delta = .7

    n_opt = 8
    init = np.array([[pitch] + [i for i in sorted(rng.uniform(0.39, 1.12, n_opt) * D)],
                     [init_beta] + [radians(i) for i in sorted(rng.uniform(-6, 6, n_opt))],
                     [init_heel] + [radians(i) for i in sorted(rng.uniform(-3, 3, n_opt), reverse=True)],
                     [init_delta] + [radians(i) for i in sorted(rng.uniform(-35, 35, n_opt), reverse=True)]])
    if FIX_PITCH:
        init[0, :] = pitch

    aerodyn_data = ['no_sail.csv', 'int_para.csv']

    n_it = 0
    outputs = [None, None]
    for n_it in range(len(init[0])):
        outputs = []
        for k in range(2):
            try:
                newprop = Aframax_prop(inUs=Us_input, inn=rps, inp=init[0, n_it])
                output = VPP(aerofile=aerodyn_data[k], aero_data='Fujiwara',
                             algorithm_option="single_solve", variable_option=3,
                             vesseltype=Aframax_ship(), vesselsail=Aframax_sail(),
                             vesselprop=newprop, vesselrudder=Aframax_rudd(),
                             vesselresistance=hull_resistance(),
                             twin_screw=False, prop_data=False,
                             singleTWA=TWA, singleTWS=TWS,
                             init_beta=init[1, n_it], init_phi=init[2, n_it],
                             init_delta=init[3, n_it],
                             savegraph=False, printcsv=False, par=True)
            except ValueError:
                output = None
            outputs.append(output)
        if outputs[0] is not None and outputs[1] is not None:
            break

    nan3 = (_b(outputs[0]), _b(outputs[1]), np.nan)
    if (outputs[0] is None or outputs[1] is None or
            any(v is None for v in outputs[0]) or any(v is None for v in outputs[1])):
        return None, n_it, "nonconv", nan3

    out0 = np.asarray(outputs[0], float)
    out1 = np.asarray(outputs[1], float)
    if not (np.all(np.isfinite(out0[:14])) and np.all(np.isfinite(out1[:14]))):
        return None, n_it, "nonfinite", (out0[0], out1[0], np.nan)

    # ---- BHP target ----
    bhp0, bhp1 = float(out0[0]), float(out1[0])
    if bhp0 <= 0 or bhp1 <= 0:
        return None, n_it, "bhp_nonpositive", (bhp0, bhp1, np.nan)
    if BHP_CALM is not None and bhp0 < BHP_MIN_FRAC * BHP_CALM:
        return None, n_it, "bhp_nosail_below_floor", (bhp0, bhp1, np.nan)
    den_y = BHP_CALM if (Y_REFERENCE == "calm" and BHP_CALM is not None) else bhp0
    y = (bhp1 - bhp0) / den_y * 100.0
    if not (Y_MIN <= y <= Y_MAX):
        return None, n_it, "y_out_of_range", (bhp0, bhp1, y)

    # ---- coefficient changes with a floored denominator ----
    eps = 1e-12
    scale = None if COEF_REF_SCALE is None else np.asarray(COEF_REF_SCALE, float)
    result = [y]
    for x in range(1, 14):
        den = abs(out0[x])
        if scale is not None:
            den = max(den, COEF_FLOOR_FRAC * abs(scale[x]))
        if den < eps:
            return None, n_it, "zero_baseline", (bhp0, bhp1, y)
        result.append((out1[x] - out0[x]) / den * 100.0)
    return result, n_it, None, (bhp0, bhp1, y)


# ------------------------------------------------------------
# PARALLEL SOLVE  (FIX 2: median + repeat-spread test)
# ------------------------------------------------------------
def point_worker(args):
    pts, reps, seed_seq = args
    rng = np.random.default_rng(seed_seq)
    np.random.seed(seed_seq.generate_state(1)[0])
    Us = SHIP_SPEED_KTS * KTS_TO_MS
    need = min(MIN_VALID_REPS, reps)
    out, stats, rej = [], Counter(), []

    def log(level, twa, tws, b0, b1, yv, reason):
        stats[level + "_" + reason] += 1
        rej.append({"level": level, "TWA": twa, "TWS": tws,
                    "BHP0": b0, "BHP1": b1, "y_pct": yv, "reason": reason})

    for pid, twa, tws in pts:
        xs, ys, b0s, b1s = [], [], [], []
        for _ in range(reps):
            result, n_it, reason, (b0, b1, yv) = VPP_4DOF_solver(Us, twa, tws, rng)
            if result is None:
                log("run", twa, tws, b0, b1, yv, reason)
                continue
            if FIRST_ATTEMPT_ONLY and n_it != 0:
                log("run", twa, tws, b0, b1, yv, "not_first_attempt")
                continue
            xs.append([result[j] for j in BASE_IDX[1:]])
            ys.append(result[0]); b0s.append(b0); b1s.append(b1)
        mb0 = float(np.median(b0s)) if b0s else float("nan")
        mb1 = float(np.median(b1s)) if b1s else float("nan")
        my = float(np.median(ys)) if ys else float("nan")
        if len(ys) < need:
            log("point", twa, tws, mb0, mb1, my, "too_few_valid_reps")
            continue
        if len(ys) >= 2 and (np.max(ys) - np.min(ys)) > SPREAD_TOL:
            log("point", twa, tws, mb0, mb1, my, "rep_spread")
            continue
        out.append((pid, twa, tws, np.median(xs, axis=0), my, mb0, mb1))
    return out, stats, rej


def solve_points(TWA, TWS, reps, batch_id, label=""):
    nw = get_num_workers()
    pts = [(i, float(a), float(s)) for i, (a, s) in enumerate(zip(TWA, TWS))]
    chunks = [c for c in np.array_split(np.arange(len(pts)), nw * 4) if len(c) > 0]
    seeds = np.random.SeedSequence([SEED, batch_id]).spawn(len(chunks))
    tasks = [([pts[i] for i in c], reps, seeds[k]) for k, c in enumerate(chunks)]
    with Pool(nw) as pool:
        res = pool.map(point_worker, tasks)
    stats = Counter()
    for _, st, _ in res:
        stats.update(st)
    rows = sorted([r for chunk, _, _ in res for r in chunk], key=lambda r: r[0])
    rejected = [row for _, _, rj in res for row in rj]
    if not rows:
        raise RuntimeError("The solver converged for no point at all.")
    print(f"  [{label}] rejection log (run_* = individual solver runs, point_* = whole points):")
    for k in sorted(stats):
        print(f"      {k:<34}{stats[k]}")
    return {"id": np.array([r[0] for r in rows]),
            "TWA": np.array([r[1] for r in rows]),
            "TWS": np.array([r[2] for r in rows]),
            "X": np.vstack([r[3] for r in rows]),
            "y": np.array([r[4] for r in rows]),
            "bhp0": np.array([r[5] for r in rows]),
            "bhp1": np.array([r[6] for r in rows]),
            "n_attempted": len(pts),
            "rejected": rejected,
            "stats": dict(stats)}


# ------------------------------------------------------------
# FIX 3: neighbour-based outlier removal
# ------------------------------------------------------------
def clean_by_neighbours(twa, tws, y, k=NN_K, nmad=NN_NMAD, mad_floor=NN_MAD_FLOOR):
    """True if the point is consistent with its k nearest neighbours in (TWA, TWS).
    TWA is embedded on a circle so that -180 and +180 are neighbours."""
    th = np.radians(twa)
    P = np.column_stack([np.cos(th) / np.pi, np.sin(th) / np.pi,
                         (tws - tws.min()) / max(np.ptp(tws), 1e-9)])
    kk = min(k + 1, len(y))
    idx = NearestNeighbors(n_neighbors=kk).fit(P).kneighbors(P)[1][:, 1:]
    med = np.median(y[idx], axis=1)
    mad = np.median(np.abs(y[idx] - med[:, None]), axis=1)
    return np.abs(y - med) < nmad * np.maximum(mad, mad_floor)


def pooled_neighbour_filter(tr, te):
    """Pool train+test points, flag outliers. Returns filtered tr, te and the rejected rows."""
    twa = np.concatenate([tr["TWA"], te["TWA"]])
    tws = np.concatenate([tr["TWS"], te["TWS"]])
    y = np.concatenate([tr["y"], te["y"]])
    b0 = np.concatenate([tr["bhp0"], te["bhp0"]])
    b1 = np.concatenate([tr["bhp1"], te["bhp1"]])
    keep = clean_by_neighbours(twa, tws, y)
    n_tr = len(tr["y"])
    k_tr, k_te = keep[:n_tr], keep[n_tr:]
    print(f"\nNeighbour filter removed {np.sum(~k_tr)} of {n_tr} training points "
          f"and {np.sum(~k_te)} of {len(te['y'])} test points.")
    rows = [{"set": "train" if i < n_tr else "test", "level": "point",
             "TWA": twa[i], "TWS": tws[i], "BHP0": b0[i], "BHP1": b1[i],
             "y_pct": y[i], "reason": "neighbour_outlier"}
            for i in np.where(~keep)[0]]

    def sub(d, m):
        return {**d, "id": d["id"][m], "TWA": d["TWA"][m], "TWS": d["TWS"][m],
                "X": d["X"][m], "y": d["y"][m], "bhp0": d["bhp0"][m], "bhp1": d["bhp1"][m]}
    return sub(tr, k_tr), sub(te, k_te), rows


# ------------------------------------------------------------
# WIND PROBABILITY (from wind_probability.distribution)
# ------------------------------------------------------------
_DIST = None


def get_dist():
    global _DIST
    if _DIST is None:
        _DIST = distribution()
    return _DIST


def mc_box(TWA_n, TWS_n):
    """TWA/TWS box for the MC points. With MC_EXTEND_HALF_BIN the box reaches half a grid step
    beyond the outer nodes, so each probability bin is covered by an equal-area cell."""
    twa_rng = (float(TWA_n.min()), float(TWA_n.max()))
    tws_rng = (float(TWS_n.min()), float(TWS_n.max()))
    if MC_EXTEND_HALF_BIN:
        dA = float(np.median(np.diff(np.unique(np.round(TWA_n, 6)))))
        dS = float(np.median(np.diff(np.unique(np.round(TWS_n, 6)))))
        twa_rng = (twa_rng[0] - dA / 2, twa_rng[1] + dA / 2)
        tws_rng = (max(tws_rng[0] - dS / 2, 1e-3), tws_rng[1] + dS / 2)
    return twa_rng, tws_rng


def wind_probability_at(twa, tws):
    """Probability mass P[WA, WS] of the bin nearest to each (TWA [deg], TWS [m/s]) point.
    TWA distance is circular, so -180 and +180 are the same direction."""
    d = get_dist()
    WA, WS, P = np.asarray(d.WA, float), np.asarray(d.WS, float), np.asarray(d.P, float)
    twa = np.atleast_1d(np.asarray(twa, float))
    tws = np.atleast_1d(np.asarray(tws, float))
    ia = np.abs((twa[:, None] - WA[None, :] + 180.0) % 360.0 - 180.0).argmin(axis=1)
    iw = np.abs(tws[:, None] - WS[None, :]).argmin(axis=1)
    return P[ia, iw]


def _wmean(w, v):
    return float(np.sum(w * v) / np.sum(w))


def _fuel_saving(w, b0, b1):
    """Saving of the EXPECTED BHP: sum(p*(BHP_sail-BHP_nosail)) / sum(p*BHP_nosail), in %."""
    return float(np.sum(w * (b1 - b0)) / np.sum(w * b0) * 100.0)


def weighted_saving_summary(tr_grid, te_mc):
    """Probability-weighted BHP change from (a) the grid nodes (direct matrix sum) and
    (b) the MC points (importance weights). Negative = saving."""
    P_total = float(np.sum(get_dist().P))
    s = {"P_total": P_total}

    # (a) grid nodes: the 'wind matrix x saving' result
    wg = wind_probability_at(tr_grid["TWA"], tr_grid["TWS"])
    yg = tr_grid["y"]
    s["grid_n"] = len(yg)
    s["grid_mass_solved"] = float(wg.sum() / P_total)
    s["grid_unweighted"] = float(yg.mean())
    s["grid_weighted"] = _wmean(wg, yg)
    s["grid_fuel_weighted"] = _fuel_saving(wg, tr_grid["bhp0"], tr_grid["bhp1"])
    s["grid_weighted_rejected_as_0"] = float(np.sum(wg * yg) / P_total)

    # (b) MC points
    wm = wind_probability_at(te_mc["TWA"], te_mc["TWS"])
    ym = te_mc["y"]
    s["mc_n"] = len(ym)
    s["mc_unweighted"] = float(ym.mean())
    s["mc_weighted"] = _wmean(wm, ym)
    s["mc_fuel_weighted"] = _fuel_saving(wm, te_mc["bhp0"], te_mc["bhp1"])
    s["mc_ess"] = float(wm.sum() ** 2 / np.sum(wm ** 2))
    rng = np.random.default_rng([SEED, 4242])
    boot = np.empty(N_BOOT)
    for b in range(N_BOOT):
        i = rng.integers(0, len(ym), len(ym))
        boot[b] = _wmean(wm[i], ym[i])
    s["mc_weighted_ci_lo"], s["mc_weighted_ci_hi"] = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    return s


def print_prob_summary(s):
    print("\n========== PROBABILITY-WEIGHTED BHP CHANGE (negative = saving) ==========")
    print(f"Grid nodes (wind matrix x VPP result), n={s['grid_n']}:")
    print(f"   probability mass covered by solved nodes : {s['grid_mass_solved']*100:6.2f}% of {s['P_total']:.4f}")
    print(f"   unweighted mean                          : {s['grid_unweighted']:8.3f}%")
    print(f"   probability-weighted mean                : {s['grid_weighted']:8.3f}%")
    print(f"   fuel-weighted (sum p*dBHP / sum p*BHP0)  : {s['grid_fuel_weighted']:8.3f}%")
    print(f"   weighted, rejected nodes counted as 0%   : {s['grid_weighted_rejected_as_0']:8.3f}%")
    print(f"MC points (importance-weighted), n={s['mc_n']}, effective sample size {s['mc_ess']:.0f}:")
    print(f"   unweighted mean                          : {s['mc_unweighted']:8.3f}%")
    print(f"   probability-weighted mean                : {s['mc_weighted']:8.3f}%  "
          f"(95% CI {s['mc_weighted_ci_lo']:.3f} to {s['mc_weighted_ci_hi']:.3f})")
    print(f"   fuel-weighted                            : {s['mc_fuel_weighted']:8.3f}%")


# ------------------------------------------------------------
# SURROGATE, SOBOL, METRICS
# ------------------------------------------------------------
def train_surrogate(X, y):
    model = RandomForestRegressor(n_estimators=RF_TREES, max_depth=RF_MAX_DEPTH,
                                  min_samples_leaf=RF_MIN_SAMPLES_LEAF, random_state=SEED,
                                  oob_score=True, n_jobs=get_num_workers())
    model.fit(X, y)
    return model


def scores(model, X, y):
    p = model.predict(X)
    return {"R2": float(r2_score(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAE": float(mean_absolute_error(y, p))}


def feature_scales(X):
    s = np.median(np.abs(X), axis=0)
    s = np.where(s > 1e-9, s, np.std(X, axis=0))
    return np.where(s > 1e-9, s, 1.0)


def make_sobol_problem(bounds, scales):
    t_bounds = [[float(np.arcsinh(lo / s)), float(np.arcsinh(hi / s))]
                for (lo, hi), s in zip(bounds, scales)]
    return {"num_vars": len(bounds), "names": SHORT_NAMES, "bounds": t_bounds}


def run_sobol(model, problem, scales):
    param_t = sobol_sample.sample(problem, N_SOBOL, calc_second_order=CALC_SECOND_ORDER, seed=SEED)
    param_x = np.asarray(scales) * np.sinh(param_t)
    Y = model.predict(param_x)
    return sobol.analyze(problem, Y, calc_second_order=CALC_SECOND_ORDER, seed=SEED)


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    pkl = Trainingdir + "vpp_surrogate_" + TrainingDat + ".pkl"

    if Training:
        if BHP_CALM is None:
            print("NOTE: BHP_CALM is None -> BHP floor skipped and y is divided by the "
                  "wind-specific no-sail BHP. Set BHP_CALM for a bounded target.")

        # ===== 1. TRAINING SET =====
        TWA_n, TWS_n, src = build_training_nodes()
        print(f"Training nodes: {len(TWA_n)} "
              f"(GRID {np.sum(src == 'GRID')}, IMO-only {np.sum(src == 'IMO')} after de-duplication)")
        print(f"Solving VPP on the training nodes ({REPS_TRAIN} runs each) on {get_num_workers()} CPUs...")
        tr = solve_points(TWA_n, TWS_n, REPS_TRAIN, TRAIN_BATCH_ID, "train")
        print(f"Training nodes solved: {len(tr['y'])} of {tr['n_attempted']}")

        # ===== 2. TEST SET =====
        rng = np.random.default_rng([SEED, TEST_BATCH_ID])
        twa_rng, tws_rng = mc_box(TWA_n, TWS_n)
        tTWA, tTWS = sample_test_points(N_TEST, twa_rng, tws_rng, rng)
        print(f"Solving VPP on {N_TEST} Monte Carlo test points "
              f"(TWA {twa_rng[0]:.0f}-{twa_rng[1]:.0f} deg, TWS {tws_rng[0]:.1f}-{tws_rng[1]:.1f} m/s)...")
        te = solve_points(tTWA, tTWS, REPS_TEST, TEST_BATCH_ID, "test")
        print(f"Test points solved: {len(te['y'])} of {te['n_attempted']}")

        # ===== 2b. FIX 3: neighbour outlier removal on pooled points =====
        nn_rows = []
        if CLEAN_BY_NEIGHBOURS:
            tr, te, nn_rows = pooled_neighbour_filter(tr, te)
            print(f"After cleaning: grid nodes {len(tr['y'])}, MC points {len(te['y'])}")

        # ===== 2b'. CSV of every rejected case =====
        rej_rows = ([{"set": "train", **r} for r in tr["rejected"]] +
                    [{"set": "test", **r} for r in te["rejected"]] + nn_rows)
        cols = ["set", "level", "TWA", "TWS", "BHP0", "BHP1", "y_pct", "reason"]
        rej_df = pd.DataFrame(rej_rows, columns=cols)
        rej_csv = Trainingdir + "rejected_cases_" + TrainingDat + ".csv"
        rej_df.to_csv(rej_csv, index=False)
        print(f"Rejected cases saved: {len(rej_df)} rows -> {rej_csv}")

        # ===== 2b''. probability-weighted BHP saving (grid nodes and MC points) =====
        prob_summary = weighted_saving_summary(tr, te)
        print_prob_summary(prob_summary)
        pd.DataFrame(list(prob_summary.items()), columns=["quantity", "value"]) \
            .to_csv(Trainingdir + "prob_weighted_saving_" + TrainingDat + ".csv", index=False)

        # ===== 2c. split the MC points: MC_TRAIN_FRAC joins the training set, rest = test =====
        n_mc = len(te["y"])
        perm = np.random.default_rng([SEED, 2024]).permutation(n_mc)
        n_mc_tr = int(round(MC_TRAIN_FRAC * n_mc))
        i_tr, i_te = np.sort(perm[:n_mc_tr]), np.sort(perm[n_mc_tr:])
        n_grid = len(tr["y"])
        tr = {"TWA": np.concatenate([tr["TWA"], te["TWA"][i_tr]]),
              "TWS": np.concatenate([tr["TWS"], te["TWS"][i_tr]]),
              "X": np.vstack([tr["X"], te["X"][i_tr]]),
              "y": np.concatenate([tr["y"], te["y"][i_tr]])}
        te = {"TWA": te["TWA"][i_te], "TWS": te["TWS"][i_te],
              "X": te["X"][i_te], "y": te["y"][i_te]}
        print(f"Final training set: {len(tr['y'])} points = {n_grid} grid nodes + {len(i_tr)} MC points")
        print(f"Held-out test set:  {len(te['y'])} MC points")

        # winsorise inputs with TRAINING percentiles (= Sobol bounds)
        win_lo = np.percentile(tr["X"], WINSOR_PCT[0], axis=0)
        win_hi = np.percentile(tr["X"], WINSOR_PCT[1], axis=0)
        win_hi = np.where(win_hi > win_lo, win_hi, win_lo + 1e-9)
        X = np.clip(tr["X"], win_lo, win_hi)
        y = tr["y"]
        X_test = np.clip(te["X"], win_lo, win_hi)
        y_test = te["y"]
        bounds = list(zip(win_lo, win_hi))
        scales = feature_scales(X)

        model = train_surrogate(X, y)
        joblib.dump({"model": model, "X": X, "y": y, "X_test": X_test, "y_test": y_test,
                     "TWA_train": tr["TWA"], "TWS_train": tr["TWS"],
                     "TWA_test": te["TWA"], "TWS_test": te["TWS"],
                     "bounds": bounds, "scales": scales, "prob_summary": prob_summary}, pkl)
        print("Model and datasets saved.")
    else:
        print("Loading trained model...")
        d = joblib.load(pkl)
        model, X, y = d["model"], d["X"], d["y"]
        X_test, y_test = d["X_test"], d["y_test"]
        bounds, scales = d["bounds"], d["scales"]
        if d.get("prob_summary"):
            print_prob_summary(d["prob_summary"])
        tr = {"TWA": d["TWA_train"], "TWS": d["TWS_train"]}
        te = {"TWA": d["TWA_test"], "TWS": d["TWS_test"]}

    # ===== R2 of training and test sets =====
    s_tr = scores(model, X, y)
    s_te = scores(model, X_test, y_test)
    print("\n========== SURROGATE ACCURACY ==========")
    print(f"Training set (grid nodes + MC-train, n={len(y)}): "
          f"R2={s_tr['R2']:.4f}  RMSE={s_tr['RMSE']:.4f}  MAE={s_tr['MAE']:.4f}")
    print(f"Held-out MC test set, n={len(y_test)}:           "
          f"R2={s_te['R2']:.4f}  RMSE={s_te['RMSE']:.4f}  MAE={s_te['MAE']:.4f}")
    print(f"OOB R2 (training set):                          {model.oob_score_:.4f}")
    if s_tr["R2"] - s_te["R2"] > 0.15:
        print("-> Large train/test gap: raise N_TEST, raise RF_MIN_SAMPLES_LEAF, or reduce RF_MAX_DEPTH.")
    pd.DataFrame([{"set": "train", "n": len(y), **s_tr}, {"set": "test", "n": len(y_test), **s_te}]) \
        .to_csv(Trainingdir + "accuracy_" + TrainingDat + ".csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for a, (Xs, ys_, nm, sc) in zip(ax, [(X, y, "Training (grid + MC)", s_tr),
                                         (X_test, y_test, "Test (held-out MC)", s_te)]):
        a.scatter(ys_, model.predict(Xs), s=6, alpha=0.5)
        lim = [min(ys_.min(), model.predict(Xs).min()), max(ys_.max(), model.predict(Xs).max())]
        a.plot(lim, lim, "k--", lw=1)
        a.set_title(f"{nm}: $R^2$={sc['R2']:.3f}")
        a.set_xlabel("VPP BHP change (%)")
    ax[0].set_ylabel("Surrogate BHP change (%)")
    plt.tight_layout()
    plt.savefig(Trainingdir + "parity_" + TrainingDat + ".png", dpi=200)
    plt.show()

    print(f"\nBHP change, training set:     mean {y.mean():.3f}%  std {y.std(ddof=1):.3f}%")
    print(f"BHP change, held-out MC:      mean {y_test.mean():.3f}%  std {y_test.std(ddof=1):.3f}%  "
          f"P(y<=-8%)={np.mean(y_test <= -8.0):.3f}")

    # ===== 3. SHAP =====
    print("\nFeature Importances (RF impurity):")
    for nm, imp in zip(SHORT_NAMES, model.feature_importances_):
        print(f"{nm}: {imp:.3f}")

    print("\nRunning SHAP on the Monte Carlo test points...")
    background = shap.sample(X, min(SHAP_BG, len(X)), random_state=SEED)
    explainer = shap.Explainer(model, background, feature_names=FEATURE_NAMES)
    srng = np.random.default_rng(SEED)
    sidx = srng.choice(len(X_test), size=min(SHAP_SAMPLES, len(X_test)), replace=False)
    X_shap = X_test[sidx]
    shap_values = explainer(X_shap, check_additivity=False)

    global_imp = np.mean(np.abs(shap_values.values), axis=0)
    share = global_imp / global_imp.sum()
    print("\nSHAP Global Importance (mean |SHAP|, pp of BHP change | share):")
    for nm, v, sh in sorted(zip(SHORT_NAMES, global_imp, share), key=lambda t: -t[1]):
        print(f"{nm:>6}: {v:.4f}   {sh*100:5.1f}%")
    pd.DataFrame({"feature": SHORT_NAMES, "mean_abs_shap": global_imp, "share": share}) \
        .sort_values("mean_abs_shap", ascending=False) \
        .to_csv(Trainingdir + "shap_global_" + TrainingDat + ".csv", index=False)

    shap.summary_plot(shap_values, X_shap, feature_names=FEATURE_NAMES, show=False)
    plt.tight_layout()
    plt.savefig(Trainingdir + "shap_summary_" + TrainingDat + ".png", dpi=200)
    plt.show()
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(Trainingdir + "shap_bar_" + TrainingDat + ".png", dpi=200)
    plt.show()

    pred_shap = model.predict(X_shap)
    case_pos = int(np.argmin(np.abs(pred_shap - np.percentile(pred_shap, 10))))
    shap.plots.waterfall(shap_values[case_pos], max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(Trainingdir + "shap_waterfall_" + TrainingDat + ".png", dpi=200)
    plt.show()
    print(f"\nWaterfall case: TWA={te['TWA'][sidx[case_pos]]:.1f} deg, "
          f"TWS={te['TWS'][sidx[case_pos]]:.1f} m/s, predicted y={pred_shap[case_pos]:.2f}%")

    # ===== 4. SOBOL =====
    D = len(SHORT_NAMES)
    n_eval = N_SOBOL * ((2 * D + 2) if CALC_SECOND_ORDER else (D + 2))
    print(f"\nRunning Sobol analysis on the surrogate ({n_eval} model evaluations)...")
    print("NOTE: Sobol indices describe the surrogate over the sampled box (inputs independent), "
          "not physical sensitivity; compare with SHAP.")
    problem = make_sobol_problem(bounds, scales)
    Si = run_sobol(model, problem, scales)

    S1, S1c = np.asarray(Si["S1"]), np.asarray(Si["S1_conf"])
    ST, STc = np.asarray(Si["ST"]), np.asarray(Si["ST_conf"])
    inter = ST - S1

    print("\nSobol indices per input (value +/- 95% CI):")
    print(f"{'input':>6} {'S1':>16} {'ST':>16} {'ST-S1 (interaction)':>22}")
    for i in np.argsort(-ST):
        print(f"{SHORT_NAMES[i]:>6} {S1[i]:8.3f}+/-{S1c[i]:.3f} {ST[i]:8.3f}+/-{STc[i]:.3f} {inter[i]:14.3f}")
    print(f"\nSum S1 = {S1.sum():.3f}  (1 - sum S1 = {1 - S1.sum():.3f} = variance due to interactions)")

    out = {"input": SHORT_NAMES, "S1": S1, "S1_conf": S1c, "ST": ST, "ST_conf": STc, "ST_minus_S1": inter}
    pd.DataFrame(out).to_csv(Trainingdir + "sobol_indices_" + TrainingDat + ".csv", index=False)

    if CALC_SECOND_ORDER:
        S2 = np.asarray(Si["S2"], float)
        S2c = np.asarray(Si["S2_conf"], float)
        S2 = np.nan_to_num(S2)
        S2s = S2 + S2.T
        pairs = [(SHORT_NAMES[i], SHORT_NAMES[j], S2[i, j], S2c[i, j])
                 for i in range(D) for j in range(i + 1, D)]
        pairs.sort(key=lambda t: -abs(t[2]))
        print("\nStrongest second-order (pairwise interaction) indices S2 (value +/- 95% CI):")
        for a, b, v, c in pairs[:10]:
            flag = "" if abs(v) > c else "   (not significant)"
            print(f"{a:>6} x {b:<6}: {v:7.3f} +/- {c:.3f}{flag}")
        pd.DataFrame(pairs, columns=["input_i", "input_j", "S2", "S2_conf"]) \
            .to_csv(Trainingdir + "sobol_S2_" + TrainingDat + ".csv", index=False)

        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(S2s, cmap="viridis")
        ax.set_xticks(range(D)); ax.set_yticks(range(D))
        ax.set_xticklabels(SHORT_NAMES, rotation=45, ha="right"); ax.set_yticklabels(SHORT_NAMES)
        fig.colorbar(im, label="Second-order index $S_{ij}$")
        ax.set_title("Pairwise interactions (Sobol S2)")
        plt.tight_layout()
        plt.savefig(Trainingdir + "sobol_S2_heatmap_" + TrainingDat + ".png", dpi=200)
        plt.show()

    x = np.arange(D)
    plt.figure(figsize=(10, 4))
    plt.bar(x - 0.2, S1, 0.4, yerr=S1c, capsize=3, label="First order $S_1$")
    plt.bar(x + 0.2, ST, 0.4, yerr=STc, capsize=3, label="Total $S_T$")
    plt.xticks(x, SHORT_NAMES, rotation=45, ha="right")
    plt.ylabel("Sobol index")
    plt.title("Global sensitivity (Sobol): individual (S1) vs total (ST); ST-S1 = interaction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Trainingdir + "sobol_S1_ST_" + TrainingDat + ".png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()
    print("Finished!")