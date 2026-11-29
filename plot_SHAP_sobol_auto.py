# ============================================================
# Plot SHAP and Sobol (S1, ST, S2) automatically from CSV files
# Reads from: Montecarlo_SHAP_Sobol_results4/
#   shap_global_{speed}kts_{condition}.csv
#   sobol_indices_{speed}kts_{condition}.csv
#   sobol_S2_{speed}kts_{condition}.csv
# ============================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------- Configuration ----------------
DATA_DIRNAME = "Montecarlo_SHAP_Sobol_results4"
SPEEDS = [13, 11, 9]                       # plotting order (top -> bottom within each group)
CASES = {                                  # title : filename suffix
    "Ballast": "ballast",
    "Fully-loaded": "fullyload",
}
COLORS = {13: '#80350E', 11: '#70AD47', 9: '#156082'}
FIG_SIZE = (6, 7)                          # size of the Sobol / SHAP inset figures
FONT_SIZE = 10                             # same font size for ballast + fully-loaded
INSET_RECT = [0.44, 0.14, 0.50, 0.50]      # [x, y, w, h] in main-axes fraction (half size)
INSET_YLABELS = True                       # show y-tick names on the inset
XLIM_PAD = 1.05                            # xlim max = largest value over BOTH cases * pad
plt.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE, 'axes.labelsize': FONT_SIZE,
                     'xtick.labelsize': FONT_SIZE, 'ytick.labelsize': FONT_SIZE})
SAVE = True                                # True -> write PNGs into DATA_DIRNAME
TOP_N_S2 = 10                              # number of strongest S2 pairs to show
SORT_FEATURES = False                      # True -> sort by 13kts ST (descending)

# Same order as the original script
FEATURE_ORDER = ["CX_A", "CX_H", "CX_R", "CMZ_A", "CMZ_R", "CMX_H",
                 "CMX_A", "CMZ_H", "CMX_R", "CY_R", "CY_H", "CY_A"]


def save_fig(fig, outdir, name, tight=True):
    path = os.path.abspath(os.path.join(outdir, name))
    fig.savefig(path, dpi=300, bbox_inches='tight' if tight else None)
    print(f"[saved] {path}")


def latex_label(name):
    """'CMZ_A' -> r'$\\varepsilon_{C_{MZ,A}}$'"""
    coef, comp = name.split("_")
    return rf"$\varepsilon_{{C_{{{coef[1:]},{comp}}}}}$"


def csv_path(datadir, kind, speed, suffix):
    return os.path.join(datadir, f"{kind}_{speed}kts_{suffix}.csv")


def load_csv(path):
    if not os.path.isfile(path):
        print(f"[warning] missing file: {path}")
        return None
    df = pd.read_csv(path, sep=None, engine="python")  # auto-detect comma/tab
    df.columns = [c.strip() for c in df.columns]
    return df


def get_order(datadir, suffix):
    if SORT_FEATURES:
        df = load_csv(csv_path(datadir, "sobol_indices", SPEEDS[0], suffix))
        if df is not None:
            return df.sort_values("ST", ascending=False)["input"].tolist()
    return FEATURE_ORDER


# -------------------------------------
# Data loaders
# -------------------------------------
def load_sobol(datadir, suffix, order):
    """-> {speed: (S1, ST)} arrays in 'order'"""
    out = {}
    for sp in SPEEDS:
        df = load_csv(csv_path(datadir, "sobol_indices", sp, suffix))
        if df is not None:
            df = df.set_index("input").reindex(order)
            out[sp] = (df["S1"].values, df["ST"].values)
    return out


def load_shap(datadir, suffix, order):
    """-> {speed: mean_abs_shap} arrays in 'order'"""
    out = {}
    for sp in SPEEDS:
        df = load_csv(csv_path(datadir, "shap_global", sp, suffix))
        if df is not None:
            out[sp] = df.set_index("feature").reindex(order)["mean_abs_shap"].values
    return out


# -------------------------------------
# Drawing helpers
# -------------------------------------
H = 0.25
OFFSETS = {13: -H, 11: 0, 9: +H}


def draw_sobol(ax, data, order, title, xmax, legend):
    y = np.arange(len(order))
    for sp in SPEEDS:
        if sp not in data:
            continue
        S1, ST = data[sp]
        ax.barh(y + OFFSETS[sp], S1, H, label=f'{sp}kts Single', color=COLORS[sp])
        ax.barh(y + OFFSETS[sp], ST - S1, H, left=S1, label=f'{sp}kts Interaction',
                color=COLORS[sp], hatch="***", alpha=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([latex_label(f) for f in order], fontsize=FONT_SIZE)
    ax.set_xlabel("Sobol Sensitivity Index", fontsize=FONT_SIZE)
    ax.set_title(title, fontsize=FONT_SIZE)
    ax.set_xlim(0, xmax)
    ax.tick_params(labelsize=FONT_SIZE)
    ax.invert_yaxis()
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=3,
                  fontsize=FONT_SIZE - 1, frameon=False)


def draw_shap(ax, data, order, title, xmax, legend):
    y = np.arange(len(order))
    for sp in SPEEDS:
        if sp not in data:
            continue
        ax.barh(y + OFFSETS[sp], data[sp], H, label=f'{sp} kts', color=COLORS[sp])
    ax.set_yticks(y)
    ax.set_yticklabels([latex_label(f) for f in order], fontsize=FONT_SIZE)
    ax.set_xlabel("SHAP Global Importance (mean |SHAP|)", fontsize=FONT_SIZE)
    ax.set_title(title, fontsize=FONT_SIZE)
    ax.set_xlim(0, xmax)
    ax.tick_params(labelsize=FONT_SIZE)
    ax.invert_yaxis()
    if legend:
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=3,
                  fontsize=FONT_SIZE - 1, frameon=False)


def inset_figure(kind, datadir, outdir, cases):
    """Ballast = main axes, Fully-loaded = half-size inset (no legend).
    Both share identical font sizes and x-limits."""
    (main_case, main_sfx), (ins_case, ins_sfx) = cases
    order = get_order(datadir, main_sfx)

    if kind == "sobol":
        load, draw, name = load_sobol, draw_sobol, "Sobol_sensitivity_inset.png"
        peak = lambda d: max([np.nanmax(v[1]) for v in d.values()] or [0])
    else:
        load, draw, name = load_shap, draw_shap, "SHAP_sensitivity_inset.png"
        peak = lambda d: max([np.nanmax(v) for v in d.values()] or [0])

    d_main, d_ins = load(datadir, main_sfx, order), load(datadir, ins_sfx, order)
    if not d_main and not d_ins:
        return
    xmax = max(peak(d_main), peak(d_ins)) * XLIM_PAD   # same xlim for both

    fig, ax = plt.subplots(figsize=FIG_SIZE)
    draw(ax, d_main, order, main_case, xmax, legend=True)

    axin = ax.inset_axes(INSET_RECT)
    axin.set_facecolor('white')
    draw(axin, d_ins, order, ins_case, xmax, legend=False)
    # enforce identical x-range and ticks on main axes and inset
    ax.set_xlim(0, xmax)
    ticks = [t for t in ax.get_xticks() if 0 <= t <= xmax]
    ax.set_xticks(ticks)
    axin.set_xlim(0, xmax)
    axin.set_xticks(ticks)
    print(f"[xlim] {kind}: main={ax.get_xlim()} inset={axin.get_xlim()}")
    axin.set_xlabel("")                      # no x-axis title on inset (tick names kept)
    if not INSET_YLABELS:
        axin.set_yticklabels([])
        axin.tick_params(axis='y', length=0)

    # fixed margins (no tight cropping) -> Sobol and SHAP files have identical pixel size
    fig.subplots_adjust(left=0.14, right=0.97, top=0.95, bottom=0.20)
    if SAVE:
        save_fig(fig, outdir, name, tight=False)
    plt.show()


# -------------------------------------
# Sobol second-order (S2): strongest pairs
# -------------------------------------
def s2_sens(datadir, outdir, case, suffix):
    fig, axes = plt.subplots(1, len(SPEEDS), figsize=(FIG_SIZE[0] * len(SPEEDS) * 0.9, FIG_SIZE[1] * 0.7),
                             sharex=True)
    any_data = False
    for ax, sp in zip(axes, SPEEDS):
        df = load_csv(csv_path(datadir, "sobol_S2", sp, suffix))
        if df is None:
            ax.set_visible(False)
            continue
        any_data = True
        df = df.reindex(df["S2"].abs().sort_values(ascending=False).index).head(TOP_N_S2)
        labels = [f"{latex_label(i)} × {latex_label(j)}" for i, j in zip(df["input_i"], df["input_j"])]
        yy = np.arange(len(df))
        ax.barh(yy, df["S2"], xerr=df["S2_conf"], color=COLORS[sp], capsize=2)
        ax.set_yticks(yy)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color='k', lw=0.6)
        ax.set_title(f"{sp} kts")
        ax.set_xlabel("S2")
    if not any_data:
        plt.close(fig)
        return
    fig.suptitle(f"{case} – top {TOP_N_S2} second-order interactions")
    fig.tight_layout()
    if SAVE:
        save_fig(fig, outdir, f"Sobol_S2_{suffix}.png")
    plt.show()


def main():
    maindir = os.path.dirname(os.path.abspath(__file__))
    datadir = os.path.join(maindir, DATA_DIRNAME)
    print(f"[info] SAVE={SAVE} | data/output directory: {datadir}")
    if not os.path.isdir(datadir):
        raise FileNotFoundError(f"Data directory not found: {datadir}")

    cases = list(CASES.items())          # [(Ballast, ballast), (Fully-loaded, fullyload)]
    inset_figure("sobol", datadir, datadir, cases)
    inset_figure("shap", datadir, datadir, cases)

    for case, suffix in cases:           # S2 plots stay separate per case
        s2_sens(datadir, datadir, case, suffix)


if __name__ == "__main__":
    main()
    print('Finished!')
