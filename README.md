# Wind-Assisted-Ship-Performance-Prediction-Programme
![Tanker animation with 6 Rigid Wing Sails](https://github.com/andhini/Wind-Assisted-Ship-Performance-Prediction-Programme/blob/master/tanker_wingsail_animation.gif)

This is a Performance Prediction Programme for wind-assisted ship in collaboration with the University of Southampton. This project is funded by the UK Research and Innovation (UKRI)-Innovate UK. This PPP is generated in accordance with the manuscript submitted for Ocean Engineering (DOI will be provided later). Please consult the paper for further info. <br />

Please refer to the manual of the program in a pdf file (will be provided later). Currently, master branch is the most updated version. The main code is as follows, and should not be modified: <br />
- VPP_WAShip.py <br />

There are two collections of aerodynamic data for different wing-sails that support the main code: <br />
- Fujiwara_aero --> is the main aero sample<br />
- G_aero --> is another example of aerodynamic of a single rigid wingsail. The file is only for example to how to feed an aero file to the Programme <br />

The main code is supported by the following ship files that can be modified: <br />
- Aframax.py  <br />
- HM_ship.py  <br />

Other important files are : <br />
- Example_power_fuel.py -->  an example of fuel-power relations<br />
- wind_probability.py --> the IMO annual wind probability matrix for global-route shipping<br />
- plot_SHAP_sobol_auto.py --> a postprocessing script to generate SHAP and Sobol graphs for OE manuscript<br />

Users access the main code and ship files by modifying (or creating) the following example files: <br />
1. example_multisolve_Aframax.py <br />
2. example_multisolve_Aframax_parallel.py <br />
3. example_singlesolve_Aframax.py <br />

The postprocessing code for a Monte Carlo + RandomForrest regression training, with SHAP and Sobol sensitivity tests:  <br />
4. example_singlesolve_Aframax_MonteCarlo_SHAP_Sensitivity.py <br />

Folder "MonteCarlo_SHAP_Sobol" contains Regression-trained models and their postprocessing results. The models are *.pkl files. <br />
- vpp_surrogate_9kts_ballast.pkl  <br />
- vpp_surrogate_9kts_fullyload.pkl  <br />
- vpp_surrogate_11kts_ballast.pkl  <br />
- vpp_surrogate_11kts_fullyload.pkl  <br />
- vpp_surrogate_13kts_ballast.pkl  <br />
- vpp_surrogate_13kts_fullyload.pkl  <br />
The rest of files in that folder are graphs and convergence results. <br />


The calling arrangement of the programme in VPP_WAShip.py can be generally explained by the following flowchart. <br />
![Alt text](https://github.com/andhini/Wind-Assisted-Ship-Performance-Prediction-Programme/blob/master/FC.png?raw=true "Flowchart")

Inquiries and request can be addressed to my email in Research Repository. the animation is created by google gemini. Enjoy the WASp PPP!