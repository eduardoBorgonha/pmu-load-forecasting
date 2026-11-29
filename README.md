# Load forecasting from low-voltage phasor measurements

One-hour-ahead forecast of the net active power at the head of a distribution feeder with photovoltaic (PV) generation, using only voltage phasors from low-voltage (LV) buses and calendar features. The study is based on quasi-static time-series simulations of a synthetic feeder and also evaluates how the forecasts degrade when measurement errors within the IEEE C37.118.1 limits are added to the phasors.

Undergraduate research project (Iniciação Científica) carried out at [LABSPOT](https://labspot.paginas.ufsc.br/) – Federal University of Santa Catarina (UFSC), Brazil, under the supervision of Prof. Miguel Moreto.

![Simulated feeder and LV measurement points](img/system_diagram.png)

## Highlights

- XGBoost and Random Forest forecast the feeder net load with a test RMSE of about 440–460 kW (MAPE ≈ 6 %), 45–47 % lower than a 1-hour persistence forecast.
- The gain depends on measurement quality: it is lost for random phasor errors with a mean TVE of about 0.2–0.4 %, and for a constant angle offset of 0.14° at the reference PMU, both well below the 1 % TVE limit of IEEE C37.118.1.
- Interactive Streamlit dashboard with the results, feature importance by bus and the sensitivity tests.

## Question

Can lagged voltage phasors measured at LV buses (as distribution-level PMUs would provide) be used to forecast the net load of a distribution feeder with PV generation, and how sensitive is such a forecast to phasor measurement errors?

## Data

- **Network:** feeder `p13uhs0_1247--p13udt13213` (San Francisco region) of the NREL SMART-DS synthetic distribution dataset, scenario with medium PV penetration and no batteries.
- **Simulation:** quasi-static time-series power flow (OpenDSS), 15-min time step, 2016–2018 (105,216 time steps).
- **Measurements:** voltage phasors of 19 LV buses and of the medium-voltage bus at the feeder head (angle reference), plus the active power at the feeder head (target). The simulated phasors are used as noise-free measurements, except in the sensitivity tests.

The data are not included in this repository (see [Data availability](#data-availability)).

## Exploratory analysis

Load statistics refer to the training years (2016–2017) unless stated otherwise (`notebooks/02_EDA.ipynb`).

- **Daily and weekly cycles:** the average net load is lowest around midday (about 3.2 MW at 12 h, when PV generation offsets part of the demand) and highest in the evening (about 8.4 MW at 19 h). Weekend load is about 12 % lower than on weekdays. The autocorrelation has peaks at one day (96 steps) and one week (672 steps).
- **Seasonal and yearly changes:** monthly averages range from about 5.2 MW (May) to 6.5 MW (December–January). The mean load also changes from year to year (6.0, 5.6 and 6.4 MW in 2016, 2017 and 2018), so the test year is not identical to the training years.
- **Reverse power flow is rare:** net load ≤ 0 at the feeder head occurs in 63 of the 70,175 training samples (2017, between 11 h and 14 h).
- **Voltages (2016–2018):** the feeder-head voltage is almost constant (1.029–1.030 pu); LV voltages reach about 1.045 pu and decrease as the feeder load increases.
- **Angles (2016–2018):** the angle of the LV buses relative to the feeder head follows the feeder power closely (correlation up to 0.98), as expected from power flow through the network impedances. Angle offsets of about 0° or ±120° reflect the primary phase that feeds each split-phase transformer.

## Method

- **Features (82):** for each LV bus, the positive-sequence voltage (three-phase buses) or the line-to-line voltage (split-phase buses), in p.u., and its angle relative to the feeder-head bus, both lagged by 1 h and 1 h 15 min; sine/cosine encodings of hour, day of week and month.
- **Models:** Linear Regression, Linear SVR, Random Forest and XGBoost. A 1-hour persistence forecast, P̂(t) = P(t − 1 h), which uses the measured feeder-head power and no phasors, is included as a naive reference.

**Training and validation**

- **Chronological split:** training and model selection on 2016–2017; the year 2018 is kept apart for the final test. The data are never shuffled.
- **No look-ahead:** the phasor features are the measurements 1 h and 1 h 15 min before the target time; the calendar features refer to the target time, which is known in advance.
- **Pipeline:** standardization + regressor (scikit-learn `Pipeline`). The scaler is fitted only on the training data of each split, so no information from validation or test data is used.
- **Time-series cross-validation:** 5 expanding-window folds (`TimeSeriesSplit`): each fold is trained on the past and validated on the following period.
- **Hyperparameter search:** combinations ranked by mean cross-validation RMSE (exhaustive for Linear SVR and XGBoost, 60 random combinations out of 180 for Random Forest); the selected model is retrained on 2016–2017. The results of every evaluated combination are saved in `reports/hyperparameter_search_*.csv`.
- **Interpretation:** feature importances (impurity-based for tree models, standardized coefficients for linear models), also aggregated by bus in the dashboard.

## Results (test year 2018, noise-free phasors)

| Model | CV RMSE (kW) | Test RMSE (kW) | Test MAE (kW) | Test MAPE | Test R² |
|---|---:|---:|---:|---:|---:|
| XGBoost | 468 | 439 | 292 | 5.8 % | 0.947 |
| Random Forest | 471 | 456 | 298 | 6.0 % | 0.942 |
| Persistence 1h | 832 | 835 | 634 | 11.5 % | 0.806 |
| Linear SVR | 553 | 914 | 722 | 14.9 % | 0.768 |
| Linear Regression | 564 | 1011 | 829 | 17.2 % | 0.717 |

The tree-based models have lower errors than the persistence reference. The linear models have higher errors than persistence, and their test error is much larger than their cross-validation error (on average they over-predict the 2018 load).

In the tree-based models, the lagged voltage angles account for about 85 % of the total feature importance, with the largest contributions from a few buses (e.g., `p13udt18499lv` and `p13udt13139lv`); calendar features account for 3–8 %.

## Sensitivity to phasor measurement errors

The trained models are evaluated on the test year after errors are added to the raw voltage phasors (features are then recomputed; the target is kept noise-free). All errors respect a Total Vector Error (TVE) of at most 1 %, the steady-state limit of IEEE C37.118.1.

- **Test 1 – error dispersion:** zero-mean random error, von Mises concentration κ from 16 to 0 (mean TVE from 0.06 % to 0.50 %).
- **Test 2 – error magnitude:** zero-mean random error with κ = 2, location µ from 0 to π (mean TVE from 0.21 % to 0.79 %).
- **Test 3 – angle offset at the reference PMU:** constant offset θ on the feeder-head phasor angles (systematic error, e.g. a timing error), from −0.573° to +0.573° (|TVE| up to 1 %; 1 µs ≈ 0.022° at 60 Hz). Since all angle features are relative to this bus, all of them shift by θ.

![Test RMSE under simulated phasor errors](img/stress_test_results.png)

In these simulations, the advantage of Random Forest and XGBoost over persistence holds only for small errors. With zero-mean random errors (Tests 1 and 2), it is lost when the mean TVE goes from about 0.2 % to 0.4 %. With a constant angle offset at the reference PMU (Test 3), both models are already worse than persistence at the smallest offset tested (±0.14°, i.e. TVE = 0.25 %). These error levels are well below the 1 % TVE limit. Details and limitations are given in `notebooks/04_Stress_Test.ipynb`.

## Scope and next steps

The study uses simulated 15-min snapshots of a single feeder as phasor measurements. Natural extensions are:

- other feeders and PV scenarios, and field measurements;
- repeated noise realizations and other systematic errors (e.g., magnitude calibration errors);
- combining phasors with past values of the feeder power.

## Repository structure

```
├── app.py                  # Streamlit dashboard
├── data/                   # raw/ and processed/ (not versioned)
├── img/                    # figures used by the README and the app
├── models/                 # trained models, joblib (not versioned)
├── notebooks/
│   ├── 01_Data_Engineering.ipynb   # raw phasors -> master DataFrame
│   ├── 02_EDA.ipynb                # exploratory analysis
│   ├── 03_Forecasting.ipynb        # features, hyperparameter search, training, test
│   └── 04_Stress_Test.ipynb        # sensitivity to phasor errors
├── reports/                # result tables (CSV)
├── src/
│   ├── data_loader.py      # loading raw and processed data
│   ├── processing.py       # symmetrical components, line voltages, per-unit, master DataFrame
│   ├── features.py         # calendar and lag features
│   ├── model.py            # model wrapper: CV, hyperparameter search, training, evaluation
│   ├── baselines.py        # persistence reference
│   ├── experiment.py       # runs and compares several models
│   └── stress_test.py      # error injection and sensitivity tests
└── requirements.txt
```

## How to run

Tested with Python 3.10 on Linux.

```bash
git clone https://github.com/eduardoBorgonha/pmu-load-forecasting.git
cd pmu-load-forecasting
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the simulation outputs in `data/raw/<year>/solar_medium_batteries_none_timeseries/p13uhs0_1247--p13udt13213/run_<year>-01-1_<days>_days/` (one parquet file per bus), then run the notebooks in order:

```bash
for nb in 01_Data_Engineering 02_EDA 03_Forecasting 04_Stress_Test; do
  python -m nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 notebooks/$nb.ipynb
done
```

Notebook 03 runs the hyperparameter search and takes several hours; the number of Random Forest combinations can be reduced with `N_ITER`. Notebook 04 needs the raw data, because the errors are added to the per-phase phasors before the features are computed.

To open the dashboard (from the repository root):

```bash
streamlit run app.py
```

## Data availability

The simulation outputs, the processed dataset and the trained models will be made available on Zenodo.
<!-- TODO: add the Zenodo DOI/link and the simulation script. -->

The network models come from:
National Renewable Energy Laboratory (NREL) (2020). *SMART-DS Synthetic Electrical Network Data OpenDSS Models for SFO, GSO, and AUS* [data set]. https://data.openei.org/submissions/2981

## Acknowledgements

Prof. Miguel Moreto and the Power Systems Laboratory (LABSPOT), Federal University of Santa Catarina (UFSC).

<!-- TODO: add a license (e.g. MIT for the code) and update this section. -->
