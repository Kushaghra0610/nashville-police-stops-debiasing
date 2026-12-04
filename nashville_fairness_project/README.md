# Measuring and Reducing Racial Bias in Search Predictions

**Nashville Police Traffic Stops — EECS 6320 Fairness and Bias in AI, Group 6, York University**

Team: Abhishek Amin, Animesh Tripathi, Kushaghra Sharma, Harshit Gupta

---

## Overview

We predict whether a driver stopped by Nashville police will be **searched** (`search_conducted = 1`).
A model trained on past searches learns past policing patterns. If those patterns differ by race, the
model can repeat them and flag innocent Black and Hispanic drivers more often than white drivers.

The project has four steps:

1. Train four different baseline models on the same preprocessed data.
2. Measure each model's racial bias with one shared set of fairness metrics.
3. Apply one debiasing method to each model.
4. Compare fairness and accuracy before and after debiasing.

## Dataset

| | |
|---|---|
| Source | [Stanford Open Policing Project](https://openpolicing.stanford.edu/data/), Nashville, TN |
| Period | Jan 2010 – Mar 2019 |
| Stops used | 2,905,209 vehicle stops |
| Target | `search_conducted` (1 = searched) |
| Search rate | 4.19% (highly imbalanced) |
| Features | 25 (location, time, precinct, violation, age, sex, plate state) |

**Race is never a model input.** It is kept aside and used only to measure fairness
(and, for some debiasing methods, to set weights or thresholds).

In the training data, Black (5.9%) and Hispanic (6.1%) drivers were searched about twice as often
as white drivers (2.9%).

> The dataset is **not included** in this repository because of its size. Download the Nashville file
> from the Stanford Open Policing Project and place it in a `data/` folder before running the notebooks.

## Preprocessing (shared by all models)

1. Keep vehicular stops only.
2. Drop rows missing the target, latitude, longitude or date.
3. Create features: `hour` (from time), `male`, `in_state` (Tennessee plate).
4. Fill missing precinct and violation with "missing", then one-hot encode.
5. Random stratified split **80 / 10 / 10** (seed 42): 2,324,167 train, 290,521 validation, 290,521 test.
6. Fill missing hour and age with the training median.
7. Standardise latitude, longitude, hour and age (scaler fit on the training set only).

**Decision threshold:** each model flags the same share of drivers as were really searched (4.19%).

## Fairness Metrics

All models are evaluated with the same script, `code/fairness_metrics.py`, on white, Black and
Hispanic test stops.

| Metric | Meaning | Fair value |
|---|---|---|
| **FPR** per group (main metric) | Share of innocent (not searched) drivers the model still flags | Equal across groups |
| **TPR gap** | Group TPR minus white TPR (share of searched drivers caught) | 0 |
| **PPV** per group | Of the drivers flagged, how many were actually searched | Equal across groups |
| **Flag rate** per group | Share of drivers the model flags | — |
| **Race leakage** | How well race can be guessed from the model's score and the true outcome (balanced accuracy) | 0.333 (chance) |
| **AUC** | How well the model ranks drivers overall | Higher is better |

A false positive is the costly error here: an innocent driver who would be searched without reason.

## Models and Debiasing Methods

| # | Baseline model | Debiasing method | Type | Member |
|---|---|---|---|---|
| 1 | Logistic regression | Reweighing | Pre-processing | Abhishek Amin |
| 2 | Decision tree (depth 15) | Group thresholds (equal FPR) | Post-processing | Animesh Tripathi |
| 3 | LightGBM (1,993 trees) | Equalized thresholds | Post-processing | Kushaghra Sharma |
| 4 | Neural network (MLP 256-128-64) | Adversarial debiasing | In-processing | Harshit Gupta |

- **Reweighing:** gives each training stop a weight so that race and the search label look independent.
- **Group thresholds (equal FPR):** keeps the tree unchanged and picks a separate cut-off for each group so all groups have the same false-positive rate.
- **Equalized thresholds:** keeps LightGBM unchanged and picks a separate cut-off for each group that moves its FPR and TPR toward the overall baseline values (chosen on the validation set).
- **Adversarial debiasing:** trains the MLP together with an adversary that tries to guess race from the prediction; the MLP learns to predict searches while making that guess fail.

Kushaghra Sharma also wrote the shared fairness metrics script, and Abhishek Amin wrote the preprocessing.

## Results (test set)

| Model | Stage | AUC | White FPR | Black FPR | Hispanic FPR | TPR gap (Black) | TPR gap (Hispanic) | Race leakage |
|---|---|---|---|---|---|---|---|---|
| Logistic regression | Before | 0.702 | 0.029 | 0.050 | 0.048 | 0.042 | 0.028 | 0.376 |
| + Reweighing | After | 0.700 | 0.032 | 0.045 | 0.054 | 0.014 | 0.018 | 0.372 |
| Decision tree | Before | 0.749 | 0.028 | 0.049 | 0.043 | 0.026 | −0.021 | 0.379 |
| + Group thresholds | After | 0.749 | 0.039 | 0.036 | 0.041 | −0.054 | −0.067 | 0.379 |
| LightGBM | Before | **0.781** | 0.024 | 0.051 | 0.045 | 0.039 | −0.005 | 0.377 |
| + Equalized thresholds | After | **0.781** | 0.032 | 0.038 | 0.043 | −0.038 | −0.045 | 0.377 |
| Neural network | Before | 0.755 | — | — | — | 0.035 | 0.012 | 0.370 |
| + Adversarial | After | 0.735 | — | — | — | −0.024 | −0.041 | **0.344** |

Post-processing methods leave the model's scores unchanged, so their AUC and race leakage do not move.

## Key Findings

- **Every baseline is biased:** all four models flag innocent Black and Hispanic drivers more often than white drivers.
- **LightGBM is the most accurate baseline** (AUC 0.781) but started with the largest Black–white FPR gap (0.051 vs 0.024).
- **Best accuracy–fairness balance: LightGBM + equalized thresholds.** It closed most of the FPR gap with no loss in AUC (accuracy stayed at 0.933).
- **Adversarial debiasing** is the only method that clearly lowered race leakage (0.370 → 0.344, close to chance), at the cost of the largest AUC drop (0.755 → 0.735).
- **Group thresholds** made FPRs nearly equal with no AUC loss, but widened the TPR gaps.
- **Reweighing helped least:** the Black FPR fell, but the Hispanic FPR rose.
- Overall accuracy changed by at most 0.0008 after debiasing. Because only 4.2% of stops are searched, AUC is a better measure of model quality than accuracy.

## Repository Structure

```
├── notebooks/           # baseline and debiasing notebooks for each model
├── code/
│   └── fairness_metrics.py   # shared fairness evaluation used by every model
├── presentation/
│   └── final_presentation.tex  # final slides (Beamer, compiles on Overleaf)
├── data/                # dataset goes here (not included, see above)
└── README.md
```

## How to Run

1. Download the Nashville dataset and place it in `data/`.
2. Install the required packages:
   ```bash
   pip install pandas numpy scikit-learn lightgbm matplotlib
   ```
3. Run the preprocessing step, then open any model notebook in `notebooks/` (they were built in Google Colab).
4. Each notebook calls `fairness_metrics.py` to produce the per-group fairness table:
   ```python
   from fairness_metrics import evaluate, plot_group_metrics
   groups, summary = evaluate(y_test, flag_test, score_test, race_test, model_name="LightGBM")
   plot_group_metrics(groups, model_name="LightGBM")
   ```

## Future Work

- Test removing or coarsening precinct and exact location, which can act as stand-ins for race.
- Use a time-based split (train on earlier years, test on later years).
- Combine methods, e.g. reweighing plus group thresholds on the same model.
- Extend the metrics to Asian/Pacific Islander and other drivers.
- Study outcome-based labels (e.g. contraband found), since past searches reflect officer decisions.
- Add bootstrap confidence intervals for every fairness metric.
