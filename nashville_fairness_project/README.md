# Nashville traffic stops: bias and debiasing

Predict whether a vehicle stop leads to a search (`search_conducted`), show the racial
bias in each model, apply a debiasing method, and measure the change with the group's
fairness metrics (with 95% bootstrap confidence intervals).

Data: Stanford Open Policing Project, Nashville TN (downloaded automatically).

## Files

| File | What it does |
|---|---|
| `data_prep.py` | Shared preprocessing: download, clean, features, random 80/10/10 split (seed 42), scaling. Race is kept apart and never used as a model input. |
| `fairness_metrics.py` | The group's 8 fairness metrics (unchanged). |
| `utils.py` | Shared helpers: overall metrics, bootstrap confidence intervals, before/after tables and charts. |
| `decision_tree.py` | Decision tree baseline + **equal-FPR thresholds** (post-processing). |
| `logistic_regression.py` | Logistic regression baseline + **reweighing** (pre-processing, Kamiran & Calders 2012). |
| `lightgbm_model.py` | LightGBM baseline + **equalized thresholds** (post-processing). |
| `mlp_model.py` | The MLP network and adversary (was `model2.py`). |
| `mlp_adversarial.py` | MLP baseline + **adversarial debiasing** (in-processing, Zhang et al. 2018) (was `train2.py`). |
| `run_all.py` | Runs every model on the same data and writes one comparison table. |

## How to run

```bash
pip install -r requirements.txt

python run_all.py                       # all models (data is downloaded to data/ first)
python run_all.py --bootstrap 200       # faster confidence intervals

# or one model at a time
python decision_tree.py
python logistic_regression.py
python lightgbm_model.py
python mlp_adversarial.py --alpha 0 3 10 30 100
```

In Google Colab: upload the folder, then run `!python run_all.py` in a cell.

## Output (`results/`)

For each model, `results/<model>/` contains:
- `*_before_group_metrics.csv`, `*_after_group_metrics.csv`: per-group TPR, FPR, PPV, AUC, ratios and gaps
- `*_before_vs_after.csv`: fairness summary side by side, with the change
- `*_overall_metrics.csv`: AUC, accuracy, balanced accuracy, precision, recall, F1, flag rate
- `*_confidence_intervals.csv`: 95% bootstrap intervals (1,000 resamples of the test set);
  `Real change = yes` when the interval of (after − before) does not include 0
- charts: `*_before.png`, `*_after.png`, `*_before_vs_after.png`, `*_confidence_intervals.png`
- plus model-specific files (depth tuning, trade-off curve, reweighing weights, thresholds, alpha sweep)

`results/all_models_comparison.csv` has every model's before and after summary in one table.

## Threshold rules (kept as in each original notebook)

| Model | Baseline threshold |
|---|---|
| Decision tree | flag rate = training search rate, set on validation scores |
| Logistic regression | flag rate = training search rate, set on training scores |
| LightGBM | flag rate = training search rate, set on training scores |
| MLP | flag rate = training search rate, set on validation scores |

## Notes

- The MLP now uses the same shared preprocessing (random split) as the other models.
  The original `train2.py` used `data_prep2` (time split), which was not in the code.
- The MLP's "after" model is the alpha with the lowest equalized-odds difference on
  validation, unless `--debias-alpha` is given. All alphas are still saved.
