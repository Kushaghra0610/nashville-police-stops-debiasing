"""
lightgbm_model.py - LightGBM baseline + equalized thresholds (Kushaghra).

Baseline   LightGBM (early stopping on validation AUC). One threshold for everyone, set on
           TRAINING scores so the share of flagged stops = training search rate.
Debiasing  Post-processing: one threshold per race (white / Black / Hispanic), chosen on
           VALIDATION so each group's FPR and TPR are as close as possible to the baseline's
           overall FPR and TPR. Other races keep the shared threshold. Scores do not change.

Run:
    python lightgbm_model.py --data data/nashville.csv.zip --out results/lightgbm
"""
import argparse
import re

import numpy as np
import pandas as pd
import lightgbm as lgb

from data_prep import prepare, DEFAULT_FILE
from utils import before_after_report, out_path, report

SEED = 42
FAIR_GROUPS = ["white", "black", "hispanic"]


def clean_names(cols):
    """LightGBM does not accept spaces / symbols in column names."""
    out, seen = [], {}
    for c in cols:
        name = re.sub(r"[^0-9a-zA-Z_]", "_", str(c))
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        out.append(name)
    return out


def rates(scores, labels, t):
    """FPR and TPR if we flag everyone with score >= t."""
    flag = scores >= t
    return flag[labels == 0].mean(), flag[labels == 1].mean()


def pick_threshold(scores, labels, target_fpr, target_tpr, default):
    """Try 1,000 cut-offs; keep the one whose FPR and TPR are both closest to the targets."""
    best_t, best_err = default, np.inf
    for t in np.quantile(scores, np.linspace(0.80, 0.999, 1000)):
        fpr, tpr = rates(scores, labels, t)
        err = max(abs(fpr / target_fpr - 1), abs(tpr / target_tpr - 1))   # relative distance
        if err < best_err:
            best_t, best_err = t, err
    return best_t


def run(data, out_dir="results/lightgbm", B=1000):
    names = clean_names(data["X_train"].columns)
    Xtr, Xval, Xte = (data[k].copy() for k in ("X_train", "X_val", "X_test"))
    for X in (Xtr, Xval, Xte):
        X.columns = names
    ytr, yval, yte = data["y_train"].values, data["y_val"].values, data["y_test"].values
    race_val, race_test = data["a_val"].values, data["a_test"].values

    # 1. train (validation used only for early stopping)
    model = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31,
                               min_child_samples=50, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    model.fit(Xtr, ytr, eval_set=[(Xval, yval)], eval_metric="auc",
              callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    print("Best number of trees:", model.best_iteration_)

    # 2. baseline: one threshold for everyone (training scores)
    train_prob = np.asarray(model.predict_proba(Xtr))
    val_prob = np.asarray(model.predict_proba(Xval))
    test_prob = np.asarray(model.predict_proba(Xte))
    THRESHOLD = np.quantile(train_prob[:, 1], 1 - ytr.mean())
    score_val = val_prob[:, 1]
    score_test = test_prob[:, 1]
    flag_before = (score_test >= THRESHOLD).astype(int)
    print(f"Shared threshold {THRESHOLD:.4f}   test flag rate {flag_before.mean():.4f}")

    # 3. equalized thresholds, chosen on validation
    in_groups = np.isin(race_val, FAIR_GROUPS)
    flag_val = score_val >= THRESHOLD
    target_FPR = flag_val[in_groups & (yval == 0)].mean()
    target_TPR = flag_val[in_groups & (yval == 1)].mean()
    print(f"Target FPR {target_FPR:.4f}   Target TPR {target_TPR:.4f}")

    group_threshold, rows = {}, []
    for g in FAIR_GROUPS:
        m = race_val == g
        group_threshold[g] = pick_threshold(score_val[m], yval[m], target_FPR, target_TPR, THRESHOLD)
        fb, tb = rates(score_val[m], yval[m], THRESHOLD)
        fa, ta = rates(score_val[m], yval[m], group_threshold[g])
        rows.append([g, THRESHOLD, group_threshold[g], fb, fa, tb, ta])
    check = pd.DataFrame(rows, columns=["group", "threshold_before", "threshold_after", "FPR_before",
                                        "FPR_after", "TPR_before", "TPR_after"]).set_index("group")
    check.to_csv(out_path(out_dir, "lightgbm_thresholds_validation.csv"))
    report("LightGBM: validation check of the group thresholds", check)

    thr_test = pd.Series(race_test).map(group_threshold).fillna(THRESHOLD).astype(float).values
    flag_after = (score_test >= thr_test).astype(int)
    print(f"Test flag rate before {flag_before.mean():.4f}   after {flag_after.mean():.4f}")

    # 4. shared before / after report
    res = before_after_report("LightGBM", "lightgbm_eqthresh", out_dir, yte, race_test,
                              before=(flag_before, score_test), after=(flag_after, score_test),
                              labels=("Before", "Equalized thresholds"), B=B, seed=SEED)

    imp = pd.Series(model.feature_importances_, index=data["X_train"].columns).sort_values(ascending=False)
    imp.to_csv(out_path(out_dir, "lightgbm_feature_importance.csv"), header=["importance"])
    pd.DataFrame({"y": yte, "score": score_test, "race": race_test, "threshold": thr_test,
                  "flag_before": flag_before, "flag_after": flag_after}) \
      .to_csv(out_path(out_dir, "lightgbm_test_predictions.csv"), index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_FILE)
    ap.add_argument("--out", default="results/lightgbm")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap resamples")
    args = ap.parse_args()
    run(prepare(args.data), args.out, B=args.bootstrap)
