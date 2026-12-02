"""
logistic_regression.py - Logistic regression baseline + reweighing.

Baseline   LogisticRegression (lbfgs, no class weights), C tuned on validation AUC.
           One threshold for everyone, set on TRAINING scores so the share of flagged
           stops = training search rate.
Debiasing  Reweighing (Kamiran & Calders, 2012), a pre-processing method. Each training stop
           gets weight(a, y) = P(race=a) * P(y) / P(race=a, y), so that after weighting every
           race has the same search rate. Race is used ONLY to compute the weights, never as
           an input. Same tuning and threshold rule as the baseline.

Run:
    python logistic_regression.py --data data/nashville.csv.zip --out results/logistic_regression
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from data_prep import prepare, DEFAULT_FILE
from utils import before_after_report, out_path, report

SEED = 42
C_GRID = [0.01, 0.1, 1, 10]


def reweighing_weights(race, y):
    """Kamiran & Calders weights, one per training stop. Missing race = its own group."""
    w_df = pd.DataFrame({"race": pd.Series(race).fillna("missing").astype(str).values,
                         "y": np.asarray(y)})
    n = len(w_df)
    p_race = w_df["race"].value_counts() / n
    p_y = w_df["y"].value_counts() / n
    p_joint = w_df.groupby(["race", "y"]).size() / n

    races = p_joint.index.get_level_values("race")
    labels = p_joint.index.get_level_values("y")
    weight_values = (
        np.asarray(p_race.loc[races].values, dtype=float)
        * np.asarray(p_y.loc[labels].values, dtype=float)
        / np.asarray(p_joint.values, dtype=float)
    )
    weight_by_cell = pd.Series(weight_values, index=p_joint.index, name="weight")
    sample_weight = w_df.merge(weight_by_cell.reset_index(), on=["race", "y"],
                               how="left")["weight"].to_numpy()
    assert len(sample_weight) == n and not np.isnan(sample_weight).any()

    # check: after weighting every race has the same search rate
    w = pd.Series(sample_weight)
    check = pd.DataFrame({
        "search rate before": w_df.groupby("race")["y"].mean(),
        "search rate after reweighing": (
            pd.Series(
                np.asarray(w_df["y"], dtype=float)
                * np.asarray(sample_weight, dtype=float),
                index=w_df.index,
            ).groupby(w_df["race"]).sum()
            / w.groupby(w_df["race"]).sum()
        ),
    })
    return sample_weight, weight_by_cell.unstack(), check


def tune(X_train, y_train, X_val, y_val, weights, label):
    """Fit one model per C and keep the best validation AUC (validation is unweighted)."""
    rows, fitted = [], {}
    for C in C_GRID:
        m = LogisticRegression(C=C, solver="lbfgs", max_iter=2000, random_state=SEED)
        m.fit(X_train, y_train, sample_weight=weights)
        val_prob = np.asarray(m.predict_proba(X_val))
        auc = roc_auc_score(y_val, val_prob[:, 1])
        n_iter = int(np.asarray(m.n_iter_[0]).item())
        rows.append({"model": label, "C": C, "val_AUC": auc, "n_iter": n_iter,
                     "converged": n_iter < 2000})
        fitted[C] = m
        print(f"{label:12} C={C:<5} val AUC={auc:.4f}  iterations={n_iter}")
    table = pd.DataFrame(rows)
    best = C_GRID[int(np.asarray(table["val_AUC"], dtype=float).argmax())]
    print(f"{label}: best C = {best}")
    return table, fitted[best]


def run(data, out_dir="results/logistic_regression", B=1000):
    X_train, X_val, X_test = data["X_train"], data["X_val"], data["X_test"]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    # 1. reweighing weights (training data only)
    sample_weight, weight_table, check = reweighing_weights(data["a_train"], y_train)
    weight_table.to_csv(out_path(out_dir, "logreg_reweighing_weights.csv"))
    report("Reweighing weight for each (race, outcome)", weight_table)
    report("Search rate by race, before and after reweighing", check)
    print(f"Mean weight = {sample_weight.mean():.4f} (should be 1.0000)")

    # 2. train + tune both models
    tune_b, model_b = tune(X_train, y_train, X_val, y_val, None, "Baseline")
    tune_r, model_r = tune(X_train, y_train, X_val, y_val, sample_weight, "Reweighing")
    pd.concat([tune_b, tune_r]).to_csv(out_path(out_dir, "logreg_tuning.csv"), index=False)

    # 3. threshold rule on TRAINING scores, applied unchanged to test
    out = {}
    for label, m in [("Baseline", model_b), ("Reweighing", model_r)]:
        thr = np.quantile(m.predict_proba(X_train)[:, 1], 1 - y_train.mean())
        score = m.predict_proba(X_test)[:, 1]
        out[label] = ((score >= thr).astype(int), score)
        print(f"{label:12} threshold = {thr:.4f}  test flag rate = {out[label][0].mean():.4f}")

    # 4. shared before / after report (two different models, so AUC can change too)
    res = before_after_report("Logistic regression", "logreg_reweighing", out_dir,
                              y_test.values, data["a_test"].values,
                              before=out["Baseline"], after=out["Reweighing"],
                              labels=("Baseline", "Reweighing"), B=B, seed=SEED)

    # 5. how reweighing moved the location / precinct coefficients (race proxies)
    coefs = pd.DataFrame({"Baseline": pd.Series(model_b.coef_[0], index=X_train.columns),
                          "Reweighing": pd.Series(model_r.coef_[0], index=X_train.columns)})
    proxy_cols = [c for c in X_train.columns if c in ("lat", "lng") or c.startswith("p_")]
    proxy = coefs.loc[proxy_cols].assign(change=lambda d: d["Reweighing"] - d["Baseline"])
    proxy.sort_values("Baseline", ascending=False).to_csv(out_path(out_dir, "logreg_proxy_coefficients.csv"))
    report("Location / precinct coefficients", proxy.sort_values("Baseline", ascending=False))
    prec = coefs.loc[[c for c in proxy_cols if c.startswith("p_")]]
    for k in coefs:
        r = prec[k].max() - prec[k].min()
        print(f"{k:12} precinct range {r:.3f}  (odds ratio highest vs lowest precinct = {np.exp(r):.2f})")

    pd.DataFrame({"y": y_test.values, "race": data["a_test"].values,
                  "score_baseline": out["Baseline"][1], "flag_baseline": out["Baseline"][0],
                  "score_reweighing": out["Reweighing"][1], "flag_reweighing": out["Reweighing"][0]}) \
      .to_csv(out_path(out_dir, "logreg_test_scores.csv"), index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_FILE)
    ap.add_argument("--out", default="results/logistic_regression")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap resamples")
    args = ap.parse_args()
    run(prepare(args.data), args.out, B=args.bootstrap)
