"""
decision_tree.py - Decision tree baseline + equal-FPR post-processing (Animesh).

Baseline   DecisionTreeClassifier, depth tuned on validation AUC (white / Black / Hispanic stops),
           min_samples_leaf=200, class_weight="balanced". One threshold for everyone, chosen
           on the full VALIDATION set so the share of flagged stops = training search rate.
Debiasing  Post-processing: one threshold per race so that innocent drivers of every race are
           flagged at the same rate (equal FPR), keeping the same overall flag rate.
           Thresholds are chosen on VALIDATION; the test set is only used to report.

Run:
    python decision_tree.py --data data/nashville.csv.zip --out results/decision_tree
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

import fairness_metrics as fm
from data_prep import prepare, DEFAULT_FILE
from utils import before_after_report, out_path, report

SEED = 42
GROUPS = ["white", "black", "hispanic"]
DEPTHS = [4, 6, 8, 10, 12, 15, 18, 20, 25]


# --------------------------------------------------------------------------- equal-FPR helpers

def threshold_for_fpr(scores, y, target_fpr):
    """Cut-off whose false-positive rate is closest to target_fpr."""
    neg = np.sort(scores[y == 0])
    cands = np.unique(scores)
    fprs = 1 - np.searchsorted(neg, cands, side="left") / len(neg)
    return float(cands[np.argmin(np.abs(fprs - target_fpr))])


def group_thresholds(score_va, y_va, A_va, target_fpr):
    return {g: threshold_for_fpr(score_va[A_va == g], y_va[A_va == g], target_fpr) for g in GROUPS}


def apply_thresholds(scores, races, thr):
    return (scores >= np.array([thr[r] for r in races])).astype(int)


# --------------------------------------------------------------------------- main

def run(data, out_dir="results/decision_tree", B=1000):
    X_train, y_tr = data["X_train"], data["y_train"].values
    FEATURES = list(X_train.columns)

    # evaluate on white, Black and Hispanic drivers only (team's fairness metrics)
    m_va = data["a_val"].isin(GROUPS).values
    m_te = data["a_test"].isin(GROUPS).values
    X_va, y_va, A_va = data["X_val"][m_va], data["y_val"].values[m_va], data["a_val"].values[m_va]
    X_te, y_te, A_te = data["X_test"][m_te], data["y_test"].values[m_te], data["a_test"].values[m_te]

    # 1. tune depth on validation AUC
    rows = []
    for depth in DEPTHS:
        t = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=200,
                                   class_weight="balanced", random_state=SEED).fit(X_train, y_tr)
        prob_va = np.asarray(t.predict_proba(X_va))[:, 1]
        rows.append({"max_depth": depth, "val_AUC": roc_auc_score(y_va, prob_va),
                     "leaves": t.get_n_leaves()})
        print(f"depth {depth:>2}: val AUC {rows[-1]['val_AUC']:.4f}")
    depth_results = pd.DataFrame(rows)
    best_depth = int(depth_results.iloc[int(np.asarray(depth_results["val_AUC"]).argmax())]["max_depth"])
    depth_results.to_csv(out_path(out_dir, "decision_tree_depth_tuning.csv"), index=False)
    print("Best depth on validation:", best_depth)

    # 2. final tree + baseline threshold (full validation set, all races)
    tree = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=200,
                                  class_weight="balanced", random_state=SEED).fit(X_train, y_tr)
    score_te = np.asarray(tree.predict_proba(X_te))[:, 1]
    score_va = np.asarray(tree.predict_proba(X_va))[:, 1]
    val_probs = np.asarray(tree.predict_proba(data["X_val"]))[:, 1]
    threshold = np.quantile(val_probs, 1 - y_tr.mean())
    flag_te = (score_te >= threshold).astype(int)
    print(f"Threshold = {threshold:.4f}  flagged {flag_te.mean():.2%} of test stops")

    # 3. equal-FPR post-processing, same overall flag rate as the baseline (on validation)
    baseline_rate_va = (score_va >= threshold).mean()
    best_target, best_gap = None, np.inf
    for t in np.linspace(0.001, 0.15, 600):
        rate = apply_thresholds(score_va, A_va, group_thresholds(score_va, y_va, A_va, t)).mean()
        if abs(rate - baseline_rate_va) < best_gap:
            best_target, best_gap = t, abs(rate - baseline_rate_va)
    thr_eq = group_thresholds(score_va, y_va, A_va, best_target)
    flag_eq = apply_thresholds(score_te, A_te, thr_eq)

    print(f"Common target FPR = {best_target:.4f}")
    for g in GROUPS:
        print(f"  {g:>9}: threshold {thr_eq[g]:.4f}  (shared was {threshold:.4f})")
    pd.Series({"shared": threshold, **thr_eq}, name="threshold") \
      .to_csv(out_path(out_dir, "decision_tree_thresholds.csv"))

    # 4. shared before / after report (metrics, CIs, plots). Scores do not change.
    name = f"Decision tree (depth {best_depth})"
    res = before_after_report(name, "decision_tree", out_dir, y_te, A_te,
                              before=(flag_te, score_te), after=(flag_eq, score_te),
                              labels=("Baseline", "Equal-FPR"), B=B, seed=SEED)

    # 5. fairness vs accuracy trade-off: move from baseline FPRs (0) to equal FPR (1)
    base_fpr = {
        g: float(np.asarray(score_va[(A_va == g) & (y_va == 0)] >= threshold).mean())
        for g in GROUPS
    }
    curve = []
    target_fpr = float(best_target) if best_target is not None else 0.0
    for lam in np.linspace(0, 1, 11):
        thr = {g: threshold_for_fpr(score_va[A_va == g], y_va[A_va == g],
                                        (1 - lam) * base_fpr[g] + lam * target_fpr) for g in GROUPS}
        f = apply_thresholds(score_te, A_te, thr)
        _, s = fm.evaluate(y_te, f, score_te, A_te, model_name="tmp")
        curve.append({"strength": lam, "EO_difference": s["EO_difference"],
                      "FPR_ratio_black": s["FPR_ratio_black"],
                      "FPR_ratio_hispanic": s["FPR_ratio_hispanic"],
                      "balanced_accuracy": balanced_accuracy_score(y_te, f), "flag_rate": f.mean()})
    curve = pd.DataFrame(curve)
    curve.to_csv(out_path(out_dir, "decision_tree_tradeoff.csv"), index=False)
    report("Decision tree: fairness vs accuracy trade-off", curve)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(curve["EO_difference"], curve["balanced_accuracy"], "o-", color="#2a78d6")
    for _, r in curve.iloc[[0, -1]].iterrows():
        ax.annotate("baseline" if r["strength"] == 0 else "equal FPR",
                    (r["EO_difference"], r["balanced_accuracy"]), xytext=(6, 6), textcoords="offset points")
    ax.set_xlabel("Equalized-odds difference (0 = fair)")
    ax.set_ylabel("Balanced accuracy (test)")
    ax.set_title("Decision tree: fairness vs accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out_path(out_dir, "decision_tree_tradeoff.png"), dpi=150); plt.close(fig)

    # 6. feature importance + the top of the tree
    imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
    imp.to_csv(out_path(out_dir, "decision_tree_feature_importance.csv"), header=["importance"])
    loc = imp[[f for f in FEATURES if f in ("lat", "lng") or f.startswith("p_")]].sum()
    print(f"Location features (lat, lng, precinct) account for {loc:.0%} of the tree's importance.")

    top = imp.head(15)[::-1]
    top_values = np.asarray(top.values, dtype=float)
    top_index = np.asarray(top.index, dtype=str)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top_index, top_values, color="#4C72B0")
    ax.set_xlabel("Importance (share of the tree's decisions)")
    ax.set_title("Decision tree: top 15 features")
    fig.tight_layout(); fig.savefig(out_path(out_dir, "decision_tree_feature_importance.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(22, 9))
    plot_tree(tree, max_depth=3, feature_names=FEATURES, class_names=["no search", "search"],
              filled=True, impurity=False, proportion=True, rounded=True, fontsize=9, ax=ax)
    fig.savefig(out_path(out_dir, "decision_tree_top_levels.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

    pd.DataFrame({"y": y_te, "race": A_te, "score": score_te, "flag_baseline": flag_te,
                  "flag_equal_fpr": flag_eq}).to_csv(out_path(out_dir, "decision_tree_test_scores.csv"), index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_FILE)
    ap.add_argument("--out", default="results/decision_tree")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap resamples")
    args = ap.parse_args()
    run(prepare(args.data), args.out, B=args.bootstrap)
