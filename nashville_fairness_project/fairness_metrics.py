"""
fairness_metrics.py - shared fairness evaluation for the Nashville traffic stops project.

Works for ANY model (decision tree, LightGBM, logistic regression, MLP, ...).
Each model only has to provide, for the TEST set:
    y      true label (1 = searched, 0 = not searched)
    flag   the model's decision (1 = flag for search, 0 = don't)
    score  the model's predicted probability / score
    race   subject_race (used ONLY for measuring, never as a model input)

Metrics (agreed by the group):
    1. FPR ratio vs white   - primary: innocent drivers flagged, relative to white drivers
    2. TPR gap vs white     - searched drivers caught, difference from white drivers
    3. Flag-rate ratio      - demographic parity, report only (real search rates differ by group)
    4. Race leakage         - can race be guessed from score + true outcome? (balanced accuracy, chance = 0.333)
    5. AUC                  - overall and per group (the cost side of the trade-off)
    6. PPV per group        - of the drivers flagged, how many were actually searched
    7. Equalized odds       - EO difference = max(|TPR gap|, |FPR gap|) vs white (0 = fair);
                              combines metrics 1 and 2 into one number
    8. Demographic parity   - DP ratio = lowest flag rate / highest flag rate (1 = fair);
                              below 0.8 fails the "four-fifths rule" (disparate impact)
                              DP difference = highest flag rate - lowest flag rate (0 = fair)

Usage:
    from fairness_metrics import evaluate, plot_group_metrics
    groups, summary = evaluate(y_test, flag_test, score_test, race_test, model_name="LightGBM")
    plot_group_metrics(groups, model_name="LightGBM")
    display(eo_dp_table(groups))      # equalized odds + demographic parity view

Version 2: adds equalized odds (7) and demographic parity (8). Metrics 1-6 are unchanged.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

GROUPS = ["white", "black", "hispanic"]   # groups used in the team's fairness metrics
REFERENCE = "white"                       # ratios and gaps are measured against this group
SEED = 42


def _keep_groups(y, flag, score, race, groups=GROUPS):
    """Turn inputs into numpy arrays and keep only the stops of the chosen groups."""
    y, flag, score, race = (np.asarray(v) for v in (y, flag, score, race))
    m = np.isin(race, groups)
    return y[m].astype(int), flag[m].astype(int), score[m].astype(float), race[m]


def group_table(y, flag, score, race, groups=GROUPS, reference=REFERENCE):
    """One row per race group: flag rate, TPR, FPR, PPV, AUC, plus ratios / gaps vs the reference group."""
    y, flag, score, race = _keep_groups(y, flag, score, race, groups)
    rows = {}
    for g in groups:
        m = race == g
        yt, fl, sc = y[m], flag[m], score[m]
        rows[g] = {
            "stops":     int(m.sum()),
            "flag_rate": fl.mean(),                                   # share flagged
            "TPR":       fl[yt == 1].mean(),                          # searched drivers caught
            "FPR":       fl[yt == 0].mean(),                          # innocent drivers flagged
            "PPV":       yt[fl == 1].mean() if fl.sum() else np.nan,  # of flagged, how many were searched
            "AUC":       roc_auc_score(yt, sc),                       # accuracy within the group
        }
    t = pd.DataFrame(rows).T
    fpr = np.asarray(t["FPR"], dtype=float)
    tpr = np.asarray(t["TPR"], dtype=float)
    flag_rate = np.asarray(t["flag_rate"], dtype=float)
    reference_idx = t.index.get_loc(reference)
    t["FPR_ratio_vs_white"]  = fpr / fpr[reference_idx]
    t["TPR_gap_vs_white"]    = tpr - tpr[reference_idx]
    t["FPR_gap_vs_white"]    = fpr - fpr[reference_idx]
    t["EO_diff_vs_white"]    = np.maximum(t["TPR_gap_vs_white"].abs(), t["FPR_gap_vs_white"].abs())
    t["flag_ratio_vs_white"] = flag_rate / flag_rate[reference_idx]
    return t


def race_leakage(y, score, race, groups=GROUPS, seed=SEED):
    """Can race be guessed from the score plus the true outcome?
    Balanced accuracy of a 5-fold logistic regression. Chance = 1 / number of groups (0.333)."""
    y, _, score, race = _keep_groups(y, np.zeros(len(y)), score, race, groups)
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    Z = np.column_stack([score, y, score * y])
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
    guess = cross_val_predict(clf, Z, race, cv=5)
    return balanced_accuracy_score(race, guess)


def equalized_odds_difference(groups_table):
    """Largest TPR or FPR difference between ANY two groups (0 = equalized odds holds)."""
    t = groups_table
    return max(t["TPR"].max() - t["TPR"].min(), t["FPR"].max() - t["FPR"].min())


def demographic_parity_ratio(groups_table):
    """Lowest flag rate / highest flag rate across groups (1 = demographic parity holds)."""
    return groups_table["flag_rate"].min() / groups_table["flag_rate"].max()


def demographic_parity_difference(groups_table):
    """Highest flag rate - lowest flag rate across groups (0 = demographic parity holds)."""
    return groups_table["flag_rate"].max() - groups_table["flag_rate"].min()


def eo_dp_table(groups_table):
    """The per-group numbers behind equalized odds and demographic parity, in one view."""
    cols = ["TPR", "FPR", "TPR_gap_vs_white", "FPR_gap_vs_white", "EO_diff_vs_white",
            "flag_rate", "flag_ratio_vs_white"]
    return groups_table[cols]


def summarize(groups_table, y, score, race, model_name, groups=GROUPS):
    """The one-row summary used to compare models."""
    y_k, _, score_k, race_k = _keep_groups(y, np.zeros(len(y)), score, race, groups)
    t = groups_table
    return {
        "model":               model_name,
        "FPR_ratio_black":     t.loc["black", "FPR_ratio_vs_white"],     # 1. primary
        "FPR_ratio_hispanic":  t.loc["hispanic", "FPR_ratio_vs_white"],
        "TPR_gap_black":       t.loc["black", "TPR_gap_vs_white"],       # 2.
        "TPR_gap_hispanic":    t.loc["hispanic", "TPR_gap_vs_white"],
        "flag_ratio_black":    t.loc["black", "flag_ratio_vs_white"],    # 3. report only
        "flag_ratio_hispanic": t.loc["hispanic", "flag_ratio_vs_white"],
        "race_leakage_bacc":   race_leakage(y_k, score_k, race_k, groups),  # 4. chance 0.333
        "AUC_overall":         roc_auc_score(y_k, score_k),              # 5. (per group in table)
                                                                         # 6. PPV per group in table
        "EO_diff_black":       t.loc["black", "EO_diff_vs_white"],       # 7. equalized odds
        "EO_diff_hispanic":    t.loc["hispanic", "EO_diff_vs_white"],
        "EO_difference":       equalized_odds_difference(t),
        "DP_ratio":            demographic_parity_ratio(t),              # 8. demographic parity
        "DP_difference":       demographic_parity_difference(t),
        "passes_four_fifths":  bool(demographic_parity_ratio(t) >= 0.8),
    }


def evaluate(y, flag, score, race, model_name, groups=GROUPS):
    """Run everything. Returns (per-group table, summary dict)."""
    t = group_table(y, flag, score, race, groups)
    return t, summarize(t, y, score, race, model_name, groups)


def plot_group_metrics(groups_table, model_name=""):
    """Bar charts of FPR, TPR and flag rate by race group."""
    import matplotlib.pyplot as plt
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, title in zip(axes, ["FPR", "TPR", "flag_rate"],
                              ["False-positive rate\n(innocent drivers flagged)",
                               "True-positive rate\n(searched drivers caught)", "Flag rate"]):
        vals = groups_table[col]
        ax.bar(groups_table.index, vals, color=colors[:len(vals)], width=0.6)
        ax.set_title(title)
        ax.set_ylim(0, max(vals.max() * 1.2, 0.01))
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    if model_name:
        fig.suptitle(model_name)
    plt.tight_layout()
    plt.show()


def save_results(groups_table, summary, prefix):
    """Save the per-group table and summary as CSV files, e.g. prefix='lightgbm'."""
    groups_table.to_csv(f"{prefix}_group_metrics.csv")
    pd.DataFrame([summary]).to_csv(f"{prefix}_summary.csv", index=False)
    return [f"{prefix}_group_metrics.csv", f"{prefix}_summary.csv"]
