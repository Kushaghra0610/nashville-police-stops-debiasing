"""
utils.py - helper functions shared by all model scripts.

    overall_metrics()     AUC, accuracy, balanced accuracy, precision, recall, F1, flag rate
    compare_summaries()   before vs after table from two fairness_metrics summaries
    fpr_tpr_table()       per-group FPR / TPR before and after, plus accuracy
    bootstrap_ci()        95% bootstrap confidence intervals, before vs after
    plot_before_after()   bar charts of FPR / TPR / flag rate, before vs after
    plot_ci()             bar charts with 95% confidence intervals
    save_group_plot()     fairness_metrics-style chart, saved to a file instead of shown
    out_path()            makes the output folder and returns a file path inside it
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                    # save figures to files; no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score)

GROUPS3 = ["white", "black", "hispanic"]


def out_path(out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, name)


# --------------------------------------------------------------------------- metrics

def overall_metrics(y, flag, score):
    """Overall test metrics, in the group's agreed order."""
    return {
        "AUC":               roc_auc_score(y, score),
        "accuracy":          accuracy_score(y, flag),
        "balanced_accuracy": balanced_accuracy_score(y, flag),
        "precision":         precision_score(y, flag, zero_division=0),
        "recall_TPR":        recall_score(y, flag),
        "F1":                f1_score(y, flag),
        "flag_rate":         float(np.mean(flag)),
    }


def compare_summaries(summary_before, summary_after):
    """Side-by-side table of two fairness_metrics summaries, with the change."""
    b = pd.Series(summary_before).drop("model")
    a = pd.Series(summary_after).drop("model")
    t = pd.DataFrame({"Before": b, "After": a})
    t["change"] = [x - y if not isinstance(x, (bool, np.bool_, str)) else ""
                   for y, x in zip(t["Before"], t["After"])]
    return t


def fpr_tpr_table(y, race, flag_before, flag_after):
    """Per-group FPR and TPR before / after, and overall accuracy before / after."""
    y, race = np.asarray(y), np.asarray(race)
    flag_before, flag_after = np.asarray(flag_before).astype(int), np.asarray(flag_after).astype(int)
    rows = {}
    for g in GROUPS3:
        neg = (race == g) & (y == 0)     # not searched
        pos = (race == g) & (y == 1)     # searched
        rows[g] = {"FPR_before": flag_before[neg].mean(), "FPR_after": flag_after[neg].mean(),
                   "TPR_before": flag_before[pos].mean(), "TPR_after": flag_after[pos].mean()}
    table = pd.DataFrame(rows).T
    acc = {"before": accuracy_score(y, flag_before), "after": accuracy_score(y, flag_after)}
    return table, acc


# --------------------------------------------------------------------------- bootstrap CI

CI_ROWS = ([("TPR", g) for g in GROUPS3] + [("FPR", g) for g in GROUPS3] +
           [("PPV", g) for g in GROUPS3] + [("AUC", g) for g in GROUPS3] +
           [("FPR ratio vs white", g) for g in GROUPS3[1:]] +
           [("Flag ratio vs white", g) for g in GROUPS3[1:]] +
           [("TPR gap vs white", g) for g in GROUPS3[1:]] +
           [("FPR gap vs white", g) for g in GROUPS3[1:]])


def _metrics_for(idx, y_all, gcode, before, after):
    """All CI metrics for one set of test rows. Same definitions as fairness_metrics.py.
    before / after = (flag, score). Returns two arrays, one value per row of CI_ROWS."""
    y, g = y_all[idx], gcode[idx]
    cell = g * 2 + y                       # white-0, white-1, black-0, black-1, hispanic-0, hispanic-1
    n = np.bincount(cell, minlength=8)[:6]
    out = []
    for flag, score in (before, after):
        flag, score = flag[idx], score[idx]
        k = np.bincount(cell, weights=flag, minlength=8)[:6]
        with np.errstate(divide="ignore", invalid="ignore"):
            fpr = k[0::2] / n[0::2]                              # not searched, but flagged
            tpr = k[1::2] / n[1::2]                              # searched, and flagged
            ppv = k[1::2] / (k[0::2] + k[1::2])                  # of the flagged, share searched
            rate = (k[0::2] + k[1::2]) / (n[0::2] + n[1::2])     # flag rate
            auc = []
            for j in range(3):
                group_y = y[g == j]
                group_score = score[g == j]
                auc.append(
                    roc_auc_score(group_y, group_score)
                    if len(np.unique(group_y)) == 2
                    else np.nan
                )
            out.append(np.concatenate([
                np.asarray(tpr, dtype=float),
                np.asarray(fpr, dtype=float),
                np.asarray(ppv, dtype=float),
                np.asarray(auc, dtype=float),
                np.asarray(fpr[1:] / fpr[0], dtype=float),
                np.asarray(rate[1:] / rate[0], dtype=float),
                np.asarray(tpr[1:] - tpr[0], dtype=float),
                np.asarray(fpr[1:] - fpr[0], dtype=float),
            ]))
    return out


def bootstrap_ci(y, race, before, after, B=1000, seed=42, verbose=True):
    """95% bootstrap confidence intervals for every metric, before vs after.

    y, race         test labels and races (all test stops; other races are ignored)
    before, after   (flag, score) tuples. Post-processing methods pass the same score twice.
    Returns (ci_table, ci) where ci holds the point values and interval ends for plot_ci().
    A row is marked real_change when the 95% interval of (after - before) excludes 0.
    """
    y = np.asarray(y).astype(int)
    gcode = pd.Series(np.asarray(race)).map({"white": 0, "black": 1, "hispanic": 2}) \
              .fillna(3).astype(int).values
    before = tuple(np.asarray(v, dtype=float) for v in before)
    after = tuple(np.asarray(v, dtype=float) for v in after)

    point_b, point_a = _metrics_for(np.arange(len(y)), y, gcode, before, after)

    rng = np.random.default_rng(seed)
    boot_b = np.zeros((B, len(CI_ROWS)))
    boot_a = np.zeros((B, len(CI_ROWS)))
    for i in range(B):
        idx = rng.integers(0, len(y), len(y))            # resample test rows with replacement
        boot_b[i], boot_a[i] = _metrics_for(idx, y, gcode, before, after)
        if verbose and (i + 1) % 200 == 0:
            print(f"  {i + 1}/{B} resamples done")

    lo_b, hi_b = np.nanpercentile(boot_b, [2.5, 97.5], axis=0)
    lo_a, hi_a = np.nanpercentile(boot_a, [2.5, 97.5], axis=0)
    lo_d, hi_d = np.nanpercentile(boot_a - boot_b, [2.5, 97.5], axis=0)
    real_change = (lo_d > 0) | (hi_d < 0)

    def fmt(v, lo, hi, signed):
        main = f"{v:+.3f}" if signed else f"{v:.3f}"
        return f"{main} [{lo:.3f}, {hi:.3f}]"

    rows, last = [], None
    for j, (metric, group) in enumerate(CI_ROWS):
        signed = "gap" in metric
        rows.append([metric if metric != last else "", group.capitalize(),
                     fmt(point_b[j], lo_b[j], hi_b[j], signed),
                     fmt(point_a[j], lo_a[j], hi_a[j], signed),
                     "yes" if real_change[j] else "no"])
        last = metric
    ci_table = pd.DataFrame(rows, columns=["Metric", "Group", "Before", "After", "Real change"])

    ci = dict(point_b=point_b, lo_b=lo_b, hi_b=hi_b,
              point_a=point_a, lo_a=lo_a, hi_a=hi_a, real_change=real_change)
    return ci_table, ci


# --------------------------------------------------------------------------- plots

def save_group_plot(groups_table, title, path):
    """Same chart as fairness_metrics.plot_group_metrics, but saved to a file."""
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col, sub in zip(axes, ["FPR", "TPR", "flag_rate"],
                            ["False-positive rate\n(innocent drivers flagged)",
                             "True-positive rate\n(searched drivers caught)", "Flag rate"]):
        vals = groups_table.loc[GROUPS3, col].astype(float)
        ax.bar(vals.index, vals, color=colors, width=0.6)
        ax.set_title(sub)
        ax.set_ylim(0, max(vals.max() * 1.2, 0.01))
        ax.spines[["top", "right"]].set_visible(False)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_before_after(groups_before, groups_after, title, path,
                      labels=("Before", "After")):
    """FPR, TPR, flag rate and FPR ratio by group, before vs after."""
    metrics = [("FPR", "False-positive rate\n(innocent drivers flagged)"),
               ("TPR", "True-positive rate\n(searched drivers caught)"),
               ("flag_rate", "Flag rate"),
               ("FPR_ratio_vs_white", "FPR ratio vs white\n(1.0 = parity)")]
    x, w = np.arange(len(GROUPS3)), 0.38
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (col, sub) in zip(axes, metrics):
        b = groups_before.loc[GROUPS3, col].values.astype(float)
        a = groups_after.loc[GROUPS3, col].values.astype(float)
        b1 = ax.bar(x - w / 2, b, w, label=labels[0], color="#b0b0b0")
        b2 = ax.bar(x + w / 2, a, w, label=labels[1], color="#2a78d6")
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                        f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
        if col == "FPR_ratio_vs_white":
            ax.axhline(1.0, color="grey", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([g.capitalize() for g in GROUPS3])
        ax.set_title(sub)
        ax.set_ylim(0, max(b.max(), a.max()) * 1.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ci(ci, title, path, labels=("Before", "After")):
    """FPR, FPR ratio and TPR gap with 95% confidence intervals, before vs after."""
    def ids(metric, groups):
        return [CI_ROWS.index((metric, g)) for g in groups]

    plot_sets = [("FPR", GROUPS3, "False-positive rate by group\n(innocent drivers flagged)", None),
                 ("FPR ratio vs white", GROUPS3[1:], "FPR ratio vs white\n(1 = fair)", 1),
                 ("TPR gap vs white", GROUPS3[1:], "TPR gap vs white\n(0 = fair)", 0)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (metric, groups, sub, fair) in zip(axes, plot_sets):
        j = ids(metric, groups)
        x = np.arange(len(j))
        for shift, label, key, color in [(-0.2, labels[0], "b", "#b0b0b0"),
                                         (0.2, labels[1], "a", "#2a78d6")]:
            v = ci[f"point_{key}"][j]
            err = [v - ci[f"lo_{key}"][j], ci[f"hi_{key}"][j] - v]
            ax.bar(x + shift, v, width=0.4, color=color, label=label,
                   yerr=err, capsize=4, error_kw={"elinewidth": 1})
        if fair is not None:
            ax.axhline(fair, color="black", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([g.capitalize() for g in groups])
        ax.set_title(sub)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def report(title, df):
    """Print a titled table."""
    print(f"\n=== {title} ===")
    print(df.round(4).to_string() if hasattr(df, "round") else df)


# --------------------------------------------------------------------------- full before/after report

def before_after_report(model_name, prefix, out_dir, y_test, race_test, before, after,
                        labels=("Before", "After"), B=1000, seed=42):
    """Everything every model reports, in one call.

    before, after   (flag, score) on the TEST set
    Writes to out_dir:
        <prefix>_before_group_metrics.csv / _summary.csv
        <prefix>_after_group_metrics.csv  / _summary.csv
        <prefix>_before_vs_after.csv           fairness summary side by side
        <prefix>_overall_metrics.csv           AUC, accuracy, F1, ... before and after
        <prefix>_fpr_tpr.csv                   per-group FPR / TPR before and after
        <prefix>_confidence_intervals.csv      95% bootstrap CIs
        <prefix>_before.png, _after.png, _before_vs_after.png, _confidence_intervals.png
    """
    import fairness_metrics as fm

    y_test, race_test = np.asarray(y_test).astype(int), np.asarray(race_test)
    (flag_b, score_b), (flag_a, score_a) = before, after

    groups_b, sum_b = fm.evaluate(y_test, flag_b, score_b, race_test,
                                  model_name=f"{model_name} ({labels[0].lower()})")
    groups_a, sum_a = fm.evaluate(y_test, flag_a, score_a, race_test,
                                  model_name=f"{model_name} ({labels[1].lower()})")
    p = lambda name: out_path(out_dir, f"{prefix}_{name}")

    fm.save_results(groups_b, sum_b, p("before"))
    fm.save_results(groups_a, sum_a, p("after"))
    report(f"{model_name}: per-group metrics, {labels[0]} (test)", groups_b)
    report(f"{model_name}: per-group metrics, {labels[1]} (test)", groups_a)

    compare = compare_summaries(sum_b, sum_a)
    compare.to_csv(p("before_vs_after.csv"))
    report(f"{model_name}: fairness summary, {labels[0]} vs {labels[1]}", compare)

    overall = pd.DataFrame({labels[0]: overall_metrics(y_test, flag_b, score_b),
                            labels[1]: overall_metrics(y_test, flag_a, score_a)})
    overall.to_csv(p("overall_metrics.csv"))
    report(f"{model_name}: overall test metrics", overall)

    rates, acc = fpr_tpr_table(y_test, race_test, flag_b, flag_a)
    rates.to_csv(p("fpr_tpr.csv"))
    report(f"{model_name}: FPR / TPR by group", rates)
    print(f"Accuracy {labels[0]}: {acc['before']:.4f}   {labels[1]}: {acc['after']:.4f}")

    print(f"\nBootstrap confidence intervals ({B} resamples)...")
    ci_table, ci = bootstrap_ci(y_test, race_test, before, after, B=B, seed=seed)
    ci_table.to_csv(p("confidence_intervals.csv"), index=False)
    report(f"{model_name}: 95% confidence intervals", ci_table)

    save_group_plot(groups_b, f"{model_name} - {labels[0]}", p("before.png"))
    save_group_plot(groups_a, f"{model_name} - {labels[1]}", p("after.png"))
    plot_before_after(groups_b, groups_a, f"{model_name}: {labels[0]} vs {labels[1]} (test set)",
                      p("before_vs_after.png"), labels)
    plot_ci(ci, f"{model_name}: {labels[0]} vs {labels[1]}, with 95% confidence intervals",
            p("confidence_intervals.png"), labels)

    return {"groups_before": groups_b, "summary_before": sum_b,
            "groups_after": groups_a, "summary_after": sum_a,
            "compare": compare, "overall": overall, "ci_table": ci_table}
