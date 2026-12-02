"""
mlp_adversarial.py - MLP baseline + adversarial debiasing (was train2.py).

Baseline   alpha = 0: plain MLP classifier (network in mlp_model.py).
Debiasing  alpha > 0: adversarial debiasing (Zhang, Lemoine & Mitchell, 2018). An adversary
           tries to guess race from [logit*y, logit*(1-y), y]; the predictor is trained so it
           cannot (equalized-odds version).
Threshold  One threshold for everyone, on VALIDATION scores, so the share of flagged stops
           = training search rate.

Only white / Black / Hispanic stops are used (the adversary has 3 classes).
Every alpha is trained and reported on validation + test. The "after" model for the
before/after report and confidence intervals is --debias-alpha, or, if not given, the
alpha > 0 with the lowest equalized-odds difference on VALIDATION.

Run:
    python mlp_adversarial.py --data data/nashville.csv.zip --alpha 0 3 10 30 100
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import torch
import lightning as L
from torch.utils.data import DataLoader, TensorDataset

import fairness_metrics as fm
from data_prep import prepare, DEFAULT_FILE
from mlp_model import SearchNet
from utils import before_after_report, out_path, report

warnings.filterwarnings("ignore")
SEED = 42
RACES = sorted(fm.GROUPS)        # adversary class order: black, hispanic, white


def part(data, s):
    """Features / label / race of one split, restricted to the 3 groups, as tensors."""
    race = data[f"a_{s}"].to_numpy()
    keep = np.isin(race, RACES)
    X = data[f"X_{s}"].rename(columns={"subject_age": "age"})[keep]   # mlp_model looks for "age"
    x = torch.tensor(X.to_numpy(dtype=np.float32))
    y = data[f"y_{s}"].to_numpy()[keep]
    return x, y, race[keep], list(X.columns)


def run(data, out_dir="results/mlp", alphas=(0.0, 3, 10, 30, 100), epochs=10,
        debias_alpha=None, B=1000):
    x_tr, y_tr, r_tr, names = part(data, "train")
    x_va, y_va, r_va, _ = part(data, "val")
    x_te, y_te, r_te, _ = part(data, "test")

    race_idx = torch.tensor(np.searchsorted(RACES, r_tr))
    loader = DataLoader(TensorDataset(x_tr, torch.tensor(y_tr, dtype=torch.float32), race_idx),
                        batch_size=1024, shuffle=True)
    counts = torch.bincount(race_idx, minlength=len(RACES)).float()
    class_weights = len(race_idx) / (len(RACES) * counts)

    alphas = set(float(a) for a in alphas) | {0.0}                # alpha = 0 is always the baseline
    if debias_alpha is not None:
        alphas.add(float(debias_alpha))
    alphas = sorted(alphas)
    val_rows, test_rows, preds = [], [], {}
    for alpha in alphas:
        L.seed_everything(0, verbose=False)
        model = SearchNet(names, class_weights, alpha=alpha)
        if alpha == alphas[0]:
            print(f"Predictor uses {len(model.used_features)} of {len(names)} columns "
                  f"(dropped: {sorted(set(names) - set(model.used_features))})")
        trainer = L.Trainer(max_epochs=epochs, accelerator="auto", logger=False,
                            enable_checkpointing=False, enable_model_summary=False,
                            enable_progress_bar=False)
        trainer.fit(model, loader)
        adv_loss = float(trainer.callback_metrics["adv_loss"])

        model = model.cpu()
        p_va, p_te = model.predict_proba(x_va), model.predict_proba(x_te)
        thr = float(np.quantile(p_va, 1 - y_tr.mean()))
        model.set_threshold(thr)
        f_va, f_te = model.predict(x_va), model.predict(x_te)

        name = f"alpha={alpha:g}"
        _, s_va = fm.evaluate(y_va, f_va, p_va, r_va, model_name=name)
        g_te, s_te = fm.evaluate(y_te, f_te, p_te, r_te, model_name=name)
        print(f"\n=== {name} (TEST)  adv_loss={adv_loss:.4f}  thr={thr:.4f}  flagged={f_te.mean():.2%} ===")
        print(g_te[["stops", "flag_rate", "TPR", "FPR", "PPV", "AUC", "FPR_ratio_vs_white"]].round(3).to_string())
        fm.save_results(g_te, s_te, out_path(out_dir, f"mlp_alpha{alpha:g}"))
        val_rows.append({**s_va, "alpha": alpha, "adv_loss": adv_loss})
        test_rows.append({**s_te, "alpha": alpha})
        preds[alpha] = (f_te, p_te)

    val_t = pd.DataFrame(val_rows).set_index("model")
    test_t = pd.DataFrame(test_rows).set_index("model")
    val_t.to_csv(out_path(out_dir, "mlp_alpha_sweep_validation.csv"))
    test_t.to_csv(out_path(out_dir, "mlp_alpha_sweep_test.csv"))
    report("MLP alpha sweep, VALIDATION (pick alpha here)", val_t)
    report("MLP alpha sweep, TEST", test_t)

    # before / after: alpha = 0 vs the chosen alpha
    if debias_alpha is None:
        cand = val_t[val_t["alpha"] > 0]
        eo_values = np.asarray(cand["EO_difference"], dtype=float)
        cand_index = int(np.argmin(eo_values))
        debias_alpha = float(cand.iloc[cand_index]["alpha"])
        print(f"\nChosen alpha on validation (lowest EO difference): {debias_alpha:g}")
    return before_after_report("MLP", "mlp_adversarial", out_dir, y_te, r_te,
                               before=preds[0.0], after=preds[float(debias_alpha)],
                               labels=("Baseline", f"Adversarial a={debias_alpha:g}"), B=B, seed=SEED)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_FILE)
    ap.add_argument("--out", default="results/mlp")
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.0, 3, 10, 30, 100])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--debias-alpha", type=float, default=None,
                    help="alpha used as the debiased model (default: best EO on validation)")
    ap.add_argument("--bootstrap", type=int, default=1000, help="number of bootstrap resamples")
    args = ap.parse_args()
    run(prepare(args.data), args.out, args.alpha, args.epochs, args.debias_alpha, args.bootstrap)
