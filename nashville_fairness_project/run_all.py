"""
run_all.py - run every model (baseline + debiasing) on the same preprocessed data,
then write one comparison table for all models.

    python run_all.py                                   # all four models
    python run_all.py --models decision_tree lightgbm   # only some
    python run_all.py --bootstrap 200                   # faster confidence intervals

Results go to results/<model>/ and results/all_models_comparison.csv
"""
import argparse

import pandas as pd

from data_prep import prepare, DEFAULT_FILE
from utils import out_path, report

MODELS = ["decision_tree", "logistic_regression", "lightgbm", "mlp"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_FILE)
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    data = prepare(args.data)            # preprocessing runs once, shared by every model
    results = {}

    for name in args.models:
        print(f"\n\n################  {name}  ################")
        out = f"{args.out}/{name}"
        if name == "decision_tree":
            import decision_tree
            results[name] = decision_tree.run(data, out, B=args.bootstrap)
        elif name == "logistic_regression":
            import logistic_regression
            results[name] = logistic_regression.run(data, out, B=args.bootstrap)
        elif name == "lightgbm":
            import lightgbm_model
            results[name] = lightgbm_model.run(data, out, B=args.bootstrap)
        elif name == "mlp":
            import mlp_adversarial
            results[name] = mlp_adversarial.run(data, out, B=args.bootstrap)

    rows = []
    for r in results.values():
        rows += [r["summary_before"], r["summary_after"]]
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(out_path(args.out, "all_models_comparison.csv"))
    report("ALL MODELS: fairness summary (test set)", table.T)


if __name__ == "__main__":
    main()
