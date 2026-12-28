"""Statistics that can be computed from confusion matrices alone.

    python -m yelp_sentiment.confusion_analysis results/confusion_matrices.json results

Writes four CSV files: test metrics with 95% bootstrap intervals, pairwise differences,
5-class predictions merged into three classes, and validation scores reweighted to the
test class mix. Rows of every matrix are true classes, columns are predictions.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SEED, STAR_TO_CLASS

N_BOOT = 10_000


def scores(cm):
    """Accuracy and macro F1 for one matrix (k, k) or a stack (n, k, k)."""
    cm = np.asarray(cm, float)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    denom = cm.sum(-1) + cm.sum(-2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return tp.sum(-1) / cm.sum((-2, -1)), f1.mean(-1)


def bootstrap(cm, rng, n_boot=N_BOOT):
    """Resampling (label, prediction) pairs is a multinomial draw over the matrix cells."""
    cm = np.asarray(cm)
    draws = rng.multinomial(cm.sum(), cm.ravel() / cm.sum(), size=n_boot)
    return scores(draws.reshape(n_boot, *cm.shape))


def merge_stars(cm):
    """Collapse a 5x5 star matrix to Negative (1-2), Neutral (3), Positive (4-5)."""
    cm = np.asarray(cm)
    out = np.zeros((3, 3), dtype=cm.dtype)
    np.add.at(out, (STAR_TO_CLASS[:, None], STAR_TO_CLASS[None, :]), cm)
    return out


def reweight(cm, class_counts):
    """Keep each class's error rates and change only the class mix."""
    cm = np.asarray(cm, float)
    return cm / cm.sum(1, keepdims=True) * np.asarray(class_counts)[:, None]


def interval(values):
    return np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("matrices", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    data = {task: {m: np.array(v["matrix"]) for m, v in models.items()}
            for task, models in json.loads(args.matrices.read_text()).items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    metric_rows, pair_rows = [], []
    for task in ("test_5class", "test_3class"):
        boot = {m: bootstrap(cm, rng) for m, cm in data[task].items()}
        for m, cm in data[task].items():
            row = {"task": task, "model": m}
            for name, point, draws in zip(("accuracy", "macro_f1"), scores(cm), boot[m]):
                low, high = interval(draws)
                row |= {name: point, f"{name}_low": low, f"{name}_high": high}
            metric_rows.append(row)
        for a, b in combinations(data[task], 2):
            row = {"task": task, "model_a": a, "model_b": b}
            points = zip(("accuracy", "macro_f1"), scores(data[task][a]), scores(data[task][b]), boot[a], boot[b])
            for name, pa, pb, da, db in points:
                low, high = interval(da - db)
                row |= {f"{name}_diff": pa - pb, f"{name}_low": low, f"{name}_high": high}
            pair_rows.append(row)

    merge_rows, shift_rows = [], []
    for split in ("validation", "test"):
        for m, cm5 in data[f"{split}_5class"].items():
            if m not in data[f"{split}_3class"]:
                continue
            merged, direct = merge_stars(cm5), data[f"{split}_3class"][m]
            row = {"split": split, "model": m}
            points = zip(("accuracy", "macro_f1"), scores(merged), scores(direct),
                         bootstrap(merged, rng), bootstrap(direct, rng))
            for name, pm, pd_, dm, dd in points:
                low, high = interval(dm - dd)
                row |= {f"merged_{name}": pm, f"direct_{name}": pd_, f"{name}_low": low, f"{name}_high": high}
            merge_rows.append(row)
    for task in ("5class", "3class", "5class merged to 3"):
        base = task.split()[0]
        for m, val in data[f"validation_{base}"].items():
            test = data[f"test_{base}"][m]
            shifted = reweight(val, test.sum(1))
            if task.endswith("to 3"):
                val, test, shifted = (merge_stars(cm) for cm in (val, test, shifted))
            shift_rows.append({"task": task, "model": m, "validation_macro_f1": scores(val)[1],
                               "reweighted_macro_f1": scores(shifted)[1], "test_macro_f1": scores(test)[1],
                               "validation_accuracy": scores(val)[0], "reweighted_accuracy": scores(shifted)[0],
                               "test_accuracy": scores(test)[0]})

    for name, rows in [("test_metrics", metric_rows), ("pairwise_differences", pair_rows),
                       ("merged_vs_direct", merge_rows), ("class_mix_shift", shift_rows)]:
        frame = pd.DataFrame(rows).round(4)
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"\n{name}\n{frame.to_string(index=False)}")


if __name__ == "__main__":
    main()
