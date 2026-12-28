"""Tune, train and test one model.

    python -m yelp_sentiment.run --model mlp --task 3class --data-dir data --out-dir runs

Writes <out-dir>/<model>_<task>[_seed<N>].json (settings, search table, history, metrics) and
an .npz with the labels and class probabilities for the validation and test reviews.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import (
    CLASS_NAMES,
    SEED,
    TOKEN_PATTERN,
    build_vocab,
    encode_words,
    make_splits,
    stratified_indices,
)
from .metrics import summarize
from .models import ReviewCNN, ReviewLSTM, ReviewMLP
from .training import SparseRows, WordSequences, device, fit, grid_search, predict

MODELS = ["logreg", "mlp", "cnn", "lstm", "distilbert"]
SCRATCH_SCHEDULE = {"search": (32_000, 8_000, 3, 2), "final": (6, 2)}  # sizes, epochs, patience
TRANSFORMER_SCHEDULE = {"search": (16_000, 4_000, 1, 1), "final": (3, 1)}


def tfidf_features(train, *others):
    vectorizer = TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), min_df=3, max_features=100_000,
                                 sublinear_tf=True, dtype=np.float32)
    return [vectorizer.fit_transform(train), *(vectorizer.transform(t) for t in others)]


def prepare(model, splits, n_classes, weighted, transformer_name):
    """Datasets, model builder, search grid and training arguments for one network."""
    fixed = {"weight_decay": 1e-5, "class_weights": weighted}
    args = {"n_classes": n_classes}
    if model == "mlp":
        x = tfidf_features(*(s.text for s in splits))
        data = [SparseRows(m, s.labels) for m, s in zip(x, splits)]
        grid = {"lr": [5e-4, 1e-3], "dropout": [0.3, 0.5], "hidden": [(512,), (512, 128)]}
        return (data, lambda idx, d: SparseRows(d.matrix[idx], d.labels[idx]),
                lambda c: ReviewMLP(x[0].shape[1], n_classes, c["hidden"], c["dropout"]),
                grid, fixed, args | {"batch_size": 256}, SCRATCH_SCHEDULE)
    if model in ("cnn", "lstm"):
        vocab = build_vocab(splits[0].text)
        data = [WordSequences(*encode_words(s.text, vocab), s.labels) for s in splits]
        subset = lambda idx, d: WordSequences(d.ids[idx], d.lengths[idx], d.labels[idx])
        if model == "cnn":
            grid = {"lr": [5e-4, 1e-3], "dropout": [0.3, 0.5], "kernels": [(3, 4, 5), (2, 3, 4, 5)]}
            build = lambda c: ReviewCNN(len(vocab), n_classes, c["kernels"], c["dropout"])
        else:
            # Weights are all 1 on the balanced 5-class data, so searching them there repeats trials.
            grid = {"lr": [5e-4, 1e-3], "dropout": [0.2, 0.4], "class_weights": [False, True] if weighted else [False]}
            build = lambda c: ReviewLSTM(len(vocab), n_classes, c["dropout"])
            fixed.pop("class_weights")
        return data, subset, build, grid, fixed, args | {"batch_size": 64}, SCRATCH_SCHEDULE

    from . import transformer as tf

    tokenizer = tf.load_tokenizer(transformer_name)
    data = [tf.SubwordSequences(tf.encode_subwords(s.text, tokenizer), s.labels, tokenizer.pad_token_id) for s in splits]
    return (data, lambda idx, d: tf.SubwordSequences(d.ids[idx], d.labels[idx], d.pad_id),
            lambda c: tf.Classifier(transformer_name, n_classes, c["dropout"]),
            {"lr": [2e-5, 3e-5, 5e-5], "dropout": [0.1, 0.3]}, fixed | {"weight_decay": 0.01},
            args | {"batch_size": 32, "eval_batch_size": 128, "amp": device.type == "cuda",
                    "make_optimizer": tf.make_optimizer}, TRANSFORMER_SCHEDULE)


def run(model, task, data_dir, out_dir, seed=SEED, limit=None, transformer_name="distilbert-base-uncased",
        config=None):
    """Run one experiment and return its results. Pass `config` to skip the grid search."""
    splits = make_splits(data_dir, task, limit)
    train, val, test = splits
    n_classes, weighted = len(CLASS_NAMES[task]), task == "3class"
    results = {"model": model, "task": task, "seed": seed,
               "reviews": {"train": len(train.text), "validation": len(val.text), "test": len(test.text)}}

    if model == "logreg":
        x_train, x_val, x_test = tfidf_features(*(s.text for s in splits))
        started = time.perf_counter()
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced" if weighted else None)
        clf.fit(x_train, train.labels)
        results["train_minutes"] = (time.perf_counter() - started) / 60
        val_prob, test_prob = clf.predict_proba(x_val), clf.predict_proba(x_test)
    else:
        data, subset, build, grid, fixed, fit_args, schedule = prepare(model, splits, n_classes, weighted,
                                                                       transformer_name)
        if config is None:
            n_train, n_val, epochs, patience = schedule["search"]
            search_train = subset(stratified_indices(train.stars, n_train, SEED), data[0])
            search_val = subset(stratified_indices(val.stars, n_val, SEED + 1), data[1])
            config, table = grid_search(build, grid, fixed, search_train, search_val, epochs=epochs,
                                        patience=patience, **fit_args)
            results["search"] = table.to_dict("records")
        epochs, patience = schedule["final"]
        started = time.perf_counter()
        net, history = fit(build, config, *data[:2], epochs=epochs, patience=patience, seed=seed, **fit_args)
        results |= {"config": config, "history": history, "train_minutes": (time.perf_counter() - started) / 60,
                    "parameters": sum(p.numel() for p in net.parameters())}
        predict_args = (fit_args.get("eval_batch_size", 512), fit_args.get("amp", False))
        val_prob, test_prob = (predict(net, d, *predict_args)[0] for d in data[1:])

    results |= {"validation": summarize(val.labels, val_prob), "test": summarize(test.labels, test_prob)}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model}_{task}" + (f"_seed{seed}" if seed != SEED else "")
    (out_dir / f"{stem}.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out_dir / f"{stem}.npz", val_label=val.labels, val_prob=val_prob, val_stars=val.stars,
                        test_label=test.labels, test_prob=test_prob, test_stars=test.stars)
    if model != "logreg":
        torch.save({"config": config, "state_dict": net.state_dict()}, out_dir / f"{stem}.pt")
    print(f"{stem}: validation macro F1 {results['validation']['macro_f1']:.4f}, "
          f"test macro F1 {results['test']['macro_f1']:.4f}, test accuracy {results['test']['accuracy']:.4f}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--task", choices=list(CLASS_NAMES), required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--seed", type=int, default=SEED, help="changes training only; the data split stays fixed")
    parser.add_argument("--limit", type=int, help="read only the first N reviews of each file (dry run)")
    parser.add_argument("--transformer-name", default="distilbert-base-uncased")
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
