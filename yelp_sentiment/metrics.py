"""Evaluation shared by every model."""
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def summarize(y_true, y_prob):
    """Metrics for one model on one split, plus the confusion matrix (rows are true classes)."""
    y_pred = y_prob.argmax(1)
    labels = list(range(y_prob.shape[1]))
    macro = {"average": "macro", "labels": labels, "zero_division": 0}
    has_all = len(np.unique(y_true)) == len(labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, **macro)),
        "macro_recall": float(recall_score(y_true, y_pred, **macro)),
        "macro_f1": float(f1_score(y_true, y_pred, **macro)),
        "auc": float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")) if has_all else None,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "quadratic_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "f1_per_class": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def paired_bootstrap(y_true, pred_a, pred_b, n_classes, n_boot=10_000, seed=63):
    """Macro F1 of A minus B on the same reviews: point estimate and 95% interval."""
    joint = np.zeros((n_classes,) * 3, dtype=np.int64)
    np.add.at(joint, (y_true, pred_a, pred_b), 1)
    draws = np.random.default_rng(seed).multinomial(joint.sum(), joint.ravel() / joint.sum(), size=n_boot)
    draws = np.concatenate([joint[None], draws.reshape(n_boot, *joint.shape)])

    def macro_f1(cm):
        denom = np.maximum(cm.sum(-1) + cm.sum(-2), 1)
        return (2 * np.diagonal(cm, axis1=-2, axis2=-1) / denom).mean(-1)

    diff = macro_f1(draws.sum(3)) - macro_f1(draws.sum(2))
    low, high = np.percentile(diff[1:], [2.5, 97.5])
    return float(diff[0]), float(low), float(high)
