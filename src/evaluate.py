"""Metrics and the read-time curve.

Zone is about 70% of plays, so plain accuracy flatters a model that always says
zone. Balanced accuracy and log loss are the numbers to watch.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score, top_k_accuracy_score,
)


def coverage_metrics(y_true, probs, classes):
    """8-way coverage metrics. probs columns are in the order of `classes`."""
    pred = np.asarray(classes)[probs.argmax(axis=1)]
    return {
        "cov_acc": accuracy_score(y_true, pred),
        "cov_bal_acc": balanced_accuracy_score(y_true, pred),
        "cov_top2": top_k_accuracy_score(y_true, probs, k=2, labels=classes),
        "cov_logloss": log_loss(y_true, probs, labels=classes),
    }


def man_zone_metrics(is_man, p_man):
    pred = (p_man >= 0.5).astype(int)
    p = np.clip(p_man, 1e-6, 1 - 1e-6)
    return {
        "mz_acc": accuracy_score(is_man, pred),
        "mz_bal_acc": balanced_accuracy_score(is_man, pred),
        "mz_auc": roc_auc_score(is_man, p),
        "mz_logloss": log_loss(is_man, p, labels=[0, 1]),
    }


def calibration_bins(is_man, p_man, n_bins=10):
    """Mean predicted vs. actual man rate per probability bin (should be close)."""
    bins = np.clip((p_man * n_bins).astype(int), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out.append({"bin": b, "n": int(m.sum()), "pred": float(p_man[m].mean()),
                        "actual": float(np.mean(np.asarray(is_man)[m]))})
    return out


def plot_read_time_curve(curve, path, title="How fast the coverage becomes readable"):
    """curve: dataframe with t, mz_bal_acc, cov_bal_acc, cov_top2 (test set)."""
    seconds = curve["t"] / 10
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(seconds, curve["mz_bal_acc"], marker="o", label="Man vs. zone (balanced acc.)")
    ax.plot(seconds, curve["cov_top2"], marker="o", label="Coverage, top-2 accuracy")
    ax.plot(seconds, curve["cov_bal_acc"], marker="o", label="Coverage, 8-way (balanced acc.)")
    ax.axhline(0.9, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Seconds after the snap")
    ax.set_ylabel("Test-set score")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
