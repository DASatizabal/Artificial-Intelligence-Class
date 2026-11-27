"""Shared evaluation helpers plus the drift check.

Metrics: accuracy, macro F1, ROC-AUC, PR-AUC, recall on the high-cost class, ECE (confidence of the chosen
answer, as in MI Part 3) and a calibration gap on P(high-cost) itself.
Drift: Population Stability Index (PSI) between the training months and the months after Pinecrest Medical
Group leaves. Rule of thumb: PSI under 0.10 stable, 0.10 to 0.25 watch, over 0.25 act.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, recall_score, roc_auc_score


def ece(probs2, y, bins=10):
    conf, pred = probs2.max(1), probs2.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            tot += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(tot)


def calib_gap(p, y, bins=10):
    """Average |predicted P(high-cost) - real share| over equal-size bins."""
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-9
    g = 0.0
    for i in range(bins):
        m = (p >= q[i]) & (p < q[i + 1])
        if m.any():
            g += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(g)


def classification_metrics(y, p1, threshold=0.5):
    probs2 = np.c_[1 - p1, p1]
    pred = (p1 >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "roc_auc": roc_auc_score(y, p1), "pr_auc": average_precision_score(y, p1),
            "recall_high": recall_score(y, pred), "ece": ece(probs2, y), "calibration_gap": calib_gap(p1, y)}


def psi(expected, actual, bins=10):
    """Population Stability Index of one numeric column (bins from the expected/training data)."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    q = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(q) < 3:                                   # nearly constant column: compare category shares
        cats = np.union1d(np.unique(expected), np.unique(actual))
        e = np.array([(expected == c).mean() for c in cats]); a = np.array([(actual == c).mean() for c in cats])
    else:
        q[0], q[-1] = -np.inf, np.inf
        e = np.histogram(expected, q)[0] / len(expected); a = np.histogram(actual, q)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(train, post, columns):
    rows = []
    for c in columns:
        v = psi(train[c], post[c])
        rows.append({"column": c, "psi": round(v, 4), "status": "act" if v > 0.25 else "watch" if v > 0.10 else "stable",
                     "train_mean": round(float(train[c].mean()), 3), "post_mean": round(float(post[c].mean()), 3)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False)
