"""Projects 1-2 baselines behind one slim adapter (fit / predict / predict_proba / save / load).

Classifier: balanced logistic regression (MI Part 2 champion) for the high-cost flag.
Regressor:  linear regression (MI Part 1 champion) for next-quarter dollars.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

from tabular_data import CAT, NUM, TARGET, preprocessor
from mlops.eval_pipeline import classification_metrics
from mlops.utils import latency


class ClassicModel:
    def __init__(self, kind="classifier", **params):
        self.kind = kind
        est = LogisticRegression(**params) if kind == "classifier" else LinearRegression(**params)
        self.pipe = Pipeline([("pre", preprocessor()), ("model", est)])

    def fit(self, X, y):
        self.pipe.fit(X[NUM + CAT], y); return self

    def predict(self, X):
        return self.pipe.predict(X[NUM + CAT])

    def predict_proba(self, X):
        return self.pipe.predict_proba(X[NUM + CAT])[:, 1]

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


def run(d, cfg, models_dir):
    c = cfg["classic"]["classifier"]
    clf = ClassicModel("classifier", class_weight=c["class_weight"], max_iter=c["max_iter"]).fit(d["train"], d["y_train"])
    reg = ClassicModel("regressor").fit(d["train"], d["train"][TARGET])
    clf.save(Path(models_dir) / "classic_classifier.joblib"); reg.save(Path(models_dir) / "classic_regressor.joblib")
    p = clf.predict_proba(d["test"])
    m = classification_metrics(d["y_test"], p, threshold=float(np.quantile(p, 0.90)))   # flag the riskiest 10%, like every model here
    one, b32 = d["test"].iloc[:1], d["test"].iloc[:32]
    m["latency_ms_batch1"], m["latency_ms_batch1_std"] = latency(lambda: clf.predict_proba(one))
    m["latency_ms_batch32"], m["latency_ms_batch32_std"] = latency(lambda: clf.predict_proba(b32))
    pr = reg.predict(d["test"])
    m["regression_mae"] = mean_absolute_error(d["test"][TARGET], pr)
    m["regression_r2"] = r2_score(d["test"][TARGET], pr)
    return {"metrics": m, "p_test": p, "model": clf}
