"""Project 3 neural model: the MLP (128 -> 64, dropout 0.2, balanced class weights), now with
MC Dropout at inference AND calibration fitted on the validation members.

Calibration, two ways:
  temperature scaling  divide the logit gap by one number T (keeps the ranking, softens or sharpens)
  Platt scaling        a*logit + b (keeps the ranking, and can also SHIFT probabilities down)
Class weights push every probability up (MI Part 3's reliability diagram showed 2 to 3 times too high).
That is a shift, so temperature alone can't fully fix it; Platt can. Both are reported.
"""
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from tabular_data import CAT, NUM, preprocessor
from mlops.eval_pipeline import classification_metrics
from mlops.utils import latency


class MLP(nn.Module):
    def __init__(self, d_in, h1=128, h2=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 2))

    def forward(self, x):
        return self.net(x)


def train(model, Xf, yf, Xv, yv, cw, cfg, seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    Xf, yf, Xv = map(torch.tensor, (Xf, yf, Xv))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32) if cw is not None else None)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    best, state, wait, epochs = -1, None, 0, 0
    for ep in range(cfg["epochs"]):
        model.train(); order = torch.randperm(len(Xf), generator=g)
        for i in range(0, len(order), cfg["batch"]):
            idx = order[i:i + cfg["batch"]]
            opt.zero_grad(); loss_fn(model(Xf[idx]), yf[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(yv, torch.softmax(model(Xv), 1)[:, 1].numpy())
        epochs = ep + 1
        if auc > best + 1e-4:
            best, state, wait = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model, epochs


def logit_gap(model, X):
    model.eval()
    with torch.no_grad():
        z = model(torch.tensor(X)).numpy()
    return z[:, 1] - z[:, 0]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_calibration(z, y):
    nll = lambda p, f: -np.mean(y * np.log(f(p) + 1e-12) + (1 - y) * np.log(1 - f(p) + 1e-12))
    T = minimize(lambda t: nll(t, lambda t_: sigmoid(z / max(t_[0], 1e-3))), [1.0], method="Nelder-Mead").x[0]
    a, b = minimize(lambda ab: nll(ab, lambda q: sigmoid(q[0] * z + q[1])), [1.0, 0.0], method="Nelder-Mead").x
    return {"temperature": float(T), "platt_a": float(a), "platt_b": float(b)}


class NeuralModel:
    """Adapter: preprocessing + MLP + Platt calibration, with MC Dropout uncertainty."""
    def __init__(self, pre, model, calib):
        self.pre, self.model, self.calib = pre, model, calib

    def _X(self, df):
        return self.pre.transform(df[NUM + CAT]).astype(np.float32)

    def predict_proba(self, df, calibrated=True):
        z = logit_gap(self.model, self._X(df))
        return sigmoid(self.calib["platt_a"] * z + self.calib["platt_b"]) if calibrated else sigmoid(z)

    def mc_dropout(self, df, passes=20, seed=42):
        torch.manual_seed(seed); X = torch.tensor(self._X(df)); self.model.train()
        with torch.no_grad():
            Z = np.stack([(lambda o: (o[:, 1] - o[:, 0]).numpy())(self.model(X)) for _ in range(passes)])
        self.model.eval()
        P = sigmoid(self.calib["platt_a"] * Z + self.calib["platt_b"])
        return P.mean(0), P.std(0)

    def save(self, folder):
        torch.save(self.model.state_dict(), Path(folder) / "neural_mlp.pt")
        joblib.dump({"pre": self.pre, "calib": self.calib, "d_in": self.model.net[0].in_features}, Path(folder) / "neural_meta.joblib")

    @staticmethod
    def load(folder):
        meta = joblib.load(Path(folder) / "neural_meta.joblib")
        m = MLP(meta["d_in"]); m.load_state_dict(torch.load(Path(folder) / "neural_mlp.pt")); m.eval()
        return NeuralModel(meta["pre"], m, meta["calib"])


def fit_neural(fit_df, y_fit, val_df, y_val, cfg, seed, extra_X=None, extra_y=None, class_weight="balanced"):
    """Train on fit rows (+ optional synthetic rows already in model space). Returns NeuralModel and epochs."""
    pre = preprocessor().fit(fit_df[NUM + CAT])
    Xf = pre.transform(fit_df[NUM + CAT]).astype(np.float32); yf = np.asarray(y_fit)
    if extra_X is not None and len(extra_X):
        Xf = np.vstack([Xf, extra_X.astype(np.float32)]); yf = np.concatenate([yf, extra_y])
    Xv = pre.transform(val_df[NUM + CAT]).astype(np.float32)
    cw = None
    if class_weight == "balanced":
        cnt = np.bincount(yf); cw = (len(yf) / (2 * cnt)).tolist()
    torch.manual_seed(seed)
    h1, h2 = cfg["hidden"]
    m, epochs = train(MLP(Xf.shape[1], h1, h2, cfg["dropout"]), Xf, yf.astype(np.int64), Xv, np.asarray(y_val), cw, cfg, seed)
    calib = fit_calibration(logit_gap(m, Xv), np.asarray(y_val))
    return NeuralModel(pre, m, calib), epochs


def run(d, cfg, models_dir, seed):
    c = cfg["neural"]
    nm, epochs = fit_neural(d["fit"], d["y_fit"], d["val"], d["y_val"], c, seed)
    nm.save(models_dir)
    raw = nm.predict_proba(d["test"], calibrated=False)
    z = logit_gap(nm.model, nm._X(d["test"]))
    temp = sigmoid(z / nm.calib["temperature"])
    platt = nm.predict_proba(d["test"])
    mc_mean, mc_sd = nm.mc_dropout(d["test"], c["mc_passes"], seed)
    out = {}
    for tag, p in (("raw", raw), ("temperature", temp), ("platt", platt), ("mc_dropout_mean", mc_mean)):
        thr = float(np.quantile(p, 0.90))       # same yes/no rule for every version: flag the riskiest 10%
        out[tag] = classification_metrics(d["y_test"], p, threshold=thr)
    one, b32 = d["test"].iloc[:1], d["test"].iloc[:32]
    lat = {"batch1": latency(lambda: nm.predict_proba(one)), "batch32": latency(lambda: nm.predict_proba(b32))}
    return {"metrics": out, "calibration": nm.calib, "epochs": epochs, "latency": lat, "p_test": platt, "p_raw": raw,
            "mc_sd": mc_sd, "model": nm}
