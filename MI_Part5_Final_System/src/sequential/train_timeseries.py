"""Project 4 forecaster inside the integrated system: Poisson LSTM (MI Part 4's best totals model).

Windowing comes from sequences.py (6-month lookback, 3-month horizon H). The horizon is 3 months because the
data is monthly and the business question is next quarter; a 14 or 30 step horizon fits daily data.
Reports MAE, MASE and MAPE on monthly totals for each step of the horizon, MC Dropout intervals and
conformal intervals (80% nominal), and plots.
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import sequences as sq
from models import LSTMForecaster, mc_dropout, predict, set_seed, train_regressor
from mlops.utils import latency


def load_windows(cfg, root):
    df = pd.read_csv(Path(root) / cfg["paths"]["data_base"] / "member_months.csv", dtype={"zip": str})
    members, months, piv, static, _ = sq.member_arrays(df)
    W = {k: sq.windows(piv, static, months, ends, members) for k, ends in
         (("train", sq.TRAIN_ENDS), ("test", sq.TEST_ENDS), ("drift", sq.DRIFT_ENDS))}
    return members, months, piv, W


def run(cfg, root, models_dir, artifacts, seed):
    c = cfg["sequential"]
    members, months, piv, W = load_windows(cfg, root)
    Xtr, Str, Ytr, rtr = W["train"]
    rng = np.random.default_rng(seed)
    val_m = set(rng.choice(members, int(0.2 * len(members)), replace=False))
    is_val = np.array([r[0] in val_m for r in rtr]); fit = ~is_val
    sc = sq.Scaler().fit(Xtr[fit])
    Yk = (Ytr / 1000).astype(np.float32)
    set_seed(seed)
    f = c["forecaster"]
    m = LSTMForecaster(len(sq.DYN), Str.shape[1], hidden=f["hidden"])
    m, log, secs = train_regressor(m, sc(Xtr[fit]), Str[fit], Yk[fit], sc(Xtr[is_val]), Str[is_val], Yk[is_val],
                                   epochs=f["epochs"], lr=f["lr"], patience=f["patience"], loss=f["loss"], seed=seed)
    torch.save(m.state_dict(), Path(models_dir) / "sequential_lstm.pt")
    scale = sq.naive_scale(piv, months)
    pv = np.exp(predict(m, sc(Xtr[is_val]), Str[is_val])) * 1000
    q = np.quantile(np.abs(Ytr[is_val] - pv), c["interval"], axis=0)          # conformal half-width per step
    joblib.dump({"scaler": sc, "d_static": Str.shape[1], "conformal_halfwidth": q}, Path(models_dir) / "sequential_meta.joblib")
    out, preds = {}, {}
    for split in ("test", "drift"):
        X, S, Y, rows = W[split]
        P = np.exp(predict(m, sc(X), S)) * 1000
        preds[split] = (P, Y, rows)
        base = sq.baselines(rows, piv, months)["Mean of last 6 months"]
        res = {"overall": sq.scores(Y, P, scale), "baseline_mean6": sq.scores(Y, base, scale)}
        for h in range(sq.H):
            res[f"step_{h + 1}"] = sq.scores(Y[:, h:h + 1], P[:, h:h + 1], scale)
        MC = np.exp(mc_dropout(m, sc(X), S, passes=c["mc_passes"], seed=seed)) * 1000
        a = (1 - c["interval"]) / 2
        lo, hi = np.quantile(MC, a, 0), np.quantile(MC, 1 - a, 0)
        res["mc_dropout_coverage"] = float(((Y >= lo) & (Y <= hi)).mean())
        res["conformal_coverage"] = float(((Y >= np.clip(P - q, 0, None)) & (Y <= P + q)).mean())
        out[split] = res
    X, S = sc(W["test"][0][:32]), W["test"][1][:32]
    m.eval()
    with torch.no_grad():
        lat = {"batch1": latency(lambda: m(torch.tensor(X[:1]), torch.tensor(S[:1]))),
               "batch32": latency(lambda: m(torch.tensor(X), torch.tensor(S)))}

    # plots: totals true vs predicted, residuals, one member with intervals
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for split, e in (("test", "2026-02"), ("drift", "2026-06")):
        P, Y, rows = preds[split]
        idx = [i for i, r in enumerate(rows) if r[1] == e]
        lab = months[months.index(e) + 1: months.index(e) + 4]
        ax[0].plot(lab, Y[idx].sum(0) / 1e3, "k-o", label="actual" if split == "test" else None)
        ax[0].plot(lab, P[idx].sum(0) / 1e3, "C2--o", label="Poisson LSTM" if split == "test" else None)
    ax[0].set_title("Monthly total cost, all members ($k)"); ax[0].legend(fontsize=8); ax[0].tick_params(axis="x", rotation=45)
    P, Y, rows = preds["test"]
    ax[1].hist(np.clip((P - Y).ravel(), -6000, 6000), bins=60, color="#1f5fbf"); ax[1].set_title("Residuals, test months (clipped at $6k)")
    i = int(np.argsort([r[3].mean() for r in rows][:len(members)])[int(0.9 * len(members))])
    e = rows[i][1]; lab = months[months.index(e) - 5: months.index(e) + 4]
    ax[2].plot(lab[:6], rows[i][3], "k-o", label="history"); ax[2].plot(lab[6:], Y[i], "ko", mfc="white", label="actual")
    ax[2].plot(lab[6:], P[i], "C2-o", label="forecast")
    ax[2].fill_between(lab[6:], np.clip(P[i] - q, 0, None), P[i] + q, color="C1", alpha=0.25, label="conformal 80%")
    ax[2].set_title(f"Member {rows[i][0]}"); ax[2].legend(fontsize=8); ax[2].tick_params(axis="x", rotation=45)
    plt.tight_layout(); plt.savefig(Path(artifacts) / "ts_forecast.png", dpi=130); plt.close()
    return {"metrics": out, "epochs": len(log), "train_seconds": secs, "latency": lat, "conformal_halfwidth": q.round(2).tolist(),
            "model": m, "scaler": sc}


def forecast_member(model, scaler, history, static):
    """API helper: history = 6 x 5 array of the last 6 months, static = 8 numbers. Returns 3 monthly forecasts ($)."""
    X = scaler(np.asarray(history, np.float32)[None]); S = np.asarray(static, np.float32)[None]
    return (np.exp(predict(model, X, S)) * 1000)[0]
