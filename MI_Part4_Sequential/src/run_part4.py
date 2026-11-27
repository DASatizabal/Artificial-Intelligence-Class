"""MI Part 4: sequential and Transformer models.

Track A (time series): forecast each member's cost for the next 3 months from the last 6 months, with naive
baselines, a linear model, an LSTM and a Transformer. Metrics: MAE, MASE, MAPE on monthly totals, ranking of
next quarter's high-cost members, MC Dropout and conformal intervals, a drift test, latency.
Track B (text): a small Transformer intent classifier vs AI Part 3's bag-of-words model.
Run from the project folder:  python src/run_part4.py   (seed 42, CPU, about 2 minutes)
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sequences as sq
from models import (LSTMForecaster, TransformerForecaster, latency_ms, mc_dropout, n_params, predict,
                    set_seed, train_regressor)
import text_transformer as tt
from intent_baseline import IntentClassifier

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
NUM = ["age", "chronic_conditions", "miles_to_pcp", "saw_pcp_last_3m", "er_visits_6m", "admits_12m",
       "cost_month", "cost_prior_3m", "cost_prior_12m"]
CAT = ["sex", "county", "plan_type"]


def to_dollars(logp):
    return np.clip(np.expm1(logp), 0, None)


def forecast_track():
    df = pd.read_csv(ROOT / "data" / "member_months.csv", dtype={"zip": str})
    members, months, piv, static, _ = sq.member_arrays(df)
    Xtr, Str, Ytr, rtr = sq.windows(piv, static, months, sq.TRAIN_ENDS, members)
    Xte, Ste, Yte, rte = sq.windows(piv, static, months, sq.TEST_ENDS, members)
    Xdr, Sdr, Ydr, rdr = sq.windows(piv, static, months, sq.DRIFT_ENDS, members)
    # validation: 20% of MEMBERS (all their training windows), only for early stopping
    rng = np.random.default_rng(SEED)
    val_m = set(rng.choice(members, int(0.2 * len(members)), replace=False))
    is_val = np.array([r[0] in val_m for r in rtr])
    sc = sq.Scaler().fit(Xtr[~is_val])
    Xtr_s, Xte_s, Xdr_s = sc(Xtr), sc(Xte), sc(Xdr)
    Ytr_l = np.log1p(Ytr).astype(np.float32)
    fit = ~is_val
    scale = sq.naive_scale(piv, months)

    preds_te, preds_dr, info, logs, models = {}, {}, [], {}, {}
    for name, P in sq.baselines(rte, piv, months).items():
        preds_te[name] = P
    for name, P in sq.baselines(rdr, piv, months).items():
        preds_dr[name] = P

    flat = lambda X, S: np.c_[X.reshape(len(X), -1), S]
    t0 = time.perf_counter()
    ridge = Ridge(alpha=1.0).fit(flat(Xtr_s[fit], Str[fit]), Ytr_l[fit])
    info.append({"model": "Linear (ridge) on the flattened window", "params": int(ridge.coef_.size + ridge.intercept_.size),
                 "train_seconds": round(time.perf_counter() - t0, 2), "epochs": None})
    logp = {info[-1]["model"]: (ridge.predict(flat(Xtr_s[is_val], Str[is_val])), ridge.predict(flat(Xte_s, Ste)),
                                ridge.predict(flat(Xdr_s, Sdr)))}

    for name, ctor in (("LSTM (hidden 64)", lambda: LSTMForecaster(len(sq.DYN), Str.shape[1])),
                       ("Transformer (2 layers, 4 heads, d 32)", lambda: TransformerForecaster(len(sq.DYN), Str.shape[1], sq.L))):
        set_seed()
        m = ctor()
        m, log, secs = train_regressor(m, Xtr_s[fit], Str[fit], Ytr_l[fit], Xtr_s[is_val], Str[is_val], Ytr_l[is_val])
        models[name], logs[name] = m, log
        info.append({"model": name, "params": n_params(m), "train_seconds": secs, "epochs": len(log)})
        logp[name] = (predict(m, Xtr_s[is_val], Str[is_val]), predict(m, Xte_s, Ste), predict(m, Xdr_s, Sdr))

    # A model trained on log(cost) predicts the TYPICAL member (close to a median), which undercounts totals.
    # Tried first: Duan's smearing factor (average of exp(residual) on validation members). It overshoots
    # here because so many months are $0 and the residuals are huge, so it is recorded, not used.
    smear = {}
    for name, (pv, pt, pd_) in logp.items():
        preds_te[name] = to_dollars(pt); preds_dr[name] = to_dollars(pd_)
        f = np.exp(Ytr_l[is_val] - pv).mean(0)
        sm = np.clip(np.exp(pt) * f - 1, 0, None)
        smear[name] = {"factors": np.round(f, 2).tolist(), "test_total_bias_pct": sq.scores(Yte, sm, scale)["total_bias_pct"]}
    # The fix used instead: train a second copy of each model on dollars with a Poisson loss (log link), so it
    # learns the AVERAGE member. Same inputs, same split.
    Ytr_k = (Ytr / 1000).astype(np.float32)
    t0 = time.perf_counter()
    pr = PoissonRegressor(alpha=1e-4, max_iter=1000).fit(flat(Xtr_s[fit], Str[fit]), Ytr_k[fit].sum(1))
    share = Ytr_k[fit].mean(0) / Ytr_k[fit].mean(0).sum()          # split the 3-month total across the months
    nm = "Linear Poisson (mean forecast)"
    info.append({"model": nm, "params": int(pr.coef_.size + 1), "train_seconds": round(time.perf_counter() - t0, 2), "epochs": None})
    preds_te[nm] = np.outer(pr.predict(flat(Xte_s, Ste)), share) * 1000; preds_dr[nm] = np.outer(pr.predict(flat(Xdr_s, Sdr)), share) * 1000
    for name, ctor in (("LSTM Poisson (mean forecast)", lambda: LSTMForecaster(len(sq.DYN), Str.shape[1])),
                       ("Transformer Poisson (mean forecast)", lambda: TransformerForecaster(len(sq.DYN), Str.shape[1], sq.L))):
        set_seed()
        m = ctor()
        m, log, secs = train_regressor(m, Xtr_s[fit], Str[fit], Ytr_k[fit], Xtr_s[is_val], Str[is_val], Ytr_k[is_val], loss="poisson")
        logs[name] = log
        info.append({"model": name, "params": n_params(m), "train_seconds": secs, "epochs": len(log)})
        preds_te[name] = np.exp(predict(m, Xte_s, Ste)) * 1000; preds_dr[name] = np.exp(predict(m, Xdr_s, Sdr)) * 1000

    rows = []
    for name in preds_te:
        rows.append({"model": name, **{f"test_{k}": v for k, v in sq.scores(Yte, preds_te[name], scale).items()},
                     **{f"drift_{k}": v for k, v in sq.scores(Ydr, preds_dr[name], scale).items()}})
    table = pd.DataFrame(rows).merge(pd.DataFrame(info), on="model", how="left")

    # ranking next quarter's high-cost members (the MI Part 2 question) on the same test rows
    tr_rows = df.drop_duplicates()
    tr_rows = tr_rows[(tr_rows.month >= "2025-01") & (tr_rows.month <= "2025-09")]
    cutoff = float(tr_rows["cost_next_3m"].quantile(0.90))
    y_hc = np.array([r[2] >= cutoff for r in rte]).astype(int)
    te_rows = df.drop_duplicates().set_index(["member_id", "month"]).loc[[(r[0], r[1]) for r in rte]].reset_index()
    pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", Pipeline([("f", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                                                               ("o", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    lr = Pipeline([("p", pre), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(
        tr_rows[NUM + CAT], (tr_rows["cost_next_3m"] >= cutoff).astype(int))
    rank = {"Logistic regression, balanced (MI Part 2 champion)": round(roc_auc_score(y_hc, lr.predict_proba(te_rows[NUM + CAT])[:, 1]), 4)}
    for name, P in preds_te.items():
        rank[name] = round(roc_auc_score(y_hc, P.sum(1)), 4)
    table["test_high_cost_roc_auc"] = table["model"].map(rank)

    # intervals: MC Dropout (model uncertainty only) vs split conformal (validation residuals), 80% nominal
    intervals = []
    for name, m in models.items():
        P = mc_dropout(m, Xte_s, Ste)                                    # (30, n, 3) in log space
        lo, hi = to_dollars(np.quantile(P, 0.10, 0)), to_dollars(np.quantile(P, 0.90, 0))
        mc_cov = float(((Yte >= lo) & (Yte <= hi)).mean())
        res = np.abs(predict(m, Xtr_s[is_val], Str[is_val]) - Ytr_l[is_val])
        q = np.quantile(res, 0.80, axis=0)
        mid = predict(m, Xte_s, Ste)
        clo, chi = to_dollars(mid - q), to_dollars(mid + q)
        intervals.append({"model": name, "mc_dropout_coverage": round(mc_cov, 4),
                          "mc_dropout_median_width": round(float(np.median(hi - lo)), 2),
                          "conformal_coverage": round(float(((Yte >= clo) & (Yte <= chi)).mean()), 4),
                          "conformal_median_width": round(float(np.median(chi - clo)), 2)})
        if name.startswith("LSTM"):
            ex = (P, lo, hi, clo, chi)

    # latency, batch 1 and batch 32 (100 runs each)
    lat = []
    for name, m in models.items():
        m.eval()
        for b in (1, 32):
            x, s = torch.tensor(Xte_s[:b]), torch.tensor(Ste[:b])
            with torch.no_grad():
                mu, sd = latency_ms(lambda: m(x, s))
            lat.append({"model": name, "batch": b, "ms_mean": mu, "ms_std": sd})
    for b in (1, 32):
        F = flat(Xte_s[:b], Ste[:b]); mu, sd = latency_ms(lambda: ridge.predict(F))
        lat.append({"model": "Linear (ridge) on the flattened window", "batch": b, "ms_mean": mu, "ms_std": sd})

    # plots
    test_months, drift_months = months[months.index("2026-02"):months.index("2026-05") + 1], months[months.index("2026-06"):]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    tot = lambda P, rows, e: P[[i for i, r in enumerate(rows) if r[1] == e]].sum(0)
    show = ["Mean of last 6 months", "LSTM (hidden 64)", "LSTM Poisson (mean forecast)", "Transformer Poisson (mean forecast)"]
    for e, rows_, Y, P_ in (("2026-02", rte, Yte, preds_te), ("2026-06", rdr, Ydr, preds_dr)):
        lab = months[months.index(e) + 1: months.index(e) + 4]
        ax[0].plot(lab, tot(Y, rows_, e) / 1e3, "k-o", lw=2, label="actual" if e == "2026-02" else None)
        for k, name in enumerate(show):
            ax[0].plot(lab, tot(P_[name], rows_, e) / 1e3, "--", color=f"C{k}", label=name.replace(" (mean forecast)", "").split(" (")[0] if e == "2026-02" else None)
    ax[0].axvline(2.5, color="gray", ls=":"); ax[0].text(2.6, ax[0].get_ylim()[1] * 0.95, "Pinecrest leaves", fontsize=8)
    ax[0].set_ylabel("total monthly cost, all members ($ thousands)"); ax[0].set_title("Population totals: actual vs forecast"); ax[0].legend(fontsize=7)
    ax[0].tick_params(axis="x", rotation=45)
    r = (preds_te["LSTM (hidden 64)"] - Yte).ravel()
    ax[1].hist(np.clip(r, -6000, 6000), bins=60, color="#1f5fbf"); ax[1].set_title("LSTM residuals (test months, clipped at $6k)")
    ax[1].set_xlabel("forecast minus actual ($)")
    P, lo, hi, clo, chi = ex
    hist_mean = np.array([r_[3].mean() for r_ in rte][:len(members)])  # a member with steady, higher-than-usual bills
    i = int(np.argsort(hist_mean)[int(0.90 * len(members))])
    lab = months[months.index(rte[i][1]) - 5: months.index(rte[i][1]) + 4]
    ax[2].plot(lab[:6], rte[i][3], "k-o", label="history")
    ax[2].plot(lab[6:], Yte[i], "ko", mfc="white", label="actual")
    ax[2].plot(lab[6:], preds_te["LSTM (hidden 64)"][i], "C2-o", label="LSTM forecast")
    ax[2].fill_between(lab[6:], lo[i], hi[i], color="C2", alpha=0.35, label="MC Dropout 80%")
    ax[2].fill_between(lab[6:], clo[i], chi[i], color="C1", alpha=0.15, label="conformal 80%")
    ax[2].set_title(f"Member {rte[i][0]}: forecast with intervals"); ax[2].legend(fontsize=7); ax[2].tick_params(axis="x", rotation=45)
    plt.tight_layout(); plt.savefig(OUT / "forecast_plots.png", dpi=140); plt.close()

    fig, ax = plt.subplots(figsize=(6, 3.6))
    for name, log in logs.items():
        if "Poisson" in name:
            continue                      # different loss scale; logged in the CSV
        d = pd.DataFrame(log); ax.plot(d.epoch, d.train_loss, "--", label=f"{name.split(' (')[0]} train"); ax.plot(d.epoch, d.val_loss, label=f"{name.split(' (')[0]} val")
    ax.set_xlabel("epoch"); ax.set_ylabel("MSE on log(1 + cost)"); ax.set_title("Forecaster training curves"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "forecast_training_curves.png", dpi=140); plt.close()

    tm = models["Transformer (2 layers, 4 heads, d 32)"]
    predict(tm, Xte_s[:512], Ste[:512]); A = tm.last_attention.mean(0).numpy()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(A, cmap="Blues"); lab = [f"t-{5 - k}" if k < 5 else "t" for k in range(6)]
    ax.set_xticks(range(6), lab); ax.set_yticks(range(6), lab); ax.set_xlabel("month attended to"); ax.set_ylabel("month doing the looking")
    ax.set_title("Forecaster attention (last layer, avg)", fontsize=9); plt.colorbar(im, fraction=0.046)
    plt.tight_layout(); plt.savefig(OUT / "forecast_attention.png", dpi=140); plt.close()

    pd.concat([pd.DataFrame(l).assign(model=n) for n, l in logs.items()]).to_csv(OUT / "forecast_training_logs.csv", index=False)
    table.to_csv(OUT / "forecast_comparison.csv", index=False)
    return {"smearing_attempt": smear, "ranking_roc_auc": rank, "windows": {"train": int(fit.sum()), "validation": int(is_val.sum()), "test": len(Xte), "drift": len(Xdr)},
            "lookback": sq.L, "horizon": sq.H, "mase_scale_dollars": round(scale, 2), "high_cost_cutoff": round(cutoff, 2),
            "comparison": table.to_dict("records"), "intervals": intervals, "latency": lat,
            "attention_last_layer": np.round(A, 3).tolist()}


def text_track():
    req = pd.read_csv(ROOT / "data" / "nlp" / "requests.csv")
    chal = pd.read_csv(ROOT / "data" / "nlp" / "challenge_requests.csv")
    train, test = train_test_split(req, test_size=0.30, stratify=req["intent"], random_state=SEED)    # same as AI Part 3
    fit, val = train_test_split(train, test_size=0.15, stratify=train["intent"], random_state=SEED)
    labels = sorted(req["intent"].unique()); lid = {l: i for i, l in enumerate(labels)}
    bow = IntentClassifier("bow").fit(train["utterance"], train["intent"])
    vocab = tt.Vocab().fit(fit["utterance"])
    enc = lambda d: vocab.encode(list(d["utterance"]))
    set_seed()
    m = tt.TextTransformer(len(vocab.itos), len(labels))
    m, log, secs = tt.train_classifier(m, enc(fit), fit["intent"].map(lid).to_numpy(), enc(val), val["intent"].map(lid).to_numpy())
    rows = []
    for name, d in (("test", test), ("challenge", chal)):
        pb = bow.predict(d["utterance"]); pt = np.array(labels)[tt.predict_proba(m, enc(d)).argmax(1)]
        for model, p in (("Bag-of-words + logistic regression (AI Part 3)", pb), ("Transformer (2 layers, 4 heads, d 64)", pt)):
            rows.append({"model": model, "set": name, "n": len(d), "accuracy": round(accuracy_score(d["intent"], p), 4),
                         "macro_f1": round(f1_score(d["intent"], p, average="macro"), 4)})
    res = pd.DataFrame(rows)
    pt_ch = np.array(labels)[tt.predict_proba(m, enc(chal)).argmax(1)]; pb_ch = bow.predict(chal["utterance"])
    diffs = chal.assign(bow=pb_ch, transformer=pt_ch)
    diffs = diffs[(diffs.bow != diffs.intent) | (diffs.transformer != diffs.intent)][["request_id", "utterance", "intent", "bow", "transformer"]]
    unk = float(np.mean([w not in vocab.stoi for t in chal["utterance"] for w in tt.tokenize(t)]))
    lat = []
    for b in (1, 32):
        X = torch.tensor(enc(test)[:b]); mu, sd = latency_ms(lambda: m(X))
        lat.append({"model": "Transformer", "batch": b, "ms_mean": mu, "ms_std": sd})
        T = list(test["utterance"][:b]); mu, sd = latency_ms(lambda: bow.predict_proba(T))
        lat.append({"model": "Bag-of-words + LR", "batch": b, "ms_mean": mu, "ms_std": sd})

    # attention picture for one challenge request
    ex = chal[chal.request_id == diffs.request_id.iloc[0]] if len(diffs) else chal.iloc[:1]
    ids = enc(ex); tt.predict_proba(m, ids)
    toks = tt.tokenize(ex["utterance"].iloc[0])[:tt.MAX_LEN]; A = m.last_attention[0, :len(toks), :len(toks)].numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    im = ax[0].imshow(A, cmap="Blues"); ax[0].set_xticks(range(len(toks)), toks, rotation=60, fontsize=8); ax[0].set_yticks(range(len(toks)), toks, fontsize=8)
    ax[0].set_title(f"Attention, last layer: \"{ex['utterance'].iloc[0][:60]}\"", fontsize=9)
    cm = confusion_matrix(chal["intent"], pt_ch, labels=labels)
    ax[1].imshow(cm, cmap="Blues")
    for a in range(len(labels)):
        for b in range(len(labels)):
            ax[1].text(b, a, cm[a, b], ha="center", va="center", color="white" if cm[a, b] > cm.max() / 2 else "black")
    sh = [l.replace("_", "\n") for l in labels]
    ax[1].set_xticks(range(len(labels)), sh, fontsize=8); ax[1].set_yticks(range(len(labels)), sh, fontsize=8)
    ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true"); ax[1].set_title("Transformer on the challenge set", fontsize=9)
    plt.tight_layout(); plt.savefig(OUT / "text_transformer.png", dpi=140); plt.close()
    pd.DataFrame(log).to_csv(OUT / "text_training_log.csv", index=False)
    return {"split": {"fit": len(fit), "validation": len(val), "test": len(test), "challenge": len(chal)},
            "vocab_size": len(vocab.itos), "challenge_unknown_word_share": round(unk, 4), "params": n_params(m),
            "train_seconds": secs, "epochs": len(log), "results": res.to_dict("records"),
            "challenge_disagreements": diffs.to_dict("records"), "latency": lat}


def main():
    t0 = time.perf_counter()
    f = forecast_track()
    t = text_track()
    with open(OUT / "metrics.json", "w") as fh:
        json.dump({"seed": SEED, "forecast": f, "text": t, "runtime_seconds": round(time.perf_counter() - t0, 1)}, fh, indent=2,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(pd.DataFrame(f["comparison"]).to_string(index=False)); print(pd.DataFrame(f["intervals"]).to_string(index=False))
    print(pd.DataFrame(f["latency"]).to_string(index=False)); print(pd.DataFrame(t["results"]).to_string(index=False))
    print(pd.DataFrame(t["challenge_disagreements"]).to_string(index=False)); print(pd.DataFrame(t["latency"]).to_string(index=False))
    print({k: v for k, v in t.items() if k not in ("results", "challenge_disagreements", "latency")})


if __name__ == "__main__":
    main()
