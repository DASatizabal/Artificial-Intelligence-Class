"""Ablation: train the Project 3 MLP with 0%, 10% and 25% synthetic high-cost rows (plus the cap, 1.0 x),
with and without class weights, and compare on the same real test rows.

Mix level = share of the high-cost training rows that are synthetic after augmenting:
  10% -> 115 synthetic rows next to 1,035 real ones; 25% -> 345; cap (50%) -> 1,035.
Test rows are always 100% real.
"""
import numpy as np
import pandas as pd

from tabular_data import CAT, NUM
from neural.train_mlp import fit_neural
from mlops.eval_pipeline import classification_metrics
from generative import vae_synth as vs


def run(d, cfg, seed, derived_dir):
    g = cfg["generative"]
    nn_cfg = cfg["neural"]
    # fit the VAE on the preprocessed real high-cost FIT rows (validation and test are never seen)
    from tabular_data import preprocessor
    pre = preprocessor().fit(d["fit"][NUM + CAT])
    Xfit = pre.transform(d["fit"][NUM + CAT]).astype(np.float32)
    Xmin = Xfit[d["y_fit"] == 1]
    vae, log = vs.train_vae(Xmin, g, seed)
    groups = vs.onehot_groups(pre)
    n_min = len(Xmin)
    cap = int(g["cap_per_class"] * n_min)
    levels = list(g["mix_levels"]) + ["cap"]
    rows, synth_all = [], None
    for lvl in levels:
        n_syn = cap if lvl == "cap" else int(round(lvl * n_min / (1 - lvl)))
        n_syn = min(n_syn, cap)
        Xs = None
        if n_syn:
            Xs, info = vs.sample(vae, n_syn, g, Xmin, groups, seed)
            if lvl == "cap":
                synth_all = (Xs, info)
        for cw in ("balanced", None):
            nm, epochs = fit_neural(d["fit"], d["y_fit"], d["val"], d["y_val"], nn_cfg, seed,
                                    extra_X=Xs, extra_y=np.ones(n_syn, int) if n_syn else None, class_weight=cw)
            p = nm.predict_proba(d["test"])
            m = classification_metrics(d["y_test"], p, threshold=float(np.quantile(p, 0.90)))
            p_raw = nm.predict_proba(d["test"], calibrated=False)
            rows.append({"mix": "cap (50%)" if lvl == "cap" else f"{int(lvl * 100)}%", "synthetic_rows": n_syn,
                         "class_weights": cw or "none", "epochs": epochs, "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                         "recall_top10": m["recall_high"], "recall_at_0.5_uncalibrated": float(((p_raw >= 0.5) & (d["y_test"] == 1)).sum() / d["y_test"].sum()),
                         "calibration_gap": m["calibration_gap"]})
    table = pd.DataFrame(rows)
    base = table[table.mix == "0%"].set_index("class_weights")
    for col in ("roc_auc", "pr_auc", "recall_top10", "recall_at_0.5_uncalibrated"):
        table[f"delta_{col}"] = table.apply(lambda r: r[col] - base.at[r["class_weights"], col], axis=1)
    Xs, info = synth_all
    Xval = pre.transform(d["val"][NUM + CAT]).astype(np.float32)[d["y_val"] == 1]
    priv = vs.privacy(Xs, Xmin, Xval, seed)
    frame = vs.to_frame(Xs, pre)
    frame.to_csv(derived_dir / "synthetic_high_cost.csv", index=False)
    # realism: compare means of the real and synthetic high-cost rows on the scaled numeric features
    names = list(pre.get_feature_names_out())
    real_vs_syn = pd.DataFrame({"feature": [n.split("__")[1] for n in names[:len(NUM)]],
                                "real_mean": Xmin[:, :len(NUM)].mean(0).round(3), "synthetic_mean": Xs[:, :len(NUM)].mean(0).round(3),
                                "real_sd": Xmin[:, :len(NUM)].std(0).round(3), "synthetic_sd": Xs[:, :len(NUM)].std(0).round(3)})
    return {"table": table, "privacy": priv, "sampling": info, "vae_final": log[-1], "real_minority_rows": n_min,
            "cap_rows": cap, "real_vs_synthetic": real_vs_syn}
