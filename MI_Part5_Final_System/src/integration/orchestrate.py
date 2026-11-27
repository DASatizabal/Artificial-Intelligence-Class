"""End-to-end DAG for the integrated system.

  load_config + seed -> load data -> classic -> neural (MC Dropout + calibration) -> generative (VAE
  augmentation ablation) -> sequential (forecaster + text Transformer) -> graph (link prediction) ->
  rl (Q-learning) -> drift (PSI) -> register artifacts, append every metric to outputs/run_log.csv,
  export the system diagram and comparison tables to docs/.

Usage (from the MI_Part5_Final_System folder):
  python src/integration/orchestrate.py                                   # every stage in configs/default.yaml
  python src/integration/orchestrate.py --stages classic,neural
  python src/integration/orchestrate.py --stages generative,neural,sequential --config configs/default.yaml
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "src" / "sequential"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score  # noqa: E402

from mlops.utils import RunLogger, load_config, new_run_id, set_seed, sha256  # noqa: E402
from mlops.eval_pipeline import drift_report  # noqa: E402
import tabular_data as td  # noqa: E402

ORDER = ["classic", "neural", "generative", "sequential", "graph", "rl", "drift"]


def system_diagram(path):
    W = 0.17
    boxes = [("Data (base)\nclaims, map, doctors,\nrequests, visit graph", 0.01, 0.50, "#c8d3e6", W),
             ("Augment (VAE)\nsynthetic high-cost\nmembers", 0.21, 0.82, "#e6e0f0", W),
             ("Supervised\nclassic LR + neural MLP\n(MC Dropout, calibration)", 0.21, 0.50, "#d7ece9", W),
             ("Sequential\nPoisson LSTM forecast\n+ text Transformer", 0.41, 0.50, "#d7ece9", W),
             ("Graph recommender\nAdamic-Adar + distance", 0.61, 0.50, "#f3e3c8", W),
             ("RL policy\nQ-learning routing", 0.81, 0.50, "#f3e3c8", W),
             ("API (FastAPI)\n/predict  /recommend\n/forecast  /policy  /intent", 0.61, 0.13, "#f2d4d0", W),
             ("MLOps sidecar (every stage)\nrun_log.csv with data + config hashes, YAML configs,\nmodel cards, drift check (PSI + tail), pytest + CI", 0.01, 0.13, "#eeeeee", 0.50)]
    fig, ax = plt.subplots(figsize=(13, 5)); ax.axis("off")
    for t, x, y, c, w in boxes:
        ax.add_patch(FancyBboxPatch((x, y - 0.1), w, 0.2, boxstyle="round,pad=0.01", fc=c, ec="#333"))
        ax.text(x + w / 2, y, t, ha="center", va="center", fontsize=8.5)
    arrows = [((0.18, 0.50), (0.21, 0.50)), ((0.10, 0.61), (0.21, 0.80)), ((0.295, 0.71), (0.295, 0.61)),
              ((0.38, 0.50), (0.41, 0.50)), ((0.58, 0.50), (0.61, 0.50)), ((0.78, 0.50), (0.81, 0.50)),
              ((0.295, 0.39), (0.63, 0.24)), ((0.495, 0.39), (0.66, 0.24)), ((0.695, 0.39), (0.695, 0.24)), ((0.895, 0.39), (0.76, 0.24))]
    for a_, b_ in arrows:
        ax.annotate("", xy=b_, xytext=a_, arrowprops=dict(arrowstyle="->", color="#333"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("MI Part 5: Data -> Augment -> Supervised -> Sequential -> Graph -> RL, with the MLOps logger alongside", fontsize=11)
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


def plots_supervised(d, cl, nn, art):
    y = d["y_test"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for k, (name, p) in enumerate((("Classic LR (balanced)", cl["p_test"]), ("Neural MLP + Platt", nn["p_test"]))):
        cm = confusion_matrix(y, (p >= np.quantile(p, 0.9)).astype(int))
        ax[k].imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax[k].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax[k].set_xticks([0, 1], ["not high", "high"]); ax[k].set_yticks([0, 1], ["not high", "high"])
        ax[k].set_title(f"{name}, riskiest 10% flagged", fontsize=9); ax[k].set_xlabel("predicted"); ax[k].set_ylabel("true")
    ax[2].plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    for name, p in (("Classic LR (balanced)", cl["p_test"]), ("Neural MLP, raw", nn["p_raw"]), ("Neural MLP + Platt", nn["p_test"])):
        q = np.quantile(p, np.linspace(0, 1, 11)); q[-1] += 1e-9
        xs = [p[(p >= q[i]) & (p < q[i + 1])].mean() for i in range(10)]; ys = [y[(p >= q[i]) & (p < q[i + 1])].mean() for i in range(10)]
        ax[2].plot(xs, ys, "o-", ms=3, label=name)
    ax[2].set_xlabel("predicted P(high-cost)"); ax[2].set_ylabel("real share"); ax[2].set_title("Reliability diagram (test months)", fontsize=9); ax[2].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(art / "supervised_confusion_reliability.png", dpi=130); plt.close()


def main(stages=None, config="configs/default.yaml"):
    t_all = time.perf_counter()
    cfg, _ = load_config("none", default=Path(config).name)
    for s in ORDER:
        cfg[s] = load_config(s, default=Path(config).name)[0].get(s, {})
    seed = cfg["seed"]; set_seed(seed)
    stages = [s for s in ORDER if s in (stages or cfg["stages"])]
    P = {k: ROOT / v for k, v in cfg["paths"].items()}
    for k in ("data_derived", "models", "artifacts"):
        P[k].mkdir(parents=True, exist_ok=True)
    run_id = new_run_id()
    log = RunLogger(P["run_log"], run_id, seed)
    ch = {s: load_config(s, default=Path(config).name)[1] for s in ORDER}
    base = P["data_base"]
    h_claims = sha256(base / "member_months.csv")
    summary, artifacts = {"run_id": run_id, "stages": stages}, []
    need_tab = any(s in stages for s in ("classic", "neural", "generative", "drift"))
    d = td.load(cfg, ROOT) if need_tab else None

    if "classic" in stages:
        from classic import train_tabular
        cl = train_tabular.run(d, cfg, P["models"])
        m = cl["metrics"]
        for k in ("roc_auc", "pr_auc", "f1_macro", "accuracy", "recall_high", "ece", "calibration_gap", "regression_mae", "regression_r2"):
            log.log("classic", k, m[k], h_claims, ch["classic"], params=cfg["classic"]["classifier"])
        log.log("classic", "latency_batch1", m["latency_ms_batch1"], h_claims, ch["classic"], latency_ms=m["latency_ms_batch1"], notes="ms per call, mean of 100")
        log.log("classic", "latency_batch32", m["latency_ms_batch32"], h_claims, ch["classic"], latency_ms=m["latency_ms_batch32"], notes="ms per call, mean of 100")
        summary["classic"] = m
    if "neural" in stages:
        from neural import train_mlp
        nn = train_mlp.run(d, cfg, P["models"], seed)
        for tag, m in nn["metrics"].items():
            for k in ("roc_auc", "pr_auc", "f1_macro", "recall_high", "ece", "calibration_gap"):
                log.log("neural", f"{tag}_{k}", m[k], h_claims, ch["neural"], params={"hidden": cfg["neural"]["hidden"], "dropout": cfg["neural"]["dropout"]})
        for b, (mu, sd) in nn["latency"].items():
            log.log("neural", f"latency_{b}", mu, h_claims, ch["neural"], latency_ms=mu, notes=f"std {sd:.3f} ms")
        summary["neural"] = {"metrics": nn["metrics"], "calibration": nn["calibration"], "epochs": nn["epochs"],
                             "latency": nn["latency"]}
        if "classic" in stages:
            plots_supervised(d, cl, nn, P["artifacts"]); artifacts.append("supervised_confusion_reliability.png")
            # ensemble: average of the two models' percentile ranks (their raw scales differ)
            r = lambda p: pd.Series(p).rank(pct=True).to_numpy()
            ens = (r(cl["p_test"]) + r(nn["p_test"])) / 2
            summary["ensemble_rank_roc_auc"] = roc_auc_score(d["y_test"], ens)
            log.log("neural", "soft_vote_rank_roc_auc", summary["ensemble_rank_roc_auc"], h_claims, ch["neural"], notes="classic+neural rank average")
    if "generative" in stages:
        from generative import augment_ablation
        g = augment_ablation.run(d, cfg, seed, P["data_derived"])
        for _, row in g["table"].iterrows():
            for k in ("roc_auc", "pr_auc", "recall_top10", "delta_pr_auc"):
                log.log("generative", k, row[k], h_claims, ch["generative"],
                        params={"mix": row["mix"], "synthetic_rows": int(row["synthetic_rows"]), "class_weights": row["class_weights"]})
        for k, v in g["privacy"].items():
            log.log("generative", k, v, h_claims, ch["generative"], notes="privacy: distance to closest real record")
        g["table"].to_csv(P["artifacts"] / "augmentation_ablation.csv", index=False); artifacts.append("augmentation_ablation.csv")
        g["real_vs_synthetic"].to_csv(P["artifacts"] / "real_vs_synthetic.csv", index=False)
        summary["generative"] = {"table": g["table"].round(4).to_dict("records"), "privacy": g["privacy"], "sampling": g["sampling"],
                                 "real_minority_rows": g["real_minority_rows"], "cap_rows": g["cap_rows"],
                                 "real_vs_synthetic": g["real_vs_synthetic"].to_dict("records")}
    if "sequential" in stages:
        from sequential import train_timeseries, train_text_transformer
        h_seq = sha256(base / "member_months.csv")
        ts = train_timeseries.run(cfg, ROOT, P["models"], P["artifacts"], seed); artifacts.append("ts_forecast.png")
        for split, res in ts["metrics"].items():
            for k in ("MAE", "MASE", "MAPE_total"):
                log.log("sequential", f"{split}_{k}", res["overall"][k], h_seq, ch["sequential"], params={"model": "lstm", "loss": "poisson", "L": 6, "H": 3})
            for h in (1, 2, 3):
                log.log("sequential", f"{split}_step{h}_MAE", res[f"step_{h}"]["MAE"], h_seq, ch["sequential"])
            log.log("sequential", f"{split}_conformal_coverage", res["conformal_coverage"], h_seq, ch["sequential"], notes="80% nominal")
            log.log("sequential", f"{split}_mc_dropout_coverage", res["mc_dropout_coverage"], h_seq, ch["sequential"], notes="80% nominal")
        log.log("sequential", "forecast_latency_batch1", ts["latency"]["batch1"][0], h_seq, ch["sequential"], latency_ms=ts["latency"]["batch1"][0])
        tx = train_text_transformer.run(cfg, ROOT, P["models"], seed)
        h_txt = sha256(base / "nlp")
        for split, res in tx["metrics"].items():
            for k, v in res.items():
                log.log("sequential", f"text_{split}_{k}", v, h_txt, ch["sequential"], params={"model": "text_transformer"})
        log.log("sequential", "text_latency_batch1", tx["latency"]["batch1"][0], h_txt, ch["sequential"], latency_ms=tx["latency"]["batch1"][0])
        summary["sequential"] = {"forecast": ts["metrics"], "forecast_epochs": ts["epochs"], "forecast_latency": ts["latency"],
                                 "conformal_halfwidth": ts["conformal_halfwidth"], "text": tx["metrics"], "text_latency": tx["latency"]}
    if "graph" in stages:
        from graph import gnn_link_pred
        h_g = sha256(base / "visit_edges.csv", base / "member_provider_miles.csv")
        gr = gnn_link_pred.run(cfg, base, seed)
        for scorer, row in gr["table"].iterrows():
            for k, v in row.items():
                log.log("graph", k, v, h_g, ch["graph"], params={"scorer": scorer})
        gr["table"].to_csv(P["artifacts"] / "graph_scorers.csv")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        t = gr["table"]; x = np.arange(len(t))
        for i, k in enumerate(cfg["graph"]["k_values"]):
            ax.bar(x + (i - 0.5) * 0.38, t[f"hit_at_{k}"], 0.38, label=f"Hit@{k}")
        ax.set_xticks(x, [s.replace("_", "\n") for s in t.index], fontsize=8); ax.set_ylabel("share of members"); ax.legend()
        ax.set_title("Graph recommender: hidden visits found in the top K"); plt.tight_layout(); plt.savefig(P["artifacts"] / "graph_hit_at_k.png", dpi=130); plt.close()
        artifacts += ["graph_scorers.csv", "graph_hit_at_k.png"]
        summary["graph"] = {"table": gr["table"].round(4).to_dict("index"), "train_edges": gr["train_edges"], "test_edges": gr["test_edges"],
                            "test_members": gr["test_members"]}
    if "rl" in stages:
        from rl import q_learning
        h_rl = sha256(base / "kb" / "county_grid.csv")
        rl = q_learning.run(cfg, base, P["models"], P["artifacts"], seed)
        for k, v in rl["metrics"].items():
            if v is not None:
                log.log("rl", k, v, h_rl, ch["rl"], params={k2: cfg["rl"][k2] for k2 in ("episodes", "gamma", "alpha0", "eps_decay")})
        for _, row in rl["sensitivity"].iterrows():
            log.log("rl", "optimal_rate", row["optimal_rate"], h_rl, ch["rl"], params={"eps_decay": row["eps_decay"], "alpha0": row["alpha0"]}, notes="sensitivity")
            log.log("rl", "convergence_episode", row["convergence_episode"], h_rl, ch["rl"], params={"eps_decay": row["eps_decay"], "alpha0": row["alpha0"]}, notes="sensitivity")
        rl["sensitivity"].to_csv(P["artifacts"] / "rl_sensitivity.csv", index=False)
        artifacts += ["rl_policy.png", "rl_returns.csv", "rl_sensitivity.csv"]
        summary["rl"] = {"metrics": rl["metrics"], "sensitivity": rl["sensitivity"].to_dict("records")}
    if "drift" in stages:
        p0, p1 = cfg["split"]["post_drift"]
        post = d["df"][(d["df"].month >= p0) & (d["df"].month <= p1)]
        rep = drift_report(d["train"], post, td.NUM + ["cost_next_3m"])
        rep.to_csv(P["artifacts"] / "drift_psi.csv", index=False); artifacts.append("drift_psi.csv")
        for _, row in rep.iterrows():
            log.log("drift", f"psi_{row['column']}", row["psi"], h_claims, ch["drift"], notes=row["status"])
        # PSI averages over the whole distribution; access problems live in the tail, so also check the share of
        # members beyond the CMS 5-mile primary care limit
        tail = {"train_share_over_5mi": float((d["train"].miles_to_pcp > 5).mean()), "post_share_over_5mi": float((post.miles_to_pcp > 5).mean())}
        tail["ratio"] = tail["post_share_over_5mi"] / tail["train_share_over_5mi"]
        log.log("drift", "share_over_5mi_ratio_post_vs_train", tail["ratio"], h_claims, ch["drift"], notes="tail check next to PSI")
        post_auc = None
        if "classic" in stages:
            yp = (post["cost_next_3m"] >= d["cutoff"]).astype(int)
            post_auc = roc_auc_score(yp, cl["model"].predict_proba(post))
            log.log("drift", "classic_roc_auc_after_pinecrest_exit", post_auc, h_claims, ch["drift"])
        summary["drift"] = {"psi": rep.to_dict("records"), "tail_check": tail, "classic_roc_auc_post": post_auc}

    system_diagram(ROOT / "docs" / "System_Diagram.png")
    reg = [{"path": f"outputs/artifacts/{a}", "sha256": sha256(P["artifacts"] / a)} for a in sorted(set(artifacts))]
    summary["artifacts"] = reg
    summary["runtime_seconds"] = round(time.perf_counter() - t_all, 1)
    sp = ROOT / "outputs" / "summary.json"
    if sp.exists() and set(stages) != set(ORDER):               # partial run: keep the other stages' results
        old = json.loads(sp.read_text())
        old.update(summary); summary = old
        summary["stages"] = stages
    with open(sp, "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    export_tables(summary)
    print(json.dumps({"run_id": run_id, "stages": stages, "runtime_seconds": summary["runtime_seconds"],
                      "run_log_rows": sum(1 for _ in open(P["run_log"])) - 1}, indent=1))
    return summary


def export_tables(s):
    """Comparison tables for the report, as Markdown in docs/."""
    lines = ["# Comparison tables (written by orchestrate.py)", ""]
    if "classic" in s and "neural" in s:
        lines += ["## Supervised (test months, riskiest 10% flagged)", "", "| Model | ROC-AUC | PR-AUC | Recall | F1 macro | ECE | Calibration gap |", "|---|---|---|---|---|---|---|"]
        rows = [("Classic: logistic regression, balanced", s["classic"])] + [(f"Neural MLP, {k}", v) for k, v in s["neural"]["metrics"].items()]
        for n, m in rows:
            lines.append(f"| {n} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['recall_high']:.4f} | {m['f1_macro']:.4f} | {m['ece']:.4f} | {m['calibration_gap']:.4f} |")
        lines.append("")
    if "generative" in s:
        lines += ["## Augmentation deltas (VAE synthetic high-cost rows)", "", "| Mix | Synthetic rows | Class weights | ROC-AUC | PR-AUC | Delta PR-AUC | Recall at 0.5 (uncalibrated) |", "|---|---|---|---|---|---|---|"]
        for r in s["generative"]["table"]:
            lines.append(f"| {r['mix']} | {r['synthetic_rows']} | {r['class_weights']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['delta_pr_auc']:+.4f} | {r['recall_at_0.5_uncalibrated']:.4f} |")
        lines.append("")
    if "graph" in s:
        lines += ["## Graph scorers (600 hidden visits)", "", "| Scorer | Hit@5 | MAP@5 | Hit@10 | MAP@10 | Coverage@10 |", "|---|---|---|---|---|---|"]
        for n, r in s["graph"]["table"].items():
            lines.append(f"| {n} | {r['hit_at_5']:.4f} | {r['map_at_5']:.4f} | {r['hit_at_10']:.4f} | {r['map_at_10']:.4f} | {r['coverage_at_10']:.4f} |")
        lines.append("")
    if "rl" in s:
        lines += ["## RL sensitivity (4,000 episodes each)", "", "| Epsilon decay | Alpha0 | Converged (episode) | Reaches office | Shortest route |", "|---|---|---|---|---|"]
        for r in s["rl"]["sensitivity"]:
            lines.append(f"| {r['eps_decay']} | {r['alpha0']} | {r['convergence_episode']} | {r['reach_rate']:.4f} | {r['optimal_rate']:.4f} |")
        lines.append("")
    (ROOT / "docs" / "Comparison_Tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=None, help="comma list: " + ",".join(ORDER))
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    main(a.stages.split(",") if a.stages else None, a.config)
