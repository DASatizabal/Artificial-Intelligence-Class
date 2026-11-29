"""AI Part 4: probabilistic reasoning (Bayesian network), reinforcement learning (Q-learning routing) and
adversarial search (minimax, alpha-beta, expectimax). Seed 42 everywhere.
Run from the project folder:  python src/run_part4.py
"""
import json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kb import KnowledgeBase
from bayes_net import BayesNet, STATES, discretize
import q_routing as qr
from stress_game import StressGame

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
TRAIN = ("2025-01", "2025-09"); TEST = ("2026-01", "2026-02"); POST = ("2026-06", "2026-09")
NUM = ["age", "chronic_conditions", "miles_to_pcp", "saw_pcp_last_3m", "er_visits_6m", "admits_12m",
       "cost_month", "cost_prior_3m", "cost_prior_12m"]
CAT = ["sex", "county", "plan_type"]
C_FP, C_FN = 50.0, 500.0        # assumed: a wasted outreach call vs a missed high-cost member (see README)
GOAL = (34, 17)                 # the Westchester (33155) office of Dr. Wright and Dr. Louis (P0036, P0024): the busiest
                                # primary care office in AI Part 1 (5 members each)
FLOOD_CANALS = ("Tamiami Canal (C-4)", "Coral Gables Canal")   # the real canals just north of that office
RISKY_GROUP = "Pinecrest Medical Group"   # leaves in June 2026 in the claims history; given a 40% chance in expectimax


def flood_cells(grid):
    """Storm: the land cells along the two canals, plus the row just north of them, go under water."""
    cc = pd.read_csv(ROOT / "data" / "kb" / "canal_cells.csv")
    cc = cc[cc["canal"].isin(FLOOD_CANALS)]
    cells = {(int(r), int(c)) for r, c in zip(cc["row"], cc["col"])} | {(int(r) - 1, int(c)) for r, c in zip(cc["row"], cc["col"])}
    return sorted(x for x in cells if x != GOAL and grid[x] == 0)


def calib_gap(p, y, bins=10):
    """Average gap between predicted chance of high-cost and the real share, over equal-size bins."""
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[-1] += 1e-9
    gap, n = 0.0, len(p)
    for i in range(bins):
        m = (p >= q[i]) & (p < q[i + 1])
        if m.any():
            gap += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return gap


def bayes_part(df):
    tr = df[(df.month >= TRAIN[0]) & (df.month <= TRAIN[1])]
    te = df[(df.month >= TEST[0]) & (df.month <= TEST[1])]
    post = df[(df.month >= POST[0]) & (df.month <= POST[1])]
    cutoff = float(tr["cost_next_3m"].quantile(0.90))
    dtr, dte, dpost = discretize(tr, cutoff), discretize(te, cutoff), discretize(post, cutoff)
    bn = BayesNet().fit(dtr)
    tables = bn.tables()
    pd.concat({k: v for k, v in tables.items()}, names=["node"]).to_csv(OUT / "bn_tables.csv")

    # queries
    name = lambda v, i: STATES[v][i]
    q = {}
    q["P(ER | distance)"] = {name("D", d): round(float(bn.query("E", {"D": d})[1]), 4) for d in range(3)}
    q["P(saw PCP | distance)"] = {name("D", d): round(float(bn.query("V", {"D": d})[1]), 4) for d in range(3)}
    q["P(high-cost | distance)"] = {name("D", d): round(float(bn.query("H", {"D": d})[1]), 4) for d in range(3)}
    q["P(high-cost | ER, chronic 3+)"] = {e: round(float(bn.query("H", {"E": i, "C": 2})[1]), 4) for i, e in enumerate(["no ER", "ER"])}
    # explaining away: an ER visit raises the chance the member is far away; also learning they have 3+
    # conditions (another cause of ER visits) pulls that chance back down
    q["explaining away"] = {"P(6+ mi)": round(float(bn.query("D", {})[2]), 4),
                            "P(6+ mi | ER)": round(float(bn.query("D", {"E": 1})[2]), 4),
                            "P(6+ mi | ER, chronic 3+)": round(float(bn.query("D", {"E": 1, "C": 2})[2]), 4),
                            "P(6+ mi | ER, chronic 0)": round(float(bn.query("D", {"E": 1, "C": 0})[2]), 4)}
    # d-separation: age and distance have no path except through H, so they are independent until H is known
    q["d-separation (age vs distance)"] = {
        "P(6+ mi | age 65+)": round(float(bn.query("D", {"A": 2})[2]), 4),
        "P(6+ mi)": round(float(bn.query("D", {})[2]), 4),
        "P(6+ mi | age 65+, high-cost)": round(float(bn.query("D", {"A": 2, "H": 1})[2]), 4),
        "P(6+ mi | high-cost)": round(float(bn.query("D", {"H": 1})[2]), 4)}
    # Risk Agent table: chance of an ER visit by distance band and conditions
    risk = pd.DataFrame([{"chronic": STATES["C"][c], **{f"{STATES['D'][d]} mi": round(float(bn.query("E", {"C": c, "D": d})[1]), 4)
                                                       for d in range(3)}} for c in range(3)])
    risk.to_csv(OUT / "bn_access_risk.csv", index=False)

    # likelihood weighting vs exact
    rng = np.random.default_rng(SEED)
    exact = float(bn.query("H", {"D": 2, "E": 1})[1])
    lw = [{"samples": n, "estimate": round(float(bn.likelihood_weighting("H", {"D": 2, "E": 1}, n, rng)[1]), 4)} for n in (100, 1000, 10000, 50000)]
    for r in lw:
        r["abs_error"] = round(abs(r["estimate"] - exact), 4)

    # prediction on the test months vs MI Part 2's champion (balanced logistic regression)
    p_bn = bn.predict_h(dte); y = dte["H"].to_numpy()
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", Pipeline([("f", SimpleImputer(strategy="constant", fill_value="Unknown")),
                                               ("o", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    lr = Pipeline([("pre", pre), ("m", LogisticRegression(max_iter=2000, class_weight="balanced"))]).fit(tr[NUM + CAT], dtr["H"])
    p_lr = lr.predict_proba(te[NUM + CAT])[:, 1]
    comp = []
    for nm, p in (("Bayesian network (6 nodes)", p_bn), ("Logistic regression, balanced (MI Part 2)", p_lr)):
        comp.append({"model": nm, "roc_auc": round(roc_auc_score(y, p), 4), "pr_auc": round(average_precision_score(y, p), 4),
                     "brier": round(brier_score_loss(y, p), 4), "calibration_gap": round(calib_gap(p, y), 4),
                     "mean_predicted": round(float(p.mean()), 4), "real_rate": round(float(y.mean()), 4)})

    # cost-optimal threshold p* = C_FP / (C_FP + C_FN), only meaningful with calibrated probabilities
    p_star = C_FP / (C_FP + C_FN)
    pol = []
    top10 = p_bn >= np.quantile(p_bn, 0.90)
    for nm, flag in (("BN at p* (cost-optimal)", p_bn >= p_star), ("BN top 10%", top10), ("Flag nobody", np.zeros_like(y, bool)),
                     ("Flag everybody", np.ones_like(y, bool)), ("LR balanced at 0.5", p_lr >= 0.5)):
        fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
        pol.append({"policy": nm, "flagged": int(flag.sum()), "recall": round(float((flag & (y == 1)).sum() / y.sum()), 4),
                    "false_alarms": fp, "missed": fn, "cost_per_1000_members": round((C_FP * fp + C_FN * fn) / len(y) * 1000, 0)})

    # drift: recount the tables on the months after Pinecrest leaves (June to Sept 2026)
    bn_post = BayesNet().fit(dpost)
    drift = []
    for c in range(3):
        for b, tag in ((bn, "before (2025)"), (bn_post, "after Pinecrest leaves (Jun-Sep 2026)")):
            e0, e1 = b.query("E", {"V": 0, "C": c})[1], b.query("E", {"V": 1, "C": c})[1]
            drift.append({"chronic": STATES["C"][c], "period": tag, "P(ER | no checkup)": round(float(e0), 4),
                          "P(ER | checkup)": round(float(e1), 4), "ratio": round(float(e0 / e1), 3)})
    dist_shift = {"share 6+ mi, 2025 training": round(float((dtr.D == 2).mean()), 4),
                  "share 6+ mi, Jun-Sep 2026": round(float((dpost.D == 2).mean()), 4)}

    # reliability plot
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    ax.plot([0, 0.6], [0, 0.6], "--", color="gray", label="perfect calibration")
    for nm, p in (("Bayesian network", p_bn), ("Logistic regression, balanced", p_lr)):
        qs = np.quantile(p, np.linspace(0, 1, 11)); qs[-1] += 1e-9
        xs, ys = [], []
        for i in range(10):
            m = (p >= qs[i]) & (p < qs[i + 1])
            if m.any():
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, "o-", ms=3, label=nm)
    ax.set_xlabel("predicted chance of high-cost"); ax.set_ylabel("share that really was high-cost")
    ax.set_title("Calibration on the test months"); ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT / "bn_reliability.png", dpi=140); plt.close()
    return bn, {"cutoff_dollars": round(cutoff, 2), "train_rows": len(tr), "test_rows": len(te), "queries": q,
                "likelihood_weighting": {"exact": round(exact, 4), "runs": lw}, "prediction": comp,
                "p_star": round(p_star, 4), "threshold_policies": pol, "drift": drift, "distance_shift": dist_shift,
                "risk_table": risk.to_dict("records")}


def rl_part(kb):
    env = qr.GridWorld(kb.grid, GOAL)
    t0 = time.perf_counter()
    Q, R = qr.train(env, episodes=6000, seed=SEED)
    secs = round(time.perf_counter() - t0, 2)
    main = {"episodes": 6000, "gamma": 0.95, "alpha0": 0.8, "tau": 500, "eps_decay": 0.998, "train_seconds": secs,
            "convergence_episode": qr.convergence_episode(R), "final_avg_return_last100": round(float(R[-100:].mean()), 2),
            **qr.evaluate(env, Q, kb.astar)}
    np.save(OUT / "q_table.npy", Q)
    (OUT / "q_policy.txt").write_text("\n".join(qr.policy_grid(env, Q)) + "\n")

    sens = []
    for eps_decay in (0.99, 0.998, 0.9995):
        for alpha0 in (0.3, 0.8):
            Qs, Rs = qr.train(env, episodes=4000, alpha0=alpha0, eps_decay=eps_decay, seed=SEED)
            sens.append({"eps_decay": eps_decay, "alpha0": alpha0, "convergence_episode": qr.convergence_episode(Rs),
                         "avg_return_last100": round(float(Rs[-100:].mean()), 2), **qr.evaluate(env, Qs, kb.astar)})

    # storm: the canal cells flood; compare relearning from the old policy vs starting over, same budget
    flooded = kb.grid.copy()
    FLOOD = flood_cells(kb.grid)
    for r, c in FLOOD:
        flooded[r, c] = 1
    env2 = qr.GridWorld(flooded, GOAL)
    kb2 = KnowledgeBase(ROOT / "data" / "kb"); kb2.grid = flooded; kb2._cache = {}
    before = qr.evaluate(env2, Q, kb2.astar)
    storm = {"flooded_cells": len(FLOOD), "flooded_canals": list(FLOOD_CANALS), "old_policy_on_flooded_map": before}
    for tag, Qinit in (("warm start (keep old Q)", Q), ("from scratch", None)):
        Q2, _ = qr.train(env2, episodes=800, eps0=0.3, seed=SEED, Q=Qinit)
        storm[tag] = qr.evaluate(env2, Q2, kb2.astar)
    storm["astar_replan_note"] = "A* replans instantly on the flooded map because it knows the map; Q-learning must re-learn by driving."

    # plots: return curve and policy heatmap (value of best action)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    roll = np.convolve(R, np.ones(100) / 100, mode="valid")
    ax[0].plot(np.arange(100, len(R) + 1), roll, color="#1f5fbf")
    ax[0].axvline(main["convergence_episode"], ls="--", color="gray", label=f"converged ~ episode {main['convergence_episode']}")
    ax[0].set_xlabel("episode"); ax[0].set_ylabel("average return (last 100 episodes)"); ax[0].set_title("Q-learning return curve"); ax[0].legend(fontsize=8)
    V = Q.max(1).reshape(env.rows, env.cols).astype(float); V[kb.grid != 0] = np.nan
    im = ax[1].imshow(V, cmap="viridis")
    for r in range(env.rows):
        for c in range(env.cols):
            if kb.grid[r, c] == 0 and (r, c) != GOAL and (r + c) % 2 == 0:
                dr, dc = qr.MOVES[int(np.argmax(Q[env.sid((r, c))]))]
                ax[1].arrow(c, r, dc * 0.35, dr * 0.35, head_width=0.25, color="white", lw=0.4)
    ax[1].scatter([GOAL[1]], [GOAL[0]], marker="*", s=160, c="red", label="doctor's office")
    ax[1].set_title("Learned policy (arrows) and value (color)"); ax[1].set_xticks([]); ax[1].set_yticks([]); ax[1].legend(fontsize=8, loc="upper right")
    plt.colorbar(im, ax=ax[1], fraction=0.035)
    plt.tight_layout(); plt.savefig(OUT / "q_learning.png", dpi=140); plt.close()
    return {"main": main, "sensitivity": sens, "storm": storm}


def game_part(kb):
    members = pd.read_csv(ROOT / "data" / "members.csv", dtype={"zip": str}).drop(columns="high_cost")
    flags = pd.read_csv(ROOT / "data" / "predicted_high_cost_flags.csv")[["member_id", "high_cost_flag"]]
    members = members.merge(flags.rename(columns={"high_cost_flag": "high_cost"}), on="member_id")
    slots = pd.read_csv(ROOT / "data" / "kb" / "provider_slots.csv")
    t0 = time.perf_counter()
    G = StressGame(kb, members, slots)
    if RISKY_GROUP not in G.groups:          # the group the claims history shows leaving is always one of MIN's options
        G.groups.append(RISKY_GROUP)
    setup = round(time.perf_counter() - t0, 2)
    plain = G.minimax(alpha_beta=False); ab = G.minimax(alpha_beta=True)
    exits = {g: G.value((), g) for g in G.groups}
    probs_risky = {g: (0.4 if g == RISKY_GROUP else 0.6 / (len(G.groups) - 1)) for g in G.groups}
    probs_uniform = {g: 1 / len(G.groups) for g in G.groups}
    assert abs(sum(probs_risky.values()) - 1) < 1e-9 and abs(sum(probs_uniform.values()) - 1) < 1e-9
    ex_risky, rows_risky = G.expectimax(probs_risky)
    ex_uni, rows_uni = G.expectimax(probs_uniform)
    r1 = ab["first_recruit"]; g = ab["worst_exit"]; r2 = G.best_response(r1, g)
    table = pd.DataFrame(rows_risky).rename(columns={"expected_placed": "expected_placed_pinecrest_40pct"}).merge(
        pd.DataFrame(rows_uni)[["first_recruit", "expected_placed"]].rename(columns={"expected_placed": "expected_placed_uniform"}))
    table.insert(1, "specialty", table.first_recruit.map(G.spec))
    table.insert(2, "gain_if_nobody_leaves", table.first_recruit.map(G.single_gain))
    table.to_csv(OUT / "stress_game_recruits.csv", index=False)
    return {"setup_seconds": setup, "placed_no_exit_no_recruit": G.no_exit, "placed_if_group_leaves": exits,
            "recruit_shortlist": G.recruits, "exit_groups": G.groups,
            "minimax_plain": plain, "minimax_alpha_beta": ab, "emergency_recruit_after_worst_exit": r2,
            "expectimax_pinecrest_40pct": ex_risky, "expectimax_uniform": ex_uni,
            "exit_probabilities_assumed": probs_risky, "leaf_evaluations_cached": G.evals}


def main():
    t0 = time.perf_counter()
    df = pd.read_csv(ROOT / "data" / "member_months.csv", dtype={"zip": str}).drop_duplicates().reset_index(drop=True)
    kb = KnowledgeBase(ROOT / "data" / "kb")
    bn, bn_m = bayes_part(df)
    rl_m = rl_part(kb)
    game_m = game_part(kb)
    metrics = {"seed": SEED, "bayes_net": bn_m, "q_learning": rl_m, "stress_game": game_m,
               "runtime_seconds": round(time.perf_counter() - t0, 1)}
    with open(OUT / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.set_option("display.width", 200)
    print(json.dumps(bn_m["queries"], indent=1)); print(pd.DataFrame(bn_m["prediction"]).to_string(index=False))
    print(pd.DataFrame(bn_m["threshold_policies"]).to_string(index=False)); print(pd.DataFrame(bn_m["drift"]).to_string(index=False))
    print(json.dumps(rl_m["main"], indent=1)); print(pd.DataFrame(rl_m["sensitivity"]).to_string(index=False)); print(json.dumps(rl_m["storm"], indent=1))
    print(json.dumps({k: v for k, v in game_m.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
