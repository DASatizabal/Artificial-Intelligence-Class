"""RL component: tabular Q-learning on the county map (routing reward), from AI Part 4's q_routing.py.

gamma in [0.9, 0.99], epsilon-greedy with decay, alpha_t = alpha0 / (1 + episode / tau).
Saves the Q table, a policy grid (JSON for the API), the policy heatmap and the return curve, and runs the
epsilon / alpha sensitivity grid. A* is the yardstick for "shortest route".
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kb import KnowledgeBase
from rl import q_routing as qr


def run(cfg, base, models_dir, artifacts, seed):
    c = cfg["rl"]
    kb = KnowledgeBase(base / "kb")
    goal = tuple(c["goal_cell"])
    env = qr.GridWorld(kb.grid, goal)
    Q, R = qr.train(env, episodes=c["episodes"], gamma=c["gamma"], alpha0=c["alpha0"], tau=c["tau"], eps0=c["eps0"],
                    eps_min=c["eps_min"], eps_decay=c["eps_decay"], seed=seed)
    main = {"convergence_episode": qr.convergence_episode(R), "avg_return_last100": float(R[-100:].mean()), **qr.evaluate(env, Q, kb.astar)}
    np.save(Path(models_dir) / "q_table.npy", Q)
    grid = qr.policy_grid(env, Q)
    (Path(models_dir) / "policy_grid.json").write_text(json.dumps({"goal": list(goal), "legend": {"^": "up", "v": "down", "<": "left", ">": "right", "#": "blocked", "G": "office"}, "rows": grid}))
    pd.DataFrame({"episode": np.arange(1, len(R) + 1), "return": R}).to_csv(Path(artifacts) / "rl_returns.csv", index=False)
    sens = []
    s = c["sensitivity"]
    for ed in s["eps_decay"]:
        for a0 in s["alpha0"]:
            Qs, Rs = qr.train(env, episodes=s["episodes"], gamma=c["gamma"], alpha0=a0, tau=c["tau"], eps_decay=ed, seed=seed)
            sens.append({"eps_decay": ed, "alpha0": a0, "convergence_episode": qr.convergence_episode(Rs), **qr.evaluate(env, Qs, kb.astar)})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    roll = np.convolve(R, np.ones(100) / 100, mode="valid")
    ax[0].plot(np.arange(100, len(R) + 1), roll); ax[0].axvline(main["convergence_episode"], ls="--", color="gray")
    ax[0].set_xlabel("episode"); ax[0].set_ylabel("avg return (last 100)"); ax[0].set_title("Q-learning return curve")
    V = Q.max(1).reshape(env.rows, env.cols).astype(float); V[kb.grid != 0] = np.nan
    im = ax[1].imshow(V, cmap="viridis"); ax[1].scatter([goal[1]], [goal[0]], marker="*", s=150, c="red")
    ax[1].set_title("Policy value heatmap (star = office)"); ax[1].set_xticks([]); ax[1].set_yticks([]); plt.colorbar(im, ax=ax[1], fraction=0.035)
    plt.tight_layout(); plt.savefig(Path(artifacts) / "rl_policy.png", dpi=130); plt.close()
    return {"metrics": main, "sensitivity": pd.DataFrame(sens), "returns": R}
