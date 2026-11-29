"""Tabular Q-learning that learns to drive across the county grid to one doctor's office.

Gridworld: the real 57 x 30 Broward and Miami-Dade grid (1 cell = 1 mile, Census TIGER). Water cells can't be entered.
  State   the cell the member is in
  Actions up, down, left, right
  Reward  -1 per mile driven, -5 for trying to drive into a blocked cell or off the map (stay put),
          +20 for reaching the office (episode ends)
Learning: Q[s, a] += alpha_t * (r + gamma * max Q[s', .] - Q[s, a])
  epsilon-greedy exploration with epsilon decaying each episode, and alpha_t = alpha0 / (1 + t / tau),
  where t counts episodes (so the learning rate shrinks as experience builds up, not every single step).
Check: A* knows the map and finds the shortest route instantly. Q-learning doesn't know the map; it learns
from trial and error. So A* is the yardstick: from every reachable cell, does the learned policy reach the
office, and in how many extra miles?
"""
import numpy as np

MOVES = np.array([(-1, 0), (1, 0), (0, -1), (0, 1)])      # up, down, left, right
ARROWS = ["^", "v", "<", ">"]


class GridWorld:
    def __init__(self, grid, goal, step_reward=-1.0, bump_reward=-5.0, goal_reward=20.0):
        self.grid = np.asarray(grid)
        self.rows, self.cols = self.grid.shape
        self.goal = tuple(goal)
        self.r_step, self.r_bump, self.r_goal = step_reward, bump_reward, goal_reward
        self.open = [tuple(c) for c in np.argwhere(self.grid == 0) if tuple(c) != self.goal]

    def sid(self, cell):
        return cell[0] * self.cols + cell[1]

    def step(self, cell, a):
        r, c = cell[0] + MOVES[a][0], cell[1] + MOVES[a][1]
        if not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[r, c] != 0:
            return cell, self.r_bump, False
        if (r, c) == self.goal:
            return (r, c), self.r_goal, True
        return (r, c), self.r_step, False


def train(env, episodes=3000, gamma=0.95, alpha0=0.8, tau=500, eps0=1.0, eps_min=0.05, eps_decay=0.998,
          max_steps=400, seed=42, Q=None):
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.rows * env.cols, 4)) if Q is None else Q.copy()
    returns, eps = [], eps0
    starts = env.open
    for ep in range(episodes):
        cell = starts[int(rng.integers(len(starts)))]
        ret = 0.0
        alpha = alpha0 / (1 + ep / tau)
        for _ in range(max_steps):
            s = env.sid(cell)
            a = int(rng.integers(4)) if rng.random() < eps else int(np.argmax(Q[s]))
            nxt, r, done = env.step(cell, a)
            target = r if done else r + gamma * Q[env.sid(nxt)].max()
            Q[s, a] += alpha * (target - Q[s, a])
            cell, ret = nxt, ret + r
            if done:
                break
        returns.append(ret)
        eps = max(eps_min, eps * eps_decay)
    return Q, np.array(returns)


def greedy_path(env, Q, start, max_steps=400):
    cell, path = tuple(start), [tuple(start)]
    for _ in range(max_steps):
        if cell == env.goal:
            return path
        nxt, _, _ = env.step(cell, int(np.argmax(Q[env.sid(cell)])))
        if nxt == cell:              # policy drives into a wall: stuck
            return None
        cell = nxt
        path.append(cell)
    return path if cell == env.goal else None


def evaluate(env, Q, astar):
    """From every open cell that A* can reach: does the greedy policy get there, and how many extra miles?"""
    reached, optimal, extra, n = 0, 0, [], 0
    for cell in env.open:
        d = astar(cell, env.goal)
        if d is None:
            continue
        n += 1
        p = greedy_path(env, Q, cell)
        if p is not None:
            reached += 1
            steps = len(p) - 1
            extra.append(steps - d)
            optimal += steps == d
    return {"start_cells": n, "reach_rate": round(reached / n, 4), "optimal_rate": round(optimal / n, 4),
            "mean_extra_miles_when_reached": round(float(np.mean(extra)), 3) if extra else None}


def convergence_episode(returns, window=100, tol=0.05):
    """First episode after which the rolling average return stays within 5% of the total climb
    (from the first window's average to the last window's average)."""
    roll = np.convolve(returns, np.ones(window) / window, mode="valid")
    final = roll[-1]
    ok = np.abs(roll - final) <= tol * abs(final - roll[0]) + 1e-9
    bad = np.where(~ok)[0]
    return int(bad[-1] + 1 + window) if len(bad) else window


def policy_grid(env, Q):
    """Arrow for each open cell, '#' for blocked, 'G' for the office."""
    out = []
    for r in range(env.rows):
        row = ""
        for c in range(env.cols):
            if (r, c) == env.goal:
                row += "G"
            elif env.grid[r, c] != 0:
                row += "#"
            else:
                row += ARROWS[int(np.argmax(Q[env.sid((r, c))]))]
        out.append(row)
    return out
