"""Generate the member-doctor visit graph (bipartite edges), synthetic and seeded (seed 42).

For each of AI Part 1's 600 members:
  * primary care: one of their 2 closest in-network PCPs (70% / 30%)
  * specialists: 2 + Poisson(0.6 x chronic conditions) visits (max 6), specialty weighted by age, sex and
    conditions; the doctor is drawn with weight exp(-miles / 5) x 4 if the doctor is in the same medical
    group as the member's PCP (referrals tend to stay inside a group).
Miles are real driving distance on the county grid (breadth-first search from each doctor's office, which
equals A* on this uniform grid). The group-referral habit is the pattern a graph method can find and a
pure distance rule cannot.
Writes data/base/visit_edges.csv (member_id, provider_id, specialty, miles).
"""
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "base"
SPEC_W = {"cardiology": lambda a, s, c: 0.5 + 0.04 * max(a - 40, 0) + 0.3 * c,
          "dermatology": lambda a, s, c: 1.0,
          "endocrinology": lambda a, s, c: 0.3 + 0.5 * c,
          "ob-gyn": lambda a, s, c: 2.0 if (s == "F" and a < 55) else 0.05,
          "orthopedic surgery": lambda a, s, c: 0.6 + 0.02 * max(a - 40, 0),
          "psychiatry": lambda a, s, c: 1.2 if a < 50 else 0.5}


def bfs_miles(grid, start):
    """Driving miles from one cell to every cell (4 moves, blocked cells can't be entered)."""
    R, C = grid.shape
    d = np.full((R, C), np.inf); d[start] = 0
    q = deque([start])
    while q:
        r, c = q.popleft()
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < R and 0 <= nc < C and grid[nr, nc] == 0 and d[nr, nc] == np.inf:
                d[nr, nc] = d[r, c] + 1; q.append((nr, nc))
    return d


def distance_table(grid, prov, members):
    D = {pid: bfs_miles(grid, (int(r), int(c))) for pid, r, c in zip(prov.provider_id, prov.row, prov.col)}
    return pd.DataFrame({pid: [D[pid][int(r), int(c)] for r, c in zip(members.row, members.col)] for pid in prov.provider_id},
                        index=members.member_id)


def main(seed=42):
    rng = np.random.default_rng(seed)
    grid = pd.read_csv(BASE / "kb" / "county_grid.csv", header=None).to_numpy()
    prov = pd.read_csv(BASE / "kb" / "providers.csv").merge(pd.read_csv(BASE / "kb" / "provider_slots.csv"), on="provider_id")
    prov = prov[prov.in_network == 1].reset_index(drop=True)
    mem = pd.read_csv(BASE / "members.csv", dtype={"zip": str})
    mm = pd.read_csv(BASE / "member_months.csv").drop_duplicates()
    info = mm[mm.month == "2025-01"].set_index("member_id")[["sex", "chronic_conditions"]]
    mem = mem.join(info, on="member_id")
    miles = distance_table(grid, prov, mem)
    group = prov.set_index("provider_id")["group"]
    pcps = prov[prov.specialty == "primary care"].provider_id.tolist()
    edges = []
    for _, m in mem.iterrows():
        dist = miles.loc[m.member_id]
        near = dist[pcps].sort_values().index[:2]
        pcp = near[0] if rng.random() < 0.7 else near[1]
        edges.append((m.member_id, pcp, "primary care", dist[pcp]))
        n_spec = min(6, 2 + rng.poisson(0.6 * m.chronic_conditions))
        specs = list(SPEC_W)
        w = np.array([SPEC_W[s](m.age, m.sex, m.chronic_conditions) for s in specs]); w /= w.sum()
        seen = {pcp}
        for s in rng.choice(specs, n_spec, p=w):
            cand = prov[(prov.specialty == s) & ~prov.provider_id.isin(seen)].provider_id.to_numpy()
            if not len(cand):
                continue
            cw = np.exp(-dist[cand].to_numpy() / 5.0) * np.where(group[cand].to_numpy() == group[pcp], 4.0, 1.0)
            p = rng.choice(cand, p=cw / cw.sum())
            seen.add(p); edges.append((m.member_id, p, s, dist[p]))
    out = pd.DataFrame(edges, columns=["member_id", "provider_id", "specialty", "miles"])
    out.to_csv(BASE / "visit_edges.csv", index=False)
    miles.round(0).astype(int).to_csv(BASE / "member_provider_miles.csv")
    return out


if __name__ == "__main__":
    e = main()
    print(len(e), "edges |", e.member_id.nunique(), "members |", e.provider_id.nunique(), "doctors |",
          "edges per member:", round(e.groupby("member_id").size().mean(), 2))
