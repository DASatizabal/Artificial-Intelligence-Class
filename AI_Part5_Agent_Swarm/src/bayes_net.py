"""Bayesian network for member access risk, learned from the claims data.

Structure (drawn from how the claims generator says care actually happens):

    Age ──────────────────────────┐
    Chronic ──┬──────────┬────────┼──> HighCost (next quarter)
              v          v        │        ^
    Distance ─> SawPCP ─> ER ─────┴────────┘
        └─────────────────^

  A  age band            18-44 | 45-64 | 65+
  C  chronic conditions  0 | 1-2 | 3+
  D  miles to PCP        0-2 | 3-5 | 6+        (CMS limit for a PCP is 5 miles)
  V  saw PCP in last 3 months      parents: D, C
  E  any ER visit in last 6 months parents: D, V, C
  H  high-cost next quarter        parents: A, C, E

Every table is COUNTED from training rows with +1 added to every cell (Laplace smoothing), so no
probability is ever exactly 0. There are only 6 variables (216 combinations), so exact inference by
enumeration over the full joint is cheap. Likelihood weighting is included to show how sampling
approaches the exact answer.
"""
import itertools
import numpy as np
import pandas as pd

STATES = {"A": ["18-44", "45-64", "65+"], "C": ["0", "1-2", "3+"], "D": ["0-2", "3-5", "6+"],
          "V": ["no", "yes"], "E": ["no", "yes"], "H": ["no", "yes"]}
PARENTS = {"A": [], "C": [], "D": [], "V": ["D", "C"], "E": ["D", "V", "C"], "H": ["A", "C", "E"]}
ORDER = ["A", "C", "D", "V", "E", "H"]        # parents always come before children


def discretize(df, cutoff):
    """Turn member-month rows into the network's discrete states (as integer codes)."""
    return pd.DataFrame({
        "A": np.digitize(df["age"], [45, 65]),
        "C": np.digitize(df["chronic_conditions"], [1, 3]),
        "D": np.digitize(df["miles_to_pcp"], [3, 6]),
        "V": df["saw_pcp_last_3m"].astype(int).to_numpy(),
        "E": (df["er_visits_6m"] > 0).astype(int).to_numpy(),
        "H": (df["cost_next_3m"] >= cutoff).astype(int).to_numpy(),
    })


def miles_band(miles):
    return int(np.digitize([miles], [3, 6])[0])


class BayesNet:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, data):
        """Count each node's table given its parents, with +alpha in every cell."""
        self.cpt = {}
        for v in ORDER:
            pa = PARENTS[v]
            shape = [len(STATES[p]) for p in pa] + [len(STATES[v])]
            counts = np.full(shape, self.alpha, dtype=float)
            np.add.at(counts, tuple(data[p].to_numpy() for p in pa) + (data[v].to_numpy(),), 1)
            self.cpt[v] = counts / counts.sum(axis=-1, keepdims=True)
        self._joint = None
        return self

    def joint(self):
        """Full joint table P(A, C, D, V, E, H): product of every node's table."""
        if self._joint is None:
            J = np.zeros([len(STATES[v]) for v in ORDER])
            for combo in itertools.product(*[range(len(STATES[v])) for v in ORDER]):
                x = dict(zip(ORDER, combo))
                J[combo] = np.prod([self.cpt[v][tuple(x[p] for p in PARENTS[v]) + (x[v],)] for v in ORDER])
            self._joint = J
        return self._joint

    def query(self, var, evidence=None):
        """Exact inference by enumeration: sum the joint over every hidden variable, then normalize."""
        J = self.joint()
        sl = [slice(None)] * len(ORDER)
        for k, val in (evidence or {}).items():
            sl[ORDER.index(k)] = slice(val, val + 1)
        sub = J[tuple(sl)]
        keep = ORDER.index(var)
        p = sub.sum(axis=tuple(i for i in range(len(ORDER)) if i != keep)).ravel()
        return p / p.sum()

    def predict_h(self, data):
        """P(HighCost = yes | every other variable observed), one row at a time from the joint."""
        J = self.joint()
        cond = J[data["A"], data["C"], data["D"], data["V"], data["E"], :]
        return cond[:, 1] / cond.sum(axis=1)

    def likelihood_weighting(self, var, evidence, n, rng):
        """Sample every non-evidence node from its table; weight each sample by P(evidence | parents)."""
        tot = np.zeros(len(STATES[var]))
        for _ in range(n):
            x, w = {}, 1.0
            for v in ORDER:
                p = self.cpt[v][tuple(x[q] for q in PARENTS[v])]
                if v in evidence:
                    x[v] = evidence[v]; w *= p[evidence[v]]
                else:
                    x[v] = int(rng.choice(len(p), p=p))
            tot[x[var]] += w
        return tot / tot.sum()

    def tables(self):
        """Readable tables for the report: one row per parent combination."""
        out = {}
        for v in ORDER:
            pa = PARENTS[v]
            rows = []
            for combo in itertools.product(*[range(len(STATES[p])) for p in pa]):
                rows.append({**{p: STATES[p][c] for p, c in zip(pa, combo)},
                             **{f"P({v}={s})": round(float(self.cpt[v][combo][k]), 4) for k, s in enumerate(STATES[v])}})
            out[v] = pd.DataFrame(rows)
        return out

    def access_risk(self, chronic_band, miles):
        """Risk Agent query: chance of an ER visit for a member with this many conditions placed this far
        from their doctor (checkup status unknown, so it is summed out)."""
        return float(self.query("E", {"C": chronic_band, "D": miles_band(miles)})[1])
