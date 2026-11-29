"""Adversarial network stress test: the network team against a provider group walking out.

The game (three moves, like a short board game):
  1. MAX (network team) recruits one out-of-network doctor before contract season.
  2. MIN (adversary) picks which provider group leaves the network. All of that group's doctors go,
     including any doctor MAX just recruited from that group.
  3. MAX makes one emergency recruit after seeing who left.
Score (utility): members who can still be seated inside the CMS distance standard, found by max flow with
each doctor's open seats and high-cost cap (same check as the AI Part 1 planner's look-ahead).

Minimax assumes the worst group leaves. Alpha-beta gives the same answer while skipping branches that
can't change it. Expectimax replaces MIN with a chance node: each group leaves with a stated probability,
and MAX maximizes the expected score instead of the worst one.
"""
from functools import lru_cache

import networkx as nx
import numpy as np
from networkx.algorithms.flow import edmonds_karp


class StressGame:
    def __init__(self, kb, members, slots, n_recruits=8, n_groups=6, recruit_seats=20):
        self.kb = kb
        self.members = members.set_index("member_id")
        prov = kb.providers.merge(slots, on="provider_id").set_index("provider_id")
        self.prov = prov
        # doctors already open to new patients
        active = prov[(prov.in_network == 1) & (prov.new_slots > 0)]
        # recruits: out-of-network doctors with room on their panel; a contract opens up to 20 seats,
        # a third of them for high-cost members (same ratio as the in-network caps). Doctors on the OIG
        # exclusion list (LEIE) can never be recruited: Medicaid can't pay them.
        excluded = prov["leie_excluded"] == 1 if "leie_excluded" in prov else False
        cand = prov[(prov.in_network == 0) & ~excluded].copy()
        cand["new_slots"] = np.minimum(recruit_seats, cand.panel_capacity - cand.panel_size).astype(int)
        cand["high_cost_cap"] = np.maximum(1, cand["new_slots"] // 3)
        cand = cand[cand.new_slots > 0]
        self.slots = {**active.new_slots.to_dict(), **cand.new_slots.to_dict()}
        self.cap = {**active.high_cost_cap.to_dict(), **cand.high_cost_cap.to_dict()}
        self.base_ids = set(active.index)
        self.group = prov["group"].to_dict()
        self.spec = prov["specialty"].to_dict()
        self._domains(list(active.index) + list(cand.index))
        self.evals = 0
        # adversary's options: the groups that currently serve the most members
        load = {}
        for mid, dom in self.dom.items():
            for p in dom:
                if p in self.base_ids:
                    load[self.group[p]] = load.get(self.group[p], 0) + 1
        self.groups = sorted(load, key=lambda g: (-load[g], g))[:n_groups]
        self.no_exit = self.value((), None)
        # MAX's shortlist: the recruits that help most when nobody leaves (also good move ordering)
        gain = {r: self.value((r,), None) - self.no_exit for r in cand.index}
        self.recruits = sorted(gain, key=lambda r: (-gain[r], r))[:n_recruits]
        self.single_gain = {r: gain[r] for r in self.recruits}

    def _domains(self, providers):
        """Each member's doctors inside the CMS distance standard (A* miles)."""
        self.dom = {}
        for mid, m in self.members.iterrows():
            std = self.kb.standards[m["need_specialty"]]
            out = []
            for p in providers:
                pr = self.prov.loc[p]
                if pr["specialty"] != m["need_specialty"]:
                    continue
                if abs(pr["row"] - m["row"]) + abs(pr["col"] - m["col"]) > std:
                    continue
                d = self.kb.astar((int(m["row"]), int(m["col"])), (int(pr["row"]), int(pr["col"])))
                if d is not None and d <= std:
                    out.append(p)
            self.dom[mid] = out

    def value(self, recruits, exit_group):
        """Members placeable inside the standard with these recruits and this group gone."""
        allowed = frozenset(p for p in (self.base_ids | set(recruits)) if self.group[p] != exit_group)
        return sum(self._spec_value(s, allowed & frozenset(p for p in self.spec if self.spec[p] == s))
                   for s in sorted(set(self.members["need_specialty"])))

    @lru_cache(maxsize=None)
    def _spec_value(self, spec, allowed):
        self.evals += 1
        g = nx.DiGraph()
        for mid in self.members.index[self.members["need_specialty"] == spec]:
            ds = [p for p in self.dom[mid] if p in allowed]
            if not ds:
                continue
            g.add_edge("S", mid, capacity=1)
            hc = self.members.at[mid, "high_cost"] == 1
            for p in ds:
                g.add_edge(mid, f"{p}_hc" if hc else p, capacity=1)
        if "S" not in g:
            return 0
        for p in sorted(allowed):
            g.add_edge(f"{p}_hc", p, capacity=int(self.cap[p]))
            g.add_edge(p, "T", capacity=int(self.slots[p]))
        return int(nx.maximum_flow_value(g, "S", "T", flow_func=edmonds_karp))

    # ---------------- search ----------------
    def minimax(self, alpha_beta=True):
        stats = {"nodes": 0}
        NEG, POS = -10 ** 9, 10 ** 9

        def max2(r1, g, a, b):
            best = NEG
            for r2 in self.recruits:
                if r2 == r1:
                    continue
                stats["nodes"] += 1
                best = max(best, self.value((r1, r2), g))
                if alpha_beta:
                    a = max(a, best)
                    if a >= b:
                        break
            return best

        def min1(r1, a, b):
            worst, arg = POS, None
            for g in self.groups:
                stats["nodes"] += 1
                v = max2(r1, g, a, b)
                if v < worst:
                    worst, arg = v, g
                if alpha_beta:
                    b = min(b, worst)
                    if a >= b:
                        break
            return worst, arg

        best, plan, a = NEG, None, NEG
        for r1 in self.recruits:
            stats["nodes"] += 1
            v, g = min1(r1, a, POS)
            if v > best:
                best, plan = v, (r1, g)
            if alpha_beta:
                a = max(a, best)
        return {"first_recruit": plan[0], "worst_exit": plan[1], "guaranteed_placed": best, **stats}

    def expectimax(self, probs):
        """probs: {group: chance it is the one that leaves}. Returns MAX's best first recruit by expected score."""
        rows = []
        for r1 in self.recruits:
            exp, worst = 0.0, 10 ** 9
            for g in self.groups:
                v = max(self.value((r1, r2), g) for r2 in self.recruits if r2 != r1)
                exp += probs[g] * v
                worst = min(worst, v)
            rows.append({"first_recruit": r1, "expected_placed": round(exp, 2), "worst_case_placed": worst})
        best = max(rows, key=lambda r: (r["expected_placed"], r["first_recruit"]))
        return best, rows

    def best_response(self, r1, g):
        """MAX's emergency recruit once group g has left."""
        return max((r2 for r2 in self.recruits if r2 != r1), key=lambda r2: (self.value((r1, r2), g), r2))
