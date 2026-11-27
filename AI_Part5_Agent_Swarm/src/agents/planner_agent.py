"""Planner Agent (from AI Part 1): assigns validated jobs to doctors and appointment slots, conflict-free.

Method: a CSP solved by backtracking with MRV (most constrained job first) and forward checking.
  Variables   validated jobs not yet booked
  Domain      (doctor, day, hour) for in-network doctors of the job's specialty (or the named doctor), with
              new-patient seats left, inside the distance limit by A* on the CURRENT map (cells the Risk Agent
              believes are flooded are closed), speaking the requested language when one is available, open at
              the requested hour. New-patient slots are 10:00 and 14:00 on business days over the next 60
              calendar days; many are already taken by existing patients. Ordered closest doctor first, then
              earliest open day.
On time = inside the distance limit AND inside the member's appointment-wait standard, which depends on the
plan type (Florida AHCA for Medicaid, CMS QHP for Marketplace and, as a stand-in, Medicare Advantage; see
wait_standards.py).
  Constraints no two jobs in one (doctor, day, hour) slot; a doctor's seats and high-cost seats never exceeded.
If a job has no slot inside its distance limit, the planner proposes the closest doctor beyond it, marked
beyond_standard, which the Safety Supervisor sends to a person instead of booking.
Replanning: when bookings are cancelled (doctor leaves, risky route), those jobs go back in the CSP.
"""
import heapq
from collections import defaultdict


import wait_standards as ws

NEW_PATIENT_HOURS = (10, 14)
DAYS = ws.business_days()
TOP_DOCTORS = 4


def astar_path(grid, start, goal):
    """A* with Manhattan heuristic; returns (miles, list of cells) or (None, None)."""
    rows, cols = grid.shape
    h = lambda p: abs(p[0] - goal[0]) + abs(p[1] - goal[1])
    frontier, best, parent = [(h(start), 0, start)], {start: 0}, {start: None}
    while frontier:
        f, g, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return g, path[::-1]
        if g > best.get(cur, 1e9):
            continue
        r, c = cur
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr, nc] == 0 and g + 1 < best.get((nr, nc), 1e9):
                best[(nr, nc)] = g + 1; parent[(nr, nc)] = cur
                heapq.heappush(frontier, (g + 1 + h((nr, nc)), g + 1, (nr, nc)))
    return None, None


class PlannerAgent:
    name = "PlannerAgent"

    def __init__(self, bb, kb, members, providers):
        self.bb, self.kb = bb, kb
        self.key = bb.register(self.name)
        self.members = members.set_index("member_id")
        self.prov = providers.set_index("provider_id")       # in-network doctors (recruits get added later)
        self.stats = {"replans": 0, "csp_nodes": 0, "csp_backtracks": 0}

    def add_provider(self, row):
        pid = row["provider_id"]
        self.prov.loc[pid] = {c: row.get(c) for c in self.prov.columns}

    def planning_grid(self):
        g = self.kb.grid.copy()
        for (r, c), p in self.bb.state["believed_flooded"].items():
            if p >= 0.5:
                g[r, c] = 1
        return g

    def domain(self, job, grid, avoid=()):
        st = self.bb.state
        m = self.members.loc[job["member_id"]]
        start = (int(m["row"]), int(m["col"]))
        if job.get("zip") and self.kb.zip_cell(job["zip"]):
            start = self.kb.zip_cell(job["zip"])
        spec = job["specialty"]
        std = self.kb.standards[spec]
        limit = min(std, job["max_miles"]) if job.get("max_miles") else std
        hc = int(m.get("high_cost", 0)) == 1
        cand = self.prov[(self.prov["specialty"] == spec)] if not job.get("provider_id") else self.prov.loc[[job["provider_id"]]] \
            if job["provider_id"] in self.prov.index else self.prov.iloc[0:0]
        rows = []
        for pid, p in cand.iterrows():
            if pid in st["removed_providers"] or pid in avoid or st["seats_left"].get(pid, 0) <= 0:
                continue
            if hc and st["hc_left"].get(pid, 0) <= 0:
                continue
            d, path = astar_path(grid, start, (int(p["row"]), int(p["col"])))
            if d is None:
                continue
            lang_ok = not job.get("language") or job["language"].lower() in str(p["languages"]).lower()
            rows.append((d, not lang_ok, pid, path, int(p["open_hour"]), int(p["close_hour"])))
        rows.sort(key=lambda r: (r[1], r[0], r[2]))             # language match first, then closest
        inside = [r for r in rows if r[0] <= limit]
        use, beyond = (inside, False) if inside else (rows[:1], True)
        vals = []
        for d, _, pid, path, oh, ch in use[:TOP_DOCTORS]:
            hours = [h for h in NEW_PATIENT_HOURS if oh <= h < ch and (job.get("time_hour") is None or h == job["time_hour"])]
            if job.get("time_hour") is not None and not hours and oh <= job["time_hour"] < ch:
                hours = [job["time_hour"]]
            for day in DAYS:
                for h in hours:
                    vals.append({"provider_id": pid, "day": day, "hour": h, "miles": int(d), "path": path,
                                 "beyond_standard": beyond, "limit": limit})
        return vals, hc

    def solve(self, jobs, avoid=None):
        """CSP over the given jobs. Returns proposals {job_id: value or None}."""
        avoid = avoid or {}
        grid = self.planning_grid()
        doms, hcs = {}, {}
        for j in jobs:
            doms[j["job_id"]], hcs[j["job_id"]] = self.domain(j, grid, avoid.get(j["job_id"], ()))
        st = self.bb.state
        used_slot = dict(st["slot_owner"])
        seats = defaultdict(int, st["seats_left"]); hcl = defaultdict(int, st["hc_left"])
        assign = {}

        def ok(jid, v):
            return (v["provider_id"], v["day"], v["hour"]) not in used_slot and seats[v["provider_id"]] > 0 and \
                (not hcs[jid] or hcl[v["provider_id"]] > 0)

        def place(jid, v, sign):
            key = (v["provider_id"], v["day"], v["hour"])
            if sign > 0:
                assign[jid] = v; used_slot[key] = jid
            else:
                del assign[jid]; del used_slot[key]
            seats[v["provider_id"]] -= sign; hcl[v["provider_id"]] -= sign * hcs[jid]

        def bt(free):
            """Never fails: a job with no slot left becomes a capacity gap so everyone else still gets placed."""
            if not free:
                return True
            jid = min(free, key=lambda x: (sum(ok(x, v) for v in doms[x]), x))      # MRV: fewest open slots first
            rest = [f for f in free if f != jid]
            vals = [v for v in doms[jid] if ok(jid, v)]
            if not vals:
                return bt(rest)                                                     # capacity or distance gap
            for v in vals:
                self.stats["csp_nodes"] += 1
                placeable = [f for f in rest if any(ok(f, w) for w in doms[f])]
                place(jid, v, +1)
                if all(any(ok(f, w) for w in doms[f]) for f in placeable):          # forward checking: nobody wiped out
                    return bt(rest)
                place(jid, v, -1)
                self.stats["csp_backtracks"] += 1
            place(jid, vals[0], +1)          # every choice leaves someone without a slot: take the best one anyway
            return bt(rest)

        bt([j["job_id"] for j in jobs])
        out = {}
        for j in jobs:
            v = assign.get(j["job_id"])
            if v is not None:
                spec = j["specialty"]
                plan = self.members.at[j["member_id"], "plan_type"] if "plan_type" in self.members.columns else "Marketplace"
                n, unit = ws.limit(plan, spec)
                waited = ws.wait(v["day"], unit)
                v = {**v, "job_id": j["job_id"], "member_id": j["member_id"], "high_cost": int(hcs[j["job_id"]]),
                     "date": ws.date_of(v["day"]), "plan_type": plan, "wait": waited, "wait_unit": unit, "wait_limit": n,
                     "wait_source": ws.SOURCE.get(plan, "CMS QHP"), "within_wait": waited <= n,
                     "on_time": (not v["beyond_standard"]) and waited <= n}
            out[j["job_id"]] = v
            self.bb.post(self.name, "proposal", {"job_id": j["job_id"], "proposal": None if v is None else
                                                 {k: v[k] for k in v if k != "path"}}, key=self.key)
        return out
