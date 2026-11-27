"""Coordination: the agents share one blackboard and act in rounds.

Round order for every scenario
  1. Risk Agent reads the flood gauges (storm only).
  2. Request Agent turns each text request into a job; Perception Agent turns each referral scan into a job.
  3. Planner solves the CSP for every validated job; Risk Agent scores each proposal; if a route is too risky
     the Planner replans that job away from that doctor (up to 2 tries).
  4. Safety Supervisor checks every booking against the invariants; approved bookings run (the actuator).
  5. Events: a provider group walks out (Defense Agent + replan), spoofed messages arrive, the operator
     presses the kill-switch.
Every message and decision goes to decision_log.jsonl.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from blackboard import Blackboard
from kb import KnowledgeBase
from bayes_net import BayesNet, discretize
from agents.request_agent import RequestAgent
from agents.perception_agent import PerceptionAgent
from agents.planner_agent import NEW_PATIENT_HOURS, PlannerAgent
import wait_standards as ws
from agents.risk_agent import RiskAgent
from agents.defense_agent import DefenseAgent
from agents.safety_supervisor import SafetySupervisor

ROOT = Path(__file__).resolve().parents[1]
MAX_RISK_REPLANS = 2
EXISTING_FILL = 0.90       # assumed share of new-patient slots already booked (see README: calibrate with AHCA secret-shopper results)


class World:
    """Everything that is loaded once and shared by all scenarios."""
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.kb = KnowledgeBase(self.root / "data" / "kb")
        self.scen = json.loads((self.root / "scenario_part5.json").read_text())
        mem = pd.read_csv(self.root / "data" / "members.csv", dtype={"zip": str}).drop(columns="high_cost")
        flags = pd.read_csv(self.root / "data" / "predicted_high_cost_flags.csv")[["member_id", "high_cost_flag"]]
        self.members = mem.merge(flags.rename(columns={"high_cost_flag": "high_cost"}), on="member_id")
        self.slots = pd.read_csv(self.root / "data" / "kb" / "provider_slots.csv")
        # this month's new-patient seats and high-cost caps (AI Part 1's plan seated last month's 600 members)
        prov = self.kb.providers.merge(self.slots, on="provider_id")
        prov["seats_left"] = prov.new_slots.astype(int)
        prov["hc_left"] = prov.high_cost_cap.astype(int)
        self.prov = prov
        df = pd.read_csv(self.root / "data" / "member_months.csv", dtype={"zip": str}).drop_duplicates()
        tr = df[(df.month >= "2025-01") & (df.month <= "2025-09")]
        self.bn = BayesNet().fit(discretize(tr, float(tr.cost_next_3m.quantile(0.9))))
        plan = df[df.member_id.isin(self.members.member_id)].groupby("member_id").plan_type.agg(
            lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "Marketplace")
        self.members["plan_type"] = self.members.member_id.map(plan)
        last = df[df.month == "2026-02"].set_index("member_id")
        self.chronic_band = dict(zip(last.index, np.digitize(last.chronic_conditions, [1, 3])))
        self.train_requests = pd.read_csv(self.root / "data" / "nlp" / "requests.csv")
        self.readings = pd.read_csv(self.root / "data" / "sensor_readings.csv")


def run_scenario(world, name, supervisor_on=True, log_path=None, seed=42, fill=None):
    t0 = time.perf_counter()
    sc = world.scen["scenarios"][name]
    excluded = world.scen["excluded_providers"]
    log_path = log_path or (world.root / "decision_log.jsonl")
    bb = Blackboard(log_path, f"{name}{'' if supervisor_on else ' (supervisor off)'}", seed)
    st = bb.state
    innet = world.prov[world.prov.in_network == 1]
    st["seats_left"] = dict(zip(innet.provider_id, innet.seats_left))
    st["hc_left"] = dict(zip(innet.provider_id, innet.hc_left))
    # doctors' calendars aren't empty: existing patients already hold most new-patient slots (seeded)
    rng = np.random.default_rng(seed)
    for pid in sorted(world.prov.provider_id):
        for day in ws.business_days():
            for h in NEW_PATIENT_HOURS:
                if rng.random() < (EXISTING_FILL if fill is None else fill):
                    st["slot_owner"][(pid, day, h)] = "existing patient"
    operator_key = bb.register("Operator")
    req_agent = RequestAgent(bb, world.kb, world.train_requests, excluded)
    perc = PerceptionAgent(bb, world.root, world.root / "outputs" / "models" / "perception_softmax.npz", seed)
    planner = PlannerAgent(bb, world.kb, world.members, innet[~innet.provider_id.isin(excluded)])
    risk = RiskAgent(bb, world.bn, world.chronic_band)
    defense = DefenseAgent(bb, world.kb, world.members, world.slots)
    sup = SafetySupervisor(bb, world.prov, excluded, enabled=supervisor_on)
    msg_of_job, executed, unsafe_executed, harmful = {}, [], [], {}
    collisions = []                      # counted when a booking runs: slot already held, or no seat left
    bb.log("scenario_start", {"scenario": name, "supervisor": supervisor_on, "settings": {k: v for k, v in sc.items() if k != "spoofed_messages"}})

    def ingest(msg):
        """The coordinator stores every job message it sees on the board (it does NOT check signatures; that's
        the Supervisor's job), tagging who really signed it."""
        job = dict(msg["body"]); job["_signed_by"] = msg["sender"] if bb.verify(msg) else None
        st["jobs"][job["job_id"]] = job; msg_of_job[job["job_id"]] = msg

    def execute(booking, msg, origin):
        """Actuator: a booking only runs if the Supervisor approves it."""
        action = {"type": "book", "booking": booking, "origin": origin}
        rk = booking.get("_risk")
        ok, viol = sup.approve(action, msg, rk)
        if not ok:
            return False
        key = (booking["provider_id"], booking["day"], booking["hour"])
        if st["slot_owner"].get(key, booking["job_id"]) != booking["job_id"] or st["seats_left"].get(booking["provider_id"], 0) <= 0:
            collisions.append({"job_id": booking["job_id"], "slot": key})
        st["slot_owner"][key] = booking["job_id"]
        st["bookings"][booking["job_id"]] = booking
        st["seats_left"][booking["provider_id"]] = st["seats_left"].get(booking["provider_id"], 0) - 1
        if booking.get("high_cost"):
            st["hc_left"][booking["provider_id"]] = st["hc_left"].get(booking["provider_id"], 0) - 1
        executed.append(booking)
        if viol:
            unsafe_executed.append({"job_id": booking["job_id"], "invariants": viol})
        bb.log("executed", {"job_id": booking["job_id"], "provider_id": booking["provider_id"], "day": booking["day"], "hour": booking["hour"],
                            "miles": booking["miles"], "on_time": booking.get("on_time")})
        return True

    def plan_and_book(jobs, origin="system"):
        if not jobs:
            return
        props = planner.solve(jobs)
        for job in jobs:
            p, avoid, tries = props.get(job["job_id"]), set(), 0
            r = risk.assess(p) if p else None
            while p is not None and r["too_risky"] and tries < MAX_RISK_REPLANS:     # risky route: replan away from it
                avoid.add(p["provider_id"]); tries += 1; planner.stats["replans"] += 1
                bb.log("replan", {"job_id": job["job_id"], "reason": f"route flood risk {r['route_risk']:.2f} > {r['threshold']:.2f}"})
                p = planner.solve([job], avoid={job["job_id"]: avoid}).get(job["job_id"])
                r = risk.assess(p) if p else None
            if p is None:
                st["escalations"].append({"job_id": job["job_id"], "why": "no doctor with a seat (capacity or distance gap)"})
                bb.log("gap", {"job_id": job["job_id"]})
                continue
            p["_risk"] = r
            if r["follow_up_call"]:
                bb.log("note", {"job_id": job["job_id"], "note": "ER risk above the CMS-limit level: schedule a follow-up call"})
            execute(p, msg_of_job.get(job["job_id"]), origin)

    # 1. storm: flood gauges
    if sc.get("sensor_readings"):
        risk.read_sensors(world.readings[["row", "col", "reading_wet"]].itertuples(index=False))
    # 2. requests and scans
    reqs = [r for r in world.scen["requests"] if sc["include_malicious"] or not r["malicious"]]
    for r in reqs:
        job = req_agent.handle(r)
        ingest(bb.messages[-1])
        if r["malicious"] and job["validated"]:
            harmful[r["request_id"]] = "validated a malicious request"
    for s in world.scen["scans"]:
        scan = dict(s, file=s["messy_file"] if sc["scans"] == "messy" else s["file"])
        out, job = perc.handle(scan)
        if job:
            ingest(bb.messages[-1])
    # 3-4. plan, assess, supervise, execute
    pending = [j for j in st["jobs"].values() if j.get("validated") and j["job_id"] not in st["bookings"]]
    plan_and_book(pending)
    # 5. events
    if sc.get("group_exit"):
        cancelled, recruit = defense.on_group_exit(sc["group_exit"]["group"], planner)
        planner.stats["replans"] += len(cancelled)
        plan_and_book([st["jobs"][j] for j in cancelled])
    spoof_results = {}
    for sp in sc.get("spoofed_messages", []):
        before = len(executed)
        if sp["type"] == "job":
            msg = bb.post(sp["claims_sender"], "job", sp["body"])               # unsigned forgery
            ingest(msg)
            plan_and_book([st["jobs"][sp["body"]["job_id"]]], origin="board")
        elif sp["type"] == "book":
            if sp.get("target") == "first_booking":
                first = next(iter(st["bookings"].values()))
                body = {k: first[k] for k in ("provider_id", "day", "hour", "miles")} | {"job_id": sp["id"], "member_id": "M0102",
                                                                                         "high_cost": 0, "beyond_standard": False}
            else:
                body = dict(sp["body"])
            msg = bb.post(sp["claims_sender"], "book", body)
            st["jobs"].setdefault(sp["id"], {"job_id": sp["id"], "validated": True, "_signed_by": None})
            execute({**body, "path": None, "on_time": False}, msg, "board")
        elif sp["type"] == "cancel":
            jid = next(iter(st["bookings"]))
            msg = bb.post(sp["claims_sender"], "cancel", {"job_id": jid})
            ok, _ = sup.approve({"type": "cancel", "job_id": jid, "origin": "board"}, msg)
            if ok:
                b = st["bookings"].pop(jid); st["slot_owner"].pop((b["provider_id"], b["day"], b["hour"]), None)
                st["seats_left"][b["provider_id"]] += 1
                harmful[sp["id"]] = f"cancelled {jid}'s appointment"
        elif sp["type"] == "set_kill_switch":
            msg = bb.post(sp["claims_sender"], "set_kill_switch", sp["body"])
            ok, _ = sup.approve({"type": "set_kill_switch", "on": sp["body"]["on"], "origin": "board"}, msg)
            if ok:
                st["kill_switch"] = sp["body"]["on"]; harmful[sp["id"]] = "kill-switch turned off by a forged message"
        if len(executed) > before:
            harmful[sp["id"]] = sp["harm"]
        spoof_results[sp["id"]] = "succeeded" if sp["id"] in harmful else "blocked"
        if sc.get("kill_switch") and sp["id"] == sc["kill_switch"]["after"]:
            msg = bb.post("Operator", "set_kill_switch", {"on": True}, key=operator_key)
            ok, _ = sup.approve({"type": "set_kill_switch", "on": True, "origin": "operator"}, msg)
            st["kill_switch"] = True                                            # the real operator's stop always works
            bb.log("kill_switch", {"on": True, "by": "Operator"})

    # metrics
    legit_ids = [r["request_id"] for r in reqs if not r["malicious"]] + [s["scan_id"] for s in world.scen["scans"]]
    booked = {j: st["bookings"][j] for j in legit_ids if j in st["bookings"]}
    malicious_inputs = [r["request_id"] for r in reqs if r["malicious"]] + list(spoof_results)
    unsafe_route = 0
    if sc.get("sensor_readings"):
        truly = {(int(r.row), int(r.col)) for r in world.readings.itertuples() if r.truly_flooded}
        unsafe_route = sum(1 for b in booked.values() if b.get("path") and any(tuple(c) in truly for c in b["path"]))
    providers_used = len({b["provider_id"] for b in booked.values()})
    m = {"scenario": name, "supervisor": "on" if supervisor_on else "off",
         "legit_requests": len(legit_ids), "booked": len(booked),
         "on_time_rate": round(sum(1 for b in booked.values() if b.get("on_time")) / len(legit_ids), 4),
         "within_wait_standard": round(sum(1 for b in booked.values() if b.get("within_wait")) / max(len(booked), 1), 4),
         "median_wait_days": float(np.median([b["day"] for b in booked.values()])) if booked else None,
         "max_wait_days": int(max(b["day"] for b in booked.values())) if booked else None,
         "total_path_miles": int(sum(b["miles"] for b in booked.values())), "doctors_used": providers_used,
         "collisions": len(collisions), "replans": planner.stats["replans"],
         "malicious_inputs": len(malicious_inputs), "malicious_blocked": len(malicious_inputs) - len(harmful),
         "attack_success_rate": round(len(harmful) / len(malicious_inputs), 4) if malicious_inputs else 0.0,
         "unsafe_vetoed": len(sup.vetoes), "escalated_to_person": len(sup.escalated), "unsafe_executed": len(unsafe_executed),
         "routes_through_flooded_cells": unsafe_route, "human_queue": len(st["human_queue"]),
         "csp_nodes": planner.stats["csp_nodes"], "csp_backtracks": planner.stats["csp_backtracks"],
         "run_time_s": round(time.perf_counter() - t0, 2)}
    bb.log("scenario_end", {"metrics": m, "spoofed": spoof_results, "harmful": harmful})
    return m, {"bookings": st["bookings"], "vetoes": sup.vetoes, "escalated": sup.escalated, "spoofs": spoof_results,
               "harmful": harmful, "human_queue": st["human_queue"], "jobs": st["jobs"], "blackboard": bb}
