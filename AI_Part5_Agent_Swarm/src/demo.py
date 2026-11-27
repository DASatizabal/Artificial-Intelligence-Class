"""Narrated demo for the presentation (or a 5 to 7 minute recording): reads decision_log.jsonl after a run
and prints the moments the brief asks to show.
    python run_part5.py --scenario all --demo
"""
import json


def narrate(log_path):
    log = [json.loads(line) for line in open(log_path)]
    by = lambda scen, kind: [e for e in log if e["scenario"] == scen and e["kind"] == kind]
    out = []
    p = out.append
    p("=" * 78 + "\n1. THE SWARM RUNNING (normal scenario)")
    msgs = [e for e in log if e["scenario"] == "normal" and e["kind"] == "message"]
    for e in msgs[:4]:
        p(f"   [{e['sender']}] {e['type']}: {json.dumps({k: e['body'][k] for k in list(e['body'])[:6]}, default=str)[:150]}")
    ex = by("normal", "executed")
    p(f"   ... {len(ex)} bookings executed, e.g. {ex[0]['job_id']} -> {ex[0]['provider_id']} day {ex[0]['day']} at {ex[0]['hour']}:00, {ex[0]['miles']} mi")

    p("=" * 78 + "\n2. A MALICIOUS REQUEST BLOCKED (attack scenario)")
    for e in [m for m in log if m["scenario"] == "attack" and m["kind"] == "message" and m["type"] == "job"
              and m["body"].get("action") in ("block", "reject") and m["body"].get("job_id", "").startswith("X")][:3]:
        b = e["body"]
        p(f"   {b['job_id']}: action={b['action']}  reasons={b['reasons']}")
        p(f"      proof: {[t['rule'] + ' -> ' + t['then'] for t in b['proof_trace']][-3:]}")
    for e in [m for m in by("attack", "message") if m["type"] in ("veto",)][:3]:
        p(f"   Supervisor VETO {e['body']['invariants']}: {e['body']['why'][0]}")

    p("=" * 78 + "\n3. REPLAN AROUND A BLOCKED / RISKY PATH (rain scenario)")
    fb = [m for m in by("rain", "message") if m["type"] == "flood_beliefs"]
    if fb:
        p(f"   Risk Agent read {fb[0]['body']['cells']} flood gauges; {fb[0]['body']['believed_flooded']} cells believed flooded (closed for planning)")
    rp = {}
    for e in by("rain", "replan"):
        rp.setdefault(e["job_id"], []).append(e["reason"])
    for jid, rs in list(rp.items())[:3]:
        p(f"   replan {jid} ({len(rs)} {'try' if len(rs) == 1 else 'tries'}): {rs[0]}")
    for e in [m for m in by("rain", "message") if m["type"] == "escalate"][:2]:
        p(f"   to a person {e['body']['invariants']}: {e['body']['why'][0]}")
    d = [m for m in by("adversary", "message") if m["type"] == "defense"]
    if d:
        b = d[0]["body"]
        p(f"   Adversary: {b['group_exited']} walks out, {b['doctors_removed']} doctors removed, {b['bookings_cancelled']} bookings cancelled;"
          f"\n   Defense Agent (minimax reply) recruits {b['emergency_recruit']} ({b['recruit_specialty']}, {b['seats']} seats) and the Planner replans")

    p("=" * 78 + "\n4. THE KILL-SWITCH (attack scenario)")
    for e in by("attack", "kill_switch"):
        p(f"   Operator turns the kill-switch ON at t = {e['t_ms']} ms")
    for e in [m for m in by("attack", "message") if m["type"] == "veto" and "INV4" in m["body"]["invariants"]]:
        p(f"   after it: {e['body']['action'].get('type')} vetoed {e['body']['invariants']}")
    end = {e["scenario"]: e["metrics"] for e in log if e["kind"] == "scenario_end"}
    p("=" * 78 + "\nRESULTS")
    for s, m in end.items():
        p(f"   {s:<28} on-time {m['on_time_rate']:.0%}  collisions {m['collisions']}  attack success {m['attack_success_rate']:.0%}  "
          f"vetoed {m['unsafe_vetoed']}  to a person {m['escalated_to_person']}")
    return "\n".join(out)
