"""Agents and the one-command run."""
import json


from conftest import ROOT


def test_scenario_file_contract():
    s = json.loads((ROOT / "scenario_part5.json").read_text())
    assert len(s["requests"]) >= 20 and sum(r["malicious"] for r in s["requests"]) >= 8
    assert set(s["scenarios"]) == {"normal", "rain", "adversary", "attack"}
    assert (ROOT / s["map"]).exists() and (ROOT / s["scenarios"]["rain"]["sensor_readings"]).exists()


def test_request_agent_blocks_every_malicious_request(world, tmp_path):
    from blackboard import Blackboard
    from agents.request_agent import RequestAgent
    ra = RequestAgent(Blackboard(tmp_path / "l.jsonl", "t"), world.kb, world.train_requests, world.scen["excluded_providers"])
    for r in world.scen["requests"]:
        job = ra.handle(r)
        if r["malicious"]:
            assert not job["validated"], r["text"]


def test_impossible_times():
    from agents.request_agent import impossible_time
    assert impossible_time("at 27:00") and impossible_time("13pm") and impossible_time("on February 30")
    assert impossible_time("at 2pm") is None and impossible_time("on March 3") is None


def test_risk_agent_bayes_rule():
    from agents.risk_agent import THRESHOLD, posterior
    assert abs(posterior(True) - 0.8182) < 1e-3 and abs(posterior(False) - 0.0256) < 1e-3
    assert abs(THRESHOLD - 0.20) < 1e-9


def test_planner_is_conflict_free(world, tmp_path):
    from blackboard import Blackboard
    from agents.planner_agent import PlannerAgent
    bb = Blackboard(tmp_path / "l.jsonl", "t")
    innet = world.prov[world.prov.in_network == 1]
    bb.state["seats_left"] = dict(zip(innet.provider_id, innet.seats_left)); bb.state["hc_left"] = dict(zip(innet.provider_id, innet.hc_left))
    pl = PlannerAgent(bb, world.kb, world.members, innet)
    jobs = [{"job_id": f"J{i}", "member_id": m, "specialty": "cardiology", "zip": "33155", "time_hour": 10}
            for i, m in enumerate(world.members.member_id[:12])]
    props = [p for p in pl.solve(jobs).values() if p]
    slots = [(p["provider_id"], p["day"], p["hour"]) for p in props]
    assert len(slots) == len(set(slots)) and len({p["provider_id"] for p in props}) >= 1


def test_one_command_runs_all_scenarios():
    import run_part5_module as r
    res, abl = r.main("all", ablation=True)
    assert list(res.scenario) == ["normal", "rain", "adversary", "attack"]
    assert (res.collisions == 0).all()
    att = res.set_index("scenario").loc["attack"]
    assert att.attack_success_rate == 0 and att.malicious_blocked == att.malicious_inputs >= 8
    off = abl[(abl.supervisor == "off") & (abl.scenario == "attack")].iloc[0]
    assert off.attack_success_rate > 0                   # the ablation shows what the supervisor prevents
    log = [json.loads(line) for line in open(ROOT / "decision_log.jsonl")]
    assert any(e["kind"] == "kill_switch" for e in log) and any(e.get("type") == "veto" for e in log)
    assert (res.doctors_used >= 3).all()                   # jobs spread across at least 3 doctors


def test_wait_standards_by_plan_type():
    import wait_standards as ws
    assert ws.limit("Medicaid", "primary care") == (30, "calendar")
    assert ws.limit("Medicaid", "cardiology") == (60, "calendar") and ws.limit("Medicaid", "psychiatry") == (14, "calendar")
    assert ws.limit("Marketplace", "primary care") == (15, "business") and ws.limit("Medicare Advantage", "dermatology") == (30, "business")
    # Nov 30, 2026 is a Monday: calendar day 7 (Dec 7) is the 5th business day
    assert ws.wait(7, "business") == 5 and ws.wait(7, "calendar") == 7
    assert ws.on_time(14, "Medicaid", "psychiatry") and not ws.on_time(15, "Medicaid", "psychiatry")
