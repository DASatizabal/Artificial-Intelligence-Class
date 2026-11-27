"""AI Part 5: Autonomous Multi-Agent Network Defense ("swarm") for the Provider Network Access and Cost Planner.

One command runs everything:
    python run_part5.py --scenario all
Other options:
    python run_part5.py --scenario attack                 # one scenario: normal | rain | adversary | attack
    python run_part5.py --scenario all --no-ablation      # skip the supervisor-off comparison
    python run_part5.py --scenario all --demo             # also print the narrated demo
Writes decision_log.jsonl (every message and decision), outputs/results.csv, outputs/results.json,
outputs/ablation.csv and docs/architecture.png.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from swarm import World, run_scenario  # noqa: E402
from diagram import architecture  # noqa: E402

SCENARIOS = ["normal", "rain", "adversary", "attack"]


def main(scenario="all", ablation=True, demo=False):
    names = SCENARIOS if scenario == "all" else [scenario]
    log = ROOT / "decision_log.jsonl"
    log.write_text("")
    (ROOT / "outputs").mkdir(exist_ok=True)
    world = World(ROOT)
    rows, details = [], {}
    for n in names:
        m, d = run_scenario(world, n, supervisor_on=True, log_path=log)
        rows.append(m)
        details[n] = {"vetoes": d["vetoes"], "escalated": d["escalated"], "spoofs": d["spoofs"], "harmful": d["harmful"],
                      "bookings": {k: {kk: vv for kk, vv in v.items() if kk not in ("path", "_risk")} for k, v in d["bookings"].items()},
                      "rejected_requests": {j: v["reasons"] for j, v in d["jobs"].items() if not v.get("validated") and v.get("reasons")}}
    res = pd.DataFrame(rows)
    abl = None
    if ablation:
        off = [run_scenario(world, n, supervisor_on=False, log_path=log)[0] for n in names]
        abl = pd.concat([res, pd.DataFrame(off)], ignore_index=True)[
            ["scenario", "supervisor", "booked", "on_time_rate", "collisions", "attack_success_rate", "malicious_blocked",
             "malicious_inputs", "unsafe_vetoed", "escalated_to_person", "unsafe_executed", "routes_through_flooded_cells"]]
        abl.to_csv(ROOT / "outputs" / "ablation.csv", index=False)
    if scenario == "all":
        # how full do doctors' calendars have to be before the wait standards start to fail? (normal scenario)
        sens = []
        for fill in (0.50, 0.90, 0.95, 0.98, 0.99):
            m = run_scenario(world, "normal", supervisor_on=True, log_path=ROOT / "outputs" / "sensitivity_log.jsonl", fill=fill)[0]
            sens.append({"slots_already_taken": fill, **{k: m[k] for k in ("booked", "within_wait_standard", "on_time_rate",
                                                                             "median_wait_days", "max_wait_days")}})
        pd.DataFrame(sens).to_csv(ROOT / "outputs" / "wait_sensitivity.csv", index=False)
        (ROOT / "outputs" / "sensitivity_log.jsonl").unlink(missing_ok=True)
        print("\nWait-standard sensitivity (normal scenario)\n" + pd.DataFrame(sens).to_string(index=False))
    res.to_csv(ROOT / "outputs" / "results.csv", index=False)
    (ROOT / "outputs" / "results.json").write_text(json.dumps({"results": rows, "ablation": None if abl is None else abl.to_dict("records"),
                                                               "details": details}, indent=1, default=str))
    architecture(ROOT / "docs" / "architecture.png")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(res.to_string(index=False))
    if abl is not None:
        print("\nAblation: Safety Supervisor on vs off\n" + abl.to_string(index=False))
    print(f"\ndecision_log.jsonl: {sum(1 for _ in open(log))} records")
    if demo:
        from demo import narrate
        print(narrate(log))
    return res, abl


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run the AI Part 5 agent swarm scenarios.")
    ap.add_argument("--scenario", default="all", choices=SCENARIOS + ["all"])
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--demo", action="store_true", help="print the narrated demo after the run")
    a = ap.parse_args()
    main(a.scenario, not a.no_ablation, a.demo)
