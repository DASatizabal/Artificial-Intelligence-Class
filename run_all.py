"""Run the whole project top to bottom, in dependency order, from the seeded data generators up.

    python run_all.py              # everything (about 6 minutes on a 2-core CPU)
    python run_all.py --no-tests   # skip the pytest suites

Order (each step runs inside its own Part folder):
  0. Provider_Network             -> our plan's network from the real Humana + Sunshine Medicaid directories
                                     and the real Census map (offline: uses the committed market_providers.csv),
                                     copied into every Part's data/kb
  1. AI Part 1 members            -> the 600 members every Part shares
  2. MI Parts 1-3 claims          -> member-month claims (same seed in every copy)
  3. MI Part 1, MI Part 2         -> regression; high-cost flags handed to the AI planner
  4. AI Part 1 planner            -> A* + CSP seating with MI Part 2's flags
  5. AI Part 2, AI Part 3, MI Part 3
  6. Integrated pipeline (Parts 1-3) and its sync check
  7. AI Part 4, MI Part 4
  8. MI Part 5 DAG (+ tests), AI Part 5 swarm (+ tests)
  9. Final sync check: every shared copy still identical
After each step that makes shared data, Provider_Network/src/distribute.py copies it to the Parts that use it.
Writes run_all_summary.json (step, seconds, pass/fail) and run_all.log (full output).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("Our plan's network from Humana + Sunshine", "Provider_Network", ["src/build_network.py", "network"]),
    ("Share network + real map", "Provider_Network", ["src/distribute.py", "kb"]),
    ("AI1 generate members", "AI_Part1_Search_CSP", ["src/gen_members.py"]),
    ("Share members + open slots", "Provider_Network", ["src/distribute.py", "members"]),
    ("MI1 generate claims", "MI_Part1_EDA_Regression", ["src/gen_claims.py"]),
    ("MI2 generate claims", "MI_Part2_Classification", ["src/gen_claims.py"]),
    ("MI3 generate claims", "MI_Part3_Neural", ["src/gen_claims.py"]),
    ("Share claims", "Provider_Network", ["src/distribute.py", "claims"]),
    ("MI1 EDA + regression", "MI_Part1_EDA_Regression", ["src/run_mi_part1.py"]),
    ("MI2 classification", "MI_Part2_Classification", ["src/run_mi_part2.py"]),
    ("Share high-cost flags", "Provider_Network", ["src/distribute.py", "flags"]),
    ("AI1 search + CSP planner", "AI_Part1_Search_CSP", ["src/run_part1.py"]),
    ("AI2 generate documents", "AI_Part2_Perception", ["src/gen_docs.py"]),
    ("Share documents", "Provider_Network", ["src/distribute.py", "docs"]),
    ("AI2 perception", "AI_Part2_Perception", ["src/run_part2.py"]),
    ("AI3 generate NLP data", "AI_Part3_NLP_KR", ["src/gen_data.py"]),
    ("Share requests", "Provider_Network", ["src/distribute.py", "nlp"]),
    ("AI3 NLP + rules", "AI_Part3_NLP_KR", ["src/run_part3.py"]),
    ("MI3 generate documents", "MI_Part3_Neural", ["src/gen_docs.py"]),
    ("MI3 neural models", "MI_Part3_Neural", ["src/run_part3.py"]),
    ("Integrated pipeline (Parts 1-3)", "Integrated_Pipeline", ["src/run_pipeline.py"]),
    ("AI4 Bayes net, Q-learning, minimax", "AI_Part4_Probabilistic_RL_Adversarial", ["src/run_part4.py"]),
    ("MI4 sequence models", "MI_Part4_Sequential", ["src/run_part4.py"]),
    ("MI5 generate visit graph", "MI_Part5_Final_System", ["src/graph/gen_edges.py"]),
    ("MI5 integrated system DAG", "MI_Part5_Final_System", ["src/integration/orchestrate.py"]),
    ("MI5 tests", "MI_Part5_Final_System", ["-m", "pytest", "-q"]),
    ("AI5 build scenario (requests, sensors)", "AI_Part5_Agent_Swarm", ["src/make_scenario.py"]),
    ("AI5 agent swarm, all scenarios", "AI_Part5_Agent_Swarm", ["run_part5.py", "--scenario", "all"]),
    ("AI5 tests", "AI_Part5_Agent_Swarm", ["-m", "pytest", "-q"]),
    ("Final sync check", "Integrated_Pipeline", ["src/sync_check.py"]),
]


def main(tests=True):
    log = open(ROOT / "run_all.log", "w")
    rows, t_all = [], time.perf_counter()
    for name, folder, args in STEPS:
        if not tests and "pytest" in args:
            continue
        t0 = time.perf_counter()
        r = subprocess.run([PY, *args], cwd=ROOT / folder, capture_output=True, text=True)
        secs = round(time.perf_counter() - t0, 1)
        ok = r.returncode == 0
        rows.append({"step": name, "folder": folder, "seconds": secs, "ok": ok})
        log.write(f"\n{'=' * 80}\n{name}  ({folder})  {secs}s  {'OK' if ok else 'FAILED'}\n{'=' * 80}\n{r.stdout}\n{r.stderr}\n")
        log.flush()
        print(f"{'OK    ' if ok else 'FAILED'} {secs:7.1f}s  {name}")
        if not ok:
            print(r.stdout[-1500:], r.stderr[-1500:])
            break
    total = round(time.perf_counter() - t_all, 1)
    (ROOT / "run_all_summary.json").write_text(json.dumps({"total_seconds": total, "all_ok": all(r["ok"] for r in rows),
                                                           "steps": rows}, indent=1))
    print(f"\n{'ALL STEPS PASSED' if all(r['ok'] for r in rows) else 'STOPPED ON A FAILURE'} in {total}s (log: run_all.log)")
    return all(r["ok"] for r in rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tests", action="store_true")
    sys.exit(0 if main(not ap.parse_args().no_tests) else 1)
