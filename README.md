# Provider Network Access and Cost Planner
David Satizabal · Miami Dade College · CAI4505C Artificial Intelligence and CAI4510C Machine Intelligence · Fall 2026

One agent that matches health plan members to doctors they can reach, who have room for them, and who offer the care they need, while predicting which members will cost the most. Each course Part builds one piece of it.

**Data.** The doctors are real: our plan's network is built from the public Humana Healthy Horizons and Sunshine Health (Centene) Florida Medicaid provider directories (FHIR APIs), deduped by NPI, with made-up names and IDs, on a real 1-mile Census map of Broward and Miami-Dade. Doctors excluded from Medicaid come only from the real OIG exclusion list (LEIE). Members, claims and requests are synthetic and seeded (seed 42). No real members, claims or PHI. Details: `Provider_Network/README.md`. The earlier fully synthetic version (used in the submitted Part 1 to 3 reports) is commit 8eefe26.

**Why AI and MI need each other**
```
AI (A*) measures distance  ->  MI uses distance to predict cost
MI predicts cost           ->  AI (CSP) uses cost to assign doctors fairly
```

## Project Status Table (PST)
| Part | AI | Status | MI | Status |
|---|---|---|---|---|
| 1 | Search + CSP: A* travel miles, assign members to doctors | Done (healthcare version) | Audit + EDA + regression: predict next-quarter cost | Done |
| 2 | Perception: sort paperwork images | Done | Classification: high-cost flag | Done |
| 3 | NLP + rules: understand requests, check policy, block injections | Done | Neural models: MLP, CNN, HMM, calibration | Done |
| 4 | Bayesian network, Q-learning, minimax / alpha-beta / expectimax | Done (real network) | LSTM + Transformer forecasters, text Transformer | Done (real network) |
| 5 | Six-agent network defense swarm with a safety supervisor | Done (real network) | Final integrated system: DAG, VAE, graph, RL, MLOps, API | Done (real network) |
| All | Real provider network: Humana + Sunshine Medicaid directories, OIG LEIE, Census map | Done, every Part rerun | (same network feeds every MI Part) | Done |

**Parts 1 to 3 integrated:** Done. `Integrated_Pipeline/` runs AI 1 to 3 and MI 1 to 3 as one system (sync check, member scoring, planner with cost, front door, document routing).

**Whole project, top to bottom:** `python run_all.py` builds our network from the committed market table, copies it to every Part, regenerates every dataset from its seed, and runs all 29 steps in dependency order, including both test suites (33 tests) and a final check that all 30 shared copies of data and code are identical. Last run (Nov 29, 2026): all steps passed in about 8 minutes 20 seconds on a 2-core CPU.

## Folders
| Folder | What's inside |
|---|---|
| `AI_Part1_Search_CSP/` | A* + constraint satisfaction planner, search-method comparison, stress test, map, notebook |
| `AI_Part2_Perception/` | Synthetic document images, from-scratch softmax classifier, augmentation, confusion matrices, routing, notebook |
| `MI_Part1_EDA_Regression/` | Member-month claims data (31,563 rows), audit, EDA charts, baseline regression, notebook |
| `MI_Part2_Classification/` | High-cost flag pipeline, cross-validation by member, confusion matrices, ROC/PR curves, flags for the AI planner, notebook |
| `MI_Part3_Neural/` | MLP vs MI Part 2, CNN on document images, HMM + Naive Bayes, MC Dropout, calibration, ablations, error and subgroup analysis, notebook |
| `AI_Part3_NLP_KR/` | Intent model, slot parser, rule base with proof traces, JSON outputs, notebook, APA report |
| `Integrated_Pipeline/` | Parts 1 to 3 as one system: imports every Part in place, sync check, integration rules I1 to I7, JSON answers checked against a schema, notebook |
| `AI_Part4_Probabilistic_RL_Adversarial/` | Bayesian network (Laplace tables, enumeration, likelihood weighting, cost-optimal threshold, drift), Q-learning routing vs A*, recruit-vs-walkout game with minimax, alpha-beta and expectimax, notebook |
| `MI_Part4_Sequential/` | Windowed member cost sequences, naive baselines, LSTM and Transformer forecasters (log and Poisson losses), MC Dropout vs conformal intervals, drift test, latency, text Transformer vs bag-of-words, notebook |
| `MI_Part5_Final_System/` | Integrated MI system: YAML configs, DAG orchestrator, classic + calibrated neural, VAE augmentation ablation with privacy check, graph recommender, Q-learning, run log, drift check, FastAPI, model cards, 15 tests, CI, notebook |
| `AI_Part5_Agent_Swarm/` | Six agents on a signed blackboard (Request, Perception, Planner, Risk, Defense, Safety Supervisor), scenario_part5.json, four scenarios + supervisor-off ablation, decision_log.jsonl, 18 tests, CI, risk register, notebook |
| `Provider_Network/` | Fetchers for the Humana and Centene FHIR directories, Census geocoding, the real map (TIGER water, causeways, canals, ZCTA centers), OIG LEIE check, our plan's network, the step that copies shared data into every Part |
| `run_all.py` | Runs the whole project top to bottom and writes run_all_summary.json |
| `docs/` | Revised term project proposal (Word) and a plain-language explanation of every Part |

## How to run
Everything at once: `python run_all.py` (from the repo root). To pull the doctor directories again from the internet, see `Provider_Network/README.md`.

Each Part folder also runs on its own.

In Colab: open the Part's notebook and run all cells. If the files aren't there, the first cell clones this repo (finalProject branch) for you.

Locally:
```
git clone -b finalProject https://github.com/DASatizabal/Artificial-Intelligence-Class
cd Artificial-Intelligence-Class/AI_Part1_Search_CSP
pip install pandas numpy scikit-learn matplotlib networkx
python src/gen_members.py
python src/run_part1.py
```
For MI Part 2, use `MI_Part2_Classification`, `python src/gen_claims.py`, then `python src/run_mi_part2.py`.
For MI Part 3, use `MI_Part3_Neural`, `pip install -r requirements.txt`, `python src/gen_claims.py`, `python src/gen_docs.py`, then `python src/run_part3.py`.
For AI Part 3, use `AI_Part3_NLP_KR`, `python src/gen_data.py`, then `python src/run_part3.py`.
For AI Part 2, use `AI_Part2_Perception`, `python src/gen_docs.py`, then `python src/run_part2.py`.
For MI Part 1, use `MI_Part1_EDA_Regression`, `python src/gen_claims.py`, then `python src/run_mi_part1.py`.
For AI Part 4, use `AI_Part4_Probabilistic_RL_Adversarial`, then `python src/run_part4.py`.
For MI Part 4, use `MI_Part4_Sequential`, `pip install -r requirements.txt`, then `python src/run_part4.py`.
For MI Part 5, use `MI_Part5_Final_System`, `pip install -r requirements.txt`, `python src/integration/orchestrate.py`, `python src/api/service.py --demo`, then `pytest -q`.
For AI Part 5, use `AI_Part5_Agent_Swarm`, `pip install -r requirements.txt`, `python run_part5.py --scenario all --demo`, then `pytest -q`.
For the integrated pipeline, use `Integrated_Pipeline`, `pip install -r ../MI_Part3_Neural/requirements.txt networkx jsonschema`, then `python src/run_pipeline.py` (needs every Part folder).

## Headline results (real network, Nov 29, 2026)
- **Network:** 330 Medicaid doctors in our 16 ZIPs and 7 specialties (245 Humana, 103 Sunshine, 18 in both), plus 34 doctors on the OIG exclusion list at addresses in those ZIPs. Our plan contracts with a seeded 80%: 265 in network, 65 not contracted, 34 excluded. No plan doctor was on the LEIE by NPI.
- **AI Part 1:** 537 of 600 members (89.5%) placed inside the CMS distance standard, 4.01 miles on average (synthetic version: 77.5%, 4.85). MRV + forward checking + a max-flow look-ahead solves all 7 specialty puzzles in 575 steps with zero backtracks; plain backtracking solves 2 of 7 in 1,000,213 steps.
- **AI Part 2:** unchanged (no map involved): 100% on clean scans, augmentation lifts messy scans from 78% to 99.7%, a 70% confidence line routes 99.3% automatically with zero wrong routes.
- **MI Part 1:** top 10% of rows = 64.7% of cost. Linear regression misses by $2,061 vs $2,294 for guessing the average (R² 0.106). Members 6 to 8 miles from a PCP cost about $3,361 next quarter vs $1,797 within 2 miles.
- **MI Part 2:** balanced logistic regression catches 68.5% of next quarter's high-cost members (ROC-AUC 0.763, PR-AUC 0.320) and hands the riskiest 10% to the AI planner.
- **MI Part 3:** the MLP ties balanced logistic regression (ROC-AUC 0.762 vs 0.761), so the simpler model stays champion; the CNN reads messy scans at 90.3%; the flag still misses young members.
- **AI Part 3:** TF-IDF intent model 1.000 on held-out requests, 0.833 on new wording; all 10 injections caught; new rule R17 explains when a named doctor is on the OIG exclusion list.
- **Integrated (Parts 1 to 3):** in 89 of 96 searches, AI Part 3's top pick had no seat left after the plan, because the plan fills the nearest offices first; the front door reroutes 32 and escalates 45 as capacity gaps. The 63 unplaced members carry $148,184 of predicted cost. All 378 answers pass the JSON schema.
- **AI Part 4:**
  - The Bayesian network ranks members a little worse than MI Part 2's model (ROC-AUC 0.753 vs 0.763) but its probabilities are honest (calibration gap 0.018 vs 0.322), so p* = 0.091 is usable: 67.1% recall at $29,033 per 1,000 members.
  - Q-learning on the real 50-mile-long map reaches the office from 76% of cells and takes the A* route from 64%; more episodes barely help (tabular learning doesn't scale). After the Tamiami Canal floods, a warm start beats relearning from scratch (59% vs 21% shortest routes).
  - The worst walkout is now Westchester, not Pinecrest. Minimax with alpha-beta (270 nodes instead of 456) recruits a Hollywood primary care doctor from Humana's network and guarantees 503 seated; expectimax agrees on the value (526 expected). Doctors on the exclusion list are never recruit candidates.
- **MI Part 4:** log-trained LSTM and Transformer cut the per-member miss by a third but undercount the bill by about 80%; Poisson-trained versions keep totals within 12 to 16% before Pinecrest leaves and 5 to 10% after. Conformal intervals hit 78 to 79% (target 80%); MC Dropout covers only 20 to 22%. The text Transformer is perfect on held-out requests but trails bag-of-words on new wording (0.722 vs 0.861).
- **MI Part 5:**
  - One DAG writes the run log in the brief's exact schema; Platt scaling fixes the MLP's calibration (gap 0.295 to 0.016), temperature scaling can't.
  - VAE augmentation lowers ROC-AUC and PR-AUC at every mix and copies no real member.
  - On the real network the nearest doctor beats the graph recommender at Hit@5 (0.347 vs 0.313); the graph helps further down the list.
  - PSI calls distance "stable" while the share beyond 5 miles grows 1.4 times.
- **AI Part 5:**
  - Six agents book 79% of legitimate requests on time (inside both the distance and the wait standard) in clear weather, 83% in a hurricane and 79% after Pinecrest walks out, with zero collisions. Wait standards now bind: 4 of 23 bookings miss theirs at a 90% calendar fill.
  - One request is a real access gap: no in-network endocrinologist within 15 miles of Plantation.
  - All 16 attack inputs (10 malicious texts, 6 forged agent messages) are stopped. With the Safety Supervisor off, 37.5% of attacks succeed.
  - In the hurricane, two routes cross a flooded cell whose gauge missed the flood, with the Supervisor on or off: better sensors, not a looser threshold, is the fix.
