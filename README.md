# Provider Network Access and Cost Planner
David Satizabal · Miami Dade College · CAI4505C Artificial Intelligence and CAI4510C Machine Intelligence · Fall 2026

One agent that matches health plan members to doctors they can reach, who have room for them, and who offer the care they need, while predicting which members will cost the most. Each course Part builds one piece of it. All data is synthetic and seeded (seed 42). No real members, providers, or claims.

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
| 4 | Bayesian network, Q-learning, minimax / alpha-beta / expectimax | Done | LSTM + Transformer forecasters, text Transformer | Done |
| 5 | Six-agent network defense swarm with a safety supervisor | Done | Final integrated system: DAG, VAE, graph, RL, MLOps, API | Done |

**Parts 1 to 3 integrated:** Done. `Integrated_Pipeline/` runs AI 1 to 3 and MI 1 to 3 as one system (sync check, member scoring, planner with cost, front door, document routing).

**Whole project, top to bottom:** `python run_all.py` regenerates every dataset from its seed and runs all 21 steps in dependency order, including both test suites (32 tests) and a final check that all 29 shared copies of data and code are identical. Last run: all steps passed in about 5 minutes 20 seconds on a 2-core CPU, and every number matched the committed outputs (only timing fields changed).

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
| `AI_Part5_Agent_Swarm/` | Six agents on a signed blackboard (Request, Perception, Planner, Risk, Defense, Safety Supervisor), scenario_part5.json, four scenarios + supervisor-off ablation, decision_log.jsonl, 17 tests, CI, risk register, notebook |
| `run_all.py` | Runs the whole project top to bottom and writes run_all_summary.json |
| `docs/` | Revised term project proposal (Word) and a plain-language explanation of every Part |

## How to run
Everything at once: `python run_all.py` (from the repo root).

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

## Headline results
- **AI Part 1:** uses MI Part 2's predicted high-cost flag. MRV + forward checking + a max-flow look-ahead solved all 7 specialty puzzles in 479 steps with zero backtracks. Plain backtracking solved 5 of 7 in 552,382 steps. 465 of 600 members (77.5%) placed inside the CMS distance standard, 4.85 miles on average, no rule broken.
- **AI Part 2:** from-scratch softmax classifier reads claim forms, referrals and enrollment forms at 100% on clean scans; augmentation lifts messy-scan accuracy from 78% to 99.7%; a 70% confidence threshold routes 99.3% automatically with zero wrong routes.
- **MI Part 1:** 31,563 member-months, top 10% of rows = 64.8% of cost. Linear regression average miss $2,168 vs $2,446 for guessing the average (R² 0.084). Members 9+ miles from a PCP cost about $2,700 next quarter vs $1,840 within 2 miles.
- **MI Part 2:** the "always no" baseline is 90% accurate and catches nobody; balanced logistic regression catches 66.9% of next quarter's high-cost members (ROC-AUC 0.752, PR-AUC 0.337) and hands the riskiest 10% to the AI planner.
- **MI Part 3:** the MLP ties balanced logistic regression (ROC-AUC 0.755 both), so the simpler model stays champion; a CNN reads messy scans at 90.3% vs 78.0% for the softmax (clean training); a 2-state HMM explains high-cost spells with readable tables; removing class weights drops recall from 0.65 to 0.04; the flag misses high-cost members aged 18 to 44.
- **AI Part 3:** intent accuracy .9945 on held-out requests and .8333 on new wording; slots exact when the intent is right; all 10 injection attempts detected with no false alarms.
- **Integrated (Parts 1 to 3):** in 66 of 92 searches, AI Part 3's top pick had no seat left after the AI Part 1 plan; the front door now reroutes those members (22) or escalates them as capacity gaps (36). The 135 unplaced members carry $306,859 of predicted cost. The high-cost cap doesn't bind at 10% flagged; it starts to matter around 30%. Referral scans show the open specialist seats can't absorb a month of referrals (120 of 160 escalate). All 378 answers pass the JSON schema.
- **AI Part 4:**
  - The 6-node Bayesian network ranks members a little worse than MI Part 2's model (ROC-AUC 0.731 vs 0.752), but its probabilities are honest (calibration gap 0.015 vs 0.313). That makes the cost-optimal threshold p* = 0.091 usable.
  - Q-learning learns routes to a doctor without a map: it reaches the office from 91% of start cells and takes the exact A* route from 84%.
  - Minimax with alpha-beta (82 nodes instead of 392) and expectimax both say recruit P0024 before contract season. That guarantees 442 seated members even if Pinecrest walks out.
- **MI Part 4:**
  - LSTM and Transformer forecasters trained on log(cost) cut the per-member miss by a third, but undercount the population's bill by about 80%.
  - Poisson-trained versions keep totals within 7 to 10% before Pinecrest leaves and 2 to 4% after, and rank high-cost members as well as MI Part 2's champion.
  - MC Dropout intervals cover only 19 to 24% of real bills; conformal intervals hit the 80% target.
  - The text Transformer ties bag-of-words on held-out requests (0.9945) and trails it on new wording (0.806 vs 0.833).
- **MI Part 5:**
  - One DAG writes 160+ run-log rows per run in the brief's exact schema.
  - Platt scaling fixes the class-weighted MLP's calibration (gap 0.288 to 0.023); temperature scaling can't.
  - VAE augmentation lowers PR-AUC at every mix (its members are half as varied as real ones) and copies no real member.
  - The graph recommender plus distance gives the best Hit@5 (0.477).
  - The drift check shows PSI calling distance "stable" while the share beyond 5 miles doubled.
- **AI Part 5:**
  - Six agents book 92% of legitimate requests on time in normal conditions, 79% in a hurricane and 88% after Pinecrest walks out, with zero collisions.
  - All 16 attack inputs (10 malicious texts, 6 forged agent messages) are stopped.
  - With the Safety Supervisor switched off, 37.5% of attacks succeed and two members are routed through flooded roads.

