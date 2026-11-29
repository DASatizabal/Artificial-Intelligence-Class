# AI Part 4: Probabilistic Reasoning, Reinforcement Learning and Adversarial Search
Provider Network Access and Cost Planner · David Satizabal · CAI4505C Artificial Intelligence

Three tools the planner agent gains in this Part. Each one is reused by the AI Part 5 agents. Doctors and the map are real (see `../Provider_Network/`: Humana and Sunshine Medicaid directories with made-up names, Census map); members and claims are synthetic and seeded (seed 42).

| Tool | Question it answers | Becomes (AI Part 5) |
|---|---|---|
| Bayesian network | How risky is it to place a member this far from their doctor? | Risk Agent |
| Q-learning | Can an agent learn routes without a map, and relearn when roads flood? | Storm scenario |
| Minimax, alpha-beta, expectimax | Which doctor should we recruit if a provider group may walk out? | Defense Agent |

## Run it
```
pip install pandas numpy scikit-learn matplotlib networkx
python src/run_part4.py       # about 50 seconds on a CPU -> outputs/
```
Or open `AI_Part4_Probabilistic_RL_Adversarial.ipynb` in Colab and run all cells. It clones the repo (finalProject branch) if the files are missing.

## Folder
```
data/kb/                real 1-mile map, ZIPs, canals, our 364-doctor directory, open seats (same as AI Part 1)
data/members.csv        AI Part 1's 600 members; data/predicted_high_cost_flags.csv from MI Part 2
data/member_months.csv  claims (same as MI Parts 1 to 3)
src/bayes_net.py        6-node network: Laplace-smoothed tables, enumeration, likelihood weighting, risk lookup
src/q_routing.py        gridworld on the county map, tabular Q-learning, evaluation against A*
src/stress_game.py      recruit-vs-walkout game: minimax, alpha-beta, expectimax
src/run_part4.py        runs everything, writes outputs/
```

## Bayesian network
Nodes: age band, chronic conditions band, miles to PCP band (0-2, 3-5, 6+), saw PCP in last 3 months, any ER visit in last 6 months, high-cost next quarter. Edges follow the claims generator: distance lowers checkups; distance, missed checkups and conditions raise ER visits; ER visits, conditions and age raise cost. Tables are counted from Jan to Sep 2025 with +1 smoothing.

| Query | Result |
|---|---|
| P(ER visit), 0-2 / 3-5 / 6+ miles | 0.375 / 0.434 / 0.632 |
| P(recent checkup), 0-2 / 3-5 / 6+ miles | 0.700 / 0.551 / 0.482 |
| Explaining away: P(6+ mi), then given ER, then given ER and no conditions | 0.011, 0.017, 0.024 |
| Likelihood weighting error vs exact (100 / 50,000 samples) | 0.038 / 0.001 |

| Model (test months Jan to Feb 2026) | ROC-AUC | PR-AUC | Brier | Calibration gap | Mean predicted (real 0.099) |
|---|---|---|---|---|---|
| Bayesian network | 0.753 | 0.235 | 0.083 | **0.018** | **0.102** |
| Logistic regression, balanced (MI Part 2) | **0.763** | **0.320** | 0.197 | 0.322 | 0.421 |

**Cost-optimal threshold.** p\* = C_FP / (C_FP + C_FN) = 50 / 550 = 0.091. I assumed a wasted outreach call costs $50 and a missed high-cost member costs $500. With calibrated probabilities, flagging at p\* catches 67.1% of high-cost members, at $29,033 per 1,000 members, against $49,667 for calling nobody.

**Drift.** Recounting on Jun to Sep 2026 (after Pinecrest leaves) shows the share of members 6+ miles away rising from 1.1% to 1.5%. On the real network offices sit where people live, so very few members are 6+ miles out at all. The stronger missed-checkup effect is not visible at this resolution.

## Q-learning on the real map
**Setup.** State = cell on the real 57 x 30 map (1,391 land cells), 4 moves. Rewards: -1 per mile, -5 for hitting water, +20 at the goal: the Westchester (33155) office that was busiest in AI Part 1. γ = 0.95, ε-greedy with ε × 0.998 per episode, α = 0.8 / (1 + episode / 500).

**Results (6,000 episodes, about 1.3 seconds):**
- The policy reaches the office from 75.8% of start cells.
- It takes the exact A\* shortest route from 63.9% of them (0.41 extra miles on average when it gets there).
- The return curve never fully settles (still creeping up at episode 5,926).

The real map is long and thin (Fort Lauderdale to Homestead is 50 miles), so far-away cells are visited rarely. More episodes barely help: 12,000 episodes reach 80.2% and 20,000 reach 77.8%, because the learning rate has already shrunk by the time the agent gets there. A\* has no such problem. This is the classic limit of tabular Q-learning: it learns one cell at a time.

| ε decay | α0 | Converged (episode) | Reaches office | Shortest route |
|---|---|---|---|---|
| 0.99 | 0.3 | 3,963 | 44.4% | 35.3% |
| 0.99 | 0.8 | 3,114 | 75.9% | 43.6% |
| 0.998 | 0.3 | 3,940 | 42.1% | 40.6% |
| 0.998 | 0.8 | 3,896 | 71.6% | 60.8% |
| 0.9995 | 0.3 | 3,781 | 45.8% | 38.9% |
| 0.9995 | 0.8 | 3,097 | 74.9% | 72.0% |

(The sensitivity runs use 4,000 episodes.) A big starting learning rate matters most, as before.

**Storm (30 flooded cells along the real Tamiami Canal (C-4) and Coral Gables Canal, just north of the office).** The old policy reaches the office from only 23.4% of cells. After 800 episodes of relearning:
- Warm start: 59.2% shortest routes (64.1% reach the office).
- From scratch: 21.5% (39.8% reach).

A\* replans instantly because it knows the map.

## Adversarial search: recruit before the walkout
**The game.** MAX recruits one of 8 shortlisted out-of-network doctors. Only "not contracted" doctors qualify: a doctor on the OIG exclusion list can never be recruited, because Medicaid can't pay them. MIN picks which group leaves (the 6 groups serving the most members, plus Pinecrest, the group the claims history shows leaving), and every doctor in it goes. MAX then makes an emergency recruit. The score is members seatable inside the CMS standard (max flow with seats and high-cost caps).

**Results:**
- With nobody leaving, 537 members can be seated. The worst exit is now Westchester (489), not Pinecrest (514): on the real network Westchester has the bigger cluster of primary care doctors.
- Minimax: recruit P0004 (a Hollywood primary care doctor who is in Humana's network but not ours), and after the worst exit (Westchester) recruit P0140. That guarantees 503 seated.
- Alpha-beta finds the same plan checking 270 nodes instead of 456.
- Expectimax, with Pinecrest leaving 40% of the time and each other group 10%: first recruit P0079, 526.4 seated on average. P0004 and P0079 tie exactly (526.4 expected, 503 worst case); the two searches just break the tie differently.
- Expectimax with every group equally likely: P0079 again (525.7). The worst-case and expected-case answers agree on how good the plan is.

## Outputs
`metrics.json`, `bn_tables.csv`, `bn_access_risk.csv`, `bn_reliability.png`, `q_learning.png`, `q_policy.txt`, `q_table.npy`, `stress_game_recruits.csv`

## Assumptions to state
- The outreach costs ($50 and $500) are assumptions.
- So are the exit probabilities (Pinecrest 40%, each other group 10%).
- Which doctors our plan contracts with (a seeded 80% of the real market) is an assumption; the doctors themselves are real directory listings.
- Recruit contracts open up to 20 seats, a third of them for high-cost members.
