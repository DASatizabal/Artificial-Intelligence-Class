# AI Part 4: Probabilistic Reasoning, Reinforcement Learning and Adversarial Search
Provider Network Access and Cost Planner · David Satizabal · CAI4505C Artificial Intelligence

Three tools the planner agent gains in this Part. Each one is reused by the AI Part 5 agents. All data is synthetic and seeded (seed 42).

| Tool | Question it answers | Becomes (AI Part 5) |
|---|---|---|
| Bayesian network | How risky is it to place a member this far from their doctor? | Risk Agent |
| Q-learning | Can an agent learn routes without a map, and relearn when roads flood? | Storm scenario |
| Minimax, alpha-beta, expectimax | Which doctor should we recruit if a provider group may walk out? | Defense Agent |

## Run it
```
pip install pandas numpy scikit-learn matplotlib networkx
python src/run_part4.py       # about 30 seconds on a CPU -> outputs/
```
Or open `AI_Part4_Probabilistic_RL_Adversarial.ipynb` in Colab and run all cells. It clones the repo (finalProject branch) if the files are missing.

## Folder
```
data/kb/                county grid, ZIPs, doctors, open seats (same as AI Part 1)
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
| P(ER visit), 0-2 / 3-5 / 6+ miles | 0.369 / 0.452 / 0.525 |
| P(recent checkup), 0-2 / 3-5 / 6+ miles | 0.696 / 0.565 / 0.288 |
| Explaining away: P(6+ mi), then given ER, then given ER and no conditions | 0.065, 0.082, 0.092 |
| Likelihood weighting error vs exact (100 / 50,000 samples) | 0.056 / 0.0005 |

| Model (test months Jan to Feb 2026) | ROC-AUC | PR-AUC | Brier | Calibration gap | Mean predicted (real 0.102) |
|---|---|---|---|---|---|
| Bayesian network | 0.731 | 0.236 | 0.084 | **0.015** | **0.101** |
| Logistic regression, balanced (MI Part 2) | **0.752** | **0.337** | 0.195 | 0.313 | 0.415 |

**Cost-optimal threshold.** p\* = C_FP / (C_FP + C_FN) = 50 / 550 = 0.091. I assumed a wasted outreach call costs $50 and a missed high-cost member costs $500. With calibrated probabilities, flagging at p\* catches 66.6% of high-cost members, at $30,417 per 1,000 members, against $50,833 for calling nobody.

**Drift.** Recounting on Jun to Sep 2026 (after Pinecrest leaves) shows the share of members 6+ miles away more than doubling, from 6.5% to 14.1%. The stronger missed-checkup effect is not visible at this resolution.

## Q-learning on the county map
**Setup.** State = cell, 4 moves. Rewards: -1 per mile, -5 for hitting water, +20 at Dr. Rios's office. γ = 0.95, ε-greedy with ε × 0.998 per episode, α = 0.8 / (1 + episode / 500).

**Results (6,000 episodes, about 1 second):**
- The policy reaches the office from 90.7% of start cells.
- It takes the exact A\* shortest route from 83.7% of them.
- The return curve settles around episode 750.

| ε decay | α0 | Converged (episode) | Reaches office | Shortest route |
|---|---|---|---|---|
| 0.99 | 0.3 | 2,264 | 65.8% | 58.9% |
| 0.99 | 0.8 | 782 | 90.9% | 75.7% |
| 0.998 | 0.3 | 2,281 | 64.6% | 61.1% |
| 0.998 | 0.8 | 740 | 89.8% | 81.7% |
| 0.9995 | 0.3 | 2,575 | 74.4% | 68.1% |
| 0.9995 | 0.8 | 1,624 | 92.7% | 90.7% |

**Storm (26 flooded cells).** The old policy reaches the office from only 24.3% of cells. After 800 episodes of relearning:
- Warm start: 64.0% shortest routes.
- From scratch: 13.2%.

A\* replans instantly because it knows the map.

## Adversarial search: recruit before the walkout
**The game.** MAX recruits one of 8 shortlisted out-of-network doctors. MIN picks which of the 6 biggest groups leaves, and every doctor in it goes. MAX then makes an emergency recruit. The score is members seatable inside the CMS standard (max flow with seats and high-cost caps).

**Results:**
- With nobody leaving, 465 members can be seated. If Pinecrest leaves, that drops to 402, the worst of any group.
- Minimax: recruit P0024, and after the worst exit (Pinecrest) recruit P0021. That guarantees 442 seated.
- Alpha-beta finds the same plan checking 82 nodes instead of 392.
- Expectimax, with Pinecrest leaving 40% of the time and each other group 12%: same first recruit, 462.4 seated on average.
- Expectimax with every group equally likely: same first recruit again. The worst-case and expected-case answers agree.

## Outputs
`metrics.json`, `bn_tables.csv`, `bn_access_risk.csv`, `bn_reliability.png`, `q_learning.png`, `q_policy.txt`, `q_table.npy`, `stress_game_recruits.csv`

## Assumptions to state
- The outreach costs ($50 and $500) are assumptions.
- So are the exit probabilities (Pinecrest 40%).
- Recruit contracts open up to 20 seats, a third of them for high-cost members.
