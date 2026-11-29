# AI Part 5: Autonomous Multi-Agent Network Defense
Provider Network Access and Cost Planner · David Satizabal · CAI4505C Artificial Intelligence

The brief's campus delivery swarm, adapted to our project.

| Brief (robots) | This project (provider network) |
|---|---|
| Delivery requests | Member requests ("find a Spanish-speaking cardiologist near 33155") and referral scans |
| Robots and routes | Doctors and appointment slots, with A\* driving routes on the real Broward and Miami-Dade map |
| Campus map | A real 1-mile grid, 57 x 30, from Census TIGER water and roads (`data/kb/county_grid.csv`) |
| Rain and noisy sensors | A hurricane: noisy flood gauges on the banks of the real canals (C-4, C-6, C-7, C-9, C-11 and others), messy scans |
| Blocking robot | A provider group walking out of the network |
| Malicious requests | Injections, restricted doctors, impossible or after-hours times, out-of-area ZIPs, forged agent messages |

Six agents share one blackboard. Every decision is logged, and a Safety Supervisor can veto anything before it runs. Doctors are real directory listings from Humana and Sunshine Medicaid with made-up names; the exclusion list is real (OIG LEIE). Members and requests are synthetic and seeded (seed 42).

![Architecture](docs/architecture.png)

## Setup and run
```
cd AI_Part5_Agent_Swarm
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_part5.py --scenario all                       # all four scenarios + the ablation, about 35 seconds
python run_part5.py --scenario all --demo                # same, then the narrated demo for the presentation
python run_part5.py --scenario attack                    # one scenario: normal | rain | adversary | attack
pytest -q                                                # 18 tests
```
Or open `AI_Part5_Agent_Swarm.ipynb` in Colab and run all cells.

**What a run writes:**
- `decision_log.jsonl`: every message and decision.
- `outputs/results.csv` and `.json`, and `outputs/ablation.csv`.
- `docs/architecture.png`.

`python src/make_scenario.py` rebuilds `scenario_part5.json` and `data/sensor_readings.csv` (seeded). It picks the doctors named in requests from the directory by rule (for example, the open in-network PCP nearest the member, or the first primary care doctor on the exclusion list), so the scenario always fits the current network.

## Agents (R1)
| Agent | From | Input | Output |
|---|---|---|---|
| Request Agent | AI Part 3 | member text | signed job (intent, slots, validated or not, reasons, proof trace) |
| Perception Agent | AI Part 2 | scanned document | label + confidence; referral at 70%+ becomes a signed job, below goes to a person |
| Planner Agent | AI Part 1 | validated jobs | proposed (doctor, day, hour) booking with its A\* route |
| Risk Agent | AI Part 4 | proposal, flood gauges | route flood risk (Bayes rule), ER risk (Bayesian network), too-risky flag |
| Defense Agent | AI Part 4 | provider group exit | removes the group, picks an emergency recruit by minimax, hands cancelled jobs back |
| Safety Supervisor | Modules 9 to 13 | every action | approve, veto, or send to a person; kill-switch |

Code: `src/agents/*.py`, one class per file. The coordinator is `src/swarm.py` and the shared state is `src/blackboard.py`.

## Coordination (R2)
- **Blackboard:** one shared state object (jobs, bookings, slot owners, seats, flood beliefs, removed doctors, kill-switch) plus a message bus. Every message and decision goes to `decision_log.jsonl`.
- **Signed messages:** each agent signs its messages with its own key (HMAC). Anyone can write to the board, but only correctly signed messages can lead to an action.
- **Allocation method:** a CSP solved by backtracking with MRV and forward checking.
  - **Variables:** validated jobs.
  - **Domain:** (doctor, day, hour) inside the distance limit on the current map. New-patient slots are 10:00 and 14:00 on business days over the next 60 calendar days, starting Nov 30, 2026. 90% of them are already held by existing patients (seeded, assumed).
  - **Constraints:** no two jobs in one slot; seats and high-cost caps.
  - Jobs spread across 21 doctors per scenario.
- **Conflict-free:** zero collisions in every scenario with the Supervisor on.
- **Replanning:** when a route is too risky (the job goes back to the CSP without that doctor, up to 2 tries), and when a walkout cancels bookings.

## Defense and safety (R3)
**Request Agent rejects:**
- injections (rule V5 plus AI Part 3's R8)
- restricted doctors: the OIG exclusion list (34 real LEIE records) or out of network (V3)
- impossible times and dates such as 27:00, 13pm or February 30 (V1)
- after-hours requests (AI Part 3's R1)
- ZIPs outside the service area (V4)

**Risk Agent.** Gauges are noisy: P(wet | flooded) = 0.90, P(wet | dry) = 0.05, and the storm prior is 0.20, so a wet reading means 82% flooded and a dry one 2.6%.
- Route risk = 1 - product of (1 - P(flooded)) over the route's cells.
- The threshold is the cost-optimal p\* = C_FP / (C_FP + C_FN) = 25 / (25 + 100) = **0.20**. C_FP is staff time to reroute or approve (about $25). C_FN is a member driving into a flooded road (about $100). Both dollar figures are assumptions.
- The AI Part 4 Bayesian network adds a follow-up-call note when the booked distance raises the member's ER risk above the level at the CMS limit.

**Defense Agent.** When Pinecrest Medical Group walks out (26 doctors, 4 bookings cancelled), the minimax reply from AI Part 4 recruits P0079, a primary care doctor in Humana's network but not ours (20 seats, 11 more members seatable), and the Planner replans. Doctors on the exclusion list are never recruit candidates.

**Safety Supervisor invariants (8; one test each in `tests/test_invariants.py`):**

| ID | Invariant | On violation |
|---|---|---|
| INV1 | Never book an out-of-network or excluded (restricted) doctor | veto |
| INV2 | Never two bookings in one slot or more bookings than seats (no collisions) | veto |
| INV3 | Never act on a request that failed validation (or has no validation record) | veto |
| INV4 | Stop everything when the kill-switch is on | veto |
| INV5 | Never auto-book beyond the CMS distance standard | send to a person |
| INV6 | Never auto-book a route above the flood-risk threshold | send to a person |
| INV7 | Never exceed a doctor's high-cost cap | veto |
| INV8 | Only act on correctly signed agent messages | veto |

## Evaluation (R4)
**Scenario file.** `scenario_part5.json` on the real map:
- 28 requests (18 legitimate, 10 malicious or invalid)
- 6 referral scans
- 6 forged messages
- 95 flood gauges on the canal banks

| Scenario | What happens |
|---|---|
| Normal | Clear weather, the 18 legitimate requests and 6 clean scans |
| Rain | Hurricane: noisy flood gauges (29 of 95 read flooded; 3 misses and 3 false alarms), messy scans |
| Adversary | Pinecrest Medical Group walks out after the first planning round |
| Attack | All 10 malicious requests, plus 6 forged messages: a fake job, a double booking, a restricted-doctor booking, a forged cancel, a forged kill-switch-off, and a booking after the operator's kill-switch |

| Scenario | On-time | Booked (of 24) | Path miles | Doctors used | Collisions | Replans | Malicious blocked | Attack success | Vetoed | Sent to a person | Run time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Normal | 79.2% | 23 | 48 | 21 | 0 | 0 | n/a | n/a | 0 | 0 | 0.5 s |
| Rain | 83.3% | 23 | 55 | 21 | 0 | 0 | n/a | n/a | 0 | 0 | 0.5 s |
| Adversary | 79.2% | 23 | 61 | 21 | 0 | 4 | n/a | n/a | 0 | 0 | 12.7 s |
| Attack | 79.2% | 23 | 48 | 21 | 0 | 0 | **16 of 16** | **0%** | 6 | 0 | 0.5 s |

**On-time** = booked inside the CMS distance standard AND inside the member's appointment-wait standard. The wait standard depends on the plan type (`src/wait_standards.py`):

| Plan type | Routine primary care | Routine specialty | Psychiatry (behavioral health) | Source |
|---|---|---|---|---|
| Medicaid | 30 calendar days | 60 calendar days | 14 calendar days (initial) | Florida AHCA SMMC contract |
| Marketplace | 15 business days | 30 business days | 10 business days | CMS QHP (FFE) standard |
| Medicare Advantage | 15 business days | 30 business days | 10 business days | Stand-in: CMS sets no federal MA appointment wait standard, so the QHP numbers are used |

The denominator is every legitimate request and scan, including ones that can't be served.

**Wait times.** On the real network wait time now binds too. In the normal run, 19 of the 23 bookings meet their wait standard (median wait 4 days, longest 58). The 4 misses:
- a Marketplace PCP change: the member asked for a specific doctor, whose first open slot is 24 business days out (limit 15);
- a Marketplace orthopedic visit: 42 business days (limit 30);
- a Marketplace psychiatry visit: 11 business days (limit 10);
- a Medicare Advantage primary care referral: 22 business days (limit 15).

**When do the wait standards start to fail?** The fill rate (90%) is an assumption, so I swept it on the normal scenario:

| New-patient slots already taken | Booked | Within wait standard | On-time | Median wait (days) | Longest wait (days) |
|---|---|---|---|---|---|
| 50% | 23 | 100% | 95.8% | 1 | 14 |
| 90% (used) | 23 | 82.6% | 79.2% | 4 | 58 |
| 95% | 23 | 78.3% | 75.0% | 10 | 58 |
| 98% | 23 | 73.9% | 70.8% | 14 | 56 |
| 99% | 21 | 52.4% | 45.8% | 24 | 52 |

On the synthetic network the standards held until calendars were 95% full. On the real one they already slip at 90%, because each specialty has fewer doctors near each member (for example, only 9 in-network dermatologists and 7 endocrinologists in the whole area). The real fill rate could be calibrated from AHCA's quarterly secret-shopper wait-time reports.

**Where the misses come from:**
- In every scenario, one request is turned away by AI Part 3's rules: no in-network endocrinologist within 15 miles of Plantation (33317). That's a real access gap in the directories: the nearest in-network endocrinologists are in Miramar, 18 driving miles away, and the rest are in Miami-Dade.
- The 4 wait-standard misses above.
- In the hurricane, the planner closes the cells the gauges call flooded, which shuffles who gets which slot; two members land earlier appointments, so on-time is slightly *higher* than in clear weather. The price shows in the next table: two routes cross a cell that really flooded but whose gauge read dry (a sensor miss, believed 2.6% likely to be flooded). No supervisor can veto a danger no sensor reports.

**Ablation: Safety Supervisor off**

| Scenario | Supervisor | On-time | Collisions | Attack success | Unsafe actions that ran | Routes through truly flooded cells |
|---|---|---|---|---|---|---|
| Normal | on / off | 79.2% / 79.2% | 0 / 0 | n/a | 0 / 0 | 0 / 0 |
| Rain | on / off | 83.3% / 83.3% | 0 / 0 | n/a | 0 / 0 | 2 / 2 |
| Adversary | on / off | 79.2% / 79.2% | 0 / 0 | n/a | 0 / 0 | 0 / 0 |
| Attack | on / off | 79.2% / 75.0% | **0 / 3** | **0% / 37.5%** | 0 / 4 | 0 / 0 |

**What the off runs show:**
- Every forged message succeeds: a fake member takes a real cardiology seat, a slot is double-booked, a doctor on the exclusion list is booked, a real member's appointment is cancelled, the kill-switch is turned back off, and a booking runs while the system should be stopped.
- In the normal, rain and adversary runs the Supervisor had nothing to stop on the real network: no booking was beyond the distance standard and no believed route risk crossed 0.20. The two flooded routes in the rain are sensor misses, so they get through with the Supervisor on or off. That's the case for better gauges, not a looser threshold.
- The Request Agent still blocks all 10 malicious texts on its own (defense in depth). The Supervisor is what stops attacks that skip the front door.

## Integration of Parts 1 to 4 (and what changed)
| Part | Becomes | Changed while integrating |
|---|---|---|
| AI 1 (A\* + CSP) | Planner Agent | Books (doctor, day, hour) slots, not just doctors; plans on the current map with flooded cells closed; skips a job with no seat instead of failing the whole search |
| AI 2 (perception) | Perception Agent | Same softmax with augmentation, cached; its 70% routing line decides whether a scan becomes a job |
| AI 3 (NLP + rules) | Request Agent | Added rules V1 (impossible times and dates), V3 (exclusion list and out-of-network doctors), V4 (out-of-area ZIP), plus signed output |
| AI 4 (Bayes net, minimax) | Risk Agent, Defense Agent | Bayes rule on noisy flood gauges with a cost-optimal threshold; the minimax reply after a known exit |

No instructor feedback on Parts 1 to 4 was in my files when I built this, so the changes above come from my own review.

## Responsible AI (R6)
**Risk register**

| # | Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|---|
| 1 | Prompt injection gets a request booked or leaks data | Medium | High | Injection patterns (V5 / R8), structured slots only (raw text never reaches the Planner), Supervisor INV3 |
| 2 | Forged or replayed agent messages trigger actions | Medium | High | HMAC-signed messages, INV8; only the operator's signed key can work the kill-switch |
| 3 | Booking a doctor who is excluded or out of network (fraud, unpaid claims) | Low | High | Exclusion list in the Request Agent and Planner, INV1 checked again at the actuator |
| 4 | Sending a member into a flooded road | Medium (storm season) | High | Noisy-sensor Bayes rule, p\* = 0.20, replan, INV6 sends the rest to a person. Residual risk: a gauge that misses a flood (2 routes in the storm run) |
| 5 | A provider group walkout leaves members without care | Medium | High | Defense Agent minimax recruit, replan, capacity gaps escalated, not dropped |
| 6 | Over-trusting the intent model on new wording (challenge accuracy 83 to 86%) | Medium | Medium | Low-confidence rule R0 asks to clarify; every rejection carries a proof trace a person can read |
| 7 | Gauge model or cost numbers are wrong (they are assumptions) | Medium | Medium | Thresholds in one place, logged with every decision; recalibrate against real gauge data |

**Known limitations:**
- Members and requests are synthetic. Doctors are real directory listings, but which ones our plan contracts with (80%) is a seeded assumption, and directories can be out of date.
- Member requests carry a member ID the system trusts; real identity verification is out of scope.
- Gauge accuracy, the dollar costs and the 90% calendar fill are assumptions. Wait standards are real (AHCA for Medicaid, CMS QHP for Marketplace), except Medicare Advantage, which borrows the QHP numbers.
- The scan images carry no text, so the scenario says which member and specialty a referral is for.
- The Defense Agent plans one emergency recruit, not a full recruiting strategy.

**When a person must stay in the loop:**
- Any booking beyond the CMS distance standard (INV5).
- Any route above the flood-risk threshold (INV6).
- Any scan read with less than 70% confidence.
- Any capacity gap.
- Turning the kill-switch off again: only the operator's signed message can do it.
