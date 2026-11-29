# Model Card: High-Cost Flag (classic logistic regression + neural MLP)

**Intended use.** Rank health plan members by their chance of being high-cost next quarter (top 10% of next-quarter cost, $3,904 or more), so care managers can call the riskiest members first. **Not for** denying care, setting premiums, or any decision about a single member without a person reviewing it.

**Models.**
- **Classic:** balanced logistic regression (MI Part 2 champion), 18 weights.
- **Neural:** MLP, 128 then 64 units, 20% dropout, balanced class weights (MI Part 3). It has 10,690 parameters, is Platt-calibrated on the validation members, and uses MC Dropout (20 passes) to flag unsure cases.

**Data.** 31,500 synthetic member-months (1,500 members, Jan 2025 to Sep 2026), seeded. Train on Jan to Sep 2025, then a 3-month gap, then test on Jan and Feb 2026 (3,000 rows, 10.2% high-cost). 20% of training members are held out for early stopping and calibration.

**Metrics (test months, riskiest 10% flagged):**

| Model | ROC-AUC | PR-AUC | Recall | Calibration gap |
|---|---|---|---|---|
| Logistic regression | 0.763 | 0.320 | 0.336 | 0.322 |
| MLP, raw | 0.762 | 0.320 | 0.336 | 0.295 |
| MLP + temperature scaling | 0.762 | 0.320 | 0.336 | 0.284 |
| MLP + Platt scaling | 0.762 | 0.320 | 0.336 | **0.016** |

- A rank average of the two models scores ROC-AUC 0.763.
- Latency is about 5 to 6 ms per call, at batch 1 and batch 32 (mostly preprocessing).

**Calibration.** Class weights push every probability up. Temperature scaling only stretches or squeezes the scores, so it can't fix an upward shift. Platt scaling also shifts them down and brings the calibration gap to 0.016. Only the Platt-calibrated probability should be shown to a person, or used with the cost-optimal threshold p* = 0.091 from AI Part 4.

**Known limits.**
- It catches almost no high-cost members aged 18 to 44 (MI Part 3 subgroup check).
- Medicaid recall is about 25%.
- Cost is a stand-in for health need, and it underestimates the need of members who face access barriers.
- Members and claims are synthetic, written from my own assumptions (the doctors and map are real).

**Safety.**
- Members in the top 10% of MC Dropout spread go to a person.
- The flag only triggers an outreach call.
- Recall is tracked by age group and plan every month and after any drift event.
