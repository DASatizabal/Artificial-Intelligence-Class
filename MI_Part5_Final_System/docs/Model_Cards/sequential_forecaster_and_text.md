# Model Card: Member Cost Forecaster (Poisson LSTM) and Request-Intent Transformer

## Forecaster
**Intended use.** Forecast each member's cost for the next 3 months, and add those forecasts up for the network team's budget. **Not for** pricing a single member.

**Model.**
- **Architecture:** LSTM (hidden 64) over the last 6 months, with 5 numbers per month (cost, checkup, ER visits, admissions, miles to PCP), plus 8 static features (23,043 parameters).
- **Loss:** a Poisson loss on dollars, so it predicts the **average** member. A model trained on log(cost) predicts the typical member and undercounts totals by about 80% (MI Part 4).

**Data.**
- **Train:** windows ending Jun to Sep 2025.
- **Test:** windows ending Jan and Feb 2026.
- **Drift:** windows ending May and Jun 2026, after Pinecrest Medical Group leaves.

**Metrics:**

| Set | MAE ($/member-month) | MASE | MAPE on monthly totals | 80% conformal coverage | 80% MC Dropout coverage |
|---|---|---|---|---|---|
| Test | 807 | 0.866 | 15.6% | 78.6% | 8.1% |
| Drift | 757 | 0.812 | 9.8% | 77.6% | 8.2% |

- **Baseline:** "mean of last 6 months" scores MAE $904 and MAPE on totals 9.2%. The LSTM wins per member but undercounts totals more (15.6%); in MI Part 4 the plain linear Poisson model is best on totals (11.9%).
- **Horizon:** monthly data and a next-quarter question, so H = 3, not 14 or 30.
- **Latency:** 0.18 ms per member (batch 1).

**Limits.** MC Dropout intervals measure only the model's own uncertainty and cover just 8% of real bills. Use the conformal interval (validation-member misses). Big surprise bills (an ER visit or admission) can't be forecast.

## Request-intent Transformer
**Intended use.** Route a member's typed request to find_provider, check_network, change_pcp or report_access_issue.

**Model.** 2 encoder layers, 4 heads, d = 64, 85,316 parameters, trained on 360 synthetic requests.

**Metrics.**
- Held-out test accuracy: 1.000 (bag-of-words: 0.9945).
- Challenge set (hand-written): 0.722, against 0.861 for bag-of-words. 27% of challenge words were never seen in training.
- Latency: about 1.2 ms per request.

**Limits.** Small vocabulary. Bag-of-words stays the production intent model; the Transformer is a second opinion. An injection guard (AI Part 3 rules) must run before any model output is acted on.
