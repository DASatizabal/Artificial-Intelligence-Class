# Model Card: VAE Synthetic High-Cost Members

**Intended use.** Produce synthetic high-cost member rows to test whether augmentation helps the neural flag. **Not for** release as real data, or for any reporting.

**Model.** Variational autoencoder: 17 preprocessed features, compressed to 4 latent numbers and decoded back (hidden layer 32). It is trained for 300 epochs on the 1,035 real high-cost **fit** rows only. Validation and test rows are never seen.

**Guardrails.**
- KL filter: draws in the outer 1% of the prior are dropped (4,108 kept of 4,140).
- Numeric features are clipped to the real high-cost range.
- One-hot groups are snapped to a single category.
- At most 1.0 x the real minority count is generated.
- Every row is saved with `is_synthetic = 1` in `data/derived/` (gitignored), and test data is always 100% real.

**Ablation.** All mixes keep ROC-AUC within 0.005 of the baseline, but PR-AUC drops at every level.

| Synthetic share of high-cost rows | Rows | PR-AUC change (balanced weights) | PR-AUC change (no weights) |
|---|---|---|---|
| 10% | 115 | -0.029 | -0.025 |
| 25% | 345 | -0.033 | -0.034 |
| Cap (50%) | 1,035 | -0.055 | -0.039 |

**Why it doesn't help.** The synthetic rows are about half as spread out as real high-cost members (VAE averaging). They add more "typical" high-cost members, not the unusual ones the model misses. Without class weights, synthetic rows do lift recall at 0.5 (from 4% to 12% at 25%), but class weights do far more. **Decision:** keep class weights and don't use augmentation in production.

**Privacy.**
- No synthetic row is an exact copy of a real one.
- Median distance to the closest real row is 1.47, against 1.14 for real held-out rows.
- Only 0.2% of synthetic rows sit closer than the closest 5% of real ones.
- No sign of memorized members.
