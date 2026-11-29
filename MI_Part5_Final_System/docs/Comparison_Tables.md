# Comparison tables (written by orchestrate.py)

## Supervised (test months, riskiest 10% flagged)

| Model | ROC-AUC | PR-AUC | Recall | F1 macro | ECE | Calibration gap |
|---|---|---|---|---|---|---|
| Classic: logistic regression, balanced | 0.7631 | 0.3202 | 0.3356 | 0.6304 | 0.0339 | 0.3217 |
| Neural MLP, raw | 0.7621 | 0.3196 | 0.3356 | 0.6304 | 0.0304 | 0.2945 |
| Neural MLP, temperature | 0.7621 | 0.3196 | 0.3356 | 0.6304 | 0.0208 | 0.2839 |
| Neural MLP, platt | 0.7621 | 0.3196 | 0.3356 | 0.6304 | 0.0073 | 0.0159 |
| Neural MLP, mc_dropout_mean | 0.7618 | 0.3186 | 0.3322 | 0.6285 | 0.0100 | 0.0143 |

## Augmentation deltas (VAE synthetic high-cost rows)

| Mix | Synthetic rows | Class weights | ROC-AUC | PR-AUC | Delta PR-AUC | Recall at 0.5 (uncalibrated) |
|---|---|---|---|---|---|---|
| 0% | 0 | balanced | 0.7621 | 0.3196 | +0.0000 | 0.6678 |
| 0% | 0 | none | 0.7592 | 0.3104 | +0.0000 | 0.1040 |
| 10% | 120 | balanced | 0.7507 | 0.2990 | -0.0205 | 0.5369 |
| 10% | 120 | none | 0.7498 | 0.2862 | -0.0242 | 0.0906 |
| 25% | 359 | balanced | 0.7480 | 0.2818 | -0.0378 | 0.5839 |
| 25% | 359 | none | 0.7452 | 0.2667 | -0.0437 | 0.0973 |
| cap (50%) | 1078 | balanced | 0.7463 | 0.2807 | -0.0388 | 0.3523 |
| cap (50%) | 1078 | none | 0.7449 | 0.2689 | -0.0415 | 0.0940 |

## Graph scorers (600 hidden visits)

| Scorer | Hit@5 | MAP@5 | Hit@10 | MAP@10 | Coverage@10 |
|---|---|---|---|---|---|
| popularity | 0.0817 | 0.0351 | 0.1717 | 0.0467 | 0.0528 |
| nearest_doctor | 0.3467 | 0.2235 | 0.4267 | 0.2342 | 0.9208 |
| common_neighbors | 0.1917 | 0.1031 | 0.3283 | 0.1208 | 0.6453 |
| jaccard | 0.2067 | 0.1030 | 0.3233 | 0.1180 | 0.7132 |
| adamic_adar | 0.2033 | 0.1072 | 0.3283 | 0.1239 | 0.6906 |
| adamic_adar_plus_distance | 0.3133 | 0.1714 | 0.4533 | 0.1896 | 0.7925 |

## RL sensitivity (4,000 episodes each)

| Epsilon decay | Alpha0 | Converged (episode) | Reaches office | Shortest route |
|---|---|---|---|---|
| 0.99 | 0.3 | 3963 | 0.4443 | 0.3530 |
| 0.99 | 0.8 | 3114 | 0.7592 | 0.4357 |
| 0.998 | 0.3 | 3940 | 0.4213 | 0.4062 |
| 0.998 | 0.8 | 3896 | 0.7160 | 0.6075 |
| 0.9995 | 0.3 | 3781 | 0.4579 | 0.3889 |
| 0.9995 | 0.8 | 3097 | 0.7491 | 0.7196 |

