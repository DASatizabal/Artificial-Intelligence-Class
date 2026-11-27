# Comparison tables (written by orchestrate.py)

## Supervised (test months, riskiest 10% flagged)

| Model | ROC-AUC | PR-AUC | Recall | F1 macro | ECE | Calibration gap |
|---|---|---|---|---|---|---|
| Classic: logistic regression, balanced | 0.7523 | 0.3372 | 0.3541 | 0.6425 | 0.0177 | 0.3133 |
| Neural MLP, raw | 0.7553 | 0.3344 | 0.3639 | 0.6480 | 0.0330 | 0.2883 |
| Neural MLP, temperature | 0.7553 | 0.3344 | 0.3639 | 0.6480 | 0.0383 | 0.2777 |
| Neural MLP, platt | 0.7553 | 0.3344 | 0.3639 | 0.6480 | 0.0183 | 0.0229 |
| Neural MLP, mc_dropout_mean | 0.7550 | 0.3325 | 0.3508 | 0.6406 | 0.0184 | 0.0209 |

## Augmentation deltas (VAE synthetic high-cost rows)

| Mix | Synthetic rows | Class weights | ROC-AUC | PR-AUC | Delta PR-AUC | Recall at 0.5 (uncalibrated) |
|---|---|---|---|---|---|---|
| 0% | 0 | balanced | 0.7553 | 0.3344 | +0.0000 | 0.6525 |
| 0% | 0 | none | 0.7464 | 0.3184 | +0.0000 | 0.0393 |
| 10% | 115 | balanced | 0.7532 | 0.3051 | -0.0294 | 0.6984 |
| 10% | 115 | none | 0.7487 | 0.2933 | -0.0251 | 0.0590 |
| 25% | 345 | balanced | 0.7527 | 0.3012 | -0.0333 | 0.6492 |
| 25% | 345 | none | 0.7426 | 0.2841 | -0.0343 | 0.1213 |
| cap (50%) | 1035 | balanced | 0.7508 | 0.2795 | -0.0550 | 0.4262 |
| cap (50%) | 1035 | none | 0.7462 | 0.2797 | -0.0387 | 0.0820 |

## Graph scorers (600 hidden visits)

| Scorer | Hit@5 | MAP@5 | Hit@10 | MAP@10 | Coverage@10 |
|---|---|---|---|---|---|
| popularity | 0.1233 | 0.0666 | 0.2117 | 0.0780 | 0.1443 |
| nearest_doctor | 0.4617 | 0.2732 | 0.6250 | 0.2949 | 0.9897 |
| common_neighbors | 0.3467 | 0.1822 | 0.4917 | 0.2012 | 0.9278 |
| jaccard | 0.3450 | 0.1897 | 0.4900 | 0.2091 | 0.9381 |
| adamic_adar | 0.3550 | 0.1871 | 0.4967 | 0.2055 | 0.9175 |
| adamic_adar_plus_distance | 0.4767 | 0.2638 | 0.6533 | 0.2873 | 0.9691 |

## RL sensitivity (4,000 episodes each)

| Epsilon decay | Alpha0 | Converged (episode) | Reaches office | Shortest route |
|---|---|---|---|---|
| 0.99 | 0.3 | 2264 | 0.6583 | 0.5891 |
| 0.99 | 0.8 | 782 | 0.9092 | 0.7571 |
| 0.998 | 0.3 | 2281 | 0.6459 | 0.6107 |
| 0.998 | 0.8 | 740 | 0.8978 | 0.8173 |
| 0.9995 | 0.3 | 2575 | 0.7435 | 0.6810 |
| 0.9995 | 0.8 | 1624 | 0.9274 | 0.9069 |

