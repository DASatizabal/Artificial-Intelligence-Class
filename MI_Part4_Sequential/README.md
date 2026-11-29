# MI Part 4: Sequential and Transformer Models
Provider Network Access and Cost Planner · David Satizabal · CAI4510C Machine Intelligence

Two sequence tracks. Members and claims are synthetic (seed 42); the doctors and map behind members' distances are real (`../Provider_Network/`). CPU only.
- **Time series:** forecast each member's cost for the next 3 months from their last 6 months, using an LSTM and a Transformer against baselines.
- **Text:** a small Transformer intent classifier against AI Part 3's bag-of-words model.

## Run it
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/run_part4.py       # about 1 minute on a CPU -> outputs/
```
Or open `MI_Part4_Sequential.ipynb` in Colab and run all cells. It clones the repo if the files are missing.

**Seeds:** `torch.manual_seed(42)`, NumPy seed 42, `torch.use_deterministic_algorithms(True)`.

**Hardware:** checked on a 2-core Intel Xeon CPU. A rerun gives identical tables; only the timing columns change.

## Code (src/)
| File | What it does |
|---|---|
| `sequences.py` | Windowing (6-month lookback, 3-month horizon), time split, naive baselines, MAE / MASE / MAPE |
| `models.py` | LSTM and Transformer forecasters (encoder blocks that return attention), MSE-on-log or Poisson training, MC Dropout, latency timer |
| `text_transformer.py` | Tokenizer, vocabulary, 2-layer Transformer intent classifier |
| `intent_baseline.py` | AI Part 3's bag-of-words model (same file, kept in sync) |
| `run_part4.py` | Runs both tracks, writes every table and plot |

## Time split
| Set | Windows ending | Targets |
|---|---|---|
| Train (80% of members) / validation (20%) | Jun to Sep 2025 | Jul to Dec 2025 |
| Test | Jan and Feb 2026 | Feb to May 2026 |
| Drift | May and Jun 2026 | Jun to Sep 2026 (after Pinecrest leaves on Jun 1) |

## Results: forecasting (test months; drift in the last two columns)
| Model | MAE ($/member-month) | MASE | MAPE on monthly totals | High-cost ROC-AUC | Drift MAE | Drift MAPE totals |
|---|---|---|---|---|---|---|
| Naive (last month repeats) | 998 | 1.070 | 8.7% | 0.675 | 935 | 4.2% |
| Seasonal naive | 990 | 1.062 | 9.3% | 0.684 | 948 | 3.9% |
| Mean of last 6 months | 904 | 0.970 | 9.2% | 0.714 | 880 | 4.9% |
| Linear (ridge), log target | 614 | 0.659 | 75.3% | 0.755 | 577 | 72.0% |
| LSTM, log target | 604 | 0.648 | 78.3% | 0.766 | 560 | 76.3% |
| Transformer, log target | **603** | **0.647** | 81.1% | 0.766 | **558** | 79.4% |
| Linear Poisson (mean forecast) | 821 | 0.881 | **11.9%** | 0.751 | 779 | **4.9%** |
| LSTM Poisson (mean forecast) | 807 | 0.866 | 15.6% | 0.756 | 757 | 9.8% |
| Transformer Poisson (mean forecast) | 812 | 0.871 | 13.7% | **0.768** | 772 | 5.6% |

MI Part 2's champion (balanced logistic regression) scores a high-cost ROC-AUC of 0.763 on the same 3,000 test rows.

**Takeaways:**
- **Log-trained models** have the smallest per-member miss, but they undercount the population's bill by about 80%, because they predict the typical member.
- **Smearing** was tried as the fix and overshot by 209 to 270% (`metrics.json`).
- **Poisson-trained models** predict the average member. They keep totals within about 12 to 16% before the walkout and 5 to 10% after (all on the low side), and they rank high-cost members as well as MI Part 2's champion. On the real network the plain linear Poisson model is the most accurate on totals.
- **The training loss mattered more than LSTM vs Transformer.** The linear model is as good as either.

## Intervals (80% nominal, test months)
| Model | MC Dropout coverage | Conformal coverage |
|---|---|---|
| LSTM | 20.1% | 78.9% |
| Transformer | 21.9% | 78.2% |

MC Dropout only measures how unsure the model is, not how random a member's bills are. Conformal intervals come from validation-member misses and land within 2 points of the target.

## Latency (ms, mean of 100 runs)
| Model | Batch 1 | Batch 32 |
|---|---|---|
| Linear (ridge) | 0.08 | 0.08 |
| LSTM | 0.16 | 0.35 |
| Transformer | 0.26 | 0.81 |

Attention compares every month with every other month, so its cost grows with the square of the sequence length (36 pairs at 6 months). The LSTM's cost grows in a straight line. The forecaster's attention is almost even across the 6 months, so it is mostly averaging the window.

## Results: text Transformer
| Model | Test accuracy (n=182) | Challenge accuracy (n=36) | Batch-1 latency |
|---|---|---|---|
| Bag-of-words + logistic regression (AI Part 3) | 0.9945 | **0.8611** | 0.23 ms |
| Transformer (2 layers, 4 heads, 86,660 params) | **1.0000** | 0.7222 | 1.19 ms |

27% of the challenge-set words never appear in the 360 training sentences. The Transformer is perfect on held-out requests but gets only one challenge request right that bag-of-words missed (C033), and misses six that bag-of-words got right. With 360 short sentences, the simple model generalizes better.

## Outputs
`forecast_comparison.csv`, `forecast_training_logs.csv`, `text_training_log.csv`, `metrics.json`, `forecast_plots.png`, `forecast_training_curves.png`, `forecast_attention.png`, `text_transformer.png`
