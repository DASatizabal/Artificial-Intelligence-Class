# MI Part 4: Sequential and Transformer Models
Provider Network Access and Cost Planner · David Satizabal · CAI4510C Machine Intelligence

Two sequence tracks. All data is synthetic, seed 42, CPU only.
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
| Naive (last month repeats) | 1,003 | 1.011 | 9.7% | 0.651 | 1,005 | 2.6% |
| Seasonal naive | 997 | 1.005 | 10.8% | 0.694 | 1,025 | 5.6% |
| Mean of last 6 months | 923 | 0.931 | 7.8% | 0.712 | 919 | 3.3% |
| Linear (ridge), log target | 639 | 0.644 | 74.1% | 0.729 | 595 | 73.2% |
| LSTM, log target | **621** | **0.626** | 79.5% | 0.728 | **581** | 78.1% |
| Transformer, log target | 622 | 0.627 | 81.9% | 0.738 | 583 | 80.8% |
| Linear Poisson (mean forecast) | 861 | 0.868 | 8.7% | 0.750 | 807 | 3.5% |
| LSTM Poisson (mean forecast) | 866 | 0.873 | 10.0% | **0.752** | 811 | 4.5% |
| Transformer Poisson (mean forecast) | 881 | 0.888 | **7.1%** | 0.746 | 818 | **3.3%** |

MI Part 2's champion (balanced logistic regression) scores a high-cost ROC-AUC of 0.752 on the same 3,000 test rows.

**Takeaways:**
- **Log-trained models** have the smallest per-member miss, but they undercount the population's bill by about 80%, because they predict the typical member.
- **Smearing** was tried as the fix and overshot by 130 to 190% (`metrics.json`).
- **Poisson-trained models** predict the average member. They keep totals within about 7 to 10% before the walkout and 2 to 4% after, and they rank high-cost members as well as MI Part 2's champion.
- **The training loss mattered more than LSTM vs Transformer.** The linear model is as good as either.

## Intervals (80% nominal, test months)
| Model | MC Dropout coverage | Conformal coverage |
|---|---|---|
| LSTM | 19.4% | 80.7% |
| Transformer | 24.4% | 81.1% |

MC Dropout only measures how unsure the model is, not how random a member's bills are. Conformal intervals come from validation-member misses and hit the target.

## Latency (ms, mean of 100 runs)
| Model | Batch 1 | Batch 32 |
|---|---|---|
| Linear (ridge) | 0.07 | 0.07 |
| LSTM | 0.14 | 0.24 |
| Transformer | 0.27 | 0.64 |

Attention compares every month with every other month, so its cost grows with the square of the sequence length (36 pairs at 6 months). The LSTM's cost grows in a straight line. The forecaster's attention is almost even across the 6 months, so it is mostly averaging the window.

## Results: text Transformer
| Model | Test accuracy (n=182) | Challenge accuracy (n=36) | Batch-1 latency |
|---|---|---|---|
| Bag-of-words + logistic regression (AI Part 3) | 0.9945 | **0.8333** | 0.17 ms |
| Transformer (2 layers, 4 heads, 85,316 params) | 0.9945 | 0.8056 | 0.78 ms |

30% of the challenge-set words never appear in the 360 training sentences. The Transformer gets two complaints and the injection request right that bag-of-words missed, but it misses others.

## Outputs
`forecast_comparison.csv`, `forecast_training_logs.csv`, `text_training_log.csv`, `metrics.json`, `forecast_plots.png`, `forecast_training_curves.png`, `forecast_attention.png`, `text_transformer.png`
