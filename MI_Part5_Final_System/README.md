# MI Part 5: Final Integrated System
Provider Network Access and Cost Planner · David Satizabal · CAI4510C Machine Intelligence

One system that brings every MI Part together and adds generative, graph, reinforcement learning and MLOps components. It covers all five required items (classic, neural, sequential, generative + graph, RL + MLOps), plus model cards, a drift check, tests and CI.

| Item | Component | Comes from |
|---|---|---|
| Regression / classification | Balanced logistic regression (high-cost flag), linear regression (dollars) | MI Parts 1 and 2 |
| Neural network | MLP with MC Dropout, plus temperature and Platt calibration | MI Part 3 |
| Sequential / Transformer | Poisson LSTM cost forecaster (3-month horizon), text Transformer for request intent | MI Part 4 |
| Generative | VAE that writes synthetic high-cost members; 0 / 10 / 25% / cap ablation; privacy check | new |
| Graph | Member-doctor visit graph; common neighbors, Jaccard, Adamic-Adar (+ distance); Hit@K, MAP@K, coverage | new |
| RL | Tabular Q-learning routing on the county map; return curve, policy heatmap, epsilon / alpha sensitivity | AI Part 4 |
| MLOps | `outputs/run_log.csv` (exact brief schema), YAML configs, SHA-256 data and config hashes, model cards, drift check, FastAPI, pytest, GitHub Actions CI | new |

All data is synthetic and seeded (seed 42). No real members, providers or claims.

![System diagram](docs/System_Diagram.png)

## Quickstart
```
cd MI_Part5_Final_System
python -m venv .venv && source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python src/integration/orchestrate.py                       # every stage, about 1 minute on a CPU
python src/api/service.py --demo                            # call every API endpoint and print the JSON
pytest -q                                                   # 15 tests
```
**Run only some stages:**
```
python src/integration/orchestrate.py --stages classic,neural --config configs/default.yaml
python src/integration/orchestrate.py --stages generative,neural,sequential
python src/integration/orchestrate.py --stages graph,rl
```
**Serve the API:** `uvicorn src.api.service:app --port 8000`, then open http://127.0.0.1:8000/docs.

Or open `MI_Part5_Final_System.ipynb` in Colab and run all cells.

**Hardware:** CPU only. Checked on a 2-core Intel Xeon (2.10 GHz) with Python 3.13 and the pinned versions. A rerun gives identical metrics; only the timing and the run_id change.

## Component map
```
configs/            default.yaml (paths, seed, split, stages) + one YAML per component
data/base/          immutable inputs: member_months.csv, members.csv, kb/ (map, doctors), nlp/ (requests),
                    visit_edges.csv + member_provider_miles.csv (made by src/graph/gen_edges.py)
data/derived/       synthetic rows (gitignored, rebuilt by the DAG)
src/tabular_data.py         shared data contract (split, high-cost line, preprocessing)
src/classic/                train_tabular.py  ClassicModel adapter: fit / predict / predict_proba / save / load
src/neural/                 train_mlp.py      MLP, MC Dropout, temperature + Platt calibration, NeuralModel adapter
src/sequential/             train_timeseries.py, train_text_transformer.py (+ windowing and model code from MI Part 4)
src/generative/             vae_synth.py (VAE + guardrails + privacy), augment_ablation.py
src/graph/                  gen_edges.py, gnn_link_pred.py (scorers, Hit@K, MAP@K, Recommender adapter)
src/rl/                     q_routing.py (from AI Part 4), q_learning.py
src/mlops/                  utils.py (seed, hashes, config, timer, RunLogger), runlog_schema.json, eval_pipeline.py (metrics, PSI drift)
src/api/service.py          FastAPI facade + --demo
src/integration/orchestrate.py   the DAG (--stages, --config)
outputs/run_log.csv         append-only experiment log
outputs/summary.json        latest results of every stage, with artifact paths and hashes
outputs/artifacts/          plots and tables
outputs/models/             trained models (gitignored, rebuilt by the DAG)
docs/System_Diagram.png, docs/Comparison_Tables.md, docs/Model_Cards/*.md
tests/                      data contracts, API contract, smoke integration, run-log schema
```

## API
| Endpoint | Returns |
|---|---|
| `GET /health` | loaded components |
| `POST /predict/tabular` | calibrated P(high-cost), MC Dropout spread, classic score, rank vote, outreach flag at p* = 0.091 |
| `POST /recommend/{member_id}?k=5&specialty=` | top-K in-network doctors from the visit graph |
| `POST /forecast/ts` `{"member_id", "as_of"}` | next 3 months of cost with an 80% conformal interval |
| `GET /policy/gridworld` | Q-learning policy grid (JSON) |
| `POST /intent` `{"text"}` | request intent from the text Transformer |

## Results (seed 42)
**Supervised (test months Jan and Feb 2026, riskiest 10% flagged)**

| Model | ROC-AUC | PR-AUC | Calibration gap |
|---|---|---|---|
| Classic logistic regression, balanced | 0.752 | 0.337 | 0.313 |
| MLP + temperature scaling | 0.755 | 0.334 | 0.278 |
| **MLP + Platt scaling** | **0.755** | 0.334 | **0.023** |

The rank average of the two models scores 0.755. Latency is about 4.5 ms per call at batch 1 and batch 32. Temperature scaling can't undo the upward shift that class weights cause; Platt scaling can.

**Generative augmentation.** ROC-AUC holds within 0.005 of the baseline, but PR-AUC drops 0.025 to 0.055 at every mix level. The VAE's members are about half as varied as real ones. No synthetic row copies a real member.

**Sequential (Poisson LSTM, 3-month horizon)**

| Set | MAE | MASE | MAPE on totals | Conformal 80% coverage | MC Dropout 80% coverage |
|---|---|---|---|---|---|
| Test | $866 | 0.873 | 10.0% | 82.8% | 3.4% |
| Drift (after Pinecrest) | $811 | 0.817 | 4.5% | 80.4% | 3.4% |

The text Transformer scores 0.9945 on the test set and 0.806 on the challenge set (bag-of-words: 0.9945 and 0.833).

**Graph recommender (600 hidden visits)**

| Scorer | Hit@5 | MAP@5 | Hit@10 |
|---|---|---|---|
| Popularity | 0.123 | 0.067 | 0.212 |
| Nearest doctor | 0.462 | **0.273** | 0.625 |
| Adamic-Adar | 0.355 | 0.187 | 0.497 |
| **Adamic-Adar + distance** | **0.477** | 0.264 | **0.653** |

**RL.**
- Converges around episode 750.
- Reaches the office from 90.7% of start cells, on the exact shortest route from 83.7%.
- Sensitivity: a small starting alpha (0.3) leaves 26 to 35% of start cells unable to reach the office after 4,000 episodes.

**Drift (Jun to Sep 2026 vs training).**
- PSI calls every feature stable (miles to PCP 0.046).
- The tail check shows the share of members beyond the 5-mile CMS limit grew 2.2 times (6.5% to 14.1%).
- Lesson: PSI averages over the whole distribution, while access problems sit in the tail.
- The classic model still ranks well after the exit (ROC-AUC 0.787).

Full tables: `docs/Comparison_Tables.md`. Model cards: `docs/Model_Cards/`.

## Ethics, privacy and reproducibility
- **Bias sources:** synthetic data written from my own assumptions; cost used as a stand-in for need; the flag misses young members (MI Part 3); synthetic rows are less varied than real ones.
- **Privacy:** synthetic data only; generated rows carry `is_synthetic = 1`, live in gitignored `data/derived/`, and never enter test data; the distance-to-closest-record check found no copies.
- **Transparency:** one model card per component (intended use, limits, metrics).
- **Reproducibility:**
  - Seed 42 everywhere, `torch.use_deterministic_algorithms(True)`.
  - YAML configs, pinned dependencies.
  - Base data is checked in, and its SHA-256 is logged with every metric.
  - A git commit is stamped on every run-log row.
- **Safety:** only calibrated probabilities are shown to people. MC Dropout's unsure cases go to a person. The flag triggers outreach, never denial of care.
