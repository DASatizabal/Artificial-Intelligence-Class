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
| RL | Tabular Q-learning routing on the real 57 x 30 Broward and Miami-Dade map; return curve, policy heatmap, epsilon / alpha sensitivity | AI Part 4 |
| MLOps | `outputs/run_log.csv` (exact brief schema), YAML configs, SHA-256 data and config hashes, model cards, drift check, FastAPI, pytest, GitHub Actions CI | new |

Members and claims are synthetic and seeded (seed 42); no real members or claims. Doctors come from the real Humana and Sunshine Medicaid directories with made-up names, on a real Census map (`../Provider_Network/`).

![System diagram](docs/System_Diagram.png)

**Final deliverables:** report `docs/MI_Part5_Final_Report.docx` (and .pdf), slides `docs/MI_Part5_Final_Slides.pptx` (and .pdf).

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
| Classic logistic regression, balanced | **0.763** | **0.320** | 0.322 |
| MLP + temperature scaling | 0.762 | 0.320 | 0.284 |
| **MLP + Platt scaling** | 0.762 | 0.320 | **0.016** |

The rank average of the two models scores 0.763. Latency is about 5 to 6 ms per call at batch 1 and batch 32. Temperature scaling can't undo the upward shift that class weights cause; Platt scaling can.

**Generative augmentation.** ROC-AUC drops 0.009 to 0.016 and PR-AUC drops 0.021 to 0.044 at every mix level. The VAE's members are about half as varied as real ones. No synthetic row copies a real member.

**Sequential (Poisson LSTM, 3-month horizon)**

| Set | MAE | MASE | MAPE on totals | Conformal 80% coverage | MC Dropout 80% coverage |
|---|---|---|---|---|---|
| Test | $807 | 0.866 | 15.6% | 78.6% | 8.1% |
| Drift (after Pinecrest) | $757 | 0.812 | 9.8% | 77.6% | 8.2% |

The text Transformer scores 1.000 on the test set and 0.722 on the challenge set (bag-of-words: 0.9945 and 0.861).

**Graph recommender (600 hidden visits)**

| Scorer | Hit@5 | MAP@5 | Hit@10 |
|---|---|---|---|
| Popularity | 0.082 | 0.035 | 0.172 |
| **Nearest doctor** | **0.347** | **0.224** | 0.427 |
| Adamic-Adar | 0.203 | 0.107 | 0.328 |
| Adamic-Adar + distance | 0.313 | 0.171 | **0.453** |

On the real network the nearest doctor wins at 5. Medical groups are defined by neighborhood, so "same group as my PCP" mostly means "close by", and the graph has little to add beyond distance. The graph still helps further down the list (Hit@10 0.453 vs 0.427).

**RL.**
- Goal: the busiest primary care office in AI Part 1 (Westchester, 33155), on the real map (1,391 land cells).
- Reaches the office from 75.8% of start cells, on the exact shortest route from 63.9%. The return curve never fully settles in 6,000 episodes.
- Sensitivity: a small starting alpha (0.3) leaves 54 to 58% of start cells unable to reach the office after 4,000 episodes.

**Drift (Jun to Sep 2026 vs training).**
- PSI calls every feature stable (miles to PCP 0.001).
- The tail check shows the share of members beyond the 5-mile CMS limit grew 1.4 times (1.1% to 1.5%). On the real network offices sit where people live, so the tail is small to begin with.
- Lesson: PSI averages over the whole distribution, while access problems sit in the tail.
- The classic model still ranks well after the exit (ROC-AUC 0.783).

Full tables: `docs/Comparison_Tables.md`. Model cards: `docs/Model_Cards/`.

## Ethics, privacy and reproducibility
- **Bias sources:** synthetic members and claims written from my own assumptions; a network that only covers what two plans publish; cost used as a stand-in for need; the flag misses young members (MI Part 3); synthetic rows are less varied than real ones.
- **Privacy:** synthetic members only; doctors' real names and NPIs are never stored in the repo; generated rows carry `is_synthetic = 1`, live in gitignored `data/derived/`, and never enter test data; the distance-to-closest-record check found no copies.
- **Transparency:** one model card per component (intended use, limits, metrics).
- **Reproducibility:**
  - Seed 42 everywhere, `torch.use_deterministic_algorithms(True)`.
  - YAML configs, pinned dependencies.
  - Base data is checked in, and its SHA-256 is logged with every metric.
  - A git commit is stamped on every run-log row.
- **Safety:** only calibrated probabilities are shown to people. MC Dropout's unsure cases go to a person. The flag triggers outreach, never denial of care.
