"""Shared setup: put src/ on the path and make sure the trained models exist (runs the DAG once if not)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "src" / "sequential"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

NEEDED = ["classic_classifier.joblib", "neural_mlp.pt", "neural_meta.joblib", "sequential_lstm.pt", "sequential_meta.joblib",
          "text_transformer.pt", "text_meta.joblib", "q_table.npy", "policy_grid.json"]


@pytest.fixture(scope="session")
def trained():
    models = ROOT / "outputs" / "models"
    if not all((models / f).exists() for f in NEEDED) or not (ROOT / "outputs" / "run_log.csv").exists():
        from integration import orchestrate
        orchestrate.main()
    return ROOT
