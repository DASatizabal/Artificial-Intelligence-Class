"""The DAG ran end to end and the run log follows the schema."""
import json

import pandas as pd

from conftest import ROOT


def test_run_log_schema_and_coverage(trained):
    schema = json.loads((ROOT / "src" / "mlops" / "runlog_schema.json").read_text())
    log = pd.read_csv(ROOT / "outputs" / "run_log.csv", dtype=str)
    assert list(log.columns) == [c["name"] for c in schema["columns"]]
    assert len(log) >= 10
    assert {"classic", "neural", "sequential", "graph", "rl"} <= set(log.component)
    assert log.data_hash.str.fullmatch(r"[0-9a-f]{64}").all() and log.config_hash.str.fullmatch(r"[0-9a-f]{64}").all()
    assert log.params_json.str.len().max() < 256
    assert log.metric_value.astype(float).notna().all()


def test_logger_is_append_only(tmp_path):
    from mlops.utils import RunLogger
    p = tmp_path / "log.csv"
    for i in range(3):
        RunLogger(p, f"r{i}", 42).log("rl", "x", i, "a" * 64, "b" * 64)
    assert len(pd.read_csv(p)) == 3


def test_config_hash_tracks_changes(tmp_path, monkeypatch):
    from mlops.utils import sha256
    a = tmp_path / "a.yaml"; a.write_text("seed: 42\n")
    h1 = sha256(a); a.write_text("seed: 43\n")
    assert sha256(a) != h1


def test_artifacts_registered(trained):
    s = json.loads((ROOT / "outputs" / "summary.json").read_text())
    for a in s["artifacts"]:
        assert (ROOT / a["path"]).exists()
    assert (ROOT / "docs" / "System_Diagram.png").exists()


def test_graph_metrics_in_range(trained):
    t = pd.read_csv(ROOT / "outputs" / "artifacts" / "graph_scorers.csv", index_col=0)
    assert ((t >= 0) & (t <= 1)).all().all()
