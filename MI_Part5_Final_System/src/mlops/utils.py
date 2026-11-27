"""MLOps helpers: seeds, hashing, config loading, timing and the append-only run log.

Every experiment row written to outputs/run_log.csv carries what's needed to reproduce it:
the git commit, a SHA-256 of the input data, a SHA-256 of the YAML config, the seed and the key settings.
"""
import csv
import hashlib
import json
import random
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = json.loads((Path(__file__).parent / "runlog_schema.json").read_text())
FIELDS = [c["name"] for c in SCHEMA["columns"]]
COMPONENTS = set(SCHEMA["components"])


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


def sha256(*paths):
    """One hash over one or more files (or every file in a folder), in sorted order."""
    h = hashlib.sha256()
    files = []
    for p in paths:
        p = Path(p)
        files += sorted(q for q in p.rglob("*") if q.is_file()) if p.is_dir() else [p]
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def load_config(name, default="default.yaml"):
    """Global config merged with one component's config. Returns (config, sha256 of both YAML files)."""
    d, c = ROOT / "configs" / default, ROOT / "configs" / f"{name}.yaml"
    cfg = yaml.safe_load(d.read_text())
    if c.exists():
        cfg[name] = yaml.safe_load(c.read_text())
    return cfg, sha256(d, *([c] if c.exists() else []))


def new_run_id():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter(); return self

    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t0) * 1000


def latency(fn, runs=100):
    """Mean and std of fn() in milliseconds over `runs` calls (after one warm-up)."""
    fn()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t)), float(np.std(t))


class RunLogger:
    """Append-only CSV logger that follows runlog_schema.json exactly."""
    def __init__(self, path, run_id, seed):
        self.path, self.run_id, self.seed, self.commit = Path(path), run_id, seed, git_commit()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, component, metric_name, metric_value, data_hash, config_hash, latency_ms=None, params=None, notes=""):
        assert component in COMPONENTS, f"unknown component {component}"
        params_json = json.dumps(params or {}, separators=(",", ":"), sort_keys=True)
        if len(params_json) >= 256:
            params_json = params_json[:252] + "...}"
        row = {"run_id": self.run_id, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "git_commit": self.commit, "data_hash": data_hash, "config_hash": config_hash, "seed": self.seed,
               "component": component, "metric_name": metric_name,
               "metric_value": round(float(metric_value), 6), "latency_ms": "" if latency_ms is None else round(float(latency_ms), 3),
               "params_json": params_json, "notes": notes}
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row
