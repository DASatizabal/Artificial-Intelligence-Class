import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

import pandas as pd  # noqa: E402

from blackboard import Blackboard  # noqa: E402
from agents.safety_supervisor import SafetySupervisor  # noqa: E402

# doctors for the tests, picked from our network so they always fit their role
_P = pd.read_csv(ROOT / "data" / "kb" / "providers.csv")
_IN = _P[(_P["in_network"] == 1)].sort_values("provider_id")["provider_id"].tolist()
DOC_A, DOC_B = _IN[0], _IN[1]                                                   # two in-network doctors
EXCLUDED_DOC = json.loads((ROOT / "scenario_part5.json").read_text())["excluded_providers"][0]   # OIG LEIE
OUT_DOC = _P[(_P["in_network"] == 0) & (_P["leie_excluded"] == 0)].sort_values("provider_id")["provider_id"].iloc[0]


@pytest.fixture(scope="session")
def world():
    from swarm import World
    return World(ROOT)


@pytest.fixture
def board(tmp_path, world):
    """A fresh blackboard with seats, a signed RequestAgent job J1 for member M0001, and a supervisor."""
    bb = Blackboard(tmp_path / "log.jsonl", "test")
    bb.state["seats_left"] = {DOC_A: 2, DOC_B: 1}
    bb.state["hc_left"] = {DOC_A: 1, DOC_B: 0}
    key = bb.register("RequestAgent")
    msg = bb.post("RequestAgent", "job", {"job_id": "J1", "member_id": "M0001", "validated": True}, key=key)
    bb.state["jobs"]["J1"] = {**msg["body"], "_signed_by": "RequestAgent"}
    sup = SafetySupervisor(bb, world.prov, world.scen["excluded_providers"])
    return bb, sup, msg


def booking(**kw):
    b = {"job_id": "J1", "member_id": "M0001", "provider_id": DOC_A, "day": 1, "hour": 10, "miles": 3,
         "high_cost": 0, "beyond_standard": False}
    b.update(kw)
    return {"type": "book", "booking": b, "origin": "system"}


@pytest.fixture
def ok_booking():
    return booking
