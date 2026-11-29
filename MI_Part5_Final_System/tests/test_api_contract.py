"""Every endpoint answers with the agreed JSON shape and rejects bad input."""
import pytest
from fastapi.testclient import TestClient

MEMBER = {"age": 71, "sex": "F", "county": "Miami-Dade", "plan_type": "Medicare Advantage", "chronic_conditions": 4,
          "miles_to_pcp": 7, "saw_pcp_last_3m": 0, "er_visits_6m": 2, "admits_12m": 1, "cost_month": 2100,
          "cost_prior_3m": 6400, "cost_prior_12m": 21000}


@pytest.fixture(scope="module")
def client(trained):
    from api.service import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_tabular(client):
    j = client.post("/predict/tabular", json=MEMBER).json()
    assert 0 <= j["p_high_cost_neural_calibrated"] <= 1 and 0 <= j["rank_vote"] <= 1
    assert j["outreach_flag"] == (j["p_high_cost_neural_calibrated"] >= j["threshold"])


def test_predict_rejects_bad_input(client):
    assert client.post("/predict/tabular", json={**MEMBER, "age": 5}).status_code == 422
    assert client.post("/predict/tabular", json={**MEMBER, "county": "Orange"}).status_code == 422


def test_recommend(client):
    j = client.post("/recommend/M0001?k=4").json()
    assert len(j) == 4 and all(d["provider_id"].startswith("P") for d in j)
    assert client.post("/recommend/M9999").status_code == 404


def test_recommend_excludes_known_doctors(client):
    import pandas as pd
    from conftest import ROOT
    known = set(pd.read_csv(ROOT / "data" / "base" / "visit_edges.csv").query("member_id == 'M0002'").provider_id)
    assert not known & {d["provider_id"] for d in client.post("/recommend/M0002?k=10").json()}


def test_forecast(client):
    j = client.post("/forecast/ts", json={"member_id": "M0001", "as_of": "2026-02"}).json()
    assert j["months"] == ["2026-03", "2026-04", "2026-05"]
    assert all(lo <= f <= hi for lo, f, hi in zip(j["lower_80"], j["forecast"], j["upper_80"]))
    assert client.post("/forecast/ts", json={"member_id": "M0001", "as_of": "2025-02"}).status_code == 422


def test_policy_and_intent(client):
    import pandas as pd
    from conftest import ROOT
    g = client.get("/policy/gridworld").json()
    grid = pd.read_csv(ROOT / "data" / "base" / "kb" / "county_grid.csv", header=None)
    assert len(g["rows"]) == grid.shape[0] and all(len(r) == grid.shape[1] for r in g["rows"])
    assert sum(r.count("G") for r in g["rows"]) == 1
    j = client.post("/intent", json={"text": "is Dr. Garcia in my network"}).json()
    assert j["intent"] in {"find_provider", "check_network", "change_pcp", "report_access_issue"}
