"""API facade (FastAPI) that routes requests to the trained components. Run the DAG first so outputs/models exists.

  GET  /health                      which components are loaded
  POST /predict/tabular             one member-month -> classic + neural (calibrated, MC Dropout) + rank vote
  POST /recommend/{member_id}       top-K doctors from the visit graph (optional specialty)
  POST /forecast/ts                 next 3 months of cost for a member as of a month, with an 80% interval
  GET  /policy/gridworld            the learned Q-learning policy grid (JSON)
  POST /intent                      request text -> intent from the text Transformer

Serve:  uvicorn src.api.service:app --port 8000      (from the MI_Part5_Final_System folder)
Demo:   python src/api/service.py --demo              (calls every endpoint in-process and prints the JSON)
"""
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import List, Literal, Optional

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "src" / "sequential"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

MODELS = ROOT / "outputs" / "models"
BASE = ROOT / "data" / "base"
P_STAR = 50 / (50 + 500)     # cost-optimal outreach threshold from AI Part 4 (needs calibrated probabilities)


class MemberMonth(BaseModel):
    age: int = Field(ge=18, le=110)
    sex: Literal["F", "M"]
    county: Literal["Miami-Dade", "Broward"]
    plan_type: Optional[Literal["Medicaid", "Medicare Advantage", "Marketplace"]] = None
    chronic_conditions: int = Field(ge=0, le=20)
    miles_to_pcp: float = Field(ge=0, le=100)
    saw_pcp_last_3m: int = Field(ge=0, le=1)
    er_visits_6m: int = Field(ge=0, le=50)
    admits_12m: int = Field(ge=0, le=50)
    cost_month: float
    cost_prior_3m: float
    cost_prior_12m: float


class TabularOut(BaseModel):
    p_high_cost_neural_calibrated: float
    p_high_cost_neural_mc_sd: float
    classic_score_uncalibrated: float
    rank_vote: float = Field(description="average percentile of the two models among the test population (a ranking, not a probability)")
    outreach_flag: bool
    threshold: float


class Doctor(BaseModel):
    provider_id: str
    name: str
    specialty: str
    score: float


class ForecastIn(BaseModel):
    member_id: str = Field(pattern=r"^M\d{4}$")
    as_of: str = Field(pattern=r"^20\d\d-\d\d$", description="last month of history, for example 2026-02")


class ForecastOut(BaseModel):
    member_id: str
    as_of: str
    months: List[str]
    forecast: List[float]
    lower_80: List[float]
    upper_80: List[float]


class IntentIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class IntentOut(BaseModel):
    intent: str
    confidence: float


@lru_cache(maxsize=None)
def registry():
    """Load every component once."""
    from classic.train_tabular import ClassicModel
    from neural.train_mlp import NeuralModel
    from graph.gnn_link_pred import Recommender
    import sequences as sq
    from models import LSTMForecaster
    import text_transformer as tt
    r = {"classic": ClassicModel.load(MODELS / "classic_classifier.joblib"), "neural": NeuralModel.load(MODELS)}
    edges = pd.read_csv(BASE / "visit_edges.csv"); miles = pd.read_csv(BASE / "member_provider_miles.csv", index_col=0)
    prov = pd.read_csv(BASE / "kb" / "providers.csv"); r["graph"] = Recommender(edges, miles, prov[prov.in_network == 1])
    meta = joblib.load(MODELS / "sequential_meta.joblib")
    m = LSTMForecaster(len(sq.DYN), meta["d_static"]); m.load_state_dict(torch.load(MODELS / "sequential_lstm.pt")); m.eval()
    members, months, piv, static, _ = sq.member_arrays(pd.read_csv(BASE / "member_months.csv", dtype={"zip": str}))
    r["seq"] = {"model": m, "scaler": meta["scaler"], "members": members, "months": months, "piv": piv, "static": static,
                "halfwidth": np.asarray(meta["conformal_halfwidth"])}
    tm = joblib.load(MODELS / "text_meta.joblib")
    t = tt.TextTransformer(len(tm["vocab"].itos), len(tm["labels"])); t.load_state_dict(torch.load(MODELS / "text_transformer.pt")); t.eval()
    r["text"] = {"model": t, **tm}
    r["policy"] = json.loads((MODELS / "policy_grid.json").read_text())
    # reference scores to turn raw scores into percentiles for the rank vote
    from tabular_data import load as load_tab
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    test = load_tab(cfg, ROOT)["test"]
    r["ref"] = {"classic": np.sort(r["classic"].predict_proba(test)), "neural": np.sort(r["neural"].predict_proba(test))}
    return r


app = FastAPI(title="Provider Network Access and Cost Planner: integrated system", version="1.0")


@app.get("/health")
def health():
    try:
        r = registry()
        return {"status": "ok", "components": sorted(k for k in r if k != "ref")}
    except FileNotFoundError as e:
        raise HTTPException(503, f"models missing, run orchestrate.py first: {e}")


@app.post("/predict/tabular", response_model=TabularOut)
def predict_tabular(x: MemberMonth):
    r = registry()
    df = pd.DataFrame([x.model_dump()])
    pc = float(r["classic"].predict_proba(df)[0])
    pn = float(r["neural"].predict_proba(df)[0])
    mean, sd = r["neural"].mc_dropout(df, passes=20)
    pct = lambda ref, v: float(np.searchsorted(ref, v) / len(ref))
    vote = (pct(r["ref"]["classic"], pc) + pct(r["ref"]["neural"], pn)) / 2
    return TabularOut(p_high_cost_neural_calibrated=round(pn, 4), p_high_cost_neural_mc_sd=round(float(sd[0]), 4),
                      classic_score_uncalibrated=round(pc, 4), rank_vote=round(vote, 4), outreach_flag=pn >= P_STAR, threshold=round(P_STAR, 4))


@app.post("/recommend/{member_id}", response_model=List[Doctor])
def recommend(member_id: str, k: int = Query(5, ge=1, le=20), specialty: Optional[str] = None):
    try:
        return registry()["graph"].recommend(member_id, k=k, specialty=specialty)
    except KeyError:
        raise HTTPException(404, f"unknown member {member_id}")


@app.post("/forecast/ts", response_model=ForecastOut)
def forecast(x: ForecastIn):
    import sequences as sq
    from models import predict
    s = registry()["seq"]
    if x.member_id not in s["members"]:
        raise HTTPException(404, f"unknown member {x.member_id}")
    if x.as_of not in s["months"] or s["months"].index(x.as_of) < sq.L - 1:
        raise HTTPException(422, f"as_of must be a month from {s['months'][sq.L - 1]} to {s['months'][-1]}")
    i, t = s["members"].index(x.member_id), s["months"].index(x.as_of)
    X = np.stack([s["piv"][c][i, t - sq.L + 1:t + 1] for c in sq.DYN], axis=1)[None].astype(np.float32)
    f = np.exp(predict(s["model"], s["scaler"](X), s["static"][i:i + 1]))[0].astype(float) * 1000
    y, mo = int(x.as_of[:4]), int(x.as_of[5:])
    months = [f"{y + (mo + k - 1) // 12}-{(mo + k - 1) % 12 + 1:02d}" for k in (1, 2, 3)]
    h = s["halfwidth"]
    return ForecastOut(member_id=x.member_id, as_of=x.as_of, months=months, forecast=[round(float(v), 2) for v in f],
                       lower_80=[round(float(v), 2) for v in np.clip(f - h, 0, None)], upper_80=[round(float(v), 2) for v in f + h])


@app.get("/policy/gridworld")
def policy():
    return registry()["policy"]


@app.post("/intent", response_model=IntentOut)
def intent(x: IntentIn):
    import text_transformer as tt
    t = registry()["text"]
    p = tt.predict_proba(t["model"], t["vocab"].encode([x.text]))[0]
    return IntentOut(intent=t["labels"][int(p.argmax())], confidence=round(float(p.max()), 4))


def demo():
    from fastapi.testclient import TestClient
    c = TestClient(app)
    member = {"age": 71, "sex": "F", "county": "Miami-Dade", "plan_type": "Medicare Advantage", "chronic_conditions": 4,
              "miles_to_pcp": 7, "saw_pcp_last_3m": 0, "er_visits_6m": 2, "admits_12m": 1, "cost_month": 2100,
              "cost_prior_3m": 6400, "cost_prior_12m": 21000}
    calls = [("GET", "/health", None), ("POST", "/predict/tabular", member), ("POST", "/recommend/M0001?k=3", None),
             ("POST", "/forecast/ts", {"member_id": "M0001", "as_of": "2026-02"}),
             ("POST", "/intent", {"text": "I need a cardiologist near 33155 who speaks Spanish"})]
    for method, url, body in calls:
        resp = c.request(method, url, json=body)
        print(f"{method} {url} -> {resp.status_code}\n{json.dumps(resp.json(), indent=1)}\n")
    g = c.get("/policy/gridworld").json()
    print("GET /policy/gridworld -> 200 (first 5 rows)\n" + "\n".join(g["rows"][:5]))


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo()
    else:
        print(__doc__)
