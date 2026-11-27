"""The base data has the columns, types and ranges every component assumes."""
import pandas as pd

from conftest import ROOT

BASE = ROOT / "data" / "base"


def test_member_months_contract():
    df = pd.read_csv(BASE / "member_months.csv", dtype={"zip": str})
    need = {"member_id", "month", "age", "sex", "zip", "county", "plan_type", "chronic_conditions", "miles_to_pcp",
            "saw_pcp_last_3m", "er_visits_6m", "admits_12m", "cost_month", "cost_prior_3m", "cost_prior_12m", "cost_next_3m"}
    assert need <= set(df.columns)
    assert df.member_id.str.fullmatch(r"M\d{4}").all()
    assert df.age.between(18, 110).all() and (df.miles_to_pcp >= 0).all()
    assert set(df.saw_pcp_last_3m.unique()) <= {0, 1}
    assert df.drop_duplicates().groupby("member_id").size().eq(21).all()       # 21 months per member


def test_visit_graph_contract():
    e = pd.read_csv(BASE / "visit_edges.csv")
    prov = pd.read_csv(BASE / "kb" / "providers.csv")
    mem = pd.read_csv(BASE / "members.csv")
    assert set(e.provider_id) <= set(prov[prov.in_network == 1].provider_id)   # only in-network doctors
    assert set(e.member_id) == set(mem.member_id)
    assert not e.duplicated(["member_id", "provider_id"]).any()
    assert (e.groupby("member_id").size() >= 3).all()


def test_synthetic_rows_are_flagged(trained):
    s = pd.read_csv(ROOT / "data" / "derived" / "synthetic_high_cost.csv")
    assert (s.is_synthetic == 1).all() and (s.high_cost == 1).all()
