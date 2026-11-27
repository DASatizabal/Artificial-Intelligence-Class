"""Windowing for the member cost forecaster, plus the simple baselines every model has to beat.

Each member has 21 months (Jan 2025 to Sep 2026). A window is the last L = 6 months of a member's history,
and the target is their cost in each of the next H = 3 months.

  inputs per month  log(1 + cost), saw PCP in last 3 months, ER visits in last 6 months,
                    admissions in last 12 months, miles to PCP        (5 numbers per month)
  static per member age, chronic conditions, plan type, sex, county  (8 numbers)

Time split (same idea as MI Parts 1 to 3: training answers never reach into the test months)
  train   windows ending Jun to Sep 2025      targets Jul to Dec 2025
  test    windows ending Jan and Feb 2026     targets Feb to May 2026
  drift   windows ending May and Jun 2026     targets Jun to Sep 2026 (after Pinecrest leaves on Jun 1)
Why L = 6: monthly history only starts in Jan 2025, so a 6-month window still leaves 4 training windows per
member before the test period. A 12-month window would leave only one.
"""
import numpy as np
import pandas as pd

L, H = 6, 3
DYN = ["log_cost", "saw_pcp_last_3m", "er_visits_6m", "admits_12m", "miles_to_pcp"]
TRAIN_ENDS = ["2025-06", "2025-07", "2025-08", "2025-09"]
TEST_ENDS = ["2026-01", "2026-02"]
DRIFT_ENDS = ["2026-05", "2026-06"]


def member_arrays(df):
    """Member x month arrays (the raw table has duplicates and a few refunds: drop and clip)."""
    df = df.drop_duplicates().copy()
    df["cost_month"] = df["cost_month"].clip(lower=0)
    df["log_cost"] = np.log1p(df["cost_month"])
    months = sorted(df["month"].unique())
    members = sorted(df["member_id"].unique())
    piv = {c: df.pivot(index="member_id", columns="month", values=c).loc[members, months].to_numpy(float)
           for c in DYN + ["cost_month", "cost_next_3m"]}
    st = df.sort_values("month").groupby("member_id").agg(
        age=("age", "first"), chronic=("chronic_conditions", "first"), sex=("sex", "first"), county=("county", "first"),
        plan=("plan_type", lambda s: s.dropna().mode().iloc[0] if s.notna().any() else "Unknown")).loc[members]
    static = np.c_[(st["age"] - 58) / 17, st["chronic"] / 3,
                   *(st["plan"] == p for p in ("Medicaid", "Medicare Advantage", "Marketplace")),
                   st["sex"] == "F", st["county"] == "Broward", np.ones(len(st))].astype(np.float32)
    return members, months, piv, static, st


def windows(piv, static, months, ends, members):
    """X: (n, L, 5) history, S: (n, 8) static, Y: (n, 3) next-3-month costs in dollars, plus row labels."""
    X, S, Y, rows = [], [], [], []
    for e in ends:
        t = months.index(e)
        for i, mid in enumerate(members):
            X.append(np.stack([piv[c][i, t - L + 1:t + 1] for c in DYN], axis=1))
            S.append(static[i]); Y.append(piv["cost_month"][i, t + 1:t + 1 + H])
            rows.append((mid, e, piv["cost_next_3m"][i, t], piv["cost_month"][i, t - L + 1:t + 1].copy()))
    return np.array(X, np.float32), np.array(S, np.float32), np.array(Y, np.float32), rows


class Scaler:
    def fit(self, X):
        self.mu = X.reshape(-1, X.shape[-1]).mean(0); self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        return self

    def __call__(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def baselines(rows, piv, months):
    """Naive forecasts in dollars: (n, 3) each."""
    out = {"Naive (last month repeats)": [], "Seasonal naive (same months last year)": [], "Mean of last 6 months": []}
    for mid_i, (mid, e, _, hist) in enumerate(rows):
        t = months.index(e)
        i = mid_i % piv["cost_month"].shape[0]
        out["Naive (last month repeats)"].append(np.repeat(hist[-1], H))
        out["Seasonal naive (same months last year)"].append(piv["cost_month"][i, t + 1 - 12:t + 1 - 12 + H])
        out["Mean of last 6 months"].append(np.repeat(hist.mean(), H))
    return {k: np.array(v) for k, v in out.items()}


def naive_scale(piv, months, upto="2025-12"):
    """MASE scale: mean absolute change from one month to the next, over training-period months."""
    t = months.index(upto) + 1
    c = piv["cost_month"][:, :t]
    return float(np.abs(np.diff(c, axis=1)).mean())


def scores(y, p, scale):
    """Per-member MAE and MASE in dollars, and MAPE on the population's monthly totals (individual months are
    often $0, so a per-member percentage error is undefined)."""
    mae = float(np.abs(y - p).mean())
    tot_y, tot_p = y.sum(0), p.sum(0)
    return {"MAE": round(mae, 2), "MASE": round(mae / scale, 4),
            "MAPE_total": round(float(np.mean(np.abs(tot_y - tot_p) / tot_y)) * 100, 2),
            "total_bias_pct": round(float((tot_p.sum() - tot_y.sum()) / tot_y.sum()) * 100, 2)}
