"""Tabular data contract shared by the classic, neural and generative stages.

Same rows, time split, high-cost line and preprocessing as MI Parts 1 to 3, so every number is comparable
with the earlier Parts: 13,500 training rows (Jan to Sep 2025), 3,000 test rows (Jan and Feb 2026), and
20% of the training MEMBERS held out as a validation set (early stopping and calibration only).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["age", "chronic_conditions", "miles_to_pcp", "saw_pcp_last_3m", "er_visits_6m", "admits_12m",
       "cost_month", "cost_prior_3m", "cost_prior_12m"]
CAT = ["sex", "county", "plan_type"]
TARGET = "cost_next_3m"


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])


def load(cfg, root):
    path = Path(root) / cfg["paths"]["data_base"] / "member_months.csv"
    df = pd.read_csv(path, dtype={"zip": str}).drop_duplicates().reset_index(drop=True)
    tr0, tr1 = cfg["split"]["train"]; te0, te1 = cfg["split"]["test"]
    train = df[(df.month >= tr0) & (df.month <= tr1)].reset_index(drop=True)
    test = df[(df.month >= te0) & (df.month <= te1)].reset_index(drop=True)
    cutoff = float(train[TARGET].quantile(cfg["high_cost_quantile"]))
    rng = np.random.default_rng(cfg["seed"])
    members = np.array(sorted(train["member_id"].unique()))
    val_members = set(rng.choice(members, int(0.2 * len(members)), replace=False))
    is_val = train["member_id"].isin(val_members).to_numpy()
    y = lambda d: (d[TARGET] >= cutoff).astype(int).to_numpy()
    return {"df": df, "train": train, "test": test, "fit": train[~is_val].reset_index(drop=True),
            "val": train[is_val].reset_index(drop=True), "cutoff": cutoff,
            "y_train": y(train), "y_test": y(test), "y_fit": y(train[~is_val]), "y_val": y(train[is_val]),
            "path": path}
