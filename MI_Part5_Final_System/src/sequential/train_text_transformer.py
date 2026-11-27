"""Project 4 text Transformer inside the integrated system: request intent, same split as AI Part 3."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import text_transformer as tt
from models import set_seed
from mlops.utils import latency


def run(cfg, root, models_dir, seed):
    base = Path(root) / cfg["paths"]["data_base"] / "nlp"
    req, chal = pd.read_csv(base / "requests.csv"), pd.read_csv(base / "challenge_requests.csv")
    train, test = train_test_split(req, test_size=0.30, stratify=req["intent"], random_state=seed)
    fit, val = train_test_split(train, test_size=0.15, stratify=train["intent"], random_state=seed)
    labels = sorted(req["intent"].unique()); lid = {l: i for i, l in enumerate(labels)}
    vocab = tt.Vocab().fit(fit["utterance"]); enc = lambda d: vocab.encode(list(d["utterance"]))
    set_seed(seed)
    c = cfg["sequential"]["text"]
    m = tt.TextTransformer(len(vocab.itos), len(labels), d=c["d_model"], heads=c["heads"], layers=c["layers"])
    m, log, secs = tt.train_classifier(m, enc(fit), fit["intent"].map(lid).to_numpy(), enc(val), val["intent"].map(lid).to_numpy(),
                                       epochs=c["epochs"], patience=c["patience"], seed=seed)
    torch.save(m.state_dict(), Path(models_dir) / "text_transformer.pt")
    joblib.dump({"vocab": vocab, "labels": labels}, Path(models_dir) / "text_meta.joblib")
    res = {}
    for name, d in (("test", test), ("challenge", chal)):
        p = np.array(labels)[tt.predict_proba(m, enc(d)).argmax(1)]
        res[name] = {"accuracy": accuracy_score(d["intent"], p), "f1_macro": f1_score(d["intent"], p, average="macro")}
    X1, X32 = torch.tensor(enc(test)[:1]), torch.tensor(enc(test)[:32])
    m.eval()
    with torch.no_grad():
        lat = {"batch1": latency(lambda: m(X1)), "batch32": latency(lambda: m(X32))}
    return {"metrics": res, "epochs": len(log), "train_seconds": secs, "latency": lat}
