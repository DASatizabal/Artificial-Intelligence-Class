"""Perception Agent (from AI Part 2): reads scanned paperwork and reports what it sees with a confidence.

Input:  {"scan_id", "file", "member_id", "specialty"}   (the synthetic scans carry no readable text, so the
        scenario says which member and specialty a referral is for)
Output: {"scan_id", "label", "confidence", "routed"}; a referral read with confidence >= 0.70 becomes a
        validated, signed job for the Planner; anything less goes to a person (AI Part 2's routing line).
Model: AI Part 2's from-scratch softmax trained on clean + augmented scans (99.7% on messy scans), cached.
"""
from pathlib import Path

import numpy as np

from dataset import CLASSES, Scaler, flatten, load
from simple_linear import SoftmaxClassifier

ROUTE_LINE = 0.70


def augment(X, rng, copies=2):
    """Same augmentation as AI Part 2 (tilt, shift, blur, noise, uneven light)."""
    from PIL import Image, ImageFilter
    out = []
    for _ in range(copies):
        for a in X:
            img = Image.fromarray(a.astype(np.uint8)).rotate(rng.uniform(-10, 10), resample=Image.BILINEAR, fillcolor=255,
                                                             translate=tuple(int(v) for v in rng.integers(-4, 5, 2)))
            b = np.asarray(img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0))), dtype=float)
            grad = np.linspace(rng.uniform(-50, 0), rng.uniform(0, 50), b.shape[0])
            out.append(np.clip(b + (grad[None, :] if rng.random() < 0.5 else grad[:, None]) + rng.normal(0, 18, b.shape), 0, 255))
    return np.stack(out).astype(np.float32)


class PerceptionAgent:
    name = "PerceptionAgent"

    def __init__(self, bb, root, cache, seed=42):
        self.bb, self.root = bb, Path(root)
        self.key = bb.register(self.name)
        cache = Path(cache)
        if cache.exists():
            z = np.load(cache)
            self.clf = SoftmaxClassifier(seed=seed); self.clf.W, self.clf.b = z["W"], z["b"]
            self.sc = Scaler(); self.sc.mu, self.sc.sd = z["mu"], z["sd"]
        else:
            Xtr, ytr, _ = load("train", self.root); Xva, yva, _ = load("val", self.root)
            Xa = np.concatenate([Xtr, augment(Xtr, np.random.default_rng(seed))]); ya = np.concatenate([ytr] * 3)
            self.sc = Scaler().fit(flatten(Xa))
            self.clf = SoftmaxClassifier(seed=seed).fit(self.sc.transform(flatten(Xa)), ya, self.sc.transform(flatten(Xva)), yva)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, W=self.clf.W, b=self.clf.b, mu=self.sc.mu, sd=self.sc.sd)

    def handle(self, scan):
        from PIL import Image
        x = np.asarray(Image.open(self.root / "data" / "images" / scan["file"]), dtype=np.float32)[None]
        p = self.clf.predict_proba(self.sc.transform(flatten(x)))[0]
        label, conf = CLASSES[int(p.argmax())], float(p.max())
        routed = "planner" if (label == "referral" and conf >= ROUTE_LINE) else ("human review" if conf < ROUTE_LINE else
                                                                                 {"claim_form": "claims queue", "enrollment_form": "directory queue"}.get(label, "planner"))
        out = {"scan_id": scan["scan_id"], "file": scan["file"], "label": label, "confidence": round(conf, 4), "routed": routed}
        self.bb.post(self.name, "perception", out, key=self.key)
        if routed == "human review":
            self.bb.state["human_queue"].append({"what": "scan", **out})
        job = None
        if routed == "planner":
            job = {"job_id": scan["scan_id"], "member_id": scan["member_id"], "intent": "find_provider", "confidence": round(conf, 4),
                   "specialty": scan["specialty"], "zip": scan["zip"], "language": None, "time_hour": None, "max_miles": None,
                   "provider_id": None, "validated": True, "action": "accept", "reasons": [], "message": "referral scan",
                   "proof_trace": [{"rule": "P1", "if": ["label=referral", f"confidence {conf:.2f} >= {ROUTE_LINE}"], "then": "job"}],
                   "source": "scan"}
            self.bb.post(self.name, "job", job, key=self.key)
        return out, job
