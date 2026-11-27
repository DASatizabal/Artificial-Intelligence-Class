"""Generative augmentation: a small variational autoencoder (VAE) that writes synthetic HIGH-COST members.

Why: high-cost members are only 10% of training rows. Instead of only weighting them more (class weights),
we can also add realistic new examples of them.

How: the VAE learns to squeeze each real high-cost row (17 preprocessed features) into 4 numbers (the
latent space) and rebuild it. New rows come from drawing 4 random numbers and running the decoder.
Guardrails (from the brief):
  KL filter   drop draws in the outer 1% of the latent prior (they decode into unrealistic rows)
  Range clip  numeric features are clipped to the range seen in real high-cost rows
  Categories  one-hot groups are snapped to a single category
  Cap         never more synthetic rows than real minority rows (1.0 x)
  Flag        every synthetic row is saved with is_synthetic = 1 and never mixed into test data
Privacy check: distance from each synthetic row to its closest real training row, compared with how close
real held-out rows sit to training rows. Synthetic rows much closer than that would mean memorized copies.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import chi2


class VAE(nn.Module):
    def __init__(self, d, latent=4, hidden=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, d))
        self.latent = latent

    def forward(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.dec(z), mu, logvar


def train_vae(X, cfg, seed):
    torch.manual_seed(seed)
    m = VAE(X.shape[1], cfg["latent_dim"], cfg["hidden"])
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    Xt = torch.tensor(X, dtype=torch.float32)
    log = []
    for ep in range(cfg["epochs"]):
        m.train(); opt.zero_grad()
        rec, mu, lv = m(Xt)
        recon = ((rec - Xt) ** 2).sum(1).mean()
        kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
        loss = recon + cfg["beta"] * kl
        loss.backward(); opt.step()
        log.append({"epoch": ep + 1, "recon": recon.item(), "kl": kl.item()})
    return m, log


def sample(m, n, cfg, X_real, groups, seed):
    """n synthetic rows in the preprocessed feature space, with every guardrail applied."""
    g = torch.Generator().manual_seed(seed)
    limit = chi2.ppf(cfg["kl_filter_quantile"], m.latent)
    keep, drawn = [], 0
    while sum(len(k) for k in keep) < n:
        z = torch.randn(4 * n, m.latent, generator=g); drawn += len(z)
        z = z[(z ** 2).sum(1) <= limit]                       # KL filter on the latent draw
        keep.append(z)
    z = torch.cat(keep)[:n]
    m.eval()
    with torch.no_grad():
        Xs = m.dec(z).numpy()
    lo, hi = X_real.min(0), X_real.max(0)
    num_cols = [i for i in range(X_real.shape[1]) if not any(i in grp for grp in groups)]
    Xs[:, num_cols] = np.clip(Xs[:, num_cols], lo[num_cols], hi[num_cols])
    for grp in groups:                                         # snap each one-hot group to one category
        hot = Xs[:, grp].argmax(1)
        Xs[:, grp] = 0.0
        Xs[np.arange(len(Xs)), np.array(grp)[hot]] = 1.0
    return Xs.astype(np.float32), {"drawn": drawn, "kept_after_kl_filter": int(sum(len(k) for k in keep))}


def onehot_groups(pre):
    names = list(pre.get_feature_names_out())
    groups = {}
    for i, n in enumerate(names):
        if n.startswith("cat__"):
            groups.setdefault(n.split("__")[1].rsplit("_", 1)[0], []).append(i)
    return [v for v in groups.values()]


def privacy(Xs, X_train, X_holdout, seed, n=1000):
    """Distance to closest record (DCR) in standardized space."""
    rng = np.random.default_rng(seed)
    def dcr(A):
        A = A[rng.choice(len(A), min(n, len(A)), replace=False)]
        d = ((A[:, None, :] - X_train[None, :, :]) ** 2).sum(-1)
        return np.sqrt(d.min(1))
    syn, hold = dcr(Xs), dcr(X_holdout)
    return {"synthetic_dcr_median": round(float(np.median(syn)), 4), "real_holdout_dcr_median": round(float(np.median(hold)), 4),
            "synthetic_exact_copies": int((syn < 1e-6).sum()),
            "synthetic_closer_than_5th_pct_of_real": round(float((syn < np.quantile(hold, 0.05)).mean()), 4)}


def to_frame(Xs, pre):
    df = pd.DataFrame(Xs, columns=pre.get_feature_names_out())
    df["high_cost"] = 1; df["is_synthetic"] = 1
    return df
