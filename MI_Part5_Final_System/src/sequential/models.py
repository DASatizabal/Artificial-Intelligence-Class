"""Sequence models (PyTorch, CPU): an LSTM and a small Transformer encoder, used for both the cost
forecaster and the request-intent classifier.

LSTM:        reads the months in order, keeping a running memory (hidden state 64).
Transformer: every month looks at every other month at once (self-attention, 4 heads, 2 layers, d = 32),
             with a learned position vector added so it knows which month is which.
Both end in dropout (kept on at prediction time for MC Dropout) and a small output layer.
"""
import random
import time

import numpy as np
import torch
import torch.nn as nn

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


class EncoderLayer(nn.Module):
    """One Transformer encoder block that also hands back its attention weights."""
    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.n1, self.n2, self.drop = nn.LayerNorm(d), nn.LayerNorm(d), nn.Dropout(dropout)

    def forward(self, x, pad_mask=None):
        a, w = self.att(x, x, x, key_padding_mask=pad_mask, need_weights=True, average_attn_weights=True)
        x = self.n1(x + self.drop(a))
        return self.n2(x + self.drop(self.ff(x))), w


class LSTMForecaster(nn.Module):
    def __init__(self, d_in, d_static, out=3, hidden=64, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(d_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden + d_static, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, out))

    def forward(self, x, s):
        h, _ = self.lstm(x)
        return self.head(torch.cat([h[:, -1], s], 1))


class TransformerForecaster(nn.Module):
    def __init__(self, d_in, d_static, seq_len, out=3, d=32, heads=4, layers=2, ff=64, dropout=0.2):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d))
        self.blocks = nn.ModuleList([EncoderLayer(d, heads, ff, 0.1) for _ in range(layers)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d + d_static, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, out))
        self.last_attention = None

    def forward(self, x, s):
        z = self.inp(x) + self.pos[:, :x.shape[1]]
        for b in self.blocks:
            z, w = b(z)
        self.last_attention = w.detach()
        return self.head(torch.cat([z.mean(1), s], 1))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def train_regressor(model, Xtr, Str, Ytr, Xva, Sva, Yva, epochs=60, lr=1e-3, batch=128, patience=8, seed=SEED, loss="mse"):
    """loss="mse":     targets are log(1 + cost); the model learns the TYPICAL member (good per-member error).
    loss="poisson": targets are cost in $1,000s; the output is log(expected cost), so the model learns the
                   AVERAGE (good totals). Early stopping on validation loss. Returns model, log, seconds."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    T = lambda a: torch.tensor(a)
    Xtr, Str, Ytr, Xva, Sva, Yva = map(T, (Xtr, Str, Ytr, Xva, Sva, Yva))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    crit = (lambda p, y: ((p - y) ** 2).mean()) if loss == "mse" else nn.PoissonNLLLoss(log_input=True)
    best, state, wait, log = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train(); order = torch.randperm(len(Xtr), generator=g); tot = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            opt.zero_grad(); l = crit(model(Xtr[idx], Str[idx]), Ytr[idx]); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += l.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va = crit(model(Xva, Sva), Yva).item()
        log.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_loss": va})
        if va < best - 1e-5:
            best, state, wait = va, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model, log, round(time.perf_counter() - t0, 2)


def predict(model, X, S):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X), torch.tensor(S)).numpy()


def mc_dropout(model, X, S, passes=30, seed=SEED):
    """Dropout stays on; the spread over 30 passes gives a prediction interval from model uncertainty."""
    torch.manual_seed(seed)
    model.train()
    with torch.no_grad():
        P = np.stack([model(torch.tensor(X), torch.tensor(S)).numpy() for _ in range(passes)])
    model.eval()
    return P


def latency_ms(fn, runs=100):
    fn()                                   # warm-up
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    return round(float(np.mean(t)), 3), round(float(np.std(t)), 3)
