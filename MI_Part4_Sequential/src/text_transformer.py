"""A small Transformer that reads a member's request and predicts the intent, raced against AI Part 3's
bag-of-words model on the same split (70/30, seed 42) and the same hand-written challenge set.

Tokens: lowercase words and numbers. The vocabulary comes from training sentences only; unseen words become
<unk>. Sentences are padded to 32 tokens (the longest request has 24) and padding is masked out of attention.
Model: word embedding (d = 64) + learned position embedding -> 2 encoder blocks (4 heads) -> average over
real tokens -> intent. Unlike bag-of-words, word order and context can matter ("not in network").
"""
import re
import time

import numpy as np
import torch
import torch.nn as nn

from models import EncoderLayer

MAX_LEN = 32
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN.findall(text.lower())


class Vocab:
    def fit(self, texts):
        words = sorted({w for t in texts for w in tokenize(t)})
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), MAX_LEN), np.int64)
        for i, t in enumerate(texts):
            ids = [self.stoi.get(w, 1) for w in tokenize(t)][:MAX_LEN]
            out[i, :len(ids)] = ids
        return out


class TextTransformer(nn.Module):
    def __init__(self, vocab_size, n_classes, d=64, heads=4, layers=2, ff=128, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, MAX_LEN, d))
        self.blocks = nn.ModuleList([EncoderLayer(d, heads, ff, dropout) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, n_classes)
        self.last_attention = None

    def forward(self, ids):
        pad = ids == 0
        z = self.emb(ids) + self.pos[:, :ids.shape[1]]
        for b in self.blocks:
            z, w = b(z, pad)
        self.last_attention = w.detach()
        keep = (~pad).unsqueeze(-1).float()
        return self.out(self.drop((z * keep).sum(1) / keep.sum(1).clamp(min=1)))


def train_classifier(model, Xtr, ytr, Xva, yva, epochs=80, lr=1e-3, batch=32, patience=12, seed=42):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Xtr, ytr, Xva, yva = map(torch.tensor, (Xtr, ytr, Xva, yva))
    loss_fn, opt = nn.CrossEntropyLoss(), torch.optim.Adam(model.parameters(), lr=lr)
    best, state, wait, log = np.inf, None, 0, []
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train(); order = torch.randperm(len(Xtr), generator=g); tot = 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            opt.zero_grad(); loss = loss_fn(model(Xtr[idx]), ytr[idx]); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            out = model(Xva); va = loss_fn(out, yva).item(); acc = (out.argmax(1) == yva).float().mean().item()
        log.append({"epoch": ep, "train_loss": tot / len(Xtr), "val_loss": va, "val_acc": acc})
        if va < best - 1e-4:
            best, state, wait = va, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state)
    return model, log, round(time.perf_counter() - t0, 2)


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(X)), 1).numpy()
