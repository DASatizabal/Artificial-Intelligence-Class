"""Link prediction on the member-doctor visit graph: "members who share your doctors also saw Dr. X".

Test: hide 20% of each member's visits (at least 1, for members with 3+ visits), keep the rest as the graph,
and ask each scorer to rank every doctor the member hasn't visited. A hit is a hidden visit in the top K.

Scorers (higher = recommend first). N(c) = a member's doctors, N(p) = a doctor's members.
  popularity              how many members the doctor already sees
  nearest_doctor          driving miles (closest first), the "no graph" baseline
  common_neighbors        sum over members c' who saw p of |N(c) & N(c')|   (shared doctors)
  jaccard                 same, but each overlap divided by |N(c) | N(c')|    (fair to busy members)
  adamic_adar             same, but each shared doctor counts 1 / log(its member count) (rare shared doctors count more)
  adamic_adar_plus_distance  adamic_adar x exp(-miles / 5)                  (graph plus geography)
Metrics: Hit@K, MAP@K and coverage (share of doctors that appear in anyone's top K).
"""
import numpy as np
import pandas as pd


def split(edges, cfg, seed):
    rng = np.random.default_rng(seed)
    test = []
    for mid, g in edges.groupby("member_id"):
        if len(g) >= cfg["min_degree_to_mask"]:
            k = max(1, int(round(cfg["mask_share"] * len(g))))
            test += list(rng.choice(g.index.to_numpy(), k, replace=False))
    return edges.drop(index=test), edges.loc[test]


def score_all(train, members, providers, miles):
    mi = {m: i for i, m in enumerate(members)}; pi = {p: j for j, p in enumerate(providers)}
    B = np.zeros((len(members), len(providers)))
    B[train.member_id.map(mi), train.provider_id.map(pi)] = 1
    deg_c, deg_p = B.sum(1), B.sum(0)
    O = B @ B.T; np.fill_diagonal(O, 0)
    U = deg_c[:, None] + deg_c[None, :] - O
    J = np.divide(O, U, out=np.zeros_like(O), where=U > 0)
    w = np.where(deg_p > 1, 1 / np.log(np.maximum(deg_p, 2)), 0.0)
    A = (B * w) @ B.T; np.fill_diagonal(A, 0)
    Mi = miles.loc[members, providers].to_numpy(float)
    S = {"popularity": np.tile(deg_p, (len(members), 1)), "nearest_doctor": -Mi,
         "common_neighbors": O @ B, "jaccard": J @ B, "adamic_adar": A @ B}
    S["adamic_adar_plus_distance"] = (S["adamic_adar"] + 1e-3) * np.exp(-Mi / 5.0)
    return S, B, mi, pi


def evaluate(S, B, test, mi, pi, providers, ks):
    out = {}
    truth = test.groupby("member_id")["provider_id"].apply(set)
    for name, M in S.items():
        M = np.where(B > 0, -np.inf, M + np.arange(M.shape[1]) * -1e-9)      # never re-recommend a known doctor; stable ties
        res = {}
        for k in ks:
            hits, aps, shown = [], [], set()
            for mid, rel in truth.items():
                top = np.argsort(-M[mi[mid]])[:k]
                rec = [providers[j] for j in top]; shown.update(rec)
                hit_flags = [r in rel for r in rec]
                hits.append(any(hit_flags))
                prec = [np.mean(hit_flags[:i + 1]) for i, h in enumerate(hit_flags) if h]
                aps.append(np.sum(prec) / min(len(rel), k))
            res[f"hit_at_{k}"] = float(np.mean(hits)); res[f"map_at_{k}"] = float(np.mean(aps))
            res[f"coverage_at_{k}"] = len(shown) / len(providers)
        out[name] = res
    return pd.DataFrame(out).T


class Recommender:
    """API adapter: top-K doctors for one member from the full graph (all known visits)."""
    def __init__(self, edges, miles, providers_df):
        self.members = sorted(edges.member_id.unique()); self.providers = sorted(providers_df.provider_id)
        self.S, self.B, self.mi, self.pi = score_all(edges, self.members, self.providers, miles)
        self.info = providers_df.set_index("provider_id")

    def recommend(self, member_id, k=5, scorer="adamic_adar_plus_distance", specialty=None):
        if member_id not in self.mi:
            raise KeyError(member_id)
        M = np.where(self.B[self.mi[member_id]] > 0, -np.inf, self.S[scorer][self.mi[member_id]])
        order = [self.providers[j] for j in np.argsort(-M) if np.isfinite(M[j])]
        if specialty:
            order = [p for p in order if self.info.at[p, "specialty"] == specialty]
        return [{"provider_id": p, "name": self.info.at[p, "name"], "specialty": self.info.at[p, "specialty"],
                 "score": round(float(self.S[scorer][self.mi[member_id], self.pi[p]]), 4)} for p in order[:k]]


def run(cfg, base, seed):
    g = cfg["graph"]
    edges = pd.read_csv(base / "visit_edges.csv")
    miles = pd.read_csv(base / "member_provider_miles.csv", index_col=0)
    prov = pd.read_csv(base / "kb" / "providers.csv")
    prov = prov[prov.in_network == 1]
    providers = sorted(prov.provider_id)
    members = sorted(edges.member_id.unique())
    train, test = split(edges, g, seed)
    S, B, mi, pi = score_all(train, members, providers, miles)
    table = evaluate({k: S[k] for k in g["scorers"]}, B, test, mi, pi, providers, g["k_values"])
    return {"table": table, "train_edges": len(train), "test_edges": len(test), "test_members": test.member_id.nunique(),
            "recommender": Recommender(edges, miles, prov)}
