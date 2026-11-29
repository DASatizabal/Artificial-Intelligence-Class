"""Sync check: every Part keeps its own copy of the shared data and shared code so it can run alone
in Colab. This script makes sure no copy has drifted. It stops with an error if any copy differs.

Run:  python src/sync_check.py
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parts import REPO, AI1, AI2, AI3, MI1, MI2, MI3

AI4, AI5 = REPO / "AI_Part4_Probabilistic_RL_Adversarial", REPO / "AI_Part5_Agent_Swarm"
MI4, MI5 = REPO / "MI_Part4_Sequential", REPO / "MI_Part5_Final_System"
KB = ["county_grid.csv", "zip_cells.csv", "providers.csv", "access_standards.csv", "provider_slots.csv", "canal_cells.csv"]

# each group: every (Part folder, relative path) pair must hold an identical file
GROUPS = {f"kb/{f}": [(p, f"data/kb/{f}") for p in ([AI1, AI3, MI1, MI2, MI3, AI4, AI5] if f != "provider_slots.csv" else [AI1, MI1, MI2, MI3, AI4, AI5])]
          + [(MI5, f"data/base/kb/{f}")] for f in KB}
GROUPS.update({
    "member_months.csv": [(p, "data/member_months.csv") for p in (MI1, MI2, MI3, AI4, MI4, AI5)] + [(MI5, "data/base/member_months.csv")],
    "members_part1.csv": [(p, "data/members_part1.csv") for p in (MI1, MI2, MI3)],
    "members.csv": [(p, "data/members.csv") for p in (AI1, AI4, AI5)] + [(MI5, "data/base/members.csv")],
    "predicted_high_cost_flags.csv": [(p, "data/predicted_high_cost_flags.csv") for p in (AI1, AI4, AI5)],
    "nlp/requests.csv": [(p, "data/nlp/requests.csv") for p in (AI3, MI4, AI5)] + [(MI5, "data/base/nlp/requests.csv")],
    "nlp/challenge_requests.csv": [(p, "data/nlp/challenge_requests.csv") for p in (AI3, MI4)] + [(MI5, "data/base/nlp/challenge_requests.csv")],
    "labels.csv": [(p, "data/labels.csv") for p in (AI2, MI3, AI5)],
    "kb.py": [(p, "src/kb.py") for p in (AI1, AI3, MI1, MI2, MI3, AI4, AI5, MI5)],
    "gen_claims.py": [(p, "src/gen_claims.py") for p in (MI1, MI2, MI3)],
    "gen_docs.py": [(p, "src/gen_docs.py") for p in (AI2, MI3)],
    "dataset.py": [(p, "src/dataset.py") for p in (AI2, MI3, AI5)],
    "simple_linear.py": [(p, "src/simple_linear.py") for p in (AI2, AI5)],
    "intent_baseline.py": [(p, "src/intent_baseline.py") for p in (AI3, MI4, AI5)] + [(MI5, "src/sequential/intent_baseline.py")],
    "slots.py": [(p, "src/slots.py") for p in (AI3, AI5)],
    "rules.py": [(p, "src/rules.py") for p in (AI3, AI5)],
    "bayes_net.py": [(p, "src/bayes_net.py") for p in (AI4, AI5)],
    "stress_game.py": [(p, "src/stress_game.py") for p in (AI4, AI5)],
    "q_routing.py": [(AI4, "src/q_routing.py"), (MI5, "src/rl/q_routing.py")],
    "sequences.py": [(MI4, "src/sequences.py"), (MI5, "src/sequential/sequences.py")],
    "models.py": [(MI4, "src/models.py"), (MI5, "src/sequential/models.py")],
    "text_transformer.py": [(MI4, "src/text_transformer.py"), (MI5, "src/sequential/text_transformer.py")],
})
# a hand-off file and the place it was copied to
HANDOFFS = [(MI2 / "outputs/predicted_high_cost_flags.csv", AI1 / "data/predicted_high_cost_flags.csv"),
            (AI1 / "data/members.csv", MI1 / "data/members_part1.csv")]


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def image_fingerprint(part):
    """One hash over every document image, in file-name order."""
    h = hashlib.md5()
    for f in sorted((part / "data/images").glob("*.png")):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


def check(verbose=True):
    rows, bad = [], []
    for name, pairs in GROUPS.items():
        hashes = {f"{p.name}/{rel}": md5(p / rel) for p, rel in pairs}
        ok = len(set(hashes.values())) == 1
        rows.append({"file": name, "copies": len(pairs), "identical": ok})
        if not ok:
            bad.append((name, hashes))
    imgs = {p.name: image_fingerprint(p) for p in (AI2, MI3, AI5)}
    rows.append({"file": "data/images/*.png", "copies": 3, "identical": len(set(imgs.values())) == 1})
    if len(set(imgs.values())) != 1:
        bad.append(("data/images", imgs))
    for src, dst in HANDOFFS:
        ok = md5(src) == md5(dst)
        rows.append({"file": f"{src.relative_to(REPO)} -> {dst.relative_to(REPO)}", "copies": 2, "identical": ok})
        if not ok:
            bad.append((str(dst.relative_to(REPO)), {"source": md5(src), "copy": md5(dst)}))
    if verbose:
        for r in rows:
            print(f"{'OK   ' if r['identical'] else 'DRIFT'} {r['copies']} copies  {r['file']}")
    if bad:
        raise SystemExit(f"Sync check failed: {len(bad)} shared file(s) differ between Parts: {[b[0] for b in bad]}")
    return rows


if __name__ == "__main__":
    rows = check()
    print(f"All {len(rows)} shared files match.")
