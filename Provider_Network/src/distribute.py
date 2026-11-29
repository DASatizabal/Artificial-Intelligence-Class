"""Copy shared data from the Part that makes it to every Part that keeps a copy (so each Part still runs alone
in Colab). run_all.py calls each stage right after the step that produces it; Integrated_Pipeline's sync
check then confirms every copy matches.

  python distribute.py kb        our network + real map           -> every Part's data/kb (MI5: data/base/kb)
  python distribute.py members   AI1 members + open slots          -> AI4, AI5, MI5; members_part1 for MI1-3
  python distribute.py claims    MI1 member-month claims           -> AI4, MI4, AI5, MI5
  python distribute.py flags     MI2 predicted high-cost flags     -> AI1, AI4, AI5
  python distribute.py nlp       AI3 member requests               -> MI4, AI5, MI5
  python distribute.py docs      AI2 document labels + images      -> AI5
"""
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NET = REPO / "Provider_Network" / "outputs" / "kb"
AI1, AI2, AI3 = REPO / "AI_Part1_Search_CSP", REPO / "AI_Part2_Perception", REPO / "AI_Part3_NLP_KR"
AI4, AI5 = REPO / "AI_Part4_Probabilistic_RL_Adversarial", REPO / "AI_Part5_Agent_Swarm"
MI1, MI2, MI3 = REPO / "MI_Part1_EDA_Regression", REPO / "MI_Part2_Classification", REPO / "MI_Part3_Neural"
MI4, MI5 = REPO / "MI_Part4_Sequential", REPO / "MI_Part5_Final_System"
KB_FILES = ["county_grid.csv", "zip_cells.csv", "providers.csv", "access_standards.csv", "canal_cells.csv"]
KB_DIRS = [p / "data" / "kb" for p in (AI1, AI3, MI1, MI2, MI3, AI4, AI5)] + [MI5 / "data" / "base" / "kb"]


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    return 1


def stage(name):
    n = 0
    if name == "kb":
        for d in KB_DIRS:
            for f in KB_FILES:
                n += copy(NET / f, d / f)
    elif name == "members":
        for p in (AI4, AI5):
            n += copy(AI1 / "data" / "members.csv", p / "data" / "members.csv")
        n += copy(AI1 / "data" / "members.csv", MI5 / "data" / "base" / "members.csv")
        for p in (MI1, MI2, MI3):
            n += copy(AI1 / "data" / "members.csv", p / "data" / "members_part1.csv")
        for d in KB_DIRS:
            if d.parent.parent not in (AI1, AI3):
                n += copy(AI1 / "data" / "kb" / "provider_slots.csv", d / "provider_slots.csv")
    elif name == "claims":
        for p in (AI4, MI4, AI5):
            n += copy(MI1 / "data" / "member_months.csv", p / "data" / "member_months.csv")
        n += copy(MI1 / "data" / "member_months.csv", MI5 / "data" / "base" / "member_months.csv")
    elif name == "flags":
        for p in (AI1, AI4, AI5):
            n += copy(MI2 / "outputs" / "predicted_high_cost_flags.csv", p / "data" / "predicted_high_cost_flags.csv")
    elif name == "nlp":
        for p in (MI4, AI5):
            n += copy(AI3 / "data" / "nlp" / "requests.csv", p / "data" / "nlp" / "requests.csv")
        n += copy(AI3 / "data" / "nlp" / "requests.csv", MI5 / "data" / "base" / "nlp" / "requests.csv")
    elif name == "docs":
        for p in (AI5,):                            # MI3 makes its own with the same seed
            n += copy(AI2 / "data" / "labels.csv", p / "data" / "labels.csv")
            for img in sorted((AI2 / "data" / "images").glob("*.png")):
                n += copy(img, p / "data" / "images" / img.name)
    else:
        raise SystemExit(f"unknown stage {name}")
    print(f"distribute {name}: {n} files copied")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["kb"]:
        stage(s)
