"""Draw docs/network_map.png: the real 1-mile grid, canals, ZIP centers, and our network's doctors by status."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fhir_common import ROOT

KB = ROOT / "outputs" / "kb"


def main():
    grid = pd.read_csv(KB / "county_grid.csv", header=None).values
    p = pd.read_csv(KB / "providers.csv")
    z = pd.read_csv(KB / "zip_cells.csv", dtype={"zip": str})
    cc = pd.read_csv(KB / "canal_cells.csv")
    rng = np.random.default_rng(0)                         # small jitter so doctors sharing an office are visible
    fig, ax = plt.subplots(figsize=(6.4, 10))
    ax.imshow(np.where(grid == 1, 1.0, np.nan), cmap="Blues", vmin=0, vmax=1.6)
    ax.scatter(cc["col"], cc["row"], s=10, marker="s", c="#7fb3d5", label="major canal (TIGER)")
    style = {"in network": ("#1b7f3b", "o", "in network"), "not contracted": ("#c47a00", "^", "not contracted (random 20%)"),
             "excluded (OIG LEIE)": ("#b3001b", "x", "excluded (real OIG LEIE record)")}
    for status, (color, mk, lab) in style.items():
        q = p[p["network_status"] == status]
        ax.scatter(q["col"] + rng.uniform(-0.3, 0.3, len(q)), q["row"] + rng.uniform(-0.3, 0.3, len(q)),
                   s=14, marker=mk, c=color, alpha=0.8, label=f"{lab}: {len(q)}")
    for r in z.itertuples():
        ax.annotate(f"{r.zip}\n{r.area}", (r.col, r.row), fontsize=6, ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points", color="#333")
        ax.plot(r.col, r.row, "k+", ms=6)
    ax.set_title("Our network on the real Broward + Miami-Dade map\n(1 cell = 1 mile; doctors from the Humana and "
                 "Sunshine Medicaid directories)", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, loc="lower left", framealpha=0.9)
    plt.tight_layout()
    out = ROOT / "docs" / "network_map.png"
    plt.savefig(out, dpi=150); plt.close()
    print(out)


if __name__ == "__main__":
    main()
