"""Render the METR HCAST comparison from the released replay table."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
with (here / "metr_results.csv").open() as f:
    rows = sorted((r for r in csv.DictReader(f) if r["suite"] == "HCAST" and r["prefix_s"]),
                  key=lambda r: float(r["prefix_s"]), reverse=True)
blue, ink, paper = "#166b94", "#26353b", "#ffffff"
fig, ax = plt.subplots(figsize=(8.7, 4.2), constrained_layout=True)
for i, row in enumerate(rows):
    x0, x1 = (float(row[key]) / 3600 for key in ("envelope_s", "prefix_s"))
    ax.plot([x0, x1], [i, i], color="#a4bec9", linewidth=2.5)
    ax.scatter(x1, i, s=45, color=paper, edgecolor=ink, zorder=3)
    ax.scatter(x0, i, s=43, color=blue, marker="D", zorder=4)
ax.set_yticks(range(len(rows)), [r["configuration"].replace(" (Inspect)", "") for r in rows])
ax.invert_yaxis()
ax.set_xlim(-0.3, 13)
ax.set_xticks(range(0,13,2))
ax.set_xlabel("Hours from the first recorded start in each group", loc="left", labelpad=8)
ax.set_axisbelow(True)
ax.grid(axis="x", color="#e3e9eb")
ax.tick_params(length=0, pad=7, colors=ink)
ax.spines[:].set_visible(False)
ax.legend(handles=[Line2D([], [], marker="D", lw=0, color=blue, label="Every completion forces a crossing"),
                   Line2D([], [], marker="o", lw=0, markerfacecolor=paper, markeredgecolor=ink, label="Complete ordered prefix")],
          loc="lower left", bbox_to_anchor=(-0.02, 1.035), ncol=2, frameon=False, fontsize=10)
fig.savefig(here / "hcast.png", dpi=180, facecolor=paper)
