"""
Figures for the write-up, saved in results/:
  fig1_ghosts_by_size.png   Part 1: ghost rate by bird size
  fig2_hidden_weight.png    Parts 2-3: weight given to the hidden bird, by method
  fig3_part_ghosts.png      Part 4: part ghosts that OA-CutMix catches or misses
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / "data", ROOT / "results"

# Style: two series colors, dark text for values, gray axes, light grid behind the bars
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False})

pairs = np.load(D / "pairs.npz")
lam, ga, gb = pairs["lam"], pairs["ghost_a_128"], pairs["ghost_b_128"]

# Figure 1: ghost rate by bird size (numbers from Part 1's table)
rows = [r.split(",") for r in (OUT / "part1_ghosts_by_size.csv").read_text().splitlines()[1:]]
groups = [r[0] for r in rows]
x, w = np.arange(len(groups)), 0.36
fig, ax = plt.subplots(figsize=(6, 3.6))
ba = ax.bar(x - w / 2 - 0.01, [float(r[1]) for r in rows], w, color=BLUE, label="Ghost A: A's bird fully covered")
bb = ax.bar(x + w / 2 + 0.01, [float(r[2]) for r in rows], w, color=ORANGE, label="Ghost B: box shows none of B's bird")
for bars in (ba, bb):
    ax.bar_label(bars, fmt="%.1f%%", padding=2, fontsize=9, color=INK)
ax.set_xticks(x, [f"{g} birds" for g in groups])
ax.set_ylabel("share of mixed pictures (%)")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9)
ax.set_title("Smaller birds get more ghost labels", loc="left", fontsize=11)
fig.savefig(OUT / "fig1_ghosts_by_size.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 2: weight on the hidden bird, by method (Ghost A and Ghost B pairs)
p2 = np.load(D / f"part2_{MODEL}.npz")
fl = np.load(D / f"floor_{MODEL}.npz")
keep2, p2_a = p2["keep"], p2["p_a"]
kp = fl["cap_a_keep"]
ga3, gb3 = ga[:, None] & kp, gb[:, None] & kp                     # ghost flags per caption (captions a)
w_mix, w_clean_a, w_clean_b = fl["cap_a_w_mixed"], fl["cap_a_w_clean_a"], fl["cap_a_w_clean_b"]
methods = ["CutMix label", "CLIP, species names", "CLIP, captions",
           "CLIP, captions:\nbird never in picture", "OA-CutMix label"]
hidden_a = [lam[ga].mean(), p2_a[ga & keep2].mean(), w_mix[ga3].mean(), w_clean_b[ga3].mean(), 0.0]
hidden_b = [(1 - lam[gb]).mean(), (1 - p2_a[gb & keep2]).mean(), (1 - w_mix[gb3]).mean(),
            (1 - w_clean_a[gb3]).mean(), 0.0]

y, h = np.arange(len(methods))[::-1], 0.36                       # first method at the top
fig, ax = plt.subplots(figsize=(7, 4))
ba = ax.barh(y + h / 2 + 0.01, hidden_a, h, color=BLUE, label="Ghost A pairs (A's bird hidden)")
bb = ax.barh(y - h / 2 - 0.01, hidden_b, h, color=ORANGE, label="Ghost B pairs (B's bird hidden)")
for bars in (ba, bb):
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9, color=INK)
ax.set_yticks(y, methods)
ax.set_xlabel("weight given to the bird that is not visible")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="lower right")
ba[3].set_alpha(0.45)                             # floor row (bird never in picture): lighter, it is a reference
bb[3].set_alpha(0.45)
ax.set_title("How much weight each method gives a bird that is not visible", loc="left", fontsize=11)
fig.savefig(OUT / "fig2_hidden_weight.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 3: part ghosts that OA-CutMix catches (bird fully hidden) or misses (bird partly visible)
p4 = np.load(D / f"part4_{MODEL}.npz")
caught, missed = [], []
for valid, hidden, g, w in [(p4["valid_a"], p4["hidden_a"], ga, lam),
                            (p4["valid_b"], p4["hidden_b"], gb, 1 - lam)]:
    pg = hidden & (w > 0)[:, None]                               # part ghosts under CutMix
    miss = pg & ~g[:, None]                                      # bird still partly visible
    caught.append(100 * (pg & ~miss)[valid].mean())
    missed.append(100 * miss[valid].mean())

y = np.arange(2)[::-1]
fig, ax = plt.subplots(figsize=(7, 2.6))
b1 = ax.barh(y, caught, 0.5, color=BLUE, edgecolor="white", linewidth=2,
             label="bird fully hidden: OA-CutMix gives 0 weight")
b2 = ax.barh(y, missed, 0.5, left=caught, color=ORANGE, edgecolor="white", linewidth=2,
             label="bird partly visible: OA-CutMix still gives weight")
for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.1f%%", label_type="center", fontsize=9, color=INK)
ax.set_yticks(y, ["captions of A", "captions of B"])
ax.set_xlabel("share of captions naming at least one visible part (%)")
ax.xaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
for yi, c, m in zip(y, caught, missed):           # total share at the end of each bar
    ax.text(c + m + 0.8, yi, f"{c + m:.1f}% in total", va="center", fontsize=9, color=INK)
ax.set_xlim(0, 1.25 * max(c + m for c, m in zip(caught, missed)))   # room for the total
ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.3))
ax.set_title("Part ghosts: every part a caption names is hidden", loc="left", fontsize=11)
fig.savefig(OUT / "fig3_part_ghosts.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("saved: fig1_ghosts_by_size.png, fig2_hidden_weight.png, fig3_part_ghosts.png")