"""
Part 1: how often does CutMix give weight to a bird that is not visible?

Reads data/pairs.npz (made by make_pairs.py) and data/cub_test_224.npz (made by prepare_data.py).
Writes:
  results/part1_ghosts.csv          ghost rates for both mask cut-offs
  results/part1_ghosts_by_size.csv  ghost rates for small, medium and large birds
  results/part1_examples.png        one normal pair, one Ghost A pair, one Ghost B pair
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from cutmix import mix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
data = np.load(ROOT / "data" / "cub_test_224.npz")
pairs = np.load(ROOT / "data" / "pairs.npz")
photos, masks = data["photos"], data["masks"]
b_idx, boxes, lam = pairs["b_idx"], pairs["boxes"], pairs["lam"]

# Ghost rates for each cut-off.
# mean_gap = average distance between the CutMix weight and the OA-CutMix weight, |lambda - lambda_oa|.
lines = ["cutoff,ghost_A_%,ghost_B_%,any_ghost_%,mean_gap"]
for name, label in [("128", ">=128"), ("0", ">0")]:
    ga, gb = pairs[f"ghost_a_{name}"], pairs[f"ghost_b_{name}"]
    gap = np.abs(lam - pairs[f"lam_oa_{name}"]).mean()
    lines.append(f"{label},{100*ga.mean():.1f},{100*gb.mean():.1f},{100*(ga | gb).mean():.1f},{gap:.3f}")

# Ghost rates by bird size (main cut-off).
# Bird size = share of the picture covered by the bird; photos are split into three equal groups.
size = (masks >= 128).mean(axis=(1, 2))
edges = np.quantile(size, [1/3, 2/3])
group = np.digitize(size, edges)                       # 0 = small, 1 = medium, 2 = large
ga, gb = pairs["ghost_a_128"], pairs["ghost_b_128"]
size_lines = ["bird_size,ghost_A_%,ghost_B_%"]
for g, label in enumerate(["small", "medium", "large"]):
    # Ghost A depends on the size of A's bird; Ghost B on the size of B's bird.
    size_lines.append(f"{label},{100*ga[group == g].mean():.1f},{100*gb[group[b_idx] == g].mean():.1f}")

(OUT / "part1_ghosts.csv").write_text("\n".join(lines))
(OUT / "part1_ghosts_by_size.csv").write_text("\n".join(size_lines))
print("\n".join(lines), "\n")
print("\n".join(size_lines))
print("size group limits (share of picture):", np.round(edges, 3))

# Picture: the first normal pair, the first Ghost A pair and the first Ghost B pair.
examples = {"normal": np.flatnonzero(~ga & ~gb)[0],
            "Ghost A": np.flatnonzero(ga)[0],
            "Ghost B": np.flatnonzero(gb)[0]}
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
for col, (kind, a) in enumerate(examples.items()):
    b, (y1, y2, x1, x2) = b_idx[a], boxes[a]
    mixed = mix(photos[a], photos[b], boxes[a])
    in_box = np.zeros(masks[a].shape, dtype=bool)
    in_box[y1:y2, x1:x2] = True
    vis_a = (masks[a] >= 128) & ~in_box                # A's bird pixels still visible
    vis_b = (masks[b] >= 128) & in_box                 # B's bird pixels shown inside the box

    # Top row: the mixed picture with the pasted box in red
    ax[0, col].imshow(mixed)
    ax[0, col].add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="red", lw=2))
    ax[0, col].set_title(rf"{kind}: $\lambda$ = {lam[a]:.2f},  $\lambda_{{oa}}$ = {pairs['lam_oa_128'][a]:.2f}")

    # Bottom row: the visible bird pixels, A in blue and B in orange
    color = np.zeros(masks[a].shape + (4,))
    color[vis_a] = (0, 0.4, 1, 0.6)
    color[vis_b] = (1, 0.5, 0, 0.6)
    ax[1, col].imshow(mixed)
    ax[1, col].imshow(color)
    ax[1, col].set_title("visible bird: A blue, B orange")
for x in ax.ravel():
    x.axis("off")
fig.savefig(OUT / "part1_examples.png", dpi=110, bbox_inches="tight")
plt.show()