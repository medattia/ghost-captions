"""
Make the CutMix pairs used in all experiments and compute their label weights.

For each test photo A: pick a partner photo B of a different species, draw a CutMix box,
and compute the CutMix weight (lambda) and the OA-CutMix weight (lambda_oa).
Bird masks are made yes/no with two cut-offs: >= 128 (main: at least 3 of 5 levels)
and > 0 (check). Results are saved in data/pairs.npz.
"""
from pathlib import Path
import numpy as np
from cutmix import sample_box, visible_shares, oa_weight

ROOT = Path(__file__).resolve().parent.parent
data = np.load(ROOT / "data" / "cub_test_224.npz")
masks, labels = data["masks"], data["labels"]       # only the masks are loaded, not the photos
n, S = len(labels), masks.shape[1]
rng = np.random.default_rng(0)                      # fixed seed: same pairs and boxes on every run
CUTOFFS = {"128": 128, "0": 1}                      # name -> smallest mask value counted as bird

# Partner B for each photo A: shuffle all photos; if B has the same species as A
# (this includes B being A itself), draw a new random partner until it differs.
b_idx = rng.permutation(n)
for a in range(n):
    while labels[b_idx[a]] == labels[a]:
        b_idx[a] = rng.integers(n)

# One CutMix box and its lambda for each pair
boxes = np.zeros((n, 4), dtype=int)
lam = np.zeros(n)
for a in range(n):
    boxes[a], lam[a] = sample_box(rng, S)

out = {"b_idx": b_idx, "boxes": boxes, "lam": lam}

# OA-CutMix weights and ghost flags, once for each cut-off
for name, value in CUTOFFS.items():
    f_a, f_b, lam_oa = np.zeros(n), np.zeros(n), np.zeros(n)
    empty = np.zeros(n, dtype=bool)
    for a in range(n):
        bird_a, bird_b = masks[a] >= value, masks[b_idx[a]] >= value   # yes/no masks
        empty[a] = bird_a.sum() == 0 or bird_b.sum() == 0
        f_a[a], f_b[a] = visible_shares(bird_a, bird_b, tuple(boxes[a]))
        lam_oa[a] = oa_weight(f_a[a], f_b[a])

    ghost_a = (f_a == 0) & (lam > 0)    # A's bird fully hidden, but CutMix still gives A weight
    ghost_b = (f_b == 0) & (lam < 1)    # box holds no pixel of B's bird, but CutMix gives B weight
    no_bird = (f_a == 0) & (f_b == 0)   # no bird visible at all (left out later)

    for key, arr in [("f_a", f_a), ("f_b", f_b), ("lam_oa", lam_oa), ("empty_mask", empty),
                     ("ghost_a", ghost_a), ("ghost_b", ghost_b), ("no_bird", no_bird)]:
        out[f"{key}_{name}"] = arr
    print(f"cut-off {name}: ghost A {ghost_a.mean():.1%}, ghost B {ghost_b.mean():.1%}, "
          f"no bird {no_bird.sum()}, empty masks {empty.sum()}")

np.savez(ROOT / "data" / "pairs.npz", **out)
print("pairs:", n, "  mean lambda:", round(lam.mean(), 3))
print("pair 0: B =", b_idx[0], " box =", boxes[0], " lambda =", round(lam[0], 3),
      " lambda_oa =", round(out["lam_oa_128"][0], 3))