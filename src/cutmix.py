"""
CutMix and OA-CutMix helpers.

CutMix (Yun et al., 2019): paste a box from photo B onto photo A.
  Weight of A = lambda = share of the picture that still shows A.
OA-CutMix (Nauen et al., 2026), relative mode: weight by how much of each object is visible.
  f_A = share of A's object outside the box, f_B = share of B's object inside the box,
  lambda_oa = f_A / (f_A + f_B).
"""
import numpy as np


def sample_box(rng, size):
    """CutMix box for a size x size picture. Returns the box (y1, y2, x1, x2) and lambda."""
    lam = rng.uniform(0, 1)                               # lambda drawn uniformly between 0 and 1
    side = int(size * np.sqrt(1 - lam))                   # box side, so box area = (1 - lambda) of the picture
    cy, cx = rng.integers(size), rng.integers(size)       # random box center
    y1, y2 = np.clip(cy - side // 2, 0, size), np.clip(cy + side // 2, 0, size)   # cut at the edges
    x1, x2 = np.clip(cx - side // 2, 0, size), np.clip(cx + side // 2, 0, size)
    lam = 1 - (y2 - y1) * (x2 - x1) / size**2             # recompute lambda from the final box
    return (int(y1), int(y2), int(x1), int(x2)), float(lam)


def mix(photo_a, photo_b, box):
    """The mixed picture: photo A with the box area taken from photo B."""
    y1, y2, x1, x2 = box
    out = photo_a.copy()
    out[y1:y2, x1:x2] = photo_b[y1:y2, x1:x2]
    return out


def visible_shares(bird_a, bird_b, box):
    """f_A and f_B from yes/no bird masks (True = bird pixel).
    If a mask has no bird pixel, OA-CutMix's rule for a missing mask in relative mode is used:
    the whole picture counts as object, so that photo falls back to plain CutMix."""
    y1, y2, x1, x2 = box
    if bird_a.sum() == 0:
        bird_a = np.ones_like(bird_a)
    if bird_b.sum() == 0:
        bird_b = np.ones_like(bird_b)
    f_a = (bird_a.sum() - bird_a[y1:y2, x1:x2].sum()) / bird_a.sum()   # share of A's bird outside the box
    f_b = bird_b[y1:y2, x1:x2].sum() / bird_b.sum()                     # share of B's bird inside the box
    return float(f_a), float(f_b)


def oa_weight(f_a, f_b):
    """lambda_oa = f_A / (f_A + f_B). NaN ("not a number") if no bird is visible at all (0 / 0)."""
    return f_a / (f_a + f_b) if f_a + f_b > 0 else float("nan")