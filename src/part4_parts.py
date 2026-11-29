"""
Part 4: ghosts at the level of single words in a caption.

Each caption names some bird parts ("a red crown", "black wings"). The 15 CUB part points tell us
whether each part is still visible after CutMix:
  - a part of photo A is visible if it was visible in A and its point lies outside the box,
  - a part of photo B is visible if it was visible in B and its point lies inside the box.
A "part ghost" is a caption whose named parts are all hidden, but which still gets label weight.
We also check with CLIP whether a caption's similarity drops more when the parts it names are hidden.
"""
import re
from pathlib import Path
import numpy as np

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
data = np.load(ROOT / "data" / "cub_test_224.npz")
pairs = np.load(ROOT / "data" / "pairs.npz")
saved = np.load(ROOT / "data" / f"captions_{MODEL}.npz")
captions, cap = saved["captions"], saved["cap_vec"]                   # (photos, 10): text and vectors
img = np.load(ROOT / "data" / f"clip_{MODEL}.npz")["img_vec"]          # clean photos
mixed = np.load(ROOT / "data" / f"mixed_{MODEL}.npz")["mixed_vec"]     # mixed pictures
points = data["points"]                                                # (photos, 15 parts, x / y / visible)
b, boxes, lam, lam_oa = pairs["b_idx"], pairs["boxes"], pairs["lam"], pairs["lam_oa_128"]
n = len(lam)
parts_file = ROOT / "data" / "CUB_200_2011" / "parts" / "parts.txt"
part_names = [l.split(" ", 1)[1] for l in parts_file.read_text().splitlines()] 

# Word list: region -> (CUB parts it covers, caption words that name it).
# A region counts as visible if at least one of its parts is visible.
REGIONS = {
    "beak":     (["beak"], ["beak", "beaks", "bill", "bills"]),
    "crown":    (["crown"], ["crown"]),
    "forehead": (["forehead"], ["forehead"]),
    "nape":     (["nape"], ["nape"]),
    "throat":   (["throat"], ["throat"]),
    "breast":   (["breast"], ["breast", "chest"]),
    "belly":    (["belly"], ["belly", "abdomen"]),
    "back":     (["back"], ["back"]),
    "tail":     (["tail"], ["tail", "tails"]),
    "eyes":     (["left eye", "right eye"], ["eye", "eyes", "eyering", "eyerings"]),
    "wings":    (["left wing", "right wing"], ["wing", "wings", "wingbar", "wingbars"]),
    "legs":     (["left leg", "right leg"], ["leg", "legs", "foot", "feet", "tarsus", "tarsi"]),
    "head":     (["crown", "forehead", "nape", "left eye", "right eye"], ["head"]),
    "neck":     (["nape", "throat"], ["neck"]),
}
regions = list(REGIONS)
R = len(regions)
region_parts = np.zeros((R, 15), dtype=bool)                  # which of the 15 parts belong to each region
for r, name in enumerate(regions):
    for p in REGIONS[name][0]:
        region_parts[r, part_names.index(p)] = True
word_to_region = {w: r for r, name in enumerate(regions) for w in REGIONS[name][1]}

# Which regions each caption names: (photos, 10 captions, regions)
named = np.zeros((n, 10, R), dtype=bool)
for i in range(n):
    for j in range(10):
        for w in re.findall(r"[a-z]+", captions[i, j].lower()):   # split the caption into words
            if w in word_to_region:
                named[i, j, word_to_region[w]] = True

def region_visible(part_visible):
    """(photos, 15) part flags -> (photos, regions): a region is visible if any of its parts is."""
    return (part_visible[:, None, :] & region_parts[None, :, :]).any(axis=-1)

y1, y2, x1, x2 = boxes.T
def in_box(pts):
    """(photos, 15) flags: is each part point inside the pair's box?"""
    x, y = pts[..., 0], pts[..., 1]
    return (y >= y1[:, None]) & (y < y2[:, None]) & (x >= x1[:, None]) & (x < x2[:, None])

vis_a, vis_b = points[..., 2] > 0.5, points[b][..., 2] > 0.5       # parts visible in the clean photos
clean_a, clean_b = region_visible(vis_a), region_visible(vis_b)
mixed_a = region_visible(vis_a & ~in_box(points))                  # A's parts still visible: outside the box
mixed_b = region_visible(vis_b & in_box(points[b]))                # B's parts visible: inside the box


def caption_status(named, clean, mixed):
    """Per caption: names a visible part? all those parts hidden after mixing? all still visible?"""
    considered = named & clean[:, None, :]                  # named regions that were visible in the clean photo
    n_named = considered.sum(-1)
    n_hidden = (considered & ~mixed[:, None, :]).sum(-1)
    valid = n_named > 0
    return valid, valid & (n_hidden == n_named), valid & (n_hidden == 0)

valid_a, hidden_a, shown_a = caption_status(named, clean_a, mixed_a)           # captions of A
valid_b, hidden_b, shown_b = caption_status(named[b], clean_b, mixed_b)        # captions of B


lines = []
def say(text):                                        # print and keep for the results file
    print(text)
    lines.append(text)

say(f"captions naming at least one visible part: {100 * valid_a.mean():.1f}%")
counts = named.reshape(-1, R).sum(0)
say("regions named (captions): " + ", ".join(f"{regions[r]} {counts[r]}" for r in np.argsort(-counts)))
for c in np.flatnonzero(~named.reshape(-1, R).any(1))[:3]:
    say(f"  example with no part word: {captions.ravel()[c]}")

# Part ghosts: all named parts hidden, but the caption still gets weight
for side, valid, hidden, w_cm, w_oa, ghost in [
        ("A", valid_a, hidden_a, lam, lam_oa, pairs["ghost_a_128"]),
        ("B", valid_b, hidden_b, 1 - lam, 1 - lam_oa, pairs["ghost_b_128"])]:
    pg = hidden & (w_cm > 0)[:, None]                 # part ghost under CutMix
    new = pg & ~ghost[:, None]                        # ... while part of the bird is still visible
    say(f"\ncaptions of {side}: part ghosts {100 * pg[valid].mean():.1f}%; "
        f"with the bird still partly visible {100 * new[valid].mean():.1f}%")
    say(f"  weight on those captions: CutMix {np.broadcast_to(w_cm[:, None], new.shape)[new].mean():.3f}, "
        f"OA-CutMix {np.broadcast_to(w_oa[:, None], new.shape)[new].mean():.3f}")



# CLIP check, same picture, different captions: within one pair, does the similarity drop more
# for captions whose parts are all hidden than for captions whose parts are all still visible?

def cos(pic, caps):
    return (caps * pic[:, None, :]).sum(-1)

for side, caps, clean, hidden, shown in [("A", cap, img, hidden_a, shown_a),
                                         ("B", cap[b], img[b], hidden_b, shown_b)]:
    drop = cos(mixed, caps) - cos(clean, caps)        # similarity change: mixed picture vs clean photo
    h_cnt, s_cnt = hidden.sum(1), shown.sum(1)
    both = (h_cnt > 0) & (s_cnt > 0)                  # pairs with both kinds of caption
    diff = (drop * hidden).sum(1)[both] / h_cnt[both] - (drop * shown).sum(1)[both] / s_cnt[both]
    say(f"\nCLIP, captions of {side}: {both.sum()} pairs have both kinds of caption")
    say(f"  extra drop for hidden-part captions: {diff.mean():.4f} (negative = bigger drop); "
        f"bigger drop in {100 * (diff < 0).mean():.1f}% of these pairs")

(ROOT / "results" / "part4_parts.txt").write_text("\n".join(lines))
np.savez(ROOT / "data" / f"part4_{MODEL}.npz",
         valid_a=valid_a, hidden_a=hidden_a, valid_b=valid_b, hidden_b=hidden_b)