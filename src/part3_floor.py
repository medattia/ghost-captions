"""
Check for Parts 2 and 3: is CLIP's weight on a hidden bird more than its usual weight on an absent bird?

Ghost A pairs: the mixed picture shows almost only photo B. We compare
  - CLIP's weight on A in the mixed picture (A's bird hidden by the box), with
  - CLIP's weight on A in the clean photo B (A's bird never there): the "floor".
Ghost B pairs: the same with A and B swapped (clean photo A, weight on B).
Close numbers mean the weight on the hidden bird is only CLIP's usual uncertainty.
"""
from pathlib import Path
import numpy as np

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
data = np.load(ROOT / "data" / "cub_test_224.npz")
pairs = np.load(ROOT / "data" / "pairs.npz")
clip = np.load(ROOT / "data" / f"clip_{MODEL}.npz")
labels, b = data["labels"], pairs["b_idx"]
img, text, k = clip["img_vec"], clip["text_vec"], float(clip["k"])          # clean photos, species prompts
mixed = np.load(ROOT / "data" / f"mixed_{MODEL}.npz")["mixed_vec"]          # mixed pictures
cap = np.load(ROOT / "data" / f"captions_{MODEL}.npz")["cap_vec"]           # (photos, 10, vector)
ghost_a, ghost_b, no_bird = pairs["ghost_a_128"], pairs["ghost_b_128"], pairs["no_bird_128"]


lines = []
def say(text):                                    # print and keep for the results file
    print(text)
    lines.append(text)

def weight_on_a(pic, t_a, t_b):
    """CLIP's weight for A's text against B's text, for each picture (two-way softmax)."""
    return 1 / (1 + np.exp(-k * ((pic * t_a).sum(-1) - (pic * t_b).sum(-1))))


store = {}                                        # arrays saved for the bootstrap in summary.py
def check(title, tag, t_a, t_b, fair):
    """Compare the weight on the hidden bird (mixed picture) with the weight on the absent bird (clean photo)."""
    per_caption = t_a.ndim == 3                                      # True for single captions: (photos, 10, vector)
    pic = (lambda x: x[:, None, :]) if per_caption else (lambda x: x)   # repeat each picture for its 10 captions
    col = (lambda x: x[:, None]) if per_caption else (lambda x: x)      # repeat each pair flag for its 10 captions
    keep = fair & ~col(no_bird)
    w_mixed = weight_on_a(pic(mixed), t_a, t_b)                      # weight on A in the mixed picture
    w_clean_a = weight_on_a(pic(img), t_a, t_b)                      # weight on A in clean photo A (B absent)
    w_clean_b = weight_on_a(pic(img[b]), t_a, t_b)                   # weight on A in clean photo B (A absent)
    ga, gb = col(ghost_a) & keep, col(ghost_b) & keep
    say(f"\n== {title} ==")
    say(f"Ghost A: weight on hidden A {w_mixed[ga].mean():.3f}   floor (absent A, clean photo B) {w_clean_b[ga].mean():.3f}")
    say(f"Ghost B: weight on hidden B {(1 - w_mixed[gb]).mean():.3f}   floor (absent B, clean photo A) {(1 - w_clean_a[gb]).mean():.3f}")
    store.update({f"{tag}_w_mixed": w_mixed, f"{tag}_w_clean_a": w_clean_a,
                  f"{tag}_w_clean_b": w_clean_b, f"{tag}_keep": keep})

    


# Species names (Part 2)
check("species names", "species", text[labels], text[labels[b]], clip["fair_species"])

# Captions (a): each caption on its own (fair test saved by Part 3)
fair_a = np.load(ROOT / "data" / f"part3_{MODEL}.npz")["fair"]
check("captions (a), each on its own", "cap_a", cap, cap[b], fair_a)


# Captions (b): average of the 10 caption vectors (fair test recomputed as in Part 3)
avg = cap.mean(axis=1)
avg /= np.linalg.norm(avg, axis=1, keepdims=True)
fair_b = (weight_on_a(img, avg, avg[b]) > 0.5) & (weight_on_a(img[b], avg, avg[b]) < 0.5)
check("captions (b), average", "cap_b", avg, avg[b], fair_b)

(ROOT / "results" / "part3_floor.txt").write_text("\n".join(lines))
np.savez(ROOT / "data" / f"floor_{MODEL}.npz", **store)



