"""
Part 2: CLIP as a judge, with species names.

For every CutMix pair, CLIP looks at the mixed picture and splits it between
"a photo of a {species A}, a type of bird." and "a photo of a {species B}, a type of bird.":
    p_A = 1 / (1 + exp(-k * (s_A - s_B)))      (two-way softmax)
CLIP's split is compared with the CutMix weight (lambda) and the OA-CutMix weight (lambda_oa).
Only pairs that pass the fair-test rule are used.

Also saves the CLIP vectors of all mixed pictures (data/mixed_<model>.npz) for Parts 3 and 4.
"""
from pathlib import Path
import numpy as np
import torch
import open_clip
from PIL import Image
from scipy.stats import spearmanr
from cutmix import mix

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
device = "cuda" if torch.cuda.is_available() else "cpu"

data = np.load(ROOT / "data" / "cub_test_224.npz")
pairs = np.load(ROOT / "data" / "pairs.npz")
clip = np.load(ROOT / "data" / f"clip_{MODEL}.npz")
photos, labels = data["photos"], data["labels"]
b_idx, boxes, lam = pairs["b_idx"], pairs["boxes"], pairs["lam"]
lam_oa = pairs["lam_oa_128"]                                   # main cut-off
text_vec, k = clip["text_vec"], float(clip["k"])
n = len(lam)


# CLIP vectors of the mixed pictures: computed once (about 4 minutes), then reused by Parts 3 and 4.
mixed_file = ROOT / "data" / f"mixed_{MODEL}.npz"
if mixed_file.exists():
    mixed_vec = np.load(mixed_file)["mixed_vec"]
else:
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained="openai")
    model = model.to(device).eval()
    mixed_vec = np.zeros((n, text_vec.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, 64):
            batch = torch.stack([preprocess(Image.fromarray(mix(photos[a], photos[b_idx[a]], boxes[a])))
                                 for a in range(s, min(s + 64, n))]).to(device)
            v = model.encode_image(batch)
            mixed_vec[s:s + 64] = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()
    np.savez(mixed_file, mixed_vec=mixed_vec)

# CLIP's split for each pair
a = np.arange(n)
s_a = (mixed_vec * text_vec[labels[a]]).sum(axis=1)            # cosine with A's species prompt
s_b = (mixed_vec * text_vec[labels[b_idx]]).sum(axis=1)        # cosine with B's species prompt
p_a = 1 / (1 + np.exp(-k * (s_a - s_b)))                        # CLIP's weight for A

# Pairs used: pass the fair-test rule and have at least one visible bird
keep = clip["fair_species"] & ~pairs["no_bird_128"]
ga, gb = pairs["ghost_a_128"] & keep, pairs["ghost_b_128"] & keep

lines = []
def say(text):                                                  # print and keep for the results file
    print(text)
    lines.append(text)

say(f"pairs used: {keep.sum()} of {n}")
sure = (p_a < 0.05) | (p_a > 0.95)
say(f"CLIP is very sure (p_A < 0.05 or > 0.95) in {100 * sure[keep].mean():.1f}% of pairs")

# 1. Rank agreement (Spearman): does CLIP's score put the pairs in the same order as lambda, or as lambda_oa?
r_cm = spearmanr(s_a[keep] - s_b[keep], lam[keep])[0]
r_oa = spearmanr(s_a[keep] - s_b[keep], lam_oa[keep])[0]
say(f"rank agreement with CutMix: {r_cm:.3f}   with OA-CutMix: {r_oa:.3f}")

# 2. Main bird: in pairs where CutMix and OA-CutMix disagree on which bird is the larger part,
#    which one does CLIP side with?
main_cm, main_oa, main_clip = lam > 0.5, lam_oa > 0.5, p_a > 0.5
disagree = keep & (main_cm != main_oa)
say(f"CutMix and OA-CutMix disagree on the main bird in {disagree.sum()} pairs; "
    f"CLIP sides with OA-CutMix in {100 * (main_clip == main_oa)[disagree].mean():.1f}% of them")

# 3. Ghost pairs: how much weight does each method give to the bird that is not visible?
say(f"Ghost A ({ga.sum()} pairs), weight on hidden A: CutMix {lam[ga].mean():.3f}, "
    f"CLIP {p_a[ga].mean():.3f}, OA-CutMix {lam_oa[ga].mean():.3f}")
say(f"Ghost B ({gb.sum()} pairs), weight on hidden B: CutMix {(1 - lam[gb]).mean():.3f}, "
    f"CLIP {(1 - p_a[gb]).mean():.3f}, OA-CutMix {(1 - lam_oa[gb]).mean():.3f}")

# 4. Average distance between CLIP's split and each weight (affected by how sure CLIP is)
d_cm, d_oa = np.abs(p_a - lam), np.abs(p_a - lam_oa)
say(f"mean |p_A - lambda|: {d_cm[keep].mean():.3f}   mean |p_A - lambda_oa|: {d_oa[keep].mean():.3f}")
say(f"lambda_oa is closer to CLIP than lambda in {100 * (d_oa < d_cm)[keep].mean():.1f}% of pairs")

(ROOT / "results" / "part2_species.txt").write_text("\n".join(lines))
np.savez(ROOT / "data" / f"part2_{MODEL}.npz", s_a=s_a, s_b=s_b, p_a=p_a, keep=keep)
