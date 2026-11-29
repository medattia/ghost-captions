"""
Part 3: CLIP as a judge, with captions instead of species names.

Same test as Part 2, but the text for A and B is a human-written caption of photo A and of photo B
(10 captions per photo, Reed et al., 2016). Two versions:
  (a) each caption on its own: caption i of A against caption i of B (main result),
  (b) the average of the 10 caption vectors of each photo (check).
The fair-test rule uses captions: on clean photo A, A's caption must beat B's caption, and vice versa.

Also saves the caption vectors (data/captions_<model>.npz) for Part 4.
"""
from pathlib import Path
import numpy as np
import torch
import open_clip
from scipy.stats import spearmanr

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
TXT = ROOT / "data" / "text_c10"
device = "cuda" if torch.cuda.is_available() else "cpu"

data = np.load(ROOT / "data" / "cub_test_224.npz")
pairs = np.load(ROOT / "data" / "pairs.npz")
clip = np.load(ROOT / "data" / f"clip_{MODEL}.npz")
names = data["names"]
b_idx, lam, lam_oa = pairs["b_idx"], pairs["lam"], pairs["lam_oa_128"]
img_vec, k = clip["img_vec"], float(clip["k"])                               # clean photos
mixed_vec = np.load(ROOT / "data" / f"mixed_{MODEL}.npz")["mixed_vec"]       # mixed pictures (from Part 2)
n = len(lam)

# Caption vectors: 10 per photo, computed once and saved for Part 4.
def read_captions(name):
    lines = (TXT / name).with_suffix(".txt").read_text(encoding="utf-8", errors="replace").splitlines()
    return [c.strip() for c in lines if c.strip()][:10]

cap_file = ROOT / "data" / f"captions_{MODEL}.npz"
if cap_file.exists():
    saved = np.load(cap_file)
    captions, cap_vec = saved["captions"], saved["cap_vec"]
else:
    captions = np.array([read_captions(name) for name in names])          # (photos, 10) sentences
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained="openai")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(MODEL)
    flat = captions.ravel()                                                 # all 57,940 captions in one list
    vec = np.zeros((len(flat), img_vec.shape[1]), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(flat), 256):
            t = model.encode_text(tokenizer(list(flat[s:s + 256])).to(device))
            vec[s:s + 256] = (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()
    cap_vec = vec.reshape(n, 10, -1)                                        # (photo, caption number, vector)
    np.savez(cap_file, captions=captions, cap_vec=cap_vec)


lines = []
def say(text):                                    # print and keep for the results file
    print(text)
    lines.append(text)

def cos(img, caps):
    """Cosine of each picture with each of its 10 captions: img (n, d), caps (n, 10, d) -> (n, 10)."""
    return (caps * img[:, None, :]).sum(axis=-1)

def report(title, s_a, s_b, lam, lam_oa, ghost_a, ghost_b, keep):
    """The four measures of Part 2, for any list of (s_A, s_B) scores."""
    p_a = 1 / (1 + np.exp(-k * (s_a - s_b)))
    say(f"\n== {title} ==")
    say(f"items used: {keep.sum()} of {keep.size}")
    sure = (p_a < 0.05) | (p_a > 0.95)
    say(f"CLIP is very sure in {100 * sure[keep].mean():.1f}% of items")
    r_cm = spearmanr(s_a[keep] - s_b[keep], lam[keep])[0]
    r_oa = spearmanr(s_a[keep] - s_b[keep], lam_oa[keep])[0]
    say(f"rank agreement with CutMix: {r_cm:.3f}   with OA-CutMix: {r_oa:.3f}")
    disagree = keep & ((lam > 0.5) != (lam_oa > 0.5))
    say(f"main bird: CutMix and OA-CutMix disagree in {disagree.sum()} items; "
        f"CLIP sides with OA-CutMix in {100 * ((p_a > 0.5) == (lam_oa > 0.5))[disagree].mean():.1f}%")
    ga, gb = ghost_a & keep, ghost_b & keep
    say(f"Ghost A ({ga.sum()}), weight on hidden A: CutMix {lam[ga].mean():.3f}, "
        f"CLIP {p_a[ga].mean():.3f}, OA-CutMix {lam_oa[ga].mean():.3f}")
    say(f"Ghost B ({gb.sum()}), weight on hidden B: CutMix {(1 - lam[gb]).mean():.3f}, "
        f"CLIP {(1 - p_a[gb]).mean():.3f}, OA-CutMix {(1 - lam_oa[gb]).mean():.3f}")
    d_cm, d_oa = np.abs(p_a - lam), np.abs(p_a - lam_oa)
    say(f"mean |p_A - lambda|: {d_cm[keep].mean():.3f}   mean |p_A - lambda_oa|: {d_oa[keep].mean():.3f}")
    say(f"lambda_oa closer to CLIP than lambda in {100 * (d_oa < d_cm)[keep].mean():.1f}% of items")
    return p_a


# (a) Each caption on its own: caption i of A against caption i of B.
cap_a, cap_b = cap_vec, cap_vec[b_idx]
s_a, s_b = cos(mixed_vec, cap_a), cos(mixed_vec, cap_b)                  # (pairs, 10)
fair = (cos(img_vec, cap_a) > cos(img_vec, cap_b)) & \
       (cos(img_vec[b_idx], cap_b) > cos(img_vec[b_idx], cap_a))          # fair test, per caption pair
say(f"fair-test with captions (a): {100 * fair.mean():.1f}% of caption pairs pass")

rep = lambda x: np.repeat(x, 10)                  # one value per pair -> the same value for each of its 10 captions
p_a = report("(a) each caption on its own", s_a.ravel(), s_b.ravel(), rep(lam), rep(lam_oa),
             rep(pairs["ghost_a_128"]), rep(pairs["ghost_b_128"]),
             (fair & ~pairs["no_bird_128"][:, None]).ravel())



# (b) Average of the 10 caption vectors of each photo, made length 1 again.
avg = cap_vec.mean(axis=1)
avg /= np.linalg.norm(avg, axis=1, keepdims=True)
s_a_avg, s_b_avg = (mixed_vec * avg).sum(axis=1), (mixed_vec * avg[b_idx]).sum(axis=1)
fair_avg = ((img_vec * avg).sum(axis=1) > (img_vec * avg[b_idx]).sum(axis=1)) & \
           ((img_vec[b_idx] * avg[b_idx]).sum(axis=1) > (img_vec[b_idx] * avg).sum(axis=1))
say(f"\nfair-test with captions (b): {100 * fair_avg.mean():.1f}% of pairs pass")
report("(b) average of the 10 captions", s_a_avg, s_b_avg, lam, lam_oa,
       pairs["ghost_a_128"], pairs["ghost_b_128"], fair_avg & ~pairs["no_bird_128"])

(ROOT / "results" / "part3_captions.txt").write_text("\n".join(lines))
np.savez(ROOT / "data" / f"part3_{MODEL}.npz", s_a=s_a, s_b=s_b, p_a=p_a.reshape(n, 10), fair=fair)