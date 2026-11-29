"""
Results table: the key numbers of Parts 1-4, each with a 95% confidence interval.

Confidence intervals come from a bootstrap: draw 5,794 pairs at random with replacement
(some pairs twice, some not at all), recompute every number, repeat 1,000 times, and keep
the middle 95% of the results. Whole pairs are drawn, so a pair's 10 captions stay together.
Writes results/summary.md.
"""
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

MODEL = "ViT-B-16-quickgelu"
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data"
pairs = np.load(D / "pairs.npz")
p2 = np.load(D / f"part2_{MODEL}.npz")
p3 = np.load(D / f"part3_{MODEL}.npz")
fl = np.load(D / f"floor_{MODEL}.npz")
p4 = np.load(D / f"part4_{MODEL}.npz")

# Read every array once (reading from an .npz file inside the loop would be slow)
lam, lam_oa = pairs["lam"], pairs["lam_oa_128"]
ga, gb, no_bird = pairs["ghost_a_128"], pairs["ghost_b_128"], pairs["no_bird_128"]
gap2, p2_a, keep2 = p2["s_a"] - p2["s_b"], p2["p_a"], p2["keep"]               # Part 2: one value per pair
gap3, p3_a = p3["s_a"] - p3["s_b"], p3["p_a"]                                   # Part 3 (a): per pair and caption
keep3 = p3["fair"] & ~no_bird[:, None]
floor = {key: fl[key] for key in fl.files}
valid_a, hidden_a, valid_b, hidden_b = p4["valid_a"], p4["hidden_a"], p4["valid_b"], p4["hidden_b"]
n = len(lam)

def rank_agreement(gap, l, l_oa):
    """Spearman rank agreement of CLIP's score gap with lambda and with lambda_oa."""
    return spearmanr(gap, l)[0], spearmanr(gap, l_oa)[0]

def main_bird(p, l, l_oa):
    """Where CutMix and OA-CutMix disagree on the main bird: share of cases where CLIP sides with OA-CutMix."""
    disagree = (l > 0.5) != (l_oa > 0.5)
    return ((p > 0.5) == (l_oa > 0.5))[disagree].mean()

def stats(i):
    """All key numbers, computed on the pairs i (a list of pair numbers; repeats allowed)."""
    out = {}
    # Part 1: ghosts and the CutMix weight they get
    out["Ghost A rate"] = ga[i].mean()
    out["Ghost B rate"] = gb[i].mean()
    out["Any ghost rate"] = (ga | gb)[i].mean()
    out["Share of the CutMix label on invisible birds"] = (lam * ga + (1 - lam) * gb)[i].mean()
    out["CutMix weight on a hidden A (Ghost A pairs)"] = lam[i][ga[i]].mean()
    out["CutMix weight on a hidden B (Ghost B pairs)"] = (1 - lam[i])[gb[i]].mean()

    # Part 2: CLIP judge with species names
    k = i[keep2[i]]
    cm, oa = rank_agreement(gap2[k], lam[k], lam_oa[k])
    out["Part 2 rank agreement, CutMix"] = cm
    out["Part 2 rank agreement, OA-CutMix"] = oa
    out["Part 2 rank agreement, difference"] = oa - cm
    out["Part 2 main bird: CLIP sides with OA-CutMix"] = main_bird(p2_a[k], lam[k], lam_oa[k])

    # Part 3 (a): CLIP judge with single captions
    m = keep3[i]                                                       # (pairs in i, 10 captions)
    l = np.broadcast_to(lam[i][:, None], m.shape)[m]                   # each pair's lambda, once per caption
    l_oa = np.broadcast_to(lam_oa[i][:, None], m.shape)[m]
    cm, oa = rank_agreement(gap3[i][m], l, l_oa)
    out["Part 3 rank agreement, CutMix"] = cm
    out["Part 3 rank agreement, OA-CutMix"] = oa
    out["Part 3 rank agreement, difference"] = oa - cm
    out["Part 3 main bird: CLIP sides with OA-CutMix"] = main_bird(p3_a[i][m], l, l_oa)

    # Floor check: extra weight on the hidden bird, above CLIP's weight on an absent bird
    for tag, label in [("species", "species names"), ("cap_a", "captions (a)")]:
        w_mix, w_clean_a, w_clean_b, kp = (floor[f"{tag}_{x}"][i] for x in ["w_mixed", "w_clean_a", "w_clean_b", "keep"])
        col = (lambda x: x[:, None]) if w_mix.ndim == 2 else (lambda x: x)
        a_, b_ = col(ga[i]) & kp, col(gb[i]) & kp
        out[f"Extra weight on hidden A over floor, {label}"] = w_mix[a_].mean() - w_clean_b[a_].mean()
        out[f"Extra weight on hidden B over floor, {label}"] = w_clean_a[b_].mean() - w_mix[b_].mean()

    # Part 4: part ghosts, and how many OA-CutMix misses (bird still partly visible)
    for side, valid, hidden, g, w_cm, w_oa in [("A", valid_a, hidden_a, ga, lam, lam_oa),
                                               ("B", valid_b, hidden_b, gb, 1 - lam, 1 - lam_oa)]:
        v, pg = valid[i], hidden[i] & (w_cm[i] > 0)[:, None]
        missed = pg & ~g[i][:, None]
        out[f"Part 4 part ghosts, captions of {side}"] = pg[v].mean()
        out[f"Part 4 part ghosts missed by OA-CutMix, captions of {side}"] = missed[v].mean()
        out[f"Part 4 OA-CutMix weight on missed part ghosts, captions of {side}"] = \
            np.broadcast_to(w_oa[i][:, None], missed.shape)[missed].mean()
    return out

point = stats(np.arange(n))                            # the actual results, on all pairs
rng = np.random.default_rng(1)                         # fixed seed: same intervals on every run
boot = {name: [] for name in point}
for r in range(1000):
    for name, v in stats(rng.integers(0, n, n)).items():   # n pairs drawn with replacement
        boot[name].append(v)
    if r % 100 == 0:
        print("bootstrap round", r)

def is_pct(name):                                      # show rates and shares as percentages
    return any(w in name for w in ["rate", "Share", "main bird", "part ghosts"]) and "weight" not in name

def fmt(name, v):
    return f"{100 * v:.1f}%" if is_pct(name) else f"{v:.3f}"

rows = ["| Measure | Value | 95% CI |", "|---|---|---|"]
for name, v in point.items():
    lo, hi = np.percentile(boot[name], [2.5, 97.5])    # middle 95% of the 1,000 rounds
    rows.append(f"| {name} | {fmt(name, v)} | {fmt(name, lo)} to {fmt(name, hi)} |")
(ROOT / "results" / "summary.md").write_text(
    "# Ghost captions: key numbers (CLIP ViT-B/16, mask cut-off >= 128)\n\n" + "\n".join(rows) + "\n")
print("\n".join(rows))