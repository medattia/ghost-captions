# Ghost Captions

**Do CutMix's "ghost labels" also appear when the target is a caption?**
A small measurement study that applies CLIP, CutMix and OA-CutMix to bird photos and their human-written captions. No model is trained: a pretrained CLIP is used as a judge.

*Exploratory mini-project by Muhammed Attia. The questions and analysis are my own.*

---

## Background

- **CutMix** (Yun et al., 2019) pastes a box from image B onto image A and splits the label by area: A gets weight $\lambda$ = the share of the picture that still shows A.
- **OA-CutMix** (Nauen et al., 2026) shows that this split often gives weight to an object that is not visible at all (a *ghost label*), and replaces it with a weight based on visible object pixels, $\lambda_{oa} = f_A / (f_A + f_B)$, where $f_A$ is the share of A's object outside the box and $f_B$ the share of B's object inside it.
- **Text-guided training** (e.g. TextTeacher, Nauen et al., 2026) aligns each image with one caption that describes the whole image. When images are mixed, that caption may describe something the box has removed.

## Questions

| | Question |
|---|---|
| Q1 | How often does CutMix give weight to a bird that is not visible? |
| Q2 | When CLIP looks at a mixed picture, does its split between bird A and bird B follow $\lambda$ (area) or $\lambda_{oa}$ (visible bird)? |
| Q3 | Is it the same with captions instead of species names? |
| Q4 | How often does a caption describe only body parts (e.g. "a red crown") that the box has hidden, and does CLIP notice? |

## Setup

- **Data:** CUB-200-2011 test split, 5,794 photos of 200 bird species, with a bird mask per photo (provided by Ryan Farrell), 15 body-part points with visibility flags, and 10 human-written captions per photo (Reed et al., 2016). Captions describe appearance and do not name the species. All photos, masks and points are resized to 224 × 224.
- **Masks:** values come in six levels (0, 51, …, 255 = k/5 × 255). A pixel counts as bird if its value is ≥ 128 (at least 3 of 5 levels); > 0 is reported as a check. The meaning of the levels (likely the number of annotators out of 5) is not documented by the source.
- **Pairs:** each photo A gets a partner B of a different species (fixed seed). One CutMix box per pair: $\lambda \sim U(0,1)$, box side $= 224\sqrt{1-\lambda}$, random center, cut at the edges, $\lambda$ recomputed from the final box.
- **Weights:** $\lambda$ (CutMix) and $\lambda_{oa}$ (OA-CutMix, relative mode, including its rule for missing masks).
- **Judge:** pretrained CLIP ViT-B/16 with OpenAI's weights (`open_clip`, `ViT-B-16-quickgelu`). For text $t_A$, $t_B$ and the mixed picture, with cosine similarities $s_A$, $s_B$ and CLIP's learned scale $k = 100$:
  $$p_A = \frac{1}{1 + e^{-k (s_A - s_B)}}$$
- **Fair-test rule:** a pair is used only if CLIP picks the right text on clean photo A and on clean photo B (97.5% of pairs pass with species names, 62.9% of caption pairs).
- **Uncertainty:** 95% confidence intervals from a bootstrap over pairs (1,000 rounds; a pair's 10 captions stay together).

## Results

All numbers with their 95% intervals are in [`results/summary.md`](results/summary.md).

**1. Ghost labels are common, and worst for small birds.** 21.1% of mixed pictures contain a ghost (Ghost A: A's bird fully covered, 6.0%; Ghost B: the box shows none of B's bird, 15.1%). Over all pairs, 3.8% of the CutMix label goes to birds that are not visible; in Ghost A pairs the hidden bird still gets 0.37 on average.

![Ghost rate by bird size](results/fig1_ghosts_by_size.png)

**2. CLIP's view agrees more with OA-CutMix than with CutMix.**

| CLIP judge | Rank agreement with $\lambda$ | with $\lambda_{oa}$ | Difference [95% CI] | CLIP sides with OA-CutMix when the two disagree on the main bird |
|---|---|---|---|---|
| Species names | 0.721 | 0.776 | 0.055 [0.045, 0.064] | 67.7% |
| Captions (one at a time) | 0.562 | 0.624 | 0.061 [0.052, 0.071] | 65.1% |

**3. With captions, the hidden bird gets about as much weight as a bird that was never there.** CLIP gives a hidden bird's caption 0.15–0.16, but it also gives 0.11 to the caption of a bird that is absent from a clean photo (its "floor"). The extra weight above that floor is small but real (0.049 [0.039, 0.059] for Ghost A, 0.038 [0.032, 0.044] for Ghost B). CutMix, by contrast, gives a hidden A 0.37.

![Weight given to a bird that is not visible](results/fig2_hidden_weight.png)

**4. Ghosts also exist at the level of single words, and OA-CutMix does not catch most of them.** For 30.6% of A's captions and 45.3% of B's captions, every part the caption names is hidden after mixing. In most of these cases part of the bird is still visible, so OA-CutMix still gives the caption weight (about 0.3). CLIP's whole-picture vector barely notices: comparing captions within the same mixed picture, those whose parts are hidden lose no more similarity than the others (difference 0.000 for A's captions; −0.002 for B's, in 56% of pairs).

![Part ghosts](results/fig3_part_ghosts.png)

## What this suggests (my reading)

- An area-weighted caption target inherits CutMix's ghosts. Weighting by the visible object, as OA-CutMix does for labels, matches what CLIP sees more closely.
- A bird-level correction cannot fix word-level ghosts: a caption can describe only hidden parts while the bird is still partly visible.
- A single whole-image vector (like CLIP's, or a [CLS]-level text head) cannot see these word-level mismatches; region-level signal, for example from patch tokens, would be needed.

## Limitations

- CLIP is a judge, not ground truth. It is very confident (k = 100), it may use background cues, and it is not known which photos it saw in training (CUB images also overlap with ImageNet).
- CUB has one labeled bird per photo; scenes with many objects may behave differently.
- Part visibility uses single part points, not part regions, and captions are matched to parts with a simple word list (96.7% of captions name at least one visible part).
- One random set of pairs and boxes (fixed seed); the bootstrap covers the choice of pairs but not other seeds.
- This study measures training *targets*, not their effect on training.

## Reproduce

**1. Environment** (tested on Windows, Python 3.14, an RTX 2050 with 4 GB):
```
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install open_clip_torch numpy scipy matplotlib pillow
```

**2. Data**, unpacked into `data/`:
- CUB-200-2011 images and annotations: https://data.caltech.edu/records/20098
- Segmentations: https://data.caltech.edu/records/20097
- Captions (Reed et al., 2016), birds archive linked from https://github.com/reedscot/cvpr2016 (uses the `text_c10` folder)

**3. Run, in order:**
```
python src/check_data.py       # check that all files are there
python src/prepare_data.py     # test photos, masks and part points at 224 x 224
python src/make_pairs.py       # CutMix pairs, lambda and lambda_oa, ghost flags
python src/part1_ghosts.py     # Q1
python src/clip_features.py    # CLIP vectors of clean photos, fair-test rule
python src/part2_species.py    # Q2 (encodes the mixed pictures, about 4 min)
python src/part3_captions.py   # Q3
python src/part3_floor.py      # Q3, floor check
python src/part4_parts.py      # Q4
python src/summary.py          # results table with bootstrap intervals
python src/figures.py          # figures
```
`python src/show_example.py <photo number>` draws one photo with its mask and part points.

## Repository layout

```
src/        all code (cutmix.py holds the CutMix and OA-CutMix rules)
results/    tables, text outputs and figures
data/       CUB files and saved arrays (not tracked by Git)
```

## References

- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). ICML 2021. [arXiv:2103.00020](https://arxiv.org/abs/2103.00020)
- Yun et al. *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features.* ICCV 2019. [arXiv:1905.04899](https://arxiv.org/abs/1905.04899)
- Nauen, Frolov, Raue, Moser, Dengel. *OA-CutMix: Correcting the Label Bias of CutMix.* ICANN 2026. [arXiv:2606.04820](https://arxiv.org/abs/2606.04820)
- Nauen et al. *TextTeacher: What Can Language Teach About Images?* TMLR 2026. [arXiv:2605.22098](https://arxiv.org/abs/2605.22098)
- Wah, Branson, Welinder, Perona, Belongie. *The Caltech-UCSD Birds-200-2011 Dataset.* Technical Report CNS-TR-2011-001, Caltech, 2011.
- Reed, Akata, Lee, Schiele. *Learning Deep Representations of Fine-Grained Visual Descriptions.* CVPR 2016. [arXiv:1605.05395](https://arxiv.org/abs/1605.05395)
