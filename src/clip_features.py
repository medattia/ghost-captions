"""
Load a pretrained CLIP, encode the 200 species prompts and the 5,794 clean test photos,
and apply the fair-test rule (species names) to every CutMix pair.

Writes data/clip_<model>.npz with the text vectors, image vectors and fair-test result.
"""
import time
from pathlib import Path
import numpy as np
import torch
import open_clip
from PIL import Image

MODEL = "ViT-B-16-quickgelu"        
ROOT = Path(__file__).resolve().parent.parent
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load CLIP. "preprocess" is CLIP's own picture preparation (resize, center crop, color normalization).
# Our photos are already 224 x 224, so the resize and crop change nothing; only the colors are normalized.
model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained="openai")
tokenizer = open_clip.get_tokenizer(MODEL)          # turns sentences into the word pieces CLIP reads
model = model.to(device).eval()                     # eval(): use the model, don't train it
k = model.logit_scale.exp().item()                  # CLIP's learned scale
print("model:", MODEL, "| device:", device, "| learned scale k =", round(k, 2))

# Text vectors: one prompt per species, e.g. "001.Black_footed_Albatross" -> "Black footed Albatross"
data = np.load(ROOT / "data" / "cub_test_224.npz")
labels = data["labels"]
species = [c.split(".", 1)[1].replace("_", " ") for c in data["class_names"]]
prompts = [f"a photo of a {s}, a type of bird." for s in species]

with torch.no_grad():                               # no gradients: we only use the model
    t = model.encode_text(tokenizer(prompts).to(device))
    text_vec = (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()   # length 1, so dot product = cosine


# Image vectors for the clean photos, 64 at a time, with timing
photos = data["photos"]
img_vec = np.zeros((len(photos), text_vec.shape[1]), dtype=np.float32)
start = time.time()
with torch.no_grad():
    for s in range(0, len(photos), 64):
        batch = torch.stack([preprocess(Image.fromarray(p)) for p in photos[s:s + 64]]).to(device)
        v = model.encode_image(batch)
        img_vec[s:s + 64] = (v / v.norm(dim=-1, keepdim=True)).cpu().numpy()
seconds = time.time() - start
print(f"encoded {len(photos)} photos in {seconds:.1f} s ({1000 * seconds / len(photos):.1f} ms per photo)")

# How well does CLIP know these birds? Pick the best of all 200 species for each clean photo.
sim = img_vec @ text_vec.T                          # cosine of every photo with every species prompt
print(f"200-species accuracy on clean photos: {100 * (sim.argmax(axis=1) == labels).mean():.1f}%")


# Fair-test rule: on photo A alone, A's name must beat B's name; on photo B alone, B's must beat A's.
pairs = np.load(ROOT / "data" / "pairs.npz")
b = pairs["b_idx"]
a = np.arange(len(b))
ok_a = sim[a, labels[a]] > sim[a, labels[b]]
ok_b = sim[b, labels[b]] > sim[b, labels[a]]
fair = ok_a & ok_b
print(f"fair-test (species names): {fair.sum()} of {len(fair)} pairs pass ({100 * fair.mean():.1f}%)")

np.savez(ROOT / "data" / f"clip_{MODEL}.npz", text_vec=text_vec, img_vec=img_vec, fair_species=fair, k=k)