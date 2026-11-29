"""
For each of the 5,794 test photos:
  - resize the photo to 224 x 224 (squash, no crop),
  - resize its bird mask the same way, keeping the 6 mask levels exact,
  - move its 15 part points to their new positions.
Everything is saved in one file: data/cub_test_224.npz
"""

from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CUB = ROOT / "data" / "CUB_200_2011"
SEG = ROOT / "data" / "segmentations"
OUT = ROOT / "data" / "cub_test_224.npz"
S = 224   # final size in pixels 

# 1. Which photos: keep the test split
# ---------------------------------------------------------------
# images.txt line:            "<photo id> <path>"     e.g. "1 001.Black_footed_Albatross/Black_Footed_Albatross_0046_18.jpg"
# image_class_labels.txt line: "<photo id> <species id>"
# train_test_split.txt line:   "<photo id> <1 = train, 0 = test>"
# The files count from 1; Python counts from 0, hence the "- 1"

names = [l.split(" ", 1)[1] for l in (CUB / "images.txt").read_text().splitlines()]
labels = [int(l.split()[1]) - 1 for l in (CUB / "image_class_labels.txt").read_text().splitlines()]
is_train = [l.split()[1] == "1" for l in (CUB / "train_test_split.txt").read_text().splitlines()]
test_ids = [i for i in range(len(names)) if not is_train[i]]
class_names = [l.split(" ", 1)[1] for l in (CUB / "classes.txt").read_text().splitlines()]
print("test photos:", len(test_ids))

# Part points for ALL photos in one table: 11,788 photos x 15 parts x (x, y, visible).
# part_locs.txt line: "<photo id> <part id> <x> <y> <visible>"
# Hidden parts are stored as x = 0, y = 0, visible = 0.

parts = np.zeros((len(names), 15, 3), dtype=np.float32)   # for each photo, each part: x, y, visible
for l in (CUB / "parts" / "part_locs.txt").read_text().splitlines():
    img, part, x, y, v = l.split()
    parts[int(img) - 1, int(part) - 1] = (float(x), float(y), float(v))

# Resize photos, masks and part points
n = len(test_ids)
photos = np.zeros((n, S, S, 3), dtype=np.uint8)
masks = np.zeros((n, S, S), dtype=np.uint8)
points = np.zeros((n, 15, 3), dtype=np.float32)
mismatch = 0

for k, i in enumerate(test_ids):
    # Squash to 224 x 224 with a smooth resize (BICUBIC, as in CLIP's preprocessing).
    # Convert("RGB") gives grayscale photos 3 color channels too.
    img = Image.open(CUB / "images" / names[i]).convert("RGB")
    W, H = img.size                                    # width, height
    photos[k] = np.array(img.resize((S, S), Image.Resampling.BICUBIC))

    # Same path as the photo, but .png. NEAREST copies the closest old pixel,
    # So no new in-between values are created. The cut-off (>= 128) is applied later.

    m = Image.open((SEG / names[i]).with_suffix(".png")).convert("L")
    mismatch += m.size != img.size
    masks[k] = np.array(m.resize((S, S), Image.Resampling.NEAREST))


    # Scale x by 224/width and y by 224/height.
    # Hidden points (0, 0, visible = 0) stay at 0 and stay hidden.

    p = parts[i].copy()
    p[:, 0] *= S / W                                 
    p[:, 1] *= S / H                                  
    points[k] = p

    if k % 1000 == 0:            # progress message every 1,000 photos
        print(k, "/", n)




# Save everything in one file, then check
np.savez(OUT, photos=photos, masks=masks, points=points,
         labels=np.array([labels[i] for i in test_ids]),   # species of each photo (0-199)
         names=np.array([names[i] for i in test_ids]),     # original file path of each photo
         ids=np.array(test_ids) + 1,                       # original CUB photo id (from 1)
         class_names=np.array(class_names))                # the 200 species names

print("mask/photo size mismatches:", mismatch)            # expected: 0
print("mask values after resize:", np.unique(masks))      # expected: [0 51 102 153 204 255]
print("saved:", OUT.name, round(OUT.stat().st_size / 1e6), "MB")   # expected: about 1,160 MB