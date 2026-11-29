import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CUB, SEG, TXT = ROOT / "data" / "CUB_200_2011", ROOT / "data" / "segmentations", ROOT / "data" / "text_c10"
OUT = ROOT / "results"

idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # photo number, 1 to 11788

names = [l.split(" ", 1)[1] for l in (CUB / "images.txt").read_text().splitlines()]
name = names[idx - 1]
part_names = [l.split(" ", 1)[1] for l in (CUB / "parts" / "parts.txt").read_text().splitlines()]

points = []
for line in (CUB / "parts" / "part_locs.txt").read_text().splitlines():
    img_id, part_id, x, y, vis = line.split()
    if int(img_id) == idx:
        points.append((part_names[int(part_id) - 1], float(x), float(y), int(vis)))

photo = np.array(Image.open(CUB / "images" / name).convert("RGB"))
mask = np.array(Image.open((SEG / name).with_suffix(".png")).convert("L"))
captions = (TXT / name).with_suffix(".txt").read_text(encoding="utf-8", errors="replace").splitlines()

print("photo:", name)
print("photo size:", photo.shape, "  mask size:", mask.shape)
print("mask values:", np.unique(mask))
print("bird share of photo:", round(float((mask > 0).mean()), 3))
for p, x, y, v in points:
    print(f"{p:11s} x={x:6.1f} y={y:6.1f} visible={v}")


fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].imshow(photo)
for p, x, y, v in points:
    if v:
        ax[0].plot(x, y, "o", color="yellow", markersize=5)
        ax[0].text(x + 3, y - 3, p, color="yellow", fontsize=7)
ax[0].set_title("photo + visible part points")
ax[1].imshow(photo)
ax[1].imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.5)
ax[1].set_title("photo + bird mask")
for a in ax:
    a.axis("off")
fig.suptitle(name.split("/")[0] + "\n" + captions[0], fontsize=9)
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / f"example_{idx}.png", dpi=120, bbox_inches="tight")
plt.show()