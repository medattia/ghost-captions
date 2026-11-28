from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
CUB = DATA / "CUB_200_2011"
SEG = DATA / "segmentations"
TXT = DATA / "text_c10"

# 1. Photos, split, classes
lines = (CUB / "images.txt").read_text().splitlines()
names = [line.split(" ", 1)[1] for line in lines]
print("photos listed:", len(names))
print("photo files missing:", sum(not (CUB / "images" / n).exists() for n in names))

split = [line.split()[1] for line in (CUB / "train_test_split.txt").read_text().splitlines()]
print("train / test:", split.count("1"), "/", split.count("0"))
print("classes:", len((CUB / "classes.txt").read_text().splitlines()))

# 2. Part points
parts = (CUB / "parts" / "parts.txt").read_text().splitlines()
print("parts:", len(parts), [p.split(" ", 1)[1] for p in parts])
n_points = len((CUB / "parts" / "part_locs.txt").read_text().splitlines())
print("part points:", n_points, "(expected", 15 * len(names), ")")

# 3. Masks
print("masks missing:", sum(not (SEG / n).with_suffix(".png").exists() for n in names))

# 4. Captions
counts, missing = [], 0
for n in names:
    f = (TXT / n).with_suffix(".txt")
    if not f.exists():
        missing += 1
        continue
    caps = [c for c in f.read_text(encoding="utf-8", errors="replace").splitlines() if c.strip()]
    counts.append(len(caps))
print("caption files missing:", missing)
print("captions per photo: min", min(counts), "max", max(counts))

# 5. One example
print("\nexample:", names[0])
print((TXT / names[0]).with_suffix(".txt").read_text(encoding="utf-8", errors="replace"))