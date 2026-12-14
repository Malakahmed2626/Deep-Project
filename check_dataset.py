from pathlib import Path
from collections import Counter
from PIL import Image
import imagehash

SPLIT_ROOT = Path(r"D:\task1\dataset_split")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ["train", "val", "test"]

hashes_by_split = {}
for s in SPLITS:
    counts = Counter()
    hashes = set()
    for p in (SPLIT_ROOT / s).rglob("*"):
        if p.suffix.lower() not in EXTS:
            continue
        counts[p.parent.name] += 1
        with Image.open(p) as im:
            hashes.add(str(imagehash.phash(im.convert("RGB"))))
    hashes_by_split[s] = hashes
    print(f"\n[{s}] total={sum(counts.values())}, classes={len(counts)}")
    for cls, n in sorted(counts.items()):
        print(f"  {cls}: {n}")

print("\nExact pHash overlaps:")
print("  train & val :", len(hashes_by_split["train"] & hashes_by_split["val"]))
print("  train & test:", len(hashes_by_split["train"] & hashes_by_split["test"]))
print("  val & test  :", len(hashes_by_split["val"] & hashes_by_split["test"]))