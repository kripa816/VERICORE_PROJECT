import os, csv, random
from collections import defaultdict
from PIL import Image
import numpy as np

BASE = r"D:\VERICORE PROJECT"
SRC = os.path.join(BASE, "data", "data")
OUT = os.path.join(BASE, "processed")
SIZE = 224
DENOMS = ["10", "20", "50", "100", "200", "500", "2000"]
random.seed(42)

def dhash(img):
    g = img.convert("L").resize((9, 8), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)

def group_similar(hashes, thr=2):
    n = len(hashes)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if (hashes[i] ^ hashes[j]).bit_count() <= thr:
                parent[find(i)] = find(j)
    g = defaultdict(list)
    for i in range(n):
        g[find(i)].append(i)
    return list(g.values())

# Pass 1: hash every readable image
strata = defaultdict(list)   # (label, denom) -> [(path, hash)]
skipped = []
for label in ["real", "fake"]:
    for d in DENOMS:
        folder = os.path.join(SRC, label, d)
        for f in sorted(os.listdir(folder)):
            p = os.path.join(folder, f)
            try:
                with Image.open(p) as im:
                    strata[(label, d)].append((p, dhash(im.convert("RGB"))))
            except Exception as e:
                skipped.append((p, str(e)[:60]))

print("Skipped:", len(skipped))
for s in skipped: print("  ", s)

# Pass 2: split by groups, save processed images
rows = []
counters = defaultdict(int)
for (label, d), lst in strata.items():
    groups = group_similar([h for _, h in lst])
    random.shuffle(groups)
    print(f"{label} {d}: {len(lst)} images -> {len(groups)} groups, largest={max(len(g) for g in groups)}")
    total, seen = len(lst), 0
    for g in groups:
        frac = seen / total
        split = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")
        seen += len(g)
        for i in g:
            path = lst[i][0]
            os.makedirs(os.path.join(OUT, split, label), exist_ok=True)
            counters[(split, label)] += 1
            name = f"{label}_{d}_{counters[(split, label)]:05d}.jpg"
            with Image.open(path) as im:
                im.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS).save(
                    os.path.join(OUT, split, label, name), "JPEG", quality=90)
            rows.append([path, split, label, d, name])

with open(os.path.join(OUT, "manifest.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "split", "label", "denom", "file"])
    w.writerows(rows)

print("\nFinal counts:")
for k in sorted(counters): print(k, counters[k])