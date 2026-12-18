import os, sys, random
import numpy as np, pandas as pd, cv2
from PIL import Image
sys.path.insert(0, r"D:\VERICORE PROJECT")
import app                      # reuses the app's crop_note() and prob_real()

PROC = r"D:\VERICORE PROJECT\processed"
man = pd.read_csv(os.path.join(PROC, "manifest.csv"), encoding="cp1252",
                  usecols=["source", "split", "label"])
test = man[man.split == "test"]
HI = 0.85

for label in ["fake", "real"]:
    sub = test[test.label == label].sample(min(150, (test.label == label).sum()), random_state=1)
    plain_real = crop_real = warped = n = 0
    for path in sub.source:
        try:
            im = Image.open(path).convert("RGB")
        except Exception:
            continue
        n += 1
        plain = np.asarray(im.resize((224, 224), Image.LANCZOS), np.float32)
        p1 = app.prob_real(plain)
        bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        crop, ok = app.crop_note(bgr)
        p2 = app.prob_real(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        plain_real += p1 >= HI
        crop_real += p2 >= HI
        warped += ok
    print(f"\n{label.upper()} images tested: {n}")
    print(f"  accepted as REAL with plain resize : {plain_real/n:.1%}")
    print(f"  accepted as REAL with app crop/warp: {crop_real/n:.1%}")
    print(f"  crop/warp succeeded on             : {warped/n:.1%}")