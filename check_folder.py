import os, sys, numpy as np
from PIL import Image, ImageOps
sys.path.insert(0, r"D:\VERICORE PROJECT")
import app

FOLDER = r"D:\VERICORE PROJECT\test_uploads"
rows = []
print(f"{'file':40} {'p_real':>7}  decision")
for f in sorted(os.listdir(FOLDER)):
    try:
        im = ImageOps.exif_transpose(Image.open(os.path.join(FOLDER, f))).convert("RGB")
    except Exception as e:
        print(f"{f[:40]:40}  could not open ({type(e).__name__})")
        continue
    p = app.prob_real(np.asarray(im.resize((224, 224), Image.LANCZOS), np.float32))
    dec = "REAL" if p >= app.HIGH else ("FAKE" if p < app.LOW else "UNCERTAIN")
    rows.append((f, p, dec))
    print(f"{f[:40]:40} {p:7.3f}  {dec}")

print("\n== Summary (needs file names starting with 'real' or 'fake') ==")
for truth in ["real", "fake"]:
    r = [x for x in rows if x[0].lower().startswith(truth)]
    if r:
        d = [x[2] for x in r]
        print(f"{truth}: n={len(r)}  REAL={d.count('REAL')}  FAKE={d.count('FAKE')}  UNCERTAIN={d.count('UNCERTAIN')}")