import os, numpy as np, pandas as pd, tensorflow as tf
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROC = r"D:\VERICORE PROJECT\processed"
MD = r"D:\VERICORE PROJECT\model"
model = tf.keras.models.load_model(os.path.join(MD, "currency_model.keras"))
man = pd.read_csv(os.path.join(PROC, "manifest.csv"), encoding="latin-1",
                  usecols=["split", "label", "denom", "file"])
man["denom"] = man["denom"].astype(str)

def predict(split):
    df = man[man.split == split].reset_index(drop=True)
    paths = [os.path.join(PROC, split, r.label, r.file) for r in df.itertuples()]
    probs = []
    for i in range(0, len(paths), 32):
        batch = np.stack([np.asarray(Image.open(p).convert("RGB"), np.float32) for p in paths[i:i+32]])
        probs.extend(model.predict(batch, verbose=0).ravel())
    df["p_real"] = probs
    df["y"] = (df.label == "real").astype(int)     # fake=0, real=1
    return df

val, test = predict("val"), predict("test")

def metrics(df, t):
    pred = (df.p_real >= t).astype(int)
    fake = df.y == 0
    real = df.y == 1
    return dict(t=round(t, 2),
                acc=(pred == df.y).mean(),
                fake_recall=(pred[fake] == 0).mean(),
                real_recall=(pred[real] == 1).mean())

sweep = pd.DataFrame([metrics(val, t) for t in np.arange(0.40, 0.995, 0.025)])
print("\n== Threshold sweep on VALIDATION ==")
print(sweep.round(3).to_string(index=False))

# choose: smallest threshold with fake recall >= 0.95 on val (keeps real recall as high as possible)
ok = sweep[sweep.fake_recall >= 0.95]
T = float(ok.iloc[0].t) if len(ok) else float(sweep.sort_values("fake_recall").iloc[-1].t)
print(f"\nChosen threshold (from validation): {T}")
T = 0.75

for name, t in [("default 0.50", 0.5), (f"chosen {T}", T)]:
    pred = (test.p_real >= t).astype(int)
    print(f"\n== TEST with threshold {name} ==")
    print(confusion_matrix(test.y, pred))
    print(classification_report(test.y, pred, target_names=["fake", "real"], digits=3))

# where do the default-threshold misses come from?
miss = test[(test.y == 0) & (test.p_real >= 0.5)]
print("\nMissed fakes by denomination (threshold 0.5):")
print(miss.groupby("denom").size().to_string())
print("\nFake test counts by denomination:")
print(test[test.y == 0].groupby("denom").size().to_string())

# save confusion matrix picture for the report
pred = (test.p_real >= T).astype(int)
cm = confusion_matrix(test.y, pred)
fig, ax = plt.subplots(figsize=(4, 4))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1]); ax.set_xticklabels(["fake", "real"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["fake", "real"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Test confusion matrix (t={T})")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(MD, "confusion_matrix.png"), dpi=150)

# save wrong predictions to eyeball
bad = test[(pred != test.y)]
bad.to_csv(os.path.join(MD, "test_errors.csv"), index=False)
print("\nSaved confusion_matrix.png and test_errors.csv in", MD)
with open(os.path.join(MD, "threshold.txt"), "w") as f:
    f.write(str(T))