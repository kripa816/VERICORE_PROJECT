import os, numpy as np, pandas as pd, tensorflow as tf
from PIL import Image

PROC = r"D:\VERICORE PROJECT\processed"
MD = r"D:\VERICORE PROJECT\model"
LO, HI = 0.50, 0.80      # FAKE if p<LO, REAL if p>=HI, else UNCERTAIN

man = pd.read_csv(os.path.join(PROC, "manifest.csv"), encoding="latin-1",
                  usecols=["split", "label", "denom", "file"])
man["denom"] = man["denom"].astype(str)

interp = tf.lite.Interpreter(model_path=os.path.join(MD, "currency_model_int8.tflite"))
interp.allocate_tensors()
i_in, i_out = interp.get_input_details()[0], interp.get_output_details()[0]

def run(split):
    df = man[man.split == split].reset_index(drop=True)
    probs = []
    for r in df.itertuples():
        a = np.asarray(Image.open(os.path.join(PROC, split, r.label, r.file)).convert("RGB"), np.float32)[None]
        interp.set_tensor(i_in["index"], a)
        interp.invoke()
        probs.append(float(interp.get_tensor(i_out["index"])[0][0]))
    df["p"] = probs
    df["y"] = (df.label == "real").astype(int)
    return df

val, test = run("val"), run("test")

print("== TFLite sweep on VALIDATION (two-way) ==")
for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
    pred = (val.p >= t).astype(int)
    fr = (pred[val.y == 0] == 0).mean()
    rr = (pred[val.y == 1] == 1).mean()
    print(f"t={t:.2f}  fake_recall={fr:.3f}  real_recall={rr:.3f}")

def three_way(df, name):
    d = df.copy()
    d["dec"] = np.where(d.p >= HI, "REAL", np.where(d.p < LO, "FAKE", "UNCERTAIN"))
    print(f"\n== {name}: app decisions (FAKE<{LO}, REAL>={HI}) ==")
    print(pd.crosstab(d.label, d.dec))
    fk = d[d.label == "fake"]
    rl = d[d.label == "real"]
    print(f"fake notes accepted as REAL : {(fk.dec=='REAL').sum()} / {len(fk)}  ({(fk.dec=='REAL').mean():.1%})")
    print(f"fake notes caught as FAKE   : {(fk.dec=='FAKE').sum()} / {len(fk)}  ({(fk.dec=='FAKE').mean():.1%})")
    print(f"fake notes sent to UNCERTAIN: {(fk.dec=='UNCERTAIN').sum()} / {len(fk)}")
    print(f"real notes rejected as FAKE : {(rl.dec=='FAKE').sum()} / {len(rl)}")
    print(f"real notes sent to UNCERTAIN: {(rl.dec=='UNCERTAIN').sum()} / {len(rl)}")
    return d

three_way(val, "VALIDATION")
t = three_way(test, "TEST")

print("\nFake test notes accepted as REAL, by denomination:")
print(t[(t.label == "fake") & (t.dec == "REAL")].groupby("denom").size().to_string())