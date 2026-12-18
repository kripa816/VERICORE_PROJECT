import os, glob, time, random
import numpy as np, tensorflow as tf
from PIL import Image

PROC = r"D:\VERICORE PROJECT\processed"
MD = r"D:\VERICORE PROJECT\model"
L = tf.keras.layers
random.seed(42)

model = tf.keras.models.load_model(os.path.join(MD, "currency_model.keras"))

# inference-only model (no augmentation / dropout)
rescale = next(l for l in model.layers if isinstance(l, L.Rescaling))
base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
gap = next(l for l in model.layers if isinstance(l, L.GlobalAveragePooling2D))
dense = next(l for l in model.layers if isinstance(l, L.Dense))
inp = tf.keras.Input((224, 224, 3))
x = gap(base(rescale(inp), training=False))
infer = tf.keras.Model(inp, dense(x))

def load(path):
    return np.asarray(Image.open(path).convert("RGB").resize((224, 224)), dtype=np.float32)

calib = random.sample(glob.glob(os.path.join(PROC, "train", "*", "*.jpg")), 200)
def rep():
    for f in calib:
        yield [load(f)[None]]

conv = tf.lite.TFLiteConverter.from_keras_model(infer)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
tfl = conv.convert()

out_path = os.path.join(MD, "currency_model_int8.tflite")
open(out_path, "wb").write(tfl)
print(f"\nTFLite size: {len(tfl)/1e6:.2f} MB")

# evaluate on the test split
interp = tf.lite.Interpreter(model_path=out_path)
interp.allocate_tensors()
i_in, i_out = interp.get_input_details()[0], interp.get_output_details()[0]

files, labels = [], []
for lab, name in [(0, "fake"), (1, "real")]:
    for f in glob.glob(os.path.join(PROC, "test", name, "*.jpg")):
        files.append(f); labels.append(lab)
labels = np.array(labels)

probs, times = [], []
for f in files:
    a = load(f)[None]
    t = time.perf_counter()
    interp.set_tensor(i_in["index"], a)
    interp.invoke()
    times.append((time.perf_counter() - t) * 1000)
    probs.append(float(interp.get_tensor(i_out["index"])[0][0]))
probs = np.array(probs)

print(f"TFLite INT8 test accuracy: {((probs >= .5) == labels).mean():.4f}")
print(f"Avg inference time on this laptop CPU: {np.mean(times[5:]):.1f} ms/image")

kp = infer.predict(np.stack([load(f) for f in files]), batch_size=32, verbose=0).ravel()
print(f"Keras float test accuracy: {((kp >= .5) == labels).mean():.4f}")