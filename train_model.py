import os, json, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix

PROC = r"D:\VERICORE PROJECT\processed"
OUT = r"D:\VERICORE PROJECT\model"
os.makedirs(OUT, exist_ok=True)
IMG, BS = (224, 224), 32
AUTO = tf.data.AUTOTUNE

def degrade(img, y):
    """Simulate phone/shop conditions: low resolution, JPEG artifacts, color shifts."""
    s = tf.random.uniform([], 96, 224, dtype=tf.int32)
    img = tf.image.resize(img, [s, s])
    img = tf.image.resize(img, IMG)
    img = tf.cast(tf.clip_by_value(img, 0, 255), tf.uint8)
    img = tf.image.random_jpeg_quality(img, 30, 95)
    img = tf.cast(img, tf.float32) / 255.0
    img = tf.image.random_saturation(img, 0.6, 1.4)
    img = tf.image.random_hue(img, 0.04)
    return tf.clip_by_value(img, 0, 1) * 255.0, y

def load(split, train):
    ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(PROC, split), image_size=IMG, batch_size=None,
        label_mode="binary", class_names=["fake", "real"], shuffle=train, seed=42)
    if train:
        ds = ds.shuffle(2000).map(degrade, num_parallel_calls=AUTO)
    return ds.batch(BS).prefetch(AUTO)

train, val, test = load("train", True), load("val", False), load("test", False)

n_fake = len(os.listdir(os.path.join(PROC, "train", "fake")))
n_real = len(os.listdir(os.path.join(PROC, "train", "real")))
tot = n_fake + n_real
class_weight = {0: tot / (2 * n_fake), 1: tot / (2 * n_real)}
print("train fake/real:", n_fake, n_real, "class weights:", class_weight)

aug = tf.keras.Sequential([
    layers.RandomRotation(0.1), layers.RandomZoom(0.15),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomBrightness(0.3), layers.RandomContrast(0.3)])

base = MobileNetV2(input_shape=IMG + (3,), include_top=False, weights="imagenet")
base.trainable = False

inp = layers.Input(IMG + (3,))
x = aug(inp)
x = layers.Rescaling(1 / 127.5, offset=-1)(x)
x = layers.GaussianNoise(0.05)(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inp, out)

ckpt = os.path.join(OUT, "currency_model.keras")
cbs = [tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True),
       tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)]

model.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=6, class_weight=class_weight, callbacks=cbs)

base.trainable = True
for l in base.layers[:-30]:
    l.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-5), "binary_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=5, class_weight=class_weight, callbacks=cbs)

model = tf.keras.models.load_model(ckpt)
y_true = np.concatenate([y.numpy().ravel() for _, y in test]).astype(int)
y_prob = model.predict(test).ravel()
y_pred = (y_prob >= 0.5).astype(int)
print(classification_report(y_true, y_pred, target_names=["fake", "real"], digits=3))
print(confusion_matrix(y_true, y_pred))