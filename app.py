import threading
import base64
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
from flask import Flask, request, jsonify, render_template_string

MODEL = r"D:\VERICORE PROJECT\model\currency_model_int8.tflite"
LOW, HIGH = 0.50, 0.80      # FAKE if p < LOW, REAL if p >= HIGH, else UNCERTAIN      # FAKE if p < LOW, REAL if p >= HIGH, else UNCERTAIN

interp = tf.lite.Interpreter(model_path=MODEL)
interp.allocate_tensors()
I_IN, I_OUT = interp.get_input_details()[0], interp.get_output_details()[0]
lock = threading.Lock()


def prob_real(rgb224):
    with lock:
        interp.set_tensor(I_IN["index"], rgb224.astype(np.float32)[None])
        interp.invoke()
        return float(interp.get_tensor(I_OUT["index"])[0][0])


def order_pts(p):
    s, d = p.sum(1), np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], np.float32)


def crop_note(bgr):
    """Optional: find the note boundary and 4-point perspective warp. Not used by the app now."""
    h, w = bgr.shape[:2]
    sc = 600 / max(h, w)
    small = cv2.resize(bgr, None, fx=sc, fy=sc)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(g, 50, 150), None, iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(c) > 0.25 * small.shape[0] * small.shape[1]:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            pts = approx.reshape(4, 2) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(c))
            pts = order_pts(pts.astype(np.float32))
            if np.linalg.norm(pts[3] - pts[0]) > np.linalg.norm(pts[1] - pts[0]):
                pts = pts[[1, 2, 3, 0]]
            M = cv2.getPerspectiveTransform(pts / sc, np.float32([[0, 0], [223, 0], [223, 223], [0, 223]]))
            return cv2.warpPerspective(bgr, M, (224, 224)), True
    return cv2.resize(bgr, (224, 224)), False


def speak_local(text):
    def run():
        try:
            import pyttsx3
            e = pyttsx3.init()
            e.say(text)
            e.runAndWait()
        except Exception as ex:
            print("TTS error:", ex)
    threading.Thread(target=run, daemon=True).start()


app = Flask(__name__)

PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vericore - Fake Currency Check</title>
<style>
body{font-family:system-ui;max-width:520px;margin:20px auto;padding:0 14px;text-align:center}
button,input{font-size:18px;margin:8px 0}
img{max-width:100%;border-radius:8px}
#res{font-size:24px;font-weight:700;margin-top:14px;padding:14px;border-radius:10px}
.REAL{background:#d6f5dd;color:#146c2e}.FAKE{background:#fbd8d8;color:#9b1c1c}.UNCERTAIN{background:#fff0c2;color:#7a5b00}
</style></head><body>
<h2>Smart Fake Currency Identification</h2>
<p>Photograph the note flat on a plain background, filling the frame, or upload an image.</p>
<input type="file" id="f" accept="image/*" capture="environment"><br>
<img id="prev"><br>
<button onclick="check()">Check note</button>
<div id="res"></div>
<p id="what" style="display:none">Image the model analysed:</p>
<img id="crop" width="224" style="display:none">
<script>
document.getElementById('f').onchange=e=>{
  document.getElementById('prev').src=URL.createObjectURL(e.target.files[0]);};
async function check(){
  const f=document.getElementById('f').files[0]; if(!f){alert('Choose an image first');return;}
  const fd=new FormData(); fd.append('image',f);
  const r=await (await fetch('/predict',{method:'POST',body:fd})).json();
  const el=document.getElementById('res');
  el.className=r.label; el.innerText=r.message;
  if(r.crop){const c=document.getElementById('crop'); c.src='data:image/jpeg;base64,'+r.crop;
    c.style.display='inline'; document.getElementById('what').style.display='block';}
  if(r.speak_in_browser){speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance(r.speech));}
}
</script></body></html>"""


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/predict", methods=["POST"])
def predict():
    data = np.frombuffer(request.files["image"].read(), np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(label="UNCERTAIN", message="Could not read the image", speech="Could not read the image",
                       crop="", speak_in_browser=False)

    # same preprocessing as training: whole image, plain resize to 224x224
    rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb224 = np.asarray(Image.fromarray(rgb_full).resize((224, 224), Image.LANCZOS))
    p = prob_real(rgb224)

    if p >= HIGH:
        label, msg = "REAL", f"Note appears genuine. Confidence {p*100:.0f} percent."
    elif p < LOW:
        label, msg = "FAKE", f"Warning! Note appears counterfeit. Confidence {(1-p)*100:.0f} percent."
    else:
        label, msg = "UNCERTAIN", "Could not verify this note. Please scan again in better light, or check it manually."
    shown = msg + f" (score {p:.2f})"

    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb224, cv2.COLOR_RGB2BGR))
    local = request.remote_addr in ("127.0.0.1", "::1")
    if local:
        speak_local(msg)            # offline pyttsx3 voice on the laptop
    return jsonify(label=label, message=shown, speech=msg,
                   crop=base64.b64encode(buf).decode(), speak_in_browser=not local)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, threaded=True)