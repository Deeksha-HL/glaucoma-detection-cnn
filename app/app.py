"""
FastAPI backend for Glaucoma Detection.
Run locally with:  python -m uvicorn app:app --reload
Then open index.html in your browser to use the demo.
"""

import io
import base64
from datetime import datetime
from typing import List

import numpy as np
import tensorflow as tf
import cv2
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from PIL import Image

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader

IMG_SIZE = 224
MODEL_PATH = "glaucoma_model.keras"

app = FastAPI(title="Glaucoma Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = tf.keras.models.load_model(MODEL_PATH)

# tf.keras.utils.image_dataset_from_directory sorts class folders alphabetically.
# For folders "glaucoma" and "normal", index 0 = glaucoma, index 1 = normal.
CLASS_NAMES = ["glaucoma", "normal"]


# ---------------------------------------------------------------------------
# Grad-CAM setup (built once at startup, reused per request)
# ---------------------------------------------------------------------------

def _find_efficientnet_submodel(keras_model):
    for layer in keras_model.layers:
        if "efficientnet" in layer.name.lower():
            return layer
    raise ValueError("Could not find an EfficientNet submodel inside the loaded model.")


def _find_last_conv_layer(keras_layer):
    for layer in reversed(keras_layer.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("No Conv2D layer found in the submodel.")


_efficientnet = _find_efficientnet_submodel(model)
_last_conv_name = _find_last_conv_layer(_efficientnet)

# Self-contained feature model built ONLY from the nested EfficientNet
# submodel's own input/output. We deliberately avoid spanning the outer
# model + nested submodel in a single tf.keras.Model(...) call — after a
# .keras save/load round-trip, Keras 3 can lose that cross-model graph
# connectivity ("Output ... is not connected to inputs"), even though it
# works fine in a live in-memory session. Keeping this model self-contained
# sidesteps that entirely.
_feature_model = tf.keras.Model(
    inputs=_efficientnet.input,
    outputs=[_efficientnet.get_layer(_last_conv_name).output, _efficientnet.output],
)

_efficientnet_index = model.layers.index(_efficientnet)
_head_layers = model.layers[_efficientnet_index + 1:]


def _apply_head(x):
    for layer in _head_layers:
        x = layer(x)
    return x


def make_gradcam_heatmap(img_array: np.ndarray) -> np.ndarray:
    with tf.GradientTape() as tape:
        conv_output, base_features = _feature_model(img_array)
        predictions = _apply_head(base_features)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_output[0]
    heatmap = conv_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap_on_image(original_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.42) -> Image.Image:
    img = np.array(original_img.resize((IMG_SIZE, IMG_SIZE)))
    heatmap_resized = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlayed = cv2.addWeighted(img, 1 - alpha, heatmap_color, alpha, 0)
    return Image.fromarray(overlayed)


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def load_image(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def to_model_input(img: Image.Image) -> np.ndarray:
    # The saved model already applies EfficientNet preprocessing internally
    # (it's baked into the training graph), so we only resize here.
    resized = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(resized, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


# ---------------------------------------------------------------------------
# Triage logic — turns a raw label into an actionable recommendation.
# Thresholds are illustrative, not clinically validated; a real deployment
# would calibrate these against a validation set and clinician input.
# ---------------------------------------------------------------------------

def get_triage(prediction: str, confidence: float) -> dict:
    if confidence < 0.65:
        return {
            "tier": "review",
            "label": "Manual review required",
            "detail": "Model confidence is low — a specialist should review this image directly rather than relying on the AI output.",
        }
    if prediction == "glaucoma":
        if confidence >= 0.85:
            return {
                "tier": "urgent",
                "label": "Refer within 2 weeks",
                "detail": "High-confidence glaucoma signal. Recommend prompt referral to an ophthalmologist for confirmatory testing (e.g. OCT, visual field).",
            }
        return {
            "tier": "followup",
            "label": "Follow-up screening within 1 month",
            "detail": "Possible glaucoma signal at moderate confidence. Recommend a repeat screening or specialist follow-up.",
        }
    else:
        if confidence >= 0.85:
            return {
                "tier": "routine",
                "label": "Routine screening in 12 months",
                "detail": "No signs of glaucoma detected with high confidence. Continue routine annual screening.",
            }
        return {
            "tier": "followup",
            "label": "Routine follow-up recommended",
            "detail": "Likely normal, but at moderate confidence. A routine follow-up screening is still advisable.",
        }


def run_prediction(img: Image.Image, include_heatmap: bool = True) -> dict:
    model_input = to_model_input(img)
    prob = float(model.predict(model_input, verbose=0)[0][0])  # P(class index 1 = "normal")
    predicted_idx = 1 if prob > 0.5 else 0
    confidence = prob if predicted_idx == 1 else 1 - prob
    glaucoma_risk = 1 - prob  # P(glaucoma), regardless of which class "won"

    result = {
        "prediction": CLASS_NAMES[predicted_idx],
        "confidence": round(confidence, 4),
        "raw_score": round(prob, 4),
        "glaucoma_risk": round(glaucoma_risk, 4),
        "triage": get_triage(CLASS_NAMES[predicted_idx], confidence),
    }

    if include_heatmap:
        heatmap = make_gradcam_heatmap(model_input)
        overlay_img = overlay_heatmap_on_image(img, heatmap)
        result["heatmap_image"] = f"data:image/png;base64,{image_to_base64(overlay_img)}"

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok", "message": "Glaucoma Detection API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = load_image(image_bytes)
    return run_prediction(img, include_heatmap=True)


@app.post("/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """
    Batch screening mode: run predictions on many images at once and return
    them sorted by glaucoma risk (highest first) — mirrors how a real
    screening camp would want to triage a queue of patients, seeing the
    highest-risk cases first rather than in upload order.
    Heatmaps are skipped here for speed; fetch a single image via /predict
    if a heatmap is needed for one specific case.
    """
    results = []
    for f in files:
        image_bytes = await f.read()
        img = load_image(image_bytes)
        prediction = run_prediction(img, include_heatmap=False)
        prediction["filename"] = f.filename
        results.append(prediction)

    results.sort(key=lambda r: r["glaucoma_risk"], reverse=True)
    return {"count": len(results), "results": results}


@app.post("/report")
async def generate_report(file: UploadFile = File(...)):
    """
    Generates a one-page PDF screening report: original image, Grad-CAM
    heatmap, prediction, confidence, and triage recommendation. Intended as
    a printable artifact a screening program could hand to a patient or
    attach to a record — not just an on-screen result.
    """
    image_bytes = await file.read()
    img = load_image(image_bytes)
    result = run_prediction(img, include_heatmap=True)

    heatmap_b64 = result["heatmap_image"].split(",", 1)[1]
    heatmap_img = Image.open(io.BytesIO(base64.b64decode(heatmap_b64)))

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    # Header
    c.setFillColor(colors.HexColor("#0A0E1A"))
    c.rect(0, height - 30 * mm, width, 30 * mm, fill=True, stroke=False)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(20 * mm, height - 15 * mm, "RetinaScan — Glaucoma Screening Report")
    c.setFont("Helvetica", 9)
    c.drawString(20 * mm, height - 22 * mm, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")

    # Images side by side
    img_y = height - 100 * mm
    img_size_pt = 70 * mm
    c.drawImage(ImageReader(img.resize((IMG_SIZE, IMG_SIZE))), 20 * mm, img_y, width=img_size_pt, height=img_size_pt)
    c.drawImage(ImageReader(heatmap_img), 110 * mm, img_y, width=img_size_pt, height=img_size_pt)
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.black)
    c.drawString(20 * mm, img_y - 5 * mm, "Original fundus image")
    c.drawString(110 * mm, img_y - 5 * mm, "Grad-CAM attention map")

    # Results block
    result_y = img_y - 20 * mm
    is_glaucoma = result["prediction"] == "glaucoma"
    status_color = colors.HexColor("#C0392B") if is_glaucoma else colors.HexColor("#1E8449")

    c.setFont("Helvetica-Bold", 14)
    c.setFillColor(status_color)
    c.drawString(20 * mm, result_y, f"Prediction: {result['prediction'].upper()}")

    c.setFont("Helvetica", 11)
    c.setFillColor(colors.black)
    c.drawString(20 * mm, result_y - 8 * mm, f"Confidence: {result['confidence']*100:.1f}%")
    c.drawString(20 * mm, result_y - 15 * mm, f"Raw model score: {result['raw_score']}")

    triage = result["triage"]
    c.setFont("Helvetica-Bold", 12)
    c.drawString(20 * mm, result_y - 26 * mm, f"Recommendation: {triage['label']}")
    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, result_y - 33 * mm, triage["detail"][:95])
    if len(triage["detail"]) > 95:
        c.drawString(20 * mm, result_y - 39 * mm, triage["detail"][95:190])

    # Footer disclaimer
    c.setFont("Helvetica-Oblique", 8)
    c.setFillColor(colors.grey)
    c.drawString(20 * mm, 15 * mm, "Research / educational tool only — not a certified diagnostic device.")
    c.drawString(20 * mm, 11 * mm, "Any real screening decision should involve a qualified ophthalmologist.")

    c.showPage()
    c.save()
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=glaucoma_screening_report.pdf"},
    )
