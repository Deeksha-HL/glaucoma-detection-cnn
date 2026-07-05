# Glaucoma Detection using Deep Learning (Transfer Learning + Explainable AI)

An upgraded, from-scratch rebuild of an earlier CNN glaucoma classifier — now with transfer
learning, proper medical evaluation metrics, Grad-CAM explainability, and a working
deployed demo.

## Results

Trained on the ACRIMA fundus image dataset (705 images) using transfer learning with EfficientNetB0:

| Metric | Score |
|---|---|
| Accuracy | 93% |
| ROC-AUC | 0.982 |
| Sensitivity (glaucoma recall) | 96.8% |
| Specificity | 89.7% |

Sensitivity was prioritized in evaluation since missing an actual glaucoma case (a false negative) carries a much higher real-world cost than a false alarm in a screening context.

Grad-CAM visualizations confirmed the model attends to different spatial regions for glaucoma vs. normal images — the optic cup/rim boundary for glaucoma cases vs. a more diffuse pattern for normal ones — rather than relying on spurious correlations.

## Why this version is different from a typical student CNN project

- **Transfer learning (EfficientNetB0)** instead of a small from-scratch CNN → higher
  accuracy with less data and training time.
- **Grad-CAM explainability** → shows *which part of the retina* drove the prediction,
  addressing the "black box" problem that's a real barrier to clinical AI adoption.
- **Medical-appropriate evaluation**: sensitivity, specificity, ROC-AUC, and confusion
  matrix — not just raw accuracy, which is misleading on imbalanced medical data.
- **Confidence-based safety flag**: low-confidence predictions are flagged for manual
  review instead of being presented as certain — realistic clinical-safety design.
- **Actually deployed**: a working FastAPI backend + browser demo, not just a notebook.

## Features

- **Transfer learning (EfficientNetB0)** with a two-phase training strategy (frozen base, then fine-tuning)
- **Correct, class-discriminative Grad-CAM** — gradients are taken with respect to the actual predicted score, not a generic feature channel (a subtle bug that's easy to get wrong — see code comments in `app.py`)
- **Live Grad-CAM in the browser**, not just the training notebook
- **Confidence calibration check** (reliability diagram + Brier score) in the notebook — verifies the model's stated confidence can actually be trusted before it's used for triage thresholds
- **Actionable triage recommendations**, not just a label — the API maps prediction + confidence into a real recommendation (e.g. "Refer within 2 weeks", "Routine follow-up in 12 months"), mirroring how real screening programs work
- **Batch screening mode** — upload many images at once, get a queue automatically sorted by glaucoma risk (highest risk first), with CSV export — modeled on how a real screening camp would triage a queue of patients
- **PDF report export** — generates a one-page printable report (image, Grad-CAM, prediction, recommendation) per screening, suitable for attaching to a record
- **Low-confidence safety flagging** — predictions below a trust threshold are flagged for manual review instead of presented as certain

## Project structure

```
glaucoma-detection/
├── Glaucoma_Detection_CNN.ipynb   # training notebook (run in Google Colab)
├── app/
│   ├── app.py                     # FastAPI backend serving the trained model
│   ├── index.html                 # simple browser demo (upload image -> get result)
│   └── requirements.txt
└── README.md
```

## Step 1 — Get a properly labeled dataset

The original project used RIGA, which only provides optic disc/cup boundary
annotations — **not** glaucoma/normal diagnosis labels. That's likely why it plateaued
around 82%. Use one of these instead (search on Kaggle):

- **ACRIMA** — 705 images, clean binary labels, centered optic disc (recommended for
  your first run — cleanest data)
- **ORIGA** — 650 images, 168 glaucoma / 482 healthy (good for a second dataset to test
  cross-dataset generalization — a strong resume point)

Both are typically distributed as folders like `glaucoma/` and `normal/`, which is what
the notebook's `image_dataset_from_directory` expects.

## Step 2 — Train the model

1. Open `Glaucoma_Detection_CNN.ipynb` in Google Colab (upload it, or open from Drive).
2. `Runtime > Change runtime type > T4 GPU`.
3. Run cells top to bottom. You'll need to:
   - Upload your `kaggle.json` API token when prompted
   - Set `DATASET_SLUG` to the dataset you chose
   - Confirm the printed `class_names` matches what you expect (alphabetical folder order)
4. The notebook trains in two phases (frozen base, then fine-tuning), evaluates properly,
   generates Grad-CAM visualizations, and saves `glaucoma_model.keras`.
5. Download that file at the end of the notebook.

## Step 3 — Run the demo locally

```bash
cd app
pip install -r requirements.txt
# place your downloaded glaucoma_model.keras in this app/ folder
uvicorn app:app --reload
```

Then open `index.html` directly in your browser (double-click it) — it calls the API
running on `http://127.0.0.1:8000`.

**Important:** open `app.py` and confirm `CLASS_NAMES = ["glaucoma", "normal"]` matches
the alphabetical folder order printed by the notebook — get this backwards and every
prediction will be flipped.

## Step 4 — Deploy for free (optional but strong for your resume)

- **Hugging Face Spaces** (easiest): create a Space, choose "Docker" or "Gradio" SDK,
  push `app/` contents.
- **Render.com**: free web service, point it at `app.py`, add a `Dockerfile` if needed.

## What to say about this project in interviews

- "I used transfer learning with EfficientNetB0 rather than training from scratch,
  which improved accuracy and reduced training time."
- "I evaluated with sensitivity/specificity/ROC-AUC because accuracy alone is misleading
  on imbalanced medical datasets."
- "I added Grad-CAM so the model's decisions are interpretable — a real requirement for
  clinical AI trust, not just a nice-to-have."
- "I flagged low-confidence predictions instead of forcing a binary output — that's a
  safety-conscious design choice for a diagnostic tool."
- (If you do the optional cross-dataset test) "I validated on a second, independent
  dataset to check the model generalizes rather than overfitting to one dataset's
  imaging style."

- "I added an actionable triage layer on top of the raw classification — real screening tools need to say what to *do*, not just what the model thinks, so I mapped prediction + confidence into concrete recommendations."
- "I built a batch screening mode because real deployments (like a community screening camp) process many patients at once and need to prioritize the highest-risk cases first, not process them in upload order."
- "I checked model calibration with a reliability diagram and Brier score — a model can be accurate but still overconfident, which matters a lot when confidence thresholds drive real triage decisions."

## Future scope (from your original report, still valid)

- Multi-modal integration (combine with OCT or visual field data)
- Real-time analysis in clinical settings
- Hybrid architectures (CNN + attention mechanisms)
