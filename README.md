# 🧠 Age Detection — MobileNetV2 + TensorFlow

Detect faces and predict age in **images**, a **webcam feed**, or an entire **folder of images** — powered by the pretrained MobileNetV2 regression model from [Sharris/age_detection_regression](https://huggingface.co/Sharris/age_detection_regression).

---

## 📁 Project Structure

```
age_detection/
├── main.py                 # Entry point — CLI with 3 run modes
├── config.py               # All tunable settings in one place
├── requirements.txt
│
├── core/
│   ├── model_loader.py     # Downloads & loads the Keras model
│   ├── preprocessor.py     # Face detection + MobileNetV2 preprocessing
│   └── predictor.py        # Runs inference, returns typed AgeResult objects
│
└── utils/
    ├── visualizer.py       # Draws bounding boxes & age labels on images
    └── logger.py           # Consistent logging configuration
```

---

## ⚙️ Setup

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

The model (`best_model.h5`) is **downloaded automatically** from HuggingFace on first run and cached in `models/`.

---

## 🚀 Usage

### Single image (display result)
```bash
python main.py --mode image --input photo.jpg
```

### Single image (save annotated output)
```bash
python main.py --mode image --input photo.jpg --output result.jpg
```

### Live webcam
```bash
python main.py --mode webcam
# Press 'q' to quit | Press 's' to save a snapshot
```

### Entire folder
```bash
python main.py --mode folder --input ./photos --output ./results
```

### Force re-download the model
```bash
python main.py --mode image --input photo.jpg --force-download
```

### Enable verbose debug logs
```bash
python main.py --mode image --input photo.jpg --debug
```

---

## 🔧 Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `HF_REPO_ID` | `Sharris/age_detection_regression` | HuggingFace model repo |
| `HF_FILENAME` | `best_model.h5` | Model file inside the repo |
| `MODEL_CACHE_DIR` | `models/` | Local cache folder |
| `IMAGE_SIZE` | `(224, 224)` | MobileNetV2 input size |
| `FACE_PADDING` | `0.20` | Extra padding around face crops |
| `MIN_FACE_SIZE` | `(60, 60)` | Minimum detectable face size |
| `WEBCAM_INDEX` | `0` | System camera index |
| `PREVIEW_SIZE` | `(960, 720)` | Webcam preview window size |

---

## 🧩 Model Details

| Property | Value |
|---|---|
| Architecture | MobileNetV2 (regression head) |
| Input | 224 × 224 RGB image |
| Output | Single float — predicted age in years |
| Preprocessing | `[-1, 1]` normalisation |
| Training metric | Mean Absolute Error (MAE) |
| Training dataset | UTKFace |

---

## ⚠️ Limitations

- Works best with frontal, well-lit faces.
- Model was trained on **UTKFace**, which may have demographic biases.
- Do **not** use for high-stakes decisions (employment, legal, medical).
