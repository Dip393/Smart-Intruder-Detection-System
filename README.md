# 🏠 Smart Home Surveillance System

A real-time AI-powered home surveillance system built with **Streamlit**, **YOLOv11**, **FaceNet**, and **MobileNetV2**. It detects faces from a live webcam feed, recognizes registered users, detects mask usage, and sends email alerts for unknown intruders — all through a clean web-based dashboard.

---

## ✨ Features

- **Live Face Detection** — Uses YOLO (with Haar cascade fallback) to detect faces in real time from any connected camera.
- **Face Recognition** — Identifies registered users using FaceNet (InceptionResnetV1 + MTCNN) with cosine-similarity matching on stored embeddings.
- **Mask Detection** — Classifies each detected face as `Masked` or `Unmasked` using a fine-tuned MobileNetV2 model.
- **Access Control** — Grants or denies entry based on user registration status. Supports permanent and time-limited temporary access.
- **Intrusion Alerts** — Logs unknown visitors and sends email alerts with captured images via SMTP (Gmail-ready).
- **Streamlit Dashboard** — Multi-page web UI with live surveillance feed, user management, alert review, and activity logs.
- **Alert Management** — Admins can grant permanent access, grant temporary access (with configurable duration), or reject unknown persons directly from the UI.
- **YOLO Model Benchmarking** — Utility scripts to compare YOLOv8n, YOLOv10n, YOLO11n, and YOLO12n on FPS, latency, and detection counts.

---

## 🗂️ Project Structure

```
.
├── app.py                        # Main Streamlit app (entry point)
├── app1.py                       # Alternate/experimental app version
├── surveillance_system.py        # Core AI pipeline (YOLO + FaceNet + MaskClassifier)
├── database.py                   # File-based data layer (JSON + CSV)
├── email_notifier.py             # SMTP email alert sender
├── mask_detector.py              # MobileNetV2-based mask classifier
├── mask_trainer.py               # Training script for the mask detector
├── mask_runtime_test.py          # Runtime test for mask model
├── train_model.py                # Face registration & image capture CLI
├── train_model11.py              # Extended training script variant
├── detect_from_image.py          # Run detection on a static image
├── compare_yolos.py              # YOLO model comparison (basic)
├── compare_yolos_full.py         # YOLO model comparison (full)
├── compare_yolos_full_clean.py   # YOLO comparison (cleaned version)
├── compare_yolos_full_clean_v1.py# YOLO comparison (v1 release)
├── performance.py                # Aggregate & print YOLO benchmark results
├── setup.py                      # Model downloader (YOLOv8-face weights)
├── requirements.txt              # Python dependencies
├── email_config.json             # SMTP configuration (auto-generated)
├── registered_users.json         # Seed/placeholder for user registry
├── datasets/
│   └── known_people/             # Per-user training image folders
├── data/
│   ├── registered_users.json     # Live user registry
│   ├── access_logs.csv           # Access event log
│   └── alert_logs.csv            # Intrusion alert log
├── models/
│   └── yolo11n.pt                # YOLO weights (see setup instructions)
│   └── mask_detector_pytorch.pth # Trained mask classifier weights
└── alerts/                       # Saved alert frame images
```

---

## ⚙️ Requirements

- Python 3.9+
- A connected webcam (or IP camera)
- CUDA-capable GPU *(optional but recommended for real-time performance)*

Install all dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow is only needed if you use the legacy `mask_detector.py` Keras path. The default pipeline uses PyTorch.

---

## 🚀 Getting Started

### 1. Download Model Weights

Run the setup script to download YOLO face weights:

```bash
python setup.py
```

Then manually place your YOLO detection model at:

```
models/yolo11n.pt
```

And your trained mask classifier at:

```
models/mask_detector_pytorch.pth
```

### 2. Configure Email Alerts *(optional)*

Edit `email_config.json` with your Gmail SMTP credentials:

```json
{
  "smtp_server": "smtp.gmail.com",
  "smtp_port": 587,
  "sender_email": "your_email@gmail.com",
  "sender_password": "your_app_password",
  "admin_email": "admin@gmail.com",
  "enabled": true
}
```

> Use a Gmail [App Password](https://support.google.com/accounts/answer/185833), not your main account password.

You can also configure this from the web UI under **Email Setup**.

### 3. Launch the App

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📖 Usage

### Register a New User

Go to **User Management → Register** in the sidebar. Enter the person's name, relation, and access level (`authorized`, `guest`, or `restricted`). The app opens the webcam — press `SPACE` to capture training images.

You can also register users from the command line:

```bash
python train_model.py
```

### Start Live Surveillance

Go to **Surveillance** in the sidebar, select your camera, and press ▶️ **Start**. The system will:
1. Detect faces using YOLO (falls back to Haar cascade if no model is found).
2. Recognize each face against registered embeddings.
3. Classify mask status.
4. Log the access event and trigger an alert for unknown persons.

### Manage Alerts

Go to **Active Alerts** to review pending intrusion alerts. For each alert you can:
- ✅ **Grant Permanent** access
- 🕒 **Grant Temporary** access (set duration in minutes/hours/days/weeks/years)
- ❌ **Reject** the person

### Run Detection on a Static Image

```bash
python detect_from_image.py
```

Edit `IMAGE_PATH` at the top of the file to point to your image.

---

## 🤖 AI Models

| Component | Model | Details |
|---|---|---|
| Face Detection | YOLO11n | Primary detector; Haar cascade as fallback |
| Face Recognition | FaceNet (InceptionResnetV1) | Pretrained on VGGFace2; cosine similarity matching |
| Face Alignment | MTCNN | Used before FaceNet embedding extraction |
| Mask Detection | MobileNetV2 (fine-tuned) | Binary classifier: Masked / Unmasked |

### Performance Tuning

The `HybridSurveillanceSystem` has several knobs you can adjust in `surveillance_system.py`:

| Parameter | Default | Effect |
|---|---|---|
| `process_stride` | 5 | Process 1 in every N frames (higher = faster, less accurate) |
| `detect_size` | (640, 360) | Working resolution for detection |
| `min_face` | 60px | Minimum face size to process |
| `yolo_conf` | 0.5 | YOLO confidence threshold |
| `cache_ttl_sec` | 3.0 | Seconds to cache identity before re-running recognition |

---

## 📊 YOLO Benchmarking

To compare YOLOv8n, YOLOv10n, YOLO11n, and YOLO12n on your hardware:

```bash
python compare_yolos_full_clean_v1.py
```

This generates per-model CSVs in `compare_logs_cpu/`. Then print the summary:

```bash
python performance.py
```

---

## 🗃️ Data Storage

All data is stored locally as flat files — no external database required.

| File | Contents |
|---|---|
| `data/registered_users.json` | User registry (name, relation, image paths, access level) |
| `data/access_logs.csv` | Every detection event (time, name, status, mask status, location) |
| `data/alert_logs.csv` | Intrusion alerts with image paths and resolution status |
| `email_config.json` | SMTP settings |

---

## ⚠️ Security Notes

- **Never commit `email_config.json`** to version control — it contains your SMTP credentials. Add it to `.gitignore`.
- The `registered_users.json` at the project root is a seed/placeholder; live data is written to `data/registered_users.json`.
- For production use, consider replacing the flat-file storage with a proper database and adding authentication to the Streamlit app.

---

## 📦 Dependencies

```
streamlit
ultralytics>=8.0.100
torch
torchvision
facenet-pytorch
opencv-python
numpy
pandas
Pillow
plotly
scikit-learn
tensorflow       # optional — only for legacy mask_detector.py
```

---

## 📄 License

This project is for educational and personal use. Model weights (YOLO, FaceNet, MobileNetV2) are subject to their respective upstream licenses.
