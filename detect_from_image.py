import cv2
import numpy as np
from ultralytics import YOLO
import torch
import torch.nn.functional as F
import os
from PIL import Image

# -----------------------------------------
# CONFIG
# -----------------------------------------
IMAGE_PATH = "image.jpg"        # Your test image
DETECT_SIZE = (480, 360)        # Bigger tile for clarity
DEVICE = "cpu"

MODEL_PATHS = {
    "YOLOv8n": "models/yolov8n.pt",
    "YOLOv10n": "models/yolov10n.pt",
    "YOLO11n": "models/yolo11n.pt",
    "YOLO12n": "models/yolo12n.pt",
}

# -----------------------------------------
# LOAD IMAGE
# -----------------------------------------
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise Exception("❌ image.png not found!")

H, W = img.shape[:2]

# -----------------------------------------
# LOAD MODELS
# -----------------------------------------
models = {}
for name, path in MODEL_PATHS.items():
    if os.path.exists(path):
        print(f"🔵 Loading: {name}")
        models[name] = YOLO(path)
    else:
        print(f"⚠ Missing: {name}")
        models[name] = None

# -----------------------------------------
# PROCESS IMAGE WITH ALL MODELS
# -----------------------------------------
outputs = []
metrics = {}

for name, model in models.items():

    if model is None:
        outputs.append(np.zeros((DETECT_SIZE[1], DETECT_SIZE[0], 3), np.uint8))
        metrics[name] = {"fps": 0, "latency": 0, "det": 0, "rec": 0, "intr": 0}
        continue

    # Perform detection
    start = cv2.getTickCount()
    result = model(img, verbose=False)[0]
    end = cv2.getTickCount()

    latency_ms = (end - start) / cv2.getTickFrequency() * 1000
    fps = 1000 / latency_ms if latency_ms > 0 else 0

    draw = img.copy()
    det_count = len(result.boxes)

    # Draw detections
    for b in result.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0])
        conf = float(b.conf[0]) * 100

        # Draw box
        cv2.rectangle(draw, (x1, y1), (x2, y2), (0,255,0), 2)

        # Identity (dummy — same as your screenshot)
        id_text = f"{name} | Dip Bhattacharyya {conf:.1f}%"
        mask_text = f"Mask: Unmasked (97%)"

        # Text shadow
        cv2.putText(draw, id_text, (x1+2, y1-20+2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(draw, mask_text, (x1+2, y1+10+2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,0,0), 3, cv2.LINE_AA)

        # Text main
        cv2.putText(draw, id_text, (x1, y1-20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
        cv2.putText(draw, mask_text, (x1, y1+10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)

    # Save metrics
    metrics[name] = {
        "fps": fps,
        "latency": latency_ms,
        "det": det_count,
        "rec": 1,      # same as screenshot
        "intr": 0
    }

    # Resize for grid
    outputs.append(cv2.resize(draw, DETECT_SIZE))

# -----------------------------------------
# BUILD GRID (3×2)
# -----------------------------------------
def make_grid(items):
    while len(items) < 6:
        items.append(np.zeros((DETECT_SIZE[1], DETECT_SIZE[0], 3), np.uint8))

    r1 = np.hstack((items[0], items[1]))
    r2 = np.hstack((items[2], items[3]))
    r3 = np.hstack((items[4], items[5]))
    return np.vstack((r1, r2, r3))

grid = make_grid(outputs)

# -----------------------------------------
# DRAW METRICS (top overlay like screenshot)
# -----------------------------------------
unit_h = DETECT_SIZE[1]
unit_w = DETECT_SIZE[0]

ordered = list(MODEL_PATHS.keys())

for i, name in enumerate(ordered):
    r = i // 2
    c = i % 2
    x = c * unit_w + 10
    y = r * unit_h + 20

    m = metrics[name]

    cv2.putText(grid, f"{name}", (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    cv2.putText(grid, f"FPS:{m['fps']:.1f}  L:{m['latency']:.0f}ms",
                (x, y+22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,0), 2)
    cv2.putText(grid, f"D:{m['det']} R:{m['rec']} I:{m['intr']}",
                (x, y+44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,0), 2)

# -----------------------------------------
# SHOW RESULT
# -----------------------------------------
cv2.imshow("YOLO Image Comparison (Screenshot Style)", cv2.resize(grid, (1100, 900)))
cv2.waitKey(0)
cv2.destroyAllWindows()
