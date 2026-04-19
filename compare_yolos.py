import cv2
import threading
from ultralytics import YOLO
import numpy as np
import time

# ----------------------------------------
# CONFIG
# ----------------------------------------
MODEL_PATHS = {
    "YOLOv8n": "models/yolov8n.pt",
    "YOLOv8n-face": "models/yolov8n-face.pt",
    "YOLOv9c": "models/yolov9c.pt",
    "YOLOv10n": "models/yolov10n.pt",
    "YOLO11n": "models/yolo11n.pt",
    "YOLOv9m": "models/yolov9m.pt",
}

PROCESS_STRIDE = 3         # process every 3rd frame
DETECT_SIZE = (320, 320)    # resize for better FPS


# ----------------------------------------
# Load all models
# ----------------------------------------
models = {}
for name, path in MODEL_PATHS.items():
    try:
        print(f"Loading {name}...")
        models[name] = YOLO(path)
    except Exception as e:
        print(f"⚠️ Failed to load {name}: {e}")
        models[name] = None


# ----------------------------------------
# Shared frame variable
# ----------------------------------------
shared_frame = None
stop_flag = False


def camera_loop():
    """Continuously read frames from webcam."""
    global shared_frame, stop_flag
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Camera not accessible")
        stop_flag = True
        return

    while not stop_flag:
        ret, frame = cap.read()
        if ret:
            shared_frame = frame.copy()
    cap.release()


# ----------------------------------------
# Model processing loop
# ----------------------------------------
def process_model(name, model, output_dict):
    frame_count = 0

    while not stop_flag:
        if shared_frame is None:
            continue

        frame_count += 1
        if frame_count % PROCESS_STRIDE != 0:
            continue

        # Prepare input
        small = cv2.resize(shared_frame, DETECT_SIZE)

        # Run YOLO
        if model is not None:
            try:
                result = model(small, verbose=False)[0]
                annotated = result.plot()
            except:
                annotated = small.copy()
        else:
            annotated = small.copy()

        output_dict[name] = annotated


# ----------------------------------------
# Start camera thread
# ----------------------------------------
threading.Thread(target=camera_loop, daemon=True).start()

# Storage for outputs
outputs = {name: np.zeros((320, 320, 3), dtype=np.uint8) for name in MODEL_PATHS.keys()}

# Start model threads
for name, model in models.items():
    threading.Thread(target=process_model, args=(name, model, outputs), daemon=True).start()


# ----------------------------------------
# Display loop (6-grid)
# ----------------------------------------
def make_grid(images):
    """Arrange 6 images into a 3x2 grid."""
    row1 = np.hstack((images[0], images[1]))
    row2 = np.hstack((images[2], images[3]))
    row3 = np.hstack((images[4], images[5]))
    return np.vstack((row1, row2, row3))


ordered_keys = list(MODEL_PATHS.keys())

while not stop_flag:
    grid = make_grid([outputs[k] for k in ordered_keys])
    grid = cv2.resize(grid, (1000, 800))  # scale display
    cv2.imshow("YOLO Model Comparison (6 Models)", grid)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        stop_flag = True
        break

cv2.destroyAllWindows()
print("Exited cleanly.")
