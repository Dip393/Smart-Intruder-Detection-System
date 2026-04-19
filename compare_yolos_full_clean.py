"""
compare_yolos_cpu_optimized.py
CPU-optimized full-surveillance 6-model comparison viewer.

- Full pipeline: YOLO detection -> (optional MTCNN) alignment -> FaceNet embedding -> Mask classifier
- Logging + alert CSV per model + async email (non-blocking)
- Tuned defaults for CPU-only machines:
    PROCESS_STRIDE = 12
    DETECT_SIZE = (256, 256)
    use_mtcnn = False  # fallback to fast resize-alignment for embeddings
- If you have a GPU, set use_mtcnn=True and device = "cuda" to improve accuracy.
"""

import os
import time
import cv2
import threading
import numpy as np
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

# Project modules - make sure these files exist in same folder
from database import DatabaseManager
from email_notifier import EmailNotifier
from mask_detector import MaskClassifier

# -------------------------
# CONFIG - tune these for CPU or GPU
# -------------------------
MODEL_PATHS = {
    "YOLOv8n": "models/yolov8n.pt",
    "YOLOv9s": "models/yolov9s.pt",
    "YOLOv10n": "models/yolov10n.pt",
    "YOLOv9c": "models/yolov9c.pt",
    "YOLO11n": "models/yolo11n.pt",
    "YOLOv9m": "models/yolov9m.pt",
}

# CPU-optimized defaults
PROCESS_STRIDE = 12       # process 1 in N frames (increase to reduce load)
DETECT_SIZE = (256, 256)  # working resolution for detector
MIN_FACE_PIX = 48         # ignore tiny detections
IDENTITY_CACHE_TTL = 2.5  # seconds to avoid re-ID same box
PERF_LOG_DIR = "compare_logs_cpu"
ALERT_DIR = "alerts_compare_cpu"

# Use MTCNN for alignment? On CPU this is slow: default False for CPU machines.
USE_MTCNN = False

# Device: choose "cpu" for CPU machines. If you have GPU and want to use, change to "cuda".
DEVICE = torch.device("cpu")

# Thread pools
EMAIL_POOL = ThreadPoolExecutor(max_workers=3)

# Create dirs
os.makedirs(PERF_LOG_DIR, exist_ok=True)
os.makedirs(ALERT_DIR, exist_ok=True)
os.makedirs("captured_images", exist_ok=True)


# -------------------------
# Load shared models
# -------------------------
print(f"Device: {DEVICE}")

# FaceNet (InceptionResnetV1)
print("Loading FaceNet (InceptionResnetV1)...")
try:
    from facenet_pytorch import InceptionResnetV1, MTCNN
    facenet = InceptionResnetV1(pretrained="vggface2").eval().to(DEVICE)
    print("✅ FaceNet loaded.")
except Exception as e:
    facenet = None
    print("⚠️ Could not load FaceNet (facenet_pytorch). Embeddings disabled.", e)

# MTCNN (optional)
if USE_MTCNN:
    try:
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(image_size=160, margin=20, post_process=True, device=DEVICE)
        print("✅ MTCNN loaded for alignment.")
    except Exception as e:
        mtcnn = None
        print("⚠️ MTCNN failed to load — will use fast alignment fallback.", e)
else:
    mtcnn = None
    print("MTCNN disabled (fast alignment mode).")

# Mask classifier
print("Loading MaskClassifier...")
try:
    mask_clf = MaskClassifier()
    if getattr(mask_clf, "model", None) is not None:
        mask_clf.model.to(DEVICE).eval()
    print("✅ Mask classifier loaded.")
except Exception as e:
    mask_clf = None
    print("⚠️ MaskClassifier load failed:", e)

# mask transform
mask_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# Locks (serialize heavy ops when running on CPU to avoid thrashing)
mtcnn_lock = threading.Lock()
facenet_lock = threading.Lock()
mask_lock = threading.Lock()

# -------------------------
# Database + email
# -------------------------
db = DatabaseManager()
emailer = EmailNotifier()

# -------------------------
# Helper functions
# -------------------------
def l2_normalize(tensor: torch.Tensor) -> torch.Tensor:
    return F.normalize(tensor, p=2, dim=1) if tensor is not None else None

def fast_align_and_embed(bgr_crop):
    """
    Fast fallback alignment + embedding without MTCNN:
    - Resize crop to 160x160 (center crop / pad) and feed to FaceNet.
    This is less accurate than MTCNN but much faster on CPU.
    Returns CPU tensor embedding or None.
    """
    if facenet is None or bgr_crop is None:
        return None
    try:
        # center-crop or pad to roughly square
        h, w = bgr_crop.shape[:2]
        side = max(h, w)
        # pad to square
        top = (side - h) // 2
        left = (side - w) // 2
        sq = cv2.copyMakeBorder(bgr_crop, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=[0,0,0])
        rgb = cv2.cvtColor(sq, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((160, 160))
        tensor = transforms.ToTensor()(pil).unsqueeze(0)
        # normalization as facenet expects? facenet_pytorch MTCNN does postprocessing - still okay
        with facenet_lock, torch.no_grad():
            emb = facenet(tensor.to(DEVICE))
            emb = F.normalize(emb, p=2, dim=1)
        return emb.squeeze(0).cpu().detach()
    except Exception as e:
        return None

def align_and_embed_batched(bgr_list):
    """
    Align & embed a batch of BGR crops.
    If MTCNN available and USE_MTCNN==True, prefer it. Otherwise, use fast_align_and_embed per item.
    Returns list of CPU embeddings (or None).
    """
    if not bgr_list:
        return []
    results = [None]*len(bgr_list)
    if mtcnn is not None:
        # build PIL list
        pil_list = [Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)) if (b is not None and b.size>0) else None for b in bgr_list]
        # filter valid
        valid_idx = [i for i,p in enumerate(pil_list) if p is not None]
        if not valid_idx:
            return results
        valid_imgs = [pil_list[i] for i in valid_idx]
        with mtcnn_lock:
            aligned = mtcnn(valid_imgs)  # may return Tensor or list
        if aligned is None:
            # fall back
            for i in valid_idx:
                results[i] = fast_align_and_embed(bgr_list[i])
            return results
        # aligned either list or tensor
        if isinstance(aligned, list):
            tensors = []
            idx_map = []
            for j, t in enumerate(aligned):
                if t is not None:
                    tensors.append(t)
                    idx_map.append(valid_idx[j])
            if tensors:
                batch = torch.stack(tensors).to(DEVICE)
                with facenet_lock, torch.no_grad():
                    embs = facenet(batch)
                    embs = F.normalize(embs, p=2, dim=1)
                for k, idx in enumerate(idx_map):
                    results[idx] = embs[k].cpu().detach()
            return results
        else:
            batch = aligned.to(DEVICE)
            with facenet_lock, torch.no_grad():
                embs = facenet(batch)
                embs = F.normalize(embs, p=2, dim=1)
            for k in range(len(embs)):
                results[valid_idx[k]] = embs[k].cpu().detach()
            return results
    else:
        # fast per-item align+embed
        for i, b in enumerate(bgr_list):
            if b is None or b.size == 0:
                results[i] = None
            else:
                results[i] = fast_align_and_embed(b)
        return results

def predict_masks_batched(bgr_list):
    """Return list of (label, conf). Uses mask_clf if available."""
    out = [("Unknown", 0.0) for _ in bgr_list]
    if mask_clf is None or not bgr_list:
        return out
    # build batch only for valid images
    tensors = []
    idx_map = []
    for i, b in enumerate(bgr_list):
        if b is None or b.size == 0:
            continue
        pil = Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))
        tensors.append(mask_transform(pil))
        idx_map.append(i)
    if not tensors:
        return out
    batch = torch.stack(tensors).to(DEVICE)
    with mask_lock, torch.no_grad():
        logits = mask_clf.model(batch)
        probs = torch.softmax(logits, dim=1)
        labels = torch.argmax(probs, dim=1).tolist()
        confs = probs.max(dim=1).values.tolist()
    for j, idx in enumerate(idx_map):
        lab = labels[j]
        conf = float(confs[j])
        out[idx] = ("Masked" if lab == 0 else "Unmasked", conf)
    return out

# -------------------------
# Load YOLO models (load only those that exist)
# -------------------------
print("Loading YOLO models (only files found)...")
yolo_models = {}
for name, path in MODEL_PATHS.items():
    if not os.path.exists(path):
        print(f"Model file missing: {path} -> {name} disabled.")
        yolo_models[name] = None
        continue
    try:
        print(f"Loading {name} from {path} ...")
        model = YOLO(path)
        # try to set device if model supports it (Ultralytics will choose)
        yolo_models[name] = model
    except Exception as e:
        print(f"Failed to load {name}: {e}")
        yolo_models[name] = None

# -------------------------
# Precompute registered embeddings from DB (cache)
# -------------------------
print("Loading registered user embeddings from DB (cached)...")
registered_embeddings = {}  # name -> embedding tensor CPU
users = db.get_registered_users()
# users structure: user_id -> info dict {name, image_paths,...}
for uid, info in users.items():
    name = info.get("name", "")
    paths = info.get("image_paths", [])[:5]
    embs = []
    for p in paths:
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        # fast embed (no MTCNN per stored images)
        emb = fast_align_and_embed(img)
        if emb is not None:
            embs.append(emb)
    if embs:
        mean_emb = torch.stack(embs).mean(0, keepdim=True)
        mean_emb = F.normalize(mean_emb, p=2, dim=1).squeeze(0)
        registered_embeddings[name] = mean_emb
print(f"Loaded {len(registered_embeddings)} registered embeddings.")

def identify_embedding(emb):
    """Return (name, similarity) given CPU tensor emb."""
    if emb is None or not registered_embeddings:
        return "Unknown", 0.0
    best_name, best_sim = "Unknown", 0.0
    for name, ref in registered_embeddings.items():
        # ensure same device (CPU)
        sim = F.cosine_similarity(emb, ref, dim=0).item()
        if sim > best_sim:
            best_sim, best_name = sim, name
    if best_sim < 0.55:
        return "Unknown", best_sim
    return best_name, best_sim

# -------------------------
# Shared camera frame + threading control
# -------------------------
shared_frame = None
current_display_grid = None
display_lock = threading.Lock()
camera_lock = threading.Lock()
stop_flag = False

def camera_reader(camera_index=0):
    global shared_frame, stop_flag
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Camera open failed.")
        stop_flag = True
        return
    while not stop_flag:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.01)
            continue
        with camera_lock:
            shared_frame = frame.copy()
    cap.release()

# -------------------------
# Model Worker - per-model processing
# -------------------------
class ModelWorker:
    def __init__(self, name, yolo_model):
        self.name = name
        self.yolo = yolo_model
        self.output = np.zeros((DETECT_SIZE[1], DETECT_SIZE[0], 3), dtype=np.uint8)
        self.metrics = {"fps": 0.0, "latency_ms": 0.0, "detections": 0, "recognized": 0, "intruders": 0, "frames": 0}
        self._frame_idx = 0
        self._last_boxes = []
        self._box_cache = {}  # box -> (name, expiry datetime)
        # CSV log
        self.csv = os.path.join(PERF_LOG_DIR, f"{self.name}_perf.csv")
        if not os.path.exists(self.csv):
            with open(self.csv, "w") as f:
                f.write("timestamp,fps,latency_ms,detections,recognized,intruders\n")
        # alerts file
        self.alerts_file = os.path.join(PERF_LOG_DIR, f"{self.name}_alerts.csv")
        if not os.path.exists(self.alerts_file):
            with open(self.alerts_file, "w") as f:
                f.write("Time,Alert_Type,Name,Confidence,Location,Mask_Status,Image_Path,Alert_Status\n")

    def _cache_get(self, box):
        val = self._box_cache.get(box)
        if val:
            name, expiry = val
            if datetime.now() <= expiry:
                return name
            else:
                del self._box_cache[box]
        return ""

    def _cache_put(self, box, name):
        self._box_cache[box] = (name, datetime.now() + timedelta(seconds=IDENTITY_CACHE_TTL))

    def run(self):
        last_time = time.time()
        while not stop_flag:
            with camera_lock:
                frame = None if shared_frame is None else shared_frame.copy()
            if frame is None:
                time.sleep(0.01)
                continue

            self._frame_idx += 1
            self.metrics["frames"] += 1
            start = time.time()

            # detection only every PROCESS_STRIDE frames
            do_detect = (self._frame_idx % PROCESS_STRIDE == 0)
            H0, W0 = frame.shape[:2]
            if self.name == "YOLOv8n-face":
                small = cv2.resize(frame, (416, 416))
            else:
                small = cv2.resize(frame, DETECT_SIZE)

            # scaling back to original frame
            if self.name == "YOLOv8n-face":
                sx = W0 / 416.0
                sy = H0 / 416.0
            else:
                sx = W0 / float(DETECT_SIZE[0])
                sy = H0 / float(DETECT_SIZE[1])


            boxes = []
            if self.yolo is not None and do_detect:
                try:
                    res = self.yolo(small, verbose=False)[0]
                    for b in res.boxes:
                        conf = float(b.conf[0])
                        x1, y1, x2, y2 = map(int, b.xyxy[0])
                        X1 = int(x1 * sx); Y1 = int(y1 * sy)
                        X2 = int(x2 * sx); Y2 = int(y2 * sy)
                        if (X2 - X1) >= MIN_FACE_PIX and (Y2 - Y1) >= MIN_FACE_PIX:
                            boxes.append((X1, Y1, X2, Y2))
                except Exception as e:
                    boxes = []
            else:
                # reuse last boxes
                boxes = self._last_boxes.copy()

            self._last_boxes = boxes

            # prepare crops and padded boxes
            crops = []
            padded_boxes = []
            for b in boxes:
                x1,y1,x2,y2 = b
                pad = int(0.12 * max(x2-x1, y2-y1))
                X1 = max(0, x1 - pad); Y1 = max(0, y1 - pad)
                X2 = min(W0, x2 + pad); Y2 = min(H0, y2 + pad)
                crop = frame[Y1:Y2, X1:X2] if Y2>Y1 and X2>X1 else None
                crops.append(crop)
                padded_boxes.append((X1, Y1, X2, Y2))

            # batch mask preds (fast)
            masks = predict_masks_batched(crops) if crops else []

            # batch embeddings (aligned)
            embs = align_and_embed_batched(crops) if crops else []

            # identify, render, log
            draw = frame.copy()
            recognized = 0
            intruders = 0
            for i, box in enumerate(padded_boxes):
                name = "Unknown"; sim = 0.0
                cached = self._cache_get(box)
                if cached:
                    name = cached; sim = 0.92
                else:
                    emb = embs[i] if i < len(embs) else None
                    if emb is not None:
                        name, sim = identify_embedding(emb)
                        if name != "Unknown":
                            self._cache_put(box, name)

                mask_label, mask_conf = masks[i] if i < len(masks) else ("Unknown", 0.0)

                authorized = name in registered_embeddings  # simple check by name
                # render
                x1,y1,x2,y2 = box
                color = (0,255,0) if authorized else (0,0,255)
                cv2.rectangle(draw, (x1,y1), (x2,y2), color, 2)
                conf_txt = f"{sim*100:.1f}%" if name!="Unknown" else "Unrecognized"
                lines = [f"{self.name} | {name} {conf_txt}", f"Mask: {mask_label} ({mask_conf*100:.0f}%)"]
                yoff = max(16, y1 - 24)
                for li, txt in enumerate(lines):

                    # --- SHADOW LAYER (black border for clarity)
                    cv2.putText(draw, txt,
                                (x1 + 2, yoff + li*28 + 2),
                                cv2.FONT_HERSHEY_DUPLEX,
                                1.0, (0, 0, 0), 3, cv2.LINE_AA)

                    # --- MAIN TEXT (sharp CCTV style)
                    cv2.putText(draw, txt,
                                (x1, yoff + li*28),
                                cv2.FONT_HERSHEY_DUPLEX,
                                1.0, color, 2, cv2.LINE_AA)


                # logging & alerts
                if name == "Unknown":
                    intruders += 1
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    img_path = os.path.join(ALERT_DIR, f"{self.name}_{ts}.jpg")
                    if crops and i < len(crops) and crops[i] is not None:
                        cv2.imwrite(img_path, crops[i])
                    row = {
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Alert_Type": "INTRUDER",
                        "Name": name,
                        "Confidence": f"{(1-sim)*100:.2f}",
                        "Location": self.name,
                        "Mask_Status": mask_label,
                        "Image_Path": img_path,
                        "Alert_Status": "PENDING"
                    }
                    # append alert CSV
                    try:
                        with open(self.alerts_file, "a") as f:
                            f.write(",".join([row["Time"], row["Alert_Type"], row["Name"], row["Confidence"], row["Location"], row["Mask_Status"], row["Image_Path"], row["Alert_Status"]]) + "\n")
                    except Exception:
                        pass
                    # async email (best-effort)
                    try:
                        EMAIL_POOL.submit(emailer.send_alert_with_image, "INTRUDER", name, (1-sim), self.name, mask_label, img_path)
                    except Exception:
                        pass
                else:
                    recognized += 1
                    try:
                        db.log_access(name=name, status="ACCESSED", mask_status=mask_label, location=self.name)
                    except Exception:
                        pass

            # set small output for grid
            out_small = cv2.resize(draw, DETECT_SIZE)
            self.output = out_small

            # update metrics
            end = time.time()
            latency_ms = (end - start) * 1000.0
            self.metrics["latency_ms"] = latency_ms
            self.metrics["detections"] = len(boxes)
            self.metrics["recognized"] = recognized
            self.metrics["intruders"] = intruders
            # fps
            now = time.time()
            elapsed = now - last_time if last_time else 1.0
            self.metrics["fps"] = 1.0 / elapsed if elapsed > 0 else 0.0
            last_time = now

            # append perf CSV
            try:
                with open(self.csv, "a") as f:
                    f.write(f"{datetime.now().isoformat()},{self.metrics['fps']:.2f},{latency_ms:.1f},{self.metrics['detections']},{recognized},{intruders}\n")
            except Exception:
                pass

            # short yield
            time.sleep(0.01)
    
# -------------------------
# Auto Capture Image Every 10 Seconds
# -------------------------
def auto_capture():
    global current_display_grid
    last_capture = time.time()

    while not stop_flag:
        now = time.time()
        if now - last_capture >= 10:  # capture every 10 seconds
            with display_lock:
                if current_display_grid is not None:
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = f"captured_images/screenshot_{timestamp}.jpg"
                    cv2.imwrite(save_path, current_display_grid)
                    print(f"[SCREENSHOT] Saved: {save_path}")

            last_capture = now

        time.sleep(0.1)



# -------------------------
# Start camera thread
# -------------------------
cam_thread = threading.Thread(target=camera_reader, daemon=True)
cam_thread.start()

# Start auto capture thread
auto_thread = threading.Thread(target=auto_capture, daemon=True)
auto_thread.start()



# create and start model workers
workers = []
for key in MODEL_PATHS.keys():
    w = ModelWorker(key, yolo_models.get(key))
    t = threading.Thread(target=w.run, daemon=True)
    t.start()
    workers.append((w, t))

# -------------------------
# Display loop (3x2 grid)
# -------------------------
def make_grid(imgs):
    # imgs: 6 arrays (DETECT_SIZE)
    # ensure 6
    default = np.zeros((DETECT_SIZE[1], DETECT_SIZE[0], 3), dtype=np.uint8)
    arr = []
    for i in range(6):
        if i < len(imgs) and imgs[i] is not None:
            arr.append(imgs[i])
        else:
            arr.append(default.copy())
    row1 = np.hstack((arr[0], arr[1]))
    row2 = np.hstack((arr[2], arr[3]))
    row3 = np.hstack((arr[4], arr[5]))
    return np.vstack((row1, row2, row3))

ordered = list(MODEL_PATHS.keys())
print("Display starting. Press 'q' to quit.")
try:
    while True:
        outs = [w.output for w, _ in workers]
        grid = make_grid(outs)
        # overlay metrics for each tile
        unit_h = DETECT_SIZE[1]; unit_w = DETECT_SIZE[0]
        for i, (worker, _) in enumerate(workers):
            r = i // 2; c = i % 2
            x_off = c * unit_w; y_off = r * unit_h
            # draw small panel
            txt1 = f"{worker.name}"
            txt2 = f"FPS:{worker.metrics['fps']:.1f} L:{worker.metrics['latency_ms']:.0f}ms"
            txt3 = f"D:{worker.metrics['detections']} R:{worker.metrics['recognized']} I:{worker.metrics['intruders']}"
            cv2.putText(grid, txt1, (x_off+6, y_off+16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,0), 1)
            cv2.putText(grid, txt2, (x_off+6, y_off+34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,0), 1)
            cv2.putText(grid, txt3, (x_off+6, y_off+52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255,255,0), 1)

        display = cv2.resize(grid, (1100, 900))
        cv2.imshow("6-model CPU-optimized Full Surveillance Comparison", display)
        with display_lock:
            current_display_grid = display.copy()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        # small sleep
        time.sleep(0.02)
except KeyboardInterrupt:
    pass
finally:
    stop_flag = True
    print("Shutting down...")
    time.sleep(0.5)
    cv2.destroyAllWindows()
    EMAIL_POOL.shutdown(wait=False)
    print("Done.")
