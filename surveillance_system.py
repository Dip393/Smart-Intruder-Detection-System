# surveillance_system.py  — lag-reduced (no YOLO weight change)

import os
import cv2
import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Any
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1, MTCNN
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import threading

from database import DatabaseManager
from email_notifier import EmailNotifier
from mask_detector import MaskClassifier


class HybridSurveillanceSystem:
    """
    Optimized pipeline (no YOLO model change):
      - Process every Nth frame; reuse boxes between steps
      - Detect at reduced working resolution; scale boxes back
      - Batch MTCNN alignment + FaceNet + MaskClassifier per frame
      - Short-term identity cache to avoid repeated re-ID
      - Async email sending (non-blocking)
    """

    def __init__(self, db: DatabaseManager,
                 process_stride: int = 5,          # process 1 in N frames
                 detect_size: Tuple[int, int] = (640, 360),  # working size for detection
                 min_face: int = 60,               # min face size in px
                 yolo_conf: float = 0.5,           # detection confidence thresh
                 cache_ttl_sec: float = 3.0):      # skip re-ID for same name briefly
        self.db = db
        self.emailer = EmailNotifier()

        # ---------- devices ----------
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cpu = torch.device("cpu")

        # ---------- models ----------
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True, device=self.device)
        self.mask_model = MaskClassifier()  # internal .model created
        if getattr(self.mask_model, "model", None) is not None:
            self.mask_model.model.to(self.device).eval()

        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

        # ---------- detection (no weight change) ----------
        self.yolo = self._try_load_yolo_face()
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # ---------- dirs ----------
        self.alert_dir = "alerts"
        os.makedirs(self.alert_dir, exist_ok=True)

        # ---------- embeddings ----------
        self.embeddings: Dict[str, torch.Tensor] = {}
        self._load_embeddings()

        # ---------- access overrides ----------
        self.access_overrides: Dict[str, datetime] = {}

        # ---------- perf knobs ----------
        self.process_stride = max(1, int(process_stride))
        self.detect_size = detect_size
        self.min_face = int(min_face)
        self.yolo_conf = float(yolo_conf)
        self.cache_ttl = float(cache_ttl_sec)

        # ---------- temporal state ----------
        self._frame_idx = 0
        self._last_boxes: List[Tuple[int, int, int, int]] = []
        self._last_boxes_age = 999

        # short-term identity cache: (x1,y1,x2,y2) -> (name, expiry_time)
        self._id_cache: Dict[Tuple[int, int, int, int], Tuple[str, datetime]] = {}

        # transforms
        self.mask_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    # ============================================================
    # Model loading helpers
    # ============================================================
    def _try_load_yolo_face(self):
        candidates = ["models/yolo11n.pt"]
        for path in candidates:
            if os.path.exists(path):
                try:
                    model = YOLO(path)
                    # push to GPU if available without changing weights (allowed)
                    try:
                        if torch.cuda.is_available():
                            model.to("cuda")
                    except Exception:
                        pass
                    print(f"✅ YOLO face model loaded: {path}")
                    return model
                except Exception as e:
                    print(f"⚠️ Failed to load {path}: {e}")
        print("⚠️ No YOLO face weights found. Falling back to Haar cascade.")
        return None

    # ============================================================
    # Embeddings (FaceNet)
    # ============================================================
    def _load_embeddings(self):
        users = self.db.get_registered_users()
        print(f"🔄 Loading embeddings for {len(users)} users...")
        for _, info in users.items():
            name = info.get("name", "")
            paths = info.get("image_paths", [])
            if not name or not paths:
                continue

            embs = []
            for p in paths[:5]:
                if not os.path.exists(p):
                    continue
                img = cv2.imread(p)
                if img is None:
                    continue
                emb = self._get_embedding_from_bgr(img)
                if emb is not None:
                    embs.append(emb)

            if embs:
                mean_emb = F.normalize(torch.stack(embs).mean(0, keepdim=True), p=2, dim=1).squeeze(0)
                self.embeddings[name] = mean_emb.to(self.device)

        print(f"✅ Loaded {len(self.embeddings)} embeddings.")

    def _get_embedding_from_bgr(self, bgr_img: np.ndarray):
        try:
            img = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
            # MTCNN can batch; here single for offline images
            aligned = self.mtcnn(img)
            if aligned is None:
                return None
            with torch.no_grad():
                emb = self.facenet(aligned.unsqueeze(0).to(self.device))
                emb = F.normalize(emb, p=2, dim=1)
            return emb.squeeze(0).detach()
        except Exception as e:
            print("⚠️ Face embedding error:", e)
            return None

    # batched version for runtime
    def _get_embeddings_batched(self, faces_rgb: List[Image.Image]) -> List[torch.Tensor]:
        """Returns list of L2-normalized embeddings (None where alignment failed)."""
        if not faces_rgb:
            return []

        aligned_batch = self.mtcnn(faces_rgb)  # returns Tensor [N,3,160,160] or None per item
        out: List[torch.Tensor] = []
        if aligned_batch is None:
            return [None for _ in faces_rgb]

        # mtcnn returns a Tensor or list; normalize to a Tensor batch
        if isinstance(aligned_batch, list):
            # Some items may be None; we’ll map back
            tensors = []
            idx_map = []
            for i, t in enumerate(aligned_batch):
                if t is not None:
                    tensors.append(t)
                    idx_map.append(i)
            if not tensors:
                return [None for _ in faces_rgb]
            batch = torch.stack(tensors).to(self.device)
            with torch.no_grad():
                embs = self.facenet(batch)
                embs = F.normalize(embs, p=2, dim=1)
            out = [None for _ in faces_rgb]
            for j, i in enumerate(idx_map):
                out[i] = embs[j].detach()
            return out
        else:
            # got a Tensor batch with all items
            batch = aligned_batch.to(self.device)
            with torch.no_grad():
                embs = self.facenet(batch)
                embs = F.normalize(embs, p=2, dim=1)
            return [e.detach() for e in embs]

    def _identify_from_embedding(self, emb: torch.Tensor) -> Tuple[str, float]:
        if emb is None or not self.embeddings:
            return "Unknown", 0.0
        best_name, best_sim = "Unknown", 0.0
        for name, ref in self.embeddings.items():
            sim = F.cosine_similarity(emb, ref, dim=0).item()
            if sim > best_sim:
                best_sim, best_name = sim, name
        if best_sim < 0.55:
            return "Unknown", best_sim
        return best_name, best_sim

    # ============================================================
    # Mask prediction batched
    # ============================================================
    def _predict_masks_batched(self, faces_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        if getattr(self.mask_model, "model", None) is None or not faces_bgr:
            return [("Unknown", 0.0) for _ in faces_bgr]
        try:
            pil_list = []
            valid_idx = []
            for i, f in enumerate(faces_bgr):
                if f is None or f.size == 0:
                    pil_list.append(None)
                    continue
                img_rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
                pil_list.append(Image.fromarray(img_rgb))
                valid_idx.append(i)

            tensors = []
            for im in pil_list:
                if im is None:
                    tensors.append(None)
                else:
                    tensors.append(self.mask_transform(im))

            batch_elems = [t for t in tensors if t is not None]
            if not batch_elems:
                return [("Unknown", 0.0) for _ in faces_bgr]

            batch = torch.stack(batch_elems).to(self.device)
            with torch.no_grad():
                logits = self.mask_model.model(batch)
                probs = torch.softmax(logits, dim=1)
                labels = torch.argmax(probs, dim=1).tolist()
                confs = probs[range(len(labels)), labels].tolist()

            out = [("Unknown", 0.0) for _ in faces_bgr]
            k = 0
            for i in range(len(faces_bgr)):
                if tensors[i] is None:
                    continue
                label_idx = labels[k]
                conf = float(confs[k])
                out[i] = ("Masked" if label_idx == 0 else "Unmasked", conf)
                k += 1
            return out
        except Exception:
            return [("Unknown", 0.0) for _ in faces_bgr]

    # ============================================================
    # Stats passthrough
    # ============================================================
    def get_system_stats(self):
        return self.db.get_stats()

    # ============================================================
    # Access control
    # ============================================================
    def grant_access(self, name, duration_type, duration_value):
        now = datetime.now()
        dt = duration_type.lower()
        delta = {
            "minutes": timedelta(minutes=duration_value),
            "hours": timedelta(hours=duration_value),
            "days": timedelta(days=duration_value),
            "weeks": timedelta(weeks=duration_value),
            "years": timedelta(days=365 * duration_value),
        }.get(dt, timedelta(minutes=10))
        self.access_overrides[name] = now + delta
        return True

    def _check_override(self, name):
        if name in self.access_overrides:
            if datetime.now() <= self.access_overrides[name]:
                return True
            del self.access_overrides[name]
        return False

    # ============================================================
    # Alerts CSV
    # ============================================================
    def _append_alert_row(self, row: dict):
        csv_path = getattr(self.db, "alert_log_file", os.path.join("data", "alert_logs.csv"))
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        df.to_csv(csv_path, index=False)

    # ============================================================
    # Detection backends (with stride + resize)
    # ============================================================
    def _detect_faces(self, frame_bgr) -> List[Tuple[int, int, int, int]]:
        """Return boxes (x1,y1,x2,y2) in ORIGINAL frame coords."""
        self._frame_idx += 1

        # only run detection every Nth frame; else reuse last
        do_detect = (self._frame_idx % self.process_stride == 0) or (self._last_boxes_age >= self.process_stride)

        if not do_detect:
            self._last_boxes_age += 1
            return self._last_boxes

        H0, W0 = frame_bgr.shape[:2]
        w, h = self.detect_size
        resized = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        scale_x = W0 / float(w)
        scale_y = H0 / float(h)

        boxes: List[Tuple[int, int, int, int]] = []

        if self.yolo is not None:
            results = self.yolo(resized, verbose=False)
            for b in results[0].boxes:
                conf = float(b.conf[0])
                if conf < self.yolo_conf:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                X1 = int(x1 * scale_x)
                Y1 = int(y1 * scale_y)
                X2 = int(x2 * scale_x)
                Y2 = int(y2 * scale_y)
                if (X2 - X1) >= self.min_face and (Y2 - Y1) >= self.min_face:
                    boxes.append((X1, Y1, X2, Y2))
        else:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            faces = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
            for (x, y, w0, h0) in faces:
                X1 = int(x * scale_x)
                Y1 = int(y * scale_y)
                X2 = int((x + w0) * scale_x)
                Y2 = int((y + h0) * scale_y)
                if (X2 - X1) >= self.min_face and (Y2 - Y1) >= self.min_face:
                    boxes.append((X1, Y1, X2, Y2))

        self._last_boxes = boxes
        self._last_boxes_age = 0
        return boxes

    # ============================================================
    # Helpers
    # ============================================================
    @staticmethod
    def _pad_crop(frame_bgr, box, pad_ratio=0.15):
        x1, y1, x2, y2 = box
        H, W = frame_bgr.shape[:2]
        pad = int(pad_ratio * max(x2 - x1, y2 - y1))
        X1 = max(0, x1 - pad)
        Y1 = max(0, y1 - pad)
        X2 = min(W, x2 + pad)
        Y2 = min(H, y2 + pad)
        crop = frame_bgr[Y1:Y2, X1:X2]
        return crop, (X1, Y1, X2, Y2)

    def _cached_name(self, box: Tuple[int, int, int, int]) -> str:
        now = datetime.now()
        # exact-box cache; light and effective for brief tracking
        item = self._id_cache.get(box)
        if item:
            name, expiry = item
            if now <= expiry:
                return name
            else:
                del self._id_cache[box]
        return ""

    def _put_cache(self, box: Tuple[int, int, int, int], name: str):
        self._id_cache[box] = (name, datetime.now() + timedelta(seconds=self.cache_ttl))

    # ============================================================
    # MAIN per-frame processing (batched + cached + async email)
    # ============================================================
    def process_frame(self, frame_bgr, camera_name="Camera_0", admin_display="Admin"):
        boxes = self._detect_faces(frame_bgr)

        users = self.db.get_registered_users()
        name_to_relation = {v.get("name", ""): v.get("relation", "Unknown") for v in users.values()}
        registered = set(name_to_relation.keys())

        # --- prepare crops for batch passes ---
        crops = []
        padded_boxes = []
        for box in boxes:
            crop, pbox = self._pad_crop(frame_bgr, box, pad_ratio=0.15)
            if crop is None or crop.size == 0:
                continue
            crops.append(crop)
            padded_boxes.append((box, pbox))

        # ---- batch mask predictions (fast) ----
        masks = self._predict_masks_batched(crops)  # list of (label, conf)

        # ---- batch embeddings (aligned) ----
        faces_rgb = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        embs = self._get_embeddings_batched(faces_rgb)  # list of tensors or None

        # ---- identify (with cache) ----
        results = []  # collect per face info to render/log once
        for i, ((box, _pbox), emb, (mask_label, mask_conf)) in enumerate(zip(padded_boxes, embs, masks)):
            cached = self._cached_name(box)
            if cached:
                name, sim = cached, 0.9  # assume good confidence within cache ttl
            else:
                name, sim = self._identify_from_embedding(emb)
                if name != "Unknown":
                    self._put_cache(box, name)

            conf_pct = max(0.0, min(sim * 100.0, 100.0))
            authorized = (name in registered) or self._check_override(name)
            relation = name_to_relation.get(name, "Unknown")
            person_type = "Authorized" if authorized else "Intruder"
            color = (0, 255, 0) if authorized else (0, 0, 255)

            if name == "Unknown":
                conf_text = f"Unrecognized ({100 - conf_pct:.1f}% dissimilarity)"
                email_conf = 100 - conf_pct
            elif sim < 0.55:
                conf_text = f"Low confidence ({conf_pct:.1f}%)"
                email_conf = conf_pct
            else:
                conf_text = f"{conf_pct:.1f}% match"
                email_conf = conf_pct

            results.append({
                "box": box,
                "color": color,
                "name": name,
                "conf_text": conf_text,
                "email_conf": email_conf,
                "relation": relation,
                "person_type": person_type,
                "mask_label": mask_label,
                "mask_conf": mask_conf,
                "authorized": authorized,
                "crop": crops[i]
            })

        # ---- render + log (single pass) ----
        line_h = 22
        for r in results:
            x1, y1, x2, y2 = r["box"]
            color = r["color"]
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

            lines = [
                f"{r['name']} ({r['conf_text']})",
                f"Relation: {r['relation']}",
                f"Type: {r['person_type']}",
                f"Mask: {r['mask_label']} ({r['mask_conf'] * 100:.1f}%)",
            ]
            y_start = y1 - 8 - line_h * len(lines)
            if y_start < 20:
                y_start = 20
            for i, text in enumerate(lines):
                cv2.putText(
                    frame_bgr, text, (x1, y_start + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            # logging + alert/email
            if r["authorized"]:
                self.db.log_access(
                    name=r["name"], status="ACCESSED",
                    mask_status=r["mask_label"], location=camera_name
                )
            else:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                img_path = os.path.join(self.alert_dir, f"intruder_{ts}.jpg")
                cv2.imwrite(img_path, r["crop"])

                self.db.log_access(
                    name=r["name"], status="DENIED",
                    mask_status=r["mask_label"], location=camera_name
                )
                self._append_alert_row({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Alert_Type": "INTRUDER",
                    "Name": r["name"],
                    "Confidence": f"{r['email_conf']:.2f}",
                    "Location": camera_name,
                    "Mask_Status": r["mask_label"],
                    "Image_Path": img_path,
                    "Alert_Status": "PENDING"
                })

                # async email — non-blocking
                threading.Thread(
                    target=self.emailer.send_alert_with_image,
                    args=("INTRUDER", r["name"], r["email_conf"] / 100.0, camera_name, r["mask_label"], img_path),
                    daemon=True
                ).start()

        # footer
        cv2.putText(
            frame_bgr,
            f"{camera_name} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
        return frame_bgr
