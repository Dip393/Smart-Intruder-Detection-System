# surveillance_system.py
import os
import cv2
import torch
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Tuple
from ultralytics import YOLO
from facenet_pytorch import InceptionResnetV1
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from facenet_pytorch import MTCNN

from database import DatabaseManager
from email_notifier import EmailNotifier
from mask_detector import MaskClassifier


class HybridSurveillanceSystem:
    """
    Final pipeline:
      - Face detection: YOLOv8-Face (preferred) → fallback Haar cascade
      - Face recognition: FaceNet (InceptionResnetV1) + cosine similarity (L2-normalized)
      - Mask classification: your MobileNetV2 .pth (same preproc as test script)
      - Overlays rendered ABOVE the face box (no mixed top/bottom)
    """

    def __init__(self, db: DatabaseManager):
        self.db = db
        self.emailer = EmailNotifier()
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True)

        # -------- Mask classifier (your trained .pth) --------
        self.mask_model = MaskClassifier()  # loads models/mask_detector_pytorch.pth internally
        self.mask_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.mask_transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

        # -------- Alerts dir --------
        self.alert_dir = "alerts"
        os.makedirs(self.alert_dir, exist_ok=True)

        # -------- Face detector (YOLOv8-Face) with fallback --------
        self.yolo = self._try_load_yolo_face()
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # -------- FaceNet for recognition --------
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval()

        # Known embeddings (name -> 512-dim tensor)
        self.embeddings = {}
        self._load_embeddings()

        # Temporary access overrides
        self.access_overrides = {}

    # ============================================================
    # Model loading helpers
    # ============================================================
    def _try_load_yolo_face(self):
        """Try to load a YOLO face model from common paths; return None if not found."""
        candidates = [
            "models/yolov8n-face.pt",
        ]
        for path in candidates:
            if os.path.exists(path):
                try:
                    model = YOLO(path)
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
            for p in paths[:5]:  # a few samples per user for speed
                if not os.path.exists(p):
                    continue
                img = cv2.imread(p)
                if img is None:
                    continue
                emb = self._get_embedding_from_bgr(img)
                if emb is not None:
                    embs.append(emb)

            if embs:
                # Compute mean embedding and normalize again for stability
                mean_emb = F.normalize(torch.stack(embs).mean(0, keepdim=True), p=2, dim=1).squeeze(0)
                self.embeddings[name] = mean_emb

        print(f"✅ Loaded {len(self.embeddings)} embeddings.")

    def _get_embedding_from_bgr(self, bgr_img):
        """Align + embed face."""
        try:
            img = Image.fromarray(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB))
            aligned = self.mtcnn(img)
            if aligned is None:
                return None
            with torch.no_grad():
                emb = self.facenet(aligned.unsqueeze(0))
                emb = F.normalize(emb, p=2, dim=1)
            return emb.squeeze(0)
        except Exception as e:
            print("⚠️ Face embedding error:", e)
            return None

    def _identify_face(self, face_bgr) -> Tuple[str, float]:
        """Return (best_name, similarity) with L2-normalized cosine similarity."""
        emb = self._get_embedding_from_bgr(face_bgr)
        if emb is None or not self.embeddings:
            # No embedding or no references → treat as unknown with 0 similarity
            return "Unknown", 0.0

        best_name, best_sim = "Unknown", 0.0
        for name, ref in self.embeddings.items():
            # ensure ref is normalized:
            ref_n = F.normalize(ref.unsqueeze(0), p=2, dim=1).squeeze(0)
            sim = F.cosine_similarity(emb, ref_n, dim=0).item()
            if sim > best_sim:
                best_sim, best_name = sim, name

        # relaxed & realistic threshold; normalized sims for genuine should be 0.75+
        if best_sim < 0.55:
            return "Unknown", best_sim
        return best_name, best_sim

    # ============================================================
    # Mask prediction (using your .pth model & test-time preproc)
    # ============================================================
    def _predict_mask_status(self, face_bgr) -> Tuple[str, float]:
        """
        Returns (label, confidence). Label mapping follows your test:
        0 -> Masked, 1 -> Unmasked
        """
        try:
            img_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(img_rgb)
            x = self.mask_transform(pil).unsqueeze(0).to(self.mask_device)
            with torch.no_grad():
                logits = self.mask_model.model(x)
                probs = torch.softmax(logits, dim=1)[0]
                label_idx = int(torch.argmax(probs).item())
                conf = float(probs[label_idx].item())
            label = "Masked" if label_idx == 1 else "Unmasked"
            return label, conf
        except Exception:
            return "Unknown", 0.0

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
    # Detection backends
    # ============================================================
    def _detect_faces(self, frame_bgr) -> List[Tuple[int, int, int, int]]:
        """Return list of face boxes (x1, y1, x2, y2) in original coords."""
        H, W = frame_bgr.shape[:2]

        # Prefer YOLOv8-Face
        if self.yolo is not None:
            results = self.yolo(frame_bgr, verbose=False)
            boxes = []
            for b in results[0].boxes:
                conf = float(b.conf[0])
                if conf < 0.5:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                # sanity size filter
                if (x2 - x1) >= 60 and (y2 - y1) >= 60:
                    boxes.append((x1, y1, x2, y2))
            return boxes

        # Fallback: Haar cascade
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        return [(x, y, x + w, y + h) for (x, y, w, h) in faces]

    # ============================================================
    # MAIN per-frame processing
    # ============================================================
    def process_frame(self, frame_bgr, camera_name="Camera_0", admin_display="Admin"):
        boxes = self._detect_faces(frame_bgr)

        users = self.db.get_registered_users()
        name_to_relation = {v.get("name", ""): v.get("relation", "Unknown") for v in users.values()}
        registered = set(name_to_relation.keys())

        for (x1, y1, x2, y2) in boxes:
            # pad slightly to keep full head (improves recognition)
            pad = int(0.15 * max(x2 - x1, y2 - y1))
            X1 = max(0, x1 - pad)
            Y1 = max(0, y1 - pad)
            X2 = min(frame_bgr.shape[1], x2 + pad)
            Y2 = min(frame_bgr.shape[0], y2 + pad)
            face_crop = frame_bgr[Y1:Y2, X1:X2]
            if face_crop.size == 0:
                continue

            # 1) Face recognition
            name, sim = self._identify_face(face_crop)
            # Clamp similarity to a percentage for display/logging
            conf_pct = max(0.0, min(sim * 100.0, 100.0))

            # 2) Mask classification (same pipeline as your test)
            mask_label, mask_conf = self._predict_mask_status(face_crop)

            # 3) Access & relation
            authorized = (name in registered) or self._check_override(name)
            relation = name_to_relation.get(name, "Unknown")
            person_type = "Authorized" if authorized else "Intruder"
            color = (0, 255, 0) if authorized else (0, 0, 255)

            # 4) Smart confidence display
            if name == "Unknown":
                # Unknown person → low similarity → show lack of confidence
                conf_text = f"Unrecognized ({100 - conf_pct:.1f}% dissimilarity)"
                email_conf = 100 - conf_pct
            elif sim < 0.55:
                # Known but weak match → low confidence
                conf_text = f"Low confidence ({conf_pct:.1f}%)"
                email_conf = conf_pct
            else:
                # Strong match → high confidence
                conf_text = f"{conf_pct:.1f}% match"
                email_conf = conf_pct


            # 5) Draw face box
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

            # Render ALL text neatly ABOVE the box
            line_h = 22
            lines = [
                f"{name} ({conf_text})",
                f"Relation: {relation}",
                f"Type: {person_type}",
                f"Mask: {mask_label} ({mask_conf * 100:.1f}%)",
            ]

            y_start = y1 - 8 - line_h * len(lines)
            if y_start < 20:
                y_start = 20
            for i, text in enumerate(lines):
                cv2.putText(
                    frame_bgr, text,
                    (x1, y_start + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
                )

            # 6) Logging and Alerts
            if authorized:
                self.db.log_access(
                    name=name,
                    status="ACCESSED",
                    mask_status=mask_label,
                    location=camera_name
                )
            else:
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                img_path = os.path.join(self.alert_dir, f"intruder_{ts}.jpg")
                cv2.imwrite(img_path, face_crop)

                self.db.log_access(
                    name=name,
                    status="DENIED",
                    mask_status=mask_label,
                    location=camera_name
                )

                self._append_alert_row({
                    "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Alert_Type": "INTRUDER",
                    "Name": name,
                    "Confidence": f"{email_conf:.2f}",
                    "Location": camera_name,
                    "Mask_Status": mask_label,
                    "Image_Path": img_path,
                    "Alert_Status": "PENDING"
                })

                # Attempt to email the alert
                try:
                    self.emailer.send_alert_with_image(
                        alert_type="INTRUDER",
                        person_name=name,
                        confidence=email_conf / 100.0,  # normalized 0–1 for email
                        location=camera_name,
                        mask_status=mask_label,
                        image_path=img_path
                    )
                except Exception as e:
                    print("⚠️ Email sending failed:", e)

        # Footer timestamp overlay
        cv2.putText(
            frame_bgr,
            f"{camera_name} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        return frame_bgr
