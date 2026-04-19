# train_model.py  (patched version with YOLOv8-Face + MTCNN)
import os
import cv2
import numpy as np
from datetime import datetime
from database import DatabaseManager
from ultralytics import YOLO
from facenet_pytorch import MTCNN
from PIL import Image
import torch

class FaceTrainer:
    def __init__(
        self,
        dataset_path: str = "datasets/known_people",
        camera_index: int = 0,
        use_yolo: bool = True,
        use_alignment: bool = True,
        yolo_weights: str = "models/yolov8n-face.pt"
    ):
        """
        FaceTrainer: Captures clean face samples for user registration.

        Args:
            dataset_path: Folder to store user face images.
            camera_index: Webcam index (0 = default camera).
            use_yolo: Whether to use YOLOv8-Face for detection.
            use_alignment: Whether to align faces with MTCNN after detection.
            yolo_weights: Path to YOLOv8-Face weights file.
        """
        self.dataset_path = dataset_path
        self.camera_index = camera_index
        os.makedirs(self.dataset_path, exist_ok=True)
        self.db = DatabaseManager()

        # Detection and alignment models
        self.use_yolo = use_yolo and os.path.exists(yolo_weights)
        self.use_alignment = use_alignment

        self.yolo = YOLO(yolo_weights) if self.use_yolo else None
        self.mtcnn = MTCNN(image_size=160, margin=20, post_process=True) if self.use_alignment else None

        if self.use_yolo:
            print(f"✅ YOLOv8-Face loaded from {yolo_weights}")
        else:
            print("⚠️ YOLOv8-Face not found. Falling back to raw OpenCV frames.")
        if self.use_alignment:
            print("✅ MTCNN alignment enabled.")
        else:
            print("⚠️ Face alignment disabled.")

    # ============================================================
    # FACE DETECTION USING YOLOv8-Face
    # ============================================================
    def _detect_best_face(self, frame_bgr, min_conf=0.5, min_size=80):
        """Detect the most confident and largest face using YOLOv8-Face."""
        if self.yolo is None:
            return None
        results = self.yolo(frame_bgr, verbose=False)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None

        best_box = None
        best_area = 0
        for b in results[0].boxes:
            conf = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            w, h = x2 - x1, y2 - y1
            if conf >= min_conf and w >= min_size and h >= min_size:
                area = w * h
                if area > best_area:
                    best_area = area
                    best_box = (x1, y1, x2, y2)
        return best_box

    # ============================================================
    # FACE CROPPING + ALIGNMENT
    # ============================================================
    def _crop_and_align(self, frame_bgr, box, pad_ratio=0.15):
        """Crop face region and align using MTCNN (if enabled)."""
        H, W = frame_bgr.shape[:2]
        if box is None:
            return None
        x1, y1, x2, y2 = box
        pad = int(pad_ratio * max(x2 - x1, y2 - y1))
        X1, Y1 = max(0, x1 - pad), max(0, y1 - pad)
        X2, Y2 = min(W, x2 + pad), min(H, y2 + pad)
        crop = frame_bgr[Y1:Y2, X1:X2]
        if crop.size == 0:
            return None

        if self.mtcnn is None:
            return crop

        try:
            img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            aligned = self.mtcnn(img)
            if aligned is None:
                print("⚠️ No face aligned, skipping frame.")
                return None
            aligned_np = (aligned.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            aligned_bgr = cv2.cvtColor(aligned_np, cv2.COLOR_RGB2BGR)
            return aligned_bgr
        except Exception as e:
            print("⚠️ Alignment failed:", e)
            return None


    # ============================================================
    # CAPTURE TRAINING IMAGES
    # ============================================================
    def capture_training_images(self, name, relation, num_images=20, access_level="authorized"):
        clean = "".join(c for c in name if c.isalnum() or c in (" ", "-", "_")).rstrip()
        user_folder = os.path.join(self.dataset_path, clean)
        os.makedirs(user_folder, exist_ok=True)

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("❌ Error: Could not open camera.")
            return []

        print(f"\n🎬 Capturing {num_images} images for {name}...")
        print("💡 Tip: Turn your head slightly, include masked & unmasked, good lighting.\n")

        image_paths = []
        count = 0
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                break

            disp = frame.copy()
            cv2.putText(disp, f"{name} ({count}/{num_images})", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(disp, "Press SPACE to capture | 'q' to quit", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Preview YOLO face box
            box = self._detect_best_face(frame) if self.use_yolo else None
            if box:
                x1, y1, x2, y2 = box
                cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 255), 2)

            cv2.imshow("Face Registration", disp)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):  # Capture
                if self.use_yolo:
                    if box is None:
                        print("⚠️ No face detected. Try again.")
                        continue
                    face_crop = self._crop_and_align(frame, box)
                    if face_crop is None:
                        print("⚠️ Crop failed. Try again.")
                        continue
                    to_save = face_crop
                else:
                    to_save = frame

                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"{clean}_{ts}_{count}.jpg"
                save_path = os.path.join(user_folder, fname)

                if cv2.imwrite(save_path, to_save):
                    image_paths.append(save_path)
                    count += 1
                    print(f"✅ Saved {count}/{num_images}: {save_path}")
                else:
                    print("❌ Save failed.")

            elif key == ord("q"):  # Quit
                print("⏹️ Registration cancelled.")
                break

        cap.release()
        cv2.destroyAllWindows()

        if image_paths:
            user_id = self.db.register_user(name, relation, image_paths, access_level)
            print(f"🆕 Registered {name} (id: {user_id}) with {len(image_paths)} images.")
        else:
            print("⚠️ No images captured.")

        return image_paths


# ============================================================
# MAIN EXECUTION
# ============================================================
def main():
    trainer = FaceTrainer(
        use_yolo=True,
        use_alignment=True,
        yolo_weights="models/yolov8n-face.pt"
    )

    print("\n=== Smart Surveillance - Register New User ===")
    name = input("Enter name: ").strip()
    if not name:
        print("❌ Name required.")
        return
    relation = input("Enter relation (e.g., Family, Guest): ").strip() or "Unknown"
    access_level = input("Access level (authorized/guest/restricted): ").strip() or "authorized"
    trainer.capture_training_images(name, relation, 20, access_level)
    print("🎉 Registration complete!")


if __name__ == "__main__":
    main()
