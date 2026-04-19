# train_model.py
import os
import cv2
from datetime import datetime
from database import DatabaseManager

class FaceTrainer:
    def __init__(self, dataset_path: str = "datasets/known_people", camera_index: int = 0):
        self.dataset_path = dataset_path
        self.camera_index = camera_index
        os.makedirs(self.dataset_path, exist_ok=True)
        self.db = DatabaseManager()

    def capture_training_images(self, name, relation, num_images=20, access_level="authorized"):
        """
        Capture images for a new user and register them.
        NOTE: We do NOT train here. FaceNet embeddings are refreshed inside app.py
        by calling surveillance_system._load_embeddings() after successful registration.
        """
        clean = "".join(c for c in name if c.isalnum() or c in (" ", "-", "_")).rstrip()
        user_folder = os.path.join(self.dataset_path, clean)
        os.makedirs(user_folder, exist_ok=True)

        cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            print("❌ Error: Could not open camera.")
            return []

        print(f"🎬 Capturing {num_images} images for {name}…")
        print("💡 Tip: include both masked and unmasked, multiple angles, good lighting.")

        image_paths = []
        count = 0
        while count < num_images:
            ret, frame = cap.read()
            if not ret:
                break

            disp = frame.copy()
            cv2.putText(disp, f"{name} ({count}/{num_images})", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp, "Press SPACE to capture | 'q' to quit", (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("Face Registration", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                fname = f"{clean}_{ts}_{count}.jpg"
                path = os.path.join(user_folder, fname)
                if cv2.imwrite(path, frame):
                    image_paths.append(path)
                    count += 1
                    print(f"✅ Captured {count}/{num_images}")
            elif key == ord("q"):
                print("⏹️ Registration cancelled.")
                break

        cap.release()
        cv2.destroyAllWindows()

        if image_paths:
            user_id = self.db.register_user(name, relation, image_paths, access_level)
            print(f"🆕 Registered {name} (id: {user_id}) with {len(image_paths)} images")
        else:
            print("⚠️ No images captured.")

        return image_paths


def main():
    trainer = FaceTrainer()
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
