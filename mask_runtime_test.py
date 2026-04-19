# mask_runtime_test.py (FIXED)
import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import models, transforms
from PIL import Image

# ============================================================
# LOAD TRAINED MODEL
# ============================================================
MODEL_PATH = "models/mask_detector_pytorch.pth"

model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Sequential(
    nn.Linear(model.last_channel, 128),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(128, 2)
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval().to(device)
print("✅ Model loaded and ready for inference.")

# ============================================================
# IMAGE PREPROCESSING
# ============================================================
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# ============================================================
# FACE DETECTION
# ============================================================
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def predict_mask(face_img):
    """Predict if the given face image is masked or unmasked."""
    try:
        img_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)

        img_tensor = transform(pil_img).unsqueeze(0).to(device)

        with torch.no_grad():
            preds = model(img_tensor)
            label = preds.argmax(1).item()
            confidence = torch.softmax(preds, dim=1)[0][label].item()

        # ✅ Correct label mapping
        return ("Masked" if label == 0 else "Unmasked", confidence)

    except Exception as e:
        print("Prediction error:", e)
        return ("Unknown", 0.0)


# ============================================================
# REAL-TIME CAMERA LOOP
# ============================================================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot access camera.")
    exit()

print("🎥 Starting real-time mask detection... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

    for (x, y, w, h) in faces:
        face_crop = frame[y:y+h, x:x+w]
        label, conf = predict_mask(face_crop)

        # Color based on prediction
        color = (0, 255, 0) if label == "Unmasked" else (0, 0, 255)
        text = f"{label} ({conf*100:.1f}%)"

        # Draw on frame
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Real-Time Mask Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Exiting...")
