# mask_detector.py
import torch
import cv2
import numpy as np
from torchvision import models, transforms
import torch.nn as nn

class MaskClassifier:
    def __init__(self, model_path="models/mask_detector_pytorch.pth"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Define model (must match training)
        self.model = models.mobilenet_v2(pretrained=False)
        self.model.classifier[1] = nn.Sequential(
            nn.Linear(self.model.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 2)
        )

        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval().to(self.device)
            print("✅ Mask classifier (PyTorch) loaded.")
        except Exception as e:
            print(f"⚠️ Could not load mask model: {e}")
            self.model = None

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def predict_mask(self, face_img):
        if self.model is None or face_img is None or face_img.size == 0:
            return "Unknown"
        try:
            img = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            img = self.transform(cv2.resize(img, (128, 128))).unsqueeze(0).to(self.device)
            with torch.no_grad():
                preds = self.model(img)
                label = preds.argmax(1).item()
            return "Masked" if label == 1 else "Unmasked"
        except Exception:
            return "Unknown"
