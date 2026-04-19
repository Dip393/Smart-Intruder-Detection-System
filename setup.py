# download_models.py
import requests
import os
from pathlib import Path

def download_yolov8_face_models():
    """Download YOLOv8-face models from GitHub releases"""
    models_dir = Path('models')
    models_dir.mkdir(exist_ok=True)
    
    # GitHub release URLs for YOLOv8-face models
    model_urls = {
        'yolov8n-face.pt': 'https://github.com/akanametov/yolov8-face/releases/download/v0.0.1/yolov8n-face.pt',
        'yolov8s-face.pt': 'https://github.com/akanametov/yolov8-face/releases/download/v0.0.1/yolov8s-face.pt',
        'yolov8m-face.pt': 'https://github.com/akanametov/yolov8-face/releases/download/v0.0.1/yolov8m-face.pt'
    }
    
    for model_name, url in model_urls.items():
        model_path = models_dir / model_name
        if not model_path.exists():
            print(f"📥 Downloading {model_name}...")
            try:
                response = requests.get(url, stream=True)
                response.raise_for_status()
                
                with open(model_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                print(f"✅ Downloaded: {model_name}")
            except Exception as e:
                print(f"❌ Failed to download {model_name}: {e}")
        else:
            print(f"✅ {model_name} already exists")

if __name__ == "__main__":
    download_yolov8_face_models()