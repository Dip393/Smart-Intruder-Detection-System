# mask_trainer.py
import os
import shutil
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torch.optim import Adam
from tqdm import tqdm

# ==============================================================
# CONFIG
# ==============================================================
DATA_DIR = "datasets/mask_data"
MODEL_PATH = "models/mask_detector_pytorch.pth"
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
IMG_SIZE = 128

os.makedirs("models", exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# ==============================================================
# AUTO-SPLIT DATA (from single folder dataset)
# ==============================================================
def auto_split_dataset():
    """Automatically split with_mask/without_mask folders into train/test sets."""
    if os.path.exists(os.path.join(DATA_DIR, "train")):
        print("✅ Train/Test folders already exist. Skipping auto-split.")
        return

    with_mask_dir = os.path.join(DATA_DIR, "with_mask")
    without_mask_dir = os.path.join(DATA_DIR, "without_mask")

    if not os.path.exists(with_mask_dir) or not os.path.exists(without_mask_dir):
        print("❌ ERROR: Please download a dataset containing 'with_mask' and 'without_mask' folders.")
        print("👉 Example: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset")
        return

    print("📁 Splitting dataset into train/test folders...")

    with_mask_imgs = [os.path.join(with_mask_dir, f) for f in os.listdir(with_mask_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    without_mask_imgs = [os.path.join(without_mask_dir, f) for f in os.listdir(without_mask_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

    os.makedirs(os.path.join(DATA_DIR, "train/with_mask"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "train/without_mask"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "test/with_mask"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "test/without_mask"), exist_ok=True)

    def split_and_copy(img_list, label):
        train, test = train_test_split(img_list, test_size=0.2, random_state=42)
        for src in train:
            shutil.copy(src, os.path.join(DATA_DIR, "train", label))
        for src in test:
            shutil.copy(src, os.path.join(DATA_DIR, "test", label))

    split_and_copy(with_mask_imgs, "with_mask")
    split_and_copy(without_mask_imgs, "without_mask")

    print("✅ Dataset successfully split into train/test folders.\n")

# ==============================================================
# TRANSFORMS
# ==============================================================
def get_transforms():
    train_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    test_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return train_transforms, test_transforms

# ==============================================================
# MODEL CREATION
# ==============================================================
def create_model(device):
    model = models.mobilenet_v2(pretrained=True)
    for param in model.features.parameters():
        param.requires_grad = False  # freeze convolutional base
    model.classifier[1] = nn.Sequential(
        nn.Linear(model.last_channel, 128),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(128, 2)  # 2 classes: Masked / Unmasked
    )
    model = model.to(device)
    return model

# ==============================================================
# TRAINING FUNCTION
# ==============================================================
def train_model(model, device, train_loader, val_loader, epochs=10, lr=1e-4):
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.classifier.parameters(), lr=lr)

    best_acc = 0.0
    for epoch in range(epochs):
        model.train()
        total_loss, total_correct = 0, 0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = total_correct / len(train_loader.dataset)
        avg_loss = total_loss / len(train_loader)
        print(f"📘 Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f}")

        # Validation phase
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                preds = model(imgs).argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(f"✅ Validation Accuracy: {val_acc:.4f}")

        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"💾 Saved new best model with acc={best_acc:.4f}")

    print(f"🎯 Training Complete! Best Validation Accuracy = {best_acc:.4f}")

# ==============================================================
# MAIN EXECUTION
# ==============================================================
if __name__ == "__main__":
    auto_split_dataset()

    train_transforms, test_transforms = get_transforms()

    train_path = os.path.join(DATA_DIR, "train")
    test_path = os.path.join(DATA_DIR, "test")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("❌ ERROR: Dataset folders not found. Please ensure dataset is placed correctly.")
        exit()

    train_data = datasets.ImageFolder(train_path, transform=train_transforms)
    val_data = datasets.ImageFolder(test_path, transform=test_transforms)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🧠 Using device: {device}")

    model = create_model(device)
    train_model(model, device, train_loader, val_loader, EPOCHS, LR)
