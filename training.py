from pathlib import Path
import numpy as np
import joblib
from ultralytics import YOLO
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
import torch
from torchvision import datasets, transforms, models

from config import (
    DATA_DIR,
    RUNS_DIR,
    YOLO_WEIGHTS,
    POSE_FEATURE_WEIGHTS,
    CNN_WEIGHTS,
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)
from preprocessing import extract_pose_features


def train_yolo_classifier(epochs=20, imgsz=224, batch=16, run_name="yolo_cls"):
    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=str(DATA_DIR),
        task="classify",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(RUNS_DIR),
        name=run_name,
    )
    return model, results


def build_pose_dataset(split_dir: Path):
    rows = []
    labels = []
    for cls_dir in split_dir.iterdir():
        if not cls_dir.is_dir():
            continue
        for img_path in cls_dir.iterdir():
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            import cv2
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            feat = extract_pose_features(img)
            if feat is None:
                feat = [-1.0] * 15
            rows.append(feat)
            labels.append(cls_dir.name)
    return np.array(rows, dtype=np.float32), np.array(labels)


def train_pose_feature_model():
    train_dir = Path(DATA_DIR) / "train"
    val_dir = Path(DATA_DIR) / "val"
    X_train, y_train = build_pose_dataset(train_dir)
    X_val, y_val = build_pose_dataset(val_dir)

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", ExtraTreesClassifier(n_estimators=400, random_state=42, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    acc = accuracy_score(y_val, preds)
    print("Pose-feature accuracy:", acc)
    joblib.dump(model, POSE_FEATURE_WEIGHTS)
    return model


def train_cnn(epochs=10, batch_size=16, lr=3e-4):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dir = Path(DATA_DIR) / "train"
    val_dir = Path(DATA_DIR) / "val"

    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(7),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val_tfms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_tfms)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tfms)
    class_names = train_ds.classes

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(class_names))
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        acc = correct / max(total, 1)
        print(f"Epoch {epoch}: val_acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), CNN_WEIGHTS)

    return model
