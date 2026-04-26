import time
from pathlib import Path
import cv2
import numpy as np
import joblib
from ultralytics import YOLO
import torch
from torchvision import models

from config import (
    DATA_DIR,
    RUNS_DIR,
    YOLO_WEIGHTS,
    CNN_WEIGHTS,
    POSE_FEATURE_WEIGHTS,
    INPUT_SOURCE,
    IMG_SIZE,
    POSE_FALLBACK_CONF,
    RULE_BOW_THRESHOLD,
    RULE_KNOCK_THRESHOLD,
)
from preprocessing import cnn_preprocess, extract_pose_features
from utils import resolve_yolo_weights, draw_label, fps_counter


def _pick_label(class_names, match_word):
    for name in class_names:
        if match_word in name.lower():
            return name
    return class_names[0]


def _rule_label_from_ratio(class_names, knee_x, ankle_x):
    ratio = (knee_x + 1e-6) / (ankle_x + 1e-6)
    if ratio > RULE_BOW_THRESHOLD:
        return _pick_label(class_names, "bow")
    if ratio < RULE_KNOCK_THRESHOLD:
        return _pick_label(class_names, "knock")
    return _pick_label(class_names, "normal")


def load_class_names():
    train_dir = Path(DATA_DIR) / "train"
    if train_dir.exists():
        names = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
        if names:
            return names
    return ["Bowlegs", "Knock Knees", "Normal Knee"]


def load_yolo():
    weights = resolve_yolo_weights(YOLO_WEIGHTS)
    return YOLO(str(weights))


def load_cnn(class_names):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(class_names))
    model.load_state_dict(torch.load(str(CNN_WEIGHTS), map_location=device))
    model.to(device)
    model.eval()
    return model, device


def load_pose_feature_model():
    return joblib.load(str(POSE_FEATURE_WEIGHTS))


def run_inference(source=INPUT_SOURCE):
    class_names = load_class_names()
    yolo_model = load_yolo()
    cnn_model, device = load_cnn(class_names)
    pose_model = load_pose_feature_model()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError("Cannot open video source")

    fps_gen = fps_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()

        # YOLO
        yolo_img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        yolo_res = yolo_model.predict(yolo_img, verbose=False)[0]
        yolo_probs = yolo_res.probs.data.tolist()
        yolo_idx = int(np.argmax(yolo_probs))
        yolo_label = class_names[yolo_idx]
        yolo_conf = float(yolo_probs[yolo_idx])

        # CNN
        x = cnn_preprocess(frame).to(device)
        with torch.no_grad():
            logits = cnn_model(x)
            cnn_probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        cnn_idx = int(np.argmax(cnn_probs))
        cnn_label = class_names[cnn_idx]
        cnn_conf = float(cnn_probs[cnn_idx])

        # Pose-feature
        feat = extract_pose_features(frame)
        if feat is None:
            pose_label = "Unknown"
            pose_conf = 0.0
        else:
            probs = pose_model.predict_proba(np.array([feat], dtype=np.float32))[0]
            pose_idx = int(np.argmax(probs))
            pose_label = pose_model.classes_[pose_idx]
            pose_conf = float(probs[pose_idx])
            if pose_conf < POSE_FALLBACK_CONF:
                pose_label = _rule_label_from_ratio(class_names, feat[3], feat[4])

        infer_ms = int((time.time() - t0) * 1000)
        fps = next(fps_gen)

        draw_label(frame, f"YOLO: {yolo_label} ({yolo_conf:.2f})", 30)
        draw_label(frame, f"CNN: {cnn_label} ({cnn_conf:.2f})", 60)
        draw_label(frame, f"Pose: {pose_label} ({pose_conf:.2f})", 90)
        draw_label(frame, f"Inference: {infer_ms} ms", 120, color=(0, 255, 255))
        draw_label(frame, f"FPS: {fps:.2f}", 150, color=(0, 255, 255))

        cv2.imshow("Posture Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
