"""Benchmark and evaluate the 3-model posture system.

Outputs:
- Prints a compact metrics table
- Writes a JSON report to ./benchmark_results.json

This is intended to be run from the repo root:
    myvenv\\Scripts\\python.exe benchmark_models.py
"""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
PROJECT_DIR = REPO_ROOT / "project"
DATA_DIR = PROJECT_DIR / "dataset" / "kaki-bowlegs-1"
VAL_DIR = DATA_DIR / "val"


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _safe_import(name: str):
    try:
        module = __import__(name)
        return module, None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


def _get_class_names(val_dir: Path) -> List[str]:
    if not val_dir.exists():
        return ["Bowlegs", "Knock Knees", "Normal Knee"]
    names = sorted([p.name for p in val_dir.iterdir() if p.is_dir()])
    return names or ["Bowlegs", "Knock Knees", "Normal Knee"]


CLASS_NAMES = _get_class_names(VAL_DIR)


@dataclass
class Metrics:
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    per_class: Dict[str, Dict[str, float]]


def _compute_metrics(y_true: List[str], y_pred: List[str]) -> Metrics:
    sklearn_metrics, err = _safe_import("sklearn.metrics")
    if err:
        raise RuntimeError(f"sklearn not available: {err}")

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0,
    )

    per_prec, per_rec, per_f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CLASS_NAMES,
        average=None,
        zero_division=0,
    )

    per_class: Dict[str, Dict[str, float]] = {}
    for i, cls in enumerate(CLASS_NAMES):
        per_class[cls] = {
            "precision": float(per_prec[i]),
            "recall": float(per_rec[i]),
            "f1": float(per_f1[i]),
            "support": int(support[i]),
        }

    return Metrics(
        accuracy=acc,
        precision_macro=float(prec),
        recall_macro=float(rec),
        f1_macro=float(f1),
        per_class=per_class,
    )


def _iter_images(split_dir: Path):
    for cls_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            yield cls_dir.name, img_path


def _load_cv2():
    cv2, err = _safe_import("cv2")
    if err:
        raise RuntimeError(f"opencv-python not available: {err}")
    import cv2 as _cv2

    return _cv2


def eval_yolo(weights_path: Path, warmup: int = 3, limit: Optional[int] = None) -> Dict[str, Any]:
    ultralytics, err = _safe_import("ultralytics")
    if err:
        raise RuntimeError(f"ultralytics not available: {err}")

    from ultralytics import YOLO

    cv2 = _load_cv2()

    model = YOLO(str(weights_path))

    # Warmup (on a single random image if available)
    warm_img = None
    for _, p in _iter_images(VAL_DIR):
        warm_img = str(p)
        break
    if warm_img is not None:
        for _ in range(warmup):
            _ = model.predict(warm_img, verbose=False)

    y_true: List[str] = []
    y_pred: List[str] = []

    latencies_ms: List[float] = []

    n = 0
    for cls, img_path in _iter_images(VAL_DIR):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        t0 = _now_ms()
        r0 = model.predict(img, verbose=False)[0]
        t1 = _now_ms()

        # Ultralytics classification returns r0.probs
        probs = r0.probs.data
        # probs can be torch tensor; convert safely
        try:
            probs_np = probs.detach().cpu().numpy()
        except Exception:  # noqa: BLE001
            probs_np = np.array(probs)

        pred_idx = int(np.argmax(probs_np))
        pred = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else str(pred_idx)

        y_true.append(cls)
        y_pred.append(pred)
        latencies_ms.append(t1 - t0)

        n += 1
        if limit is not None and n >= limit:
            break

    metrics = _compute_metrics(y_true, y_pred)

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "model": "YOLO (Ultralytics classifier)",
        "weights": str(weights_path),
        "n_eval": len(y_true),
        "metrics": metrics.__dict__,
        "latency_ms": {"avg": avg_ms, "p95": p95_ms},
        "fps": fps,
    }


def eval_cnn(weights_path: Path, warmup: int = 5, limit: Optional[int] = None) -> Dict[str, Any]:
    torch, err = _safe_import("torch")
    if err:
        raise RuntimeError(f"torch not available: {err}")

    torchvision, err = _safe_import("torchvision")
    if err:
        raise RuntimeError(f"torchvision not available: {err}")

    from torchvision import datasets, transforms, models
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"

    IMG_SIZE = 224
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    val_tfms = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    ds = datasets.ImageFolder(str(VAL_DIR), transform=val_tfms)
    classes = ds.classes

    # Build model matching training code (mobilenet_v3_small)
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(classes))

    state = torch.load(str(weights_path), map_location=device)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    # Optional cap for speed
    indices = list(range(len(ds)))
    if limit is not None:
        indices = indices[:limit]

    # Warmup
    if indices:
        x0, _ = ds[indices[0]]
        x0 = x0.unsqueeze(0).to(device)
        for _ in range(warmup):
            with torch.no_grad():
                _ = model(x0)

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []

    for idx in indices:
        x, y = ds[idx]
        x = x.unsqueeze(0).to(device)

        t0 = _now_ms()
        with torch.no_grad():
            logits = model(x)
        t1 = _now_ms()

        pred_idx = int(torch.argmax(logits, dim=1).detach().cpu().item())
        y_true.append(classes[int(y)])
        y_pred.append(classes[pred_idx])
        latencies_ms.append(t1 - t0)

    # Align CLASS_NAMES with dataset folder names
    global CLASS_NAMES
    CLASS_NAMES = classes

    metrics = _compute_metrics(y_true, y_pred)
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "model": "CNN (MobileNetV3-Small)",
        "weights": str(weights_path),
        "device": device,
        "n_eval": len(y_true),
        "metrics": metrics.__dict__,
        "latency_ms": {"avg": avg_ms, "p95": p95_ms},
        "fps": fps,
    }


def eval_pose_feature(weights_path: Path, warmup: int = 2, limit: Optional[int] = 150) -> Dict[str, Any]:
    """Pose-feature is slow (MediaPipe per image). Default evaluates a capped subset."""

    joblib, err = _safe_import("joblib")
    if err:
        raise RuntimeError(f"joblib not available: {err}")

    mp, err = _safe_import("mediapipe")
    if err:
        raise RuntimeError(f"mediapipe not available: {err}")

    cv2 = _load_cv2()

    import joblib
    import mediapipe as mp

    model = joblib.load(str(weights_path))

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.3)
    pose_relaxed = mp_pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.1)

    def _angle(a, b, c):
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        ba = a - b
        bc = c - b
        cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

    def _pair_dist(p1, p2):
        return float(np.linalg.norm(np.array(p1) - np.array(p2)))

    def _x_dist(p1, p2):
        return float(abs(p1[0] - p2[0]))

    def _y_dist(p1, p2):
        return float(abs(p1[1] - p2[1]))

    def _get_pose_landmarks(image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        r = pose.process(image_rgb)
        if r.pose_landmarks:
            return r.pose_landmarks.landmark
        r = pose_relaxed.process(image_rgb)
        if r.pose_landmarks:
            return r.pose_landmarks.landmark
        return None

    def extract_pose_features(image_bgr):
        lm = _get_pose_landmarks(image_bgr)
        if lm is None:
            return None
        hip_l = [lm[23].x, lm[23].y]
        knee_l = [lm[25].x, lm[25].y]
        ankle_l = [lm[27].x, lm[27].y]
        hip_r = [lm[24].x, lm[24].y]
        knee_r = [lm[26].x, lm[26].y]
        ankle_r = [lm[28].x, lm[28].y]

        hip_dist = _pair_dist(hip_l, hip_r)
        knee_dist = _pair_dist(knee_l, knee_r)
        ankle_dist = _pair_dist(ankle_l, ankle_r)
        knee_x = _x_dist(knee_l, knee_r)
        ankle_x = _x_dist(ankle_l, ankle_r)
        knee_y = _y_dist(knee_l, knee_r)
        ankle_y = _y_dist(ankle_l, ankle_r)

        left_angle = _angle(hip_l, knee_l, ankle_l)
        right_angle = _angle(hip_r, knee_r, ankle_r)

        eps = 1e-6
        hip_norm = hip_dist + eps
        knee_over_ankle = (ankle_x - knee_x) / hip_norm
        knee_ratio = knee_x / hip_norm
        ankle_ratio = ankle_x / hip_norm
        knee_ankle_ratio = (knee_x + eps) / (ankle_x + eps)

        hip_mid_x = (hip_l[0] + hip_r[0]) / 2.0
        knee_mid_x = (knee_l[0] + knee_r[0]) / 2.0
        ankle_mid_x = (ankle_l[0] + ankle_r[0]) / 2.0
        knee_mid_offset = (knee_mid_x - hip_mid_x)
        ankle_mid_offset = (ankle_mid_x - hip_mid_x)

        return [
            hip_dist,
            knee_dist,
            ankle_dist,
            knee_x,
            ankle_x,
            knee_y,
            ankle_y,
            knee_over_ankle,
            knee_ratio,
            ankle_ratio,
            knee_ankle_ratio,
            knee_mid_offset,
            ankle_mid_offset,
            left_angle,
            right_angle,
        ]

    # Warmup on first image
    warm_img = None
    for _, p in _iter_images(VAL_DIR):
        warm_img = str(p)
        break
    if warm_img is not None:
        img = cv2.imread(warm_img)
        if img is not None:
            for _ in range(warmup):
                feat = extract_pose_features(img)
                if feat is not None:
                    _ = model.predict_proba([feat])

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []

    n = 0
    for cls, img_path in _iter_images(VAL_DIR):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        t0 = _now_ms()
        feat = extract_pose_features(img)
        if feat is None:
            pred = "Unknown"
        else:
            probs = model.predict_proba([feat])[0]
            best = int(np.argmax(probs))
            pred = str(model.classes_[best])
        t1 = _now_ms()

        # Skip unknowns from metrics (pose not detected) but count latency
        if pred != "Unknown":
            y_true.append(cls)
            y_pred.append(pred)

        latencies_ms.append(t1 - t0)

        n += 1
        if limit is not None and n >= limit:
            break

    # Align class names to those seen
    if hasattr(model, "classes_"):
        global CLASS_NAMES
        CLASS_NAMES = list(model.classes_)

    metrics = _compute_metrics(y_true, y_pred) if y_true else Metrics(0, 0, 0, 0, {})
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "model": "Pose-feature (MediaPipe + ExtraTrees)",
        "weights": str(weights_path),
        "n_eval_total": n,
        "n_eval_with_pose": len(y_true),
        "metrics": metrics.__dict__,
        "latency_ms": {"avg": avg_ms, "p95": p95_ms},
        "fps": fps,
        "note": "Pose-feature metrics exclude frames where pose was not detected.",
    }


def _pick_yolo_weights() -> Optional[Path]:
    candidates = [
        PROJECT_DIR / "yolo_best.pt",
        PROJECT_DIR / "runs" / "classify" / "train6" / "weights" / "best.pt",
        PROJECT_DIR / "runs" / "yolo_cls" / "weights" / "best.pt",
        PROJECT_DIR / "runs" / "classify" / "train5" / "weights" / "best.pt",
        PROJECT_DIR / "runs" / "classify" / "train4" / "weights" / "best.pt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def main() -> int:
    if not VAL_DIR.exists():
        raise FileNotFoundError(f"Validation dir not found: {VAL_DIR}")

    yolo_weights = _pick_yolo_weights()
    cnn_weights = PROJECT_DIR / "cnn_posture.pth"
    pose_weights = PROJECT_DIR / "pose_feature_model.pkl"

    results: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "platform": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "processor": platform.processor(),
        },
        "paths": {
            "val_dir": str(VAL_DIR),
        },
        "models": [],
    }

    if yolo_weights is not None:
        print(f"[1/3] Evaluating YOLO: {yolo_weights}")
        results["models"].append(eval_yolo(yolo_weights))
    else:
        print("[1/3] YOLO weights not found; skipping.")

    if cnn_weights.exists():
        print(f"[2/3] Evaluating CNN: {cnn_weights}")
        results["models"].append(eval_cnn(cnn_weights))
    else:
        print("[2/3] CNN weights not found; skipping.")

    if pose_weights.exists():
        print(f"[3/3] Evaluating Pose-feature: {pose_weights}")
        results["models"].append(eval_pose_feature(pose_weights))
    else:
        print("[3/3] Pose-feature weights not found; skipping.")

    out_path = REPO_ROOT / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== Summary (macro) ===")
    for m in results["models"]:
        met = m.get("metrics", {})
        print(
            f"- {m['model']}: acc={met.get('accuracy', 0):.4f} "
            f"f1={met.get('f1_macro', 0):.4f} "
            f"lat={m.get('latency_ms', {}).get('avg', 0):.2f}ms "
            f"fps={m.get('fps', 0):.2f}"
        )

    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
