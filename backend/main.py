from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pathlib import Path
import cv2
import numpy as np
import time

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_HTML = BASE_DIR / "frontend" / "ui.html"
DATA_DIR = BASE_DIR / "dataset" / "kaki-bowlegs-1"

YOLO_ROOT = BASE_DIR / "runs" / "classify"
YOLO_WEIGHTS = YOLO_ROOT / "yolo_cls" / "weights" / "best.pt"
CNN_WEIGHTS = BASE_DIR / "cnn_posture.pth"
POSE_FEATURE_WEIGHTS = BASE_DIR / "pose_feature_model.pkl"

CLASS_NAMES = ["Bowlegs", "Knock Knees", "Normal Knee"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"]
    ,
    allow_methods=["*"]
    ,
    allow_headers=["*"]
    ,
)

def _resolve_yolo_weights():
    candidates = []
    if YOLO_WEIGHTS.exists():
        candidates.append(YOLO_WEIGHTS)
        
    fallback = BASE_DIR / "yolo_best.pt"
    if fallback.exists() and fallback not in candidates:
        candidates.append(fallback)
        
    if YOLO_ROOT.exists():
        for p in YOLO_ROOT.iterdir():
            if p.is_dir():
                w = p / "weights" / "best.pt"
                if w.exists() and w not in candidates:
                    candidates.append(w)
    if candidates:
        candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        return candidates[0]
    return fallback if fallback.exists() else YOLO_WEIGHTS


YOLO_WEIGHTS = _resolve_yolo_weights()
model_yolo = YOLO(str(YOLO_WEIGHTS))


def _resolve_class_names():
    train_dir = DATA_DIR / "train"
    if train_dir.exists():
        names = [p.name for p in train_dir.iterdir() if p.is_dir()]
        names = sorted(names)
        if names:
            return names
    if hasattr(model_yolo, "names") and model_yolo.names:
        if isinstance(model_yolo.names, dict):
            return [model_yolo.names[i] for i in sorted(model_yolo.names.keys())]
        return list(model_yolo.names)
    return CLASS_NAMES


CLASS_NAMES = _resolve_class_names()
_cnn_cache = {"model": None, "device": None}


def _read_image(file_bytes: bytes):
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return img


def _yolo_predict(img_bgr):
    img = cv2.resize(img_bgr, (224, 224))
    results = model_yolo.predict(img, verbose=False)
    probs = results[0].probs.data.tolist()
    max_index = int(np.argmax(probs))
    return CLASS_NAMES[max_index], float(probs[max_index]), probs


def _lazy_import_cnn():
    try:
        import torch
        from torch import nn
        from torchvision import models
        return torch, nn, models
    except Exception:
        return None, None, None


def _get_cnn_model():
    torch, nn, models = _lazy_import_cnn()
    if torch is None:
        return None, None, None
    if _cnn_cache["model"] is not None:
        return torch, nn, _cnn_cache

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(str(CNN_WEIGHTS), map_location=device))
    model.to(device)
    model.eval()
    _cnn_cache["model"] = model
    _cnn_cache["device"] = device
    return torch, nn, _cnn_cache


def _lazy_import_pose_feature():
    try:
        import mediapipe as mp
        import joblib
        return mp, joblib
    except Exception:
        return None, None


def _pick_label(match_word):
    for name in CLASS_NAMES:
        if match_word in name.lower():
            return name
    return CLASS_NAMES[0]


def _rule_label_from_ratio(knee_x, ankle_x):
    ratio = (knee_x + 1e-6) / (ankle_x + 1e-6)
    if ratio > 1.15:
        return _pick_label("bow")
    if ratio < 0.85:
        return _pick_label("knock")
    return _pick_label("normal")


@app.get("/")
def root():
    if FRONTEND_HTML.exists():
        return FileResponse(str(FRONTEND_HTML))
    return JSONResponse({"error": "frontend/ui.html not found"}, status_code=404)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "yolo": YOLO_WEIGHTS.exists(),
        "cnn": CNN_WEIGHTS.exists(),
        "pose_feature": POSE_FEATURE_WEIGHTS.exists(),
        "class_names": CLASS_NAMES,
        "paths": {
            "yolo": str(YOLO_WEIGHTS),
            "cnn": str(CNN_WEIGHTS),
            "pose_feature": str(POSE_FEATURE_WEIGHTS),
        },
    }


@app.post("/predict")
async def predict_default(file: UploadFile = File(...)):
    return await predict_yolo(file)


@app.post("/predict/yolo")
async def predict_yolo(file: UploadFile = File(...)):
    t0 = time.time()
    content = await file.read()
    img = _read_image(content)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)
    label, conf, probs = _yolo_predict(img)
    return {
        "model": "yolo",
        "label": label,
        "confidence": conf,
        "probs": probs,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/predict/cnn")
async def predict_cnn(file: UploadFile = File(...)):
    torch, nn, cache = _get_cnn_model()
    if torch is None:
        return JSONResponse({"error": "torch/torchvision not installed"}, status_code=500)
    if not CNN_WEIGHTS.exists():
        return JSONResponse({"error": "cnn_posture.pth not found"}, status_code=404)
    model = cache["model"]
    device = cache["device"]

    t0 = time.time()
    content = await file.read()
    img = _read_image(content)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    img = cv2.resize(img, (224, 224))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    x = (x - mean) / std
    x = x.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0].tolist()
    best = int(np.argmax(probs))

    return {
        "model": "cnn",
        "label": CLASS_NAMES[best],
        "confidence": float(probs[best]),
        "probs": probs,
        "latency_ms": int((time.time() - t0) * 1000),
    }


@app.post("/explain/cnn")
async def explain_cnn(file: UploadFile = File(...)):
    torch, nn, cache = _get_cnn_model()
    if torch is None:
        return JSONResponse({"error": "torch/torchvision not installed"}, status_code=500)
    if not CNN_WEIGHTS.exists():
        return JSONResponse({"error": "cnn_posture.pth not found"}, status_code=404)

    model = cache["model"]
    device = cache["device"]

    content = await file.read()
    img = _read_image(content)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    img_resized = cv2.resize(img, (224, 224))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    x = (x - mean) / std
    x = x.unsqueeze(0).to(device)

    gradients = {"value": None}
    activations = {"value": None}

    def forward_hook(_, __, output):
        activations["value"] = output

    def backward_hook(_, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    handle_f = model.features[-1].register_forward_hook(forward_hook)
    handle_b = model.features[-1].register_full_backward_hook(backward_hook)

    model.zero_grad()
    logits = model(x)
    class_idx = int(torch.argmax(logits, dim=1))
    score = logits[0, class_idx]
    score.backward(retain_graph=True)

    handle_f.remove()
    handle_b.remove()

    weights = torch.mean(gradients["value"], dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * activations["value"], dim=1)
    cam = torch.relu(cam)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-6)

    heatmap = cam.detach().cpu().numpy()[0]
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_resized, 0.6, heatmap, 0.4, 0)

    label_text = f"{CLASS_NAMES[class_idx]}"
    cv2.putText(
        overlay,
        label_text,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    ok, buf = cv2.imencode(".jpg", overlay)
    if not ok:
        return JSONResponse({"error": "Failed to encode image"}, status_code=500)
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.post("/predict/bspline")
async def predict_bspline(file: UploadFile = File(...)):
    mp, joblib = _lazy_import_pose_feature()
    if mp is None:
        return JSONResponse({"error": "mediapipe/joblib not installed"}, status_code=500)
    if not POSE_FEATURE_WEIGHTS.exists():
        return JSONResponse({"error": "pose_feature_model.pkl not found"}, status_code=404)

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=True, model_complexity=2, min_detection_confidence=0.3)
    pose_relaxed = mp_pose.Pose(static_image_mode=True, model_complexity=1, min_detection_confidence=0.1)
    model = joblib.load(str(POSE_FEATURE_WEIGHTS))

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

    def _get_landmarks(image_bgr):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        if results.pose_landmarks:
            return results.pose_landmarks.landmark
        results = pose_relaxed.process(image_rgb)
        if results.pose_landmarks:
            return results.pose_landmarks.landmark
        return None

    def _extract_features(image_bgr):
        lm = _get_landmarks(image_bgr)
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

    t0 = time.time()
    content = await file.read()
    img = _read_image(content)
    if img is None:
        return JSONResponse({"error": "Invalid image"}, status_code=400)

    feat = _extract_features(img)
    if feat is None:
        return JSONResponse({"error": "Pose not detected"}, status_code=422)

    X = np.array([feat], dtype=np.float32)
    probs = model.predict_proba(X)[0].tolist()
    best = int(np.argmax(probs))
    pred = model.classes_[best]
    conf = float(probs[best])
    if conf < 0.55:
        pred = _rule_label_from_ratio(X[0][3], X[0][4])

    return {
        "model": "pose-feature",
        "label": pred,
        "confidence": conf,
        "probs": probs,
        "latency_ms": int((time.time() - t0) * 1000),
    }