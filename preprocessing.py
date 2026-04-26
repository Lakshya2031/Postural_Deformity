from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
import torch
from config import (
    IMG_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MIN_POSE_CONF,
    POSE_MODEL_COMPLEXITY,
    POSE_RELAXED_COMPLEXITY,
)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, model_complexity=POSE_MODEL_COMPLEXITY, min_detection_confidence=MIN_POSE_CONF)
pose_relaxed = mp_pose.Pose(static_image_mode=True, model_complexity=POSE_RELAXED_COMPLEXITY, min_detection_confidence=MIN_POSE_CONF)


def cnn_preprocess(image_bgr):
    img = cv2.resize(image_bgr, (IMG_SIZE, IMG_SIZE))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    x = (x - mean) / std
    return x.unsqueeze(0)


def _get_landmarks(image_bgr):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    if results.pose_landmarks:
        return results.pose_landmarks.landmark
    results = pose_relaxed.process(image_rgb)
    if results.pose_landmarks:
        return results.pose_landmarks.landmark
    return None


def _angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def extract_pose_features(image_bgr):
    lm = _get_landmarks(image_bgr)
    if lm is None:
        return None
    hip_l = [lm[23].x, lm[23].y]
    knee_l = [lm[25].x, lm[25].y]
    ankle_l = [lm[27].x, lm[27].y]
    hip_r = [lm[24].x, lm[24].y]
    knee_r = [lm[26].x, lm[26].y]
    ankle_r = [lm[28].x, lm[28].y]

    hip_dist = float(np.linalg.norm(np.array(hip_l) - np.array(hip_r)))
    knee_dist = float(np.linalg.norm(np.array(knee_l) - np.array(knee_r)))
    ankle_dist = float(np.linalg.norm(np.array(ankle_l) - np.array(ankle_r)))
    knee_x = float(abs(knee_l[0] - knee_r[0]))
    ankle_x = float(abs(ankle_l[0] - ankle_r[0]))
    knee_y = float(abs(knee_l[1] - knee_r[1]))
    ankle_y = float(abs(ankle_l[1] - ankle_r[1]))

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
    knee_mid_offset = knee_mid_x - hip_mid_x
    ankle_mid_offset = ankle_mid_x - hip_mid_x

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
