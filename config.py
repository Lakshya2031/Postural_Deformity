from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR
DATA_DIR = PROJECT_DIR / "dataset" / "kaki-bowlegs-1"
RUNS_DIR = PROJECT_DIR / "runs"

YOLO_WEIGHTS = RUNS_DIR / "classify" / "yolo_cls" / "weights" / "best.pt"
CNN_WEIGHTS = PROJECT_DIR / "cnn_posture.pth"
POSE_FEATURE_WEIGHTS = PROJECT_DIR / "pose_feature_model.pkl"

INPUT_SOURCE = 0
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MIN_POSE_CONF = 0.1
POSE_MODEL_COMPLEXITY = 2
POSE_RELAXED_COMPLEXITY = 1

POSE_FALLBACK_CONF = 0.55
RULE_BOW_THRESHOLD = 1.15
RULE_KNOCK_THRESHOLD = 0.85

LOG_FILE = BASE_DIR / "logs" / "inference.log"
