from pathlib import Path
import time
import cv2


from config import PROJECT_DIR

def resolve_yolo_weights(base_path: Path) -> Path:
    candidates = []
    if base_path.exists():
        candidates.append(base_path)
        
    fallback = PROJECT_DIR / "yolo_best.pt"
    if fallback.exists() and fallback not in candidates:
        candidates.append(fallback)
        
    runs_dir = PROJECT_DIR / "runs" / "classify"
    if runs_dir.exists():
        for run_dir in runs_dir.iterdir():
            if run_dir.is_dir():
                w = run_dir / "weights" / "best.pt"
                if w.exists() and w not in candidates:
                    candidates.append(w)
                    
    if not candidates:
        return fallback if fallback.exists() else base_path
    candidates.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return candidates[0]


def read_image(file_bytes: bytes):
    import numpy as np
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def draw_label(frame, text, y, color=(0, 255, 0)):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def fps_counter(window=20):
    times = []
    last_time = time.time()
    while True:
        now = time.time()
        times.append(now - last_time)
        if len(times) > window:
            times.pop(0)
        last_time = now
        avg = sum(times) / len(times)
        fps = 1.0 / avg if avg > 0 else 0.0
        yield fps
