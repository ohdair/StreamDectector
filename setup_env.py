import os
import sys
import shutil
import urllib.request
import importlib
import subprocess
from typing import Dict


# Public constant for default YOLOv8s model URL
MODEL_URL: str = (
    "https://github.com/ultralytics/assets/releases/download/" "v0.0.0/yolov8s.pt"
)

# Map pip package name to import module name
REQUIRED_PY_PACKAGES: Dict[str, str] = {
    "ultralytics": "ultralytics",
    "yt-dlp": "yt_dlp",
    "opencv-python": "cv2",
    "numpy": "numpy",
    "pillow": "PIL",
    "imageio-ffmpeg": "imageio_ffmpeg",
}


def ensure_packages() -> None:
    for pip_name, mod_name in REQUIRED_PY_PACKAGES.items():
        try:
            importlib.import_module(mod_name)
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])


def ensure_model(path: str, url: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return path
    try:
        print(f"[setup] Downloading model → {path}")
        urllib.request.urlretrieve(url, path)
        print("[setup] Model download complete")
        return path
    except Exception as e:
        print(
            f"[setup] Model download failed: {e}. "
            "Will rely on Ultralytics local cache (yolov8s.pt)."
        )
        return "yolov8s.pt"


def find_ffmpeg_path() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"
