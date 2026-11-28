# -*- coding: utf-8 -*-
"""
MetroSafe AI — Environment & Path Configuration.

Key Windows Hardening:
When the project resides inside a path with non-ASCII characters (e.g., Arabic folders
like "E:\\My data\\DT\\مشروع التخرج\\models AI"), OpenCV (cv2) and ONNX Runtime on Windows
can fail when given absolute Unicode paths. This module switches the process working
directory to PROJECT_ROOT and exports METROSAFE_ROOT="." so all 6 frozen V2.1 modules
operate exclusively on pure-ASCII relative paths without modifying their frozen code.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Resolve project root automatically from this file's location (parent of api/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env if present
env_file = PROJECT_ROOT / ".env"
if env_file.exists():
    load_dotenv(env_file)


def configure_runtime_environment() -> Path:
    """Ensure CWD is PROJECT_ROOT and METROSAFE_ROOT is a safe ASCII relative path."""
    os.chdir(PROJECT_ROOT)
    # Using "." keeps all OpenCV / ONNX paths ASCII-safe even under Arabic Windows folders
    os.environ["METROSAFE_ROOT"] = "."
    code_dir = str(PROJECT_ROOT / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return PROJECT_ROOT


# Core settings
API_TITLE = os.getenv("API_TITLE", "MetroSafe AI — Smart Metro Safety & Security API")
API_VERSION = os.getenv("API_VERSION", "2.2.0")
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
DEFAULT_CAMERA_ID = os.getenv("DEFAULT_CAMERA_ID", "CAM_METRO_MAIN_01")
CORS_ORIGINS: List[str] = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "*").split(",")
    if o.strip()
]

# Relative ASCII-safe paths (relative to PROJECT_ROOT)
OUTPUTS_DIR = Path("outputs")
UNIFIED_OUT_DIR = OUTPUTS_DIR / "unified_runtime"
SNAPSHOTS_DIR = UNIFIED_OUT_DIR / "snapshots"
UPLOADS_DIR = OUTPUTS_DIR / "api_uploads"
DB_PATH = OUTPUTS_DIR / "metrosafe_events.db"


def _env_bool(key: str, default: bool = True) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


# Module toggles (can be overridden via .env)
ENABLE_FIRE_SMOKE = _env_bool("ENABLE_FIRE_SMOKE", True)
ENABLE_FALL_FAINTING = _env_bool("ENABLE_FALL_FAINTING", True)
ENABLE_ABANDONED_LUGGAGE = _env_bool("ENABLE_ABANDONED_LUGGAGE", True)
ENABLE_CROWD_ANALYTICS = _env_bool("ENABLE_CROWD_ANALYTICS", True)
ENABLE_ALTERCATION = _env_bool("ENABLE_ALTERCATION", True)
ENABLE_ANOMALY_HARASSMENT = _env_bool("ENABLE_ANOMALY_HARASSMENT", True)
SHARE_BACKBONES = _env_bool("SHARE_BACKBONES", True)
PRELOAD_ON_STARTUP = _env_bool("PRELOAD_ON_STARTUP", True)

# Upload limits
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
