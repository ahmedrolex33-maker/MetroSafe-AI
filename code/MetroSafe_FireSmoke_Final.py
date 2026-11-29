# -*- coding: utf-8 -*-
"""MetroSafe - Safety & Emergency - Fire/Smoke V3 runtime module (Audited & Hardened).

Purpose:
- Use the tested YOLOv8s V3 Fire/Smoke detector (ONNX preferred, PT fallback).
- Provide clean image/video inference functions with safe FPS handling & temporal confirmation.
- Keep training, dataset repair, Colab upload/install, and experiment code OUT of
  the deployment module.

Tested V3 metrics on D-Fire test split (4,306 images):
Overall: P=0.7828, R=0.7050, mAP50=0.7758, mAP50-95=0.4374
Smoke:   P=0.8367, R=0.7793, mAP50=0.8382, mAP50-95=0.5055
Fire:    P=0.7289, R=0.6307, mAP50=0.7135, mAP50-95=0.3694
"""

from __future__ import annotations
import math
import os
import shutil
from pathlib import Path
from typing import Iterable, Union

import cv2
import torch
from ultralytics import YOLO

# -----------------------------------------------------------------------------
# Configuration (Frozen V3 Operating Point)
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(os.environ.get("METROSAFE_ROOT", "/content/drive/MyDrive/MetroSafe"))
TRAIN_PROJECT = PROJECT_ROOT / "runs/fire_smoke"
V3_RUN = TRAIN_PROJECT / "yolov8s_fire_smoke_final_v3"
V3_BEST_MODEL = V3_RUN / "weights/best.pt"

FINAL_MODEL_DIR = PROJECT_ROOT / "models/fire_smoke"
FINAL_PT_MODEL = FINAL_MODEL_DIR / "fire_smoke_v3.pt"
FINAL_ONNX_MODEL = FINAL_MODEL_DIR / "fire_smoke_v3.onnx"
FINAL_CONFIG_FILE = FINAL_MODEL_DIR / "fire_smoke_v3_config.txt"

CLASS_NAMES = {0: "smoke", 1: "fire"}
IMG_SIZE = 640

FINAL_CONFIDENCE = 0.45
FIRE_CONFIDENCE = 0.45
SMOKE_CONFIDENCE = 0.50
SMOKE_MOTION_THRESH = 2.8
DEFAULT_CONFIRM_SECONDS = 2.5
DEFAULT_MAX_GAP_FRAMES = 3

DEVICE = 0 if torch.cuda.is_available() else "cpu"



def _compute_roi_motion(prev_gray, curr_gray, box) -> float:
    if prev_gray is None:
        return 0.0
    h, w = curr_gray.shape[:2]
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))
    return float(cv2.absdiff(prev_gray[y1:y2, x1:x2], curr_gray[y1:y2, x1:x2]).mean())

def _safe_fps(cap: cv2.VideoCapture, default: float = 25.0) -> float:
    """Safely extract FPS guarding against 0, NaN, Inf, None, or out-of-range metadata."""
    raw = cap.get(cv2.CAP_PROP_FPS)
    if raw is None or math.isnan(raw) or math.isinf(raw) or raw <= 0.1 or raw > 240.0:
        return float(default)
    return float(raw)


# -----------------------------------------------------------------------------
# Model management
# -----------------------------------------------------------------------------
def get_model_path(use_onnx: bool = True) -> Path:
    """Return official V3 ONNX (if preferred and present), else official PT or V3 best.pt."""
    if use_onnx and FINAL_ONNX_MODEL.exists():
        return FINAL_ONNX_MODEL
    if FINAL_PT_MODEL.exists():
        return FINAL_PT_MODEL
    if V3_BEST_MODEL.exists():
        return V3_BEST_MODEL
    raise FileNotFoundError(
        "No Fire/Smoke V3 model found. Expected one of:\n"
        f"1) {FINAL_ONNX_MODEL}\n"
        f"2) {FINAL_PT_MODEL}\n"
        f"3) {V3_BEST_MODEL}"
    )


def load_model(use_onnx: bool = True) -> YOLO:
    """Load the currently selected V3 model (ONNX preferred)."""
    return YOLO(str(get_model_path(use_onnx=use_onnx)), task="detect")


def check_runtime(use_onnx: bool = True) -> dict:
    """Print and return the runtime/model status without training anything."""
    status = {
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "device": str(DEVICE),
        "v3_best_exists": V3_BEST_MODEL.exists(),
        "official_pt_exists": FINAL_PT_MODEL.exists(),
        "official_onnx_exists": FINAL_ONNX_MODEL.exists(),
        "model_path": str(get_model_path(use_onnx=use_onnx)),
        "classes": CLASS_NAMES,
        "img_size": IMG_SIZE,
        "confidence": FINAL_CONFIDENCE,
        "confirm_seconds": DEFAULT_CONFIRM_SECONDS,
        "max_gap_frames": DEFAULT_MAX_GAP_FRAMES,
    }
    if torch.cuda.is_available():
        status["gpu"] = torch.cuda.get_device_name(0)

    print("=" * 70)
    print("METROSAFE - FIRE/SMOKE V3 RUNTIME")
    print("=" * 70)
    for key, value in status.items():
        print(f"{key}: {value}")
    return status


def promote_v3_to_official(overwrite: bool = False) -> Path:
    """Copy tested V3 best.pt to the stable deployment path intentionally."""
    if not V3_BEST_MODEL.exists():
        raise FileNotFoundError(V3_BEST_MODEL)

    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if FINAL_PT_MODEL.exists() and not overwrite:
        raise FileExistsError(
            f"Official V3 already exists: {FINAL_PT_MODEL}\n"
            "Call promote_v3_to_official(overwrite=True) only intentionally."
        )

    shutil.copy2(V3_BEST_MODEL, FINAL_PT_MODEL)
    FINAL_CONFIG_FILE.write_text(
        "MetroSafe - Fire & Smoke Detection\n"
        "Version: fire_smoke_v3\n"
        "Architecture: YOLOv8s\n"
        "Classes: 0=smoke, 1=fire\n"
        "Image Size: 640\n"
        f"Confidence: {FINAL_CONFIDENCE}\n"
        f"Temporal Confirmation: {DEFAULT_CONFIRM_SECONDS} sec\n"
        f"Max Gap Frames: {DEFAULT_MAX_GAP_FRAMES}\n"
        "Test Images: 4306\n"
        "Overall P/R/mAP50/mAP50-95: 0.7828/0.7050/0.7758/0.4374\n"
        "Smoke P/R/mAP50/mAP50-95: 0.8367/0.7793/0.8382/0.5055\n"
        "Fire P/R/mAP50/mAP50-95: 0.7289/0.6307/0.7135/0.3694\n",
        encoding="utf-8",
    )
    print("Official V3 model saved:", FINAL_PT_MODEL)
    return FINAL_PT_MODEL


# -----------------------------------------------------------------------------
# Image inference
# -----------------------------------------------------------------------------
def predict_images(
    image_paths: Iterable[Union[str, Path]],
    output_name: str = "fire_smoke_v3_image_inference",
    confidence: float = FINAL_CONFIDENCE,
    use_onnx: bool = True,
):
    """Run Fire/Smoke V3 inference on one or more image paths."""
    sources = [str(Path(p)) for p in image_paths]
    missing = [p for p in sources if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Image(s) not found: {missing}")

    model = load_model(use_onnx=use_onnx)
    return model.predict(
        source=sources,
        conf=confidence,
        imgsz=IMG_SIZE,
        device=DEVICE,
        save=True,
        project=str(PROJECT_ROOT / "outputs"),
        name=output_name,
        exist_ok=True,
        verbose=False,
    )


# -----------------------------------------------------------------------------
# Video inference + temporal confirmation
# -----------------------------------------------------------------------------
def process_video(
    input_video: Union[str, Path],
    temporal: bool = True,
    confirm_seconds: float = DEFAULT_CONFIRM_SECONDS,
    max_gap_frames: int = DEFAULT_MAX_GAP_FRAMES,
    confidence: float = FINAL_CONFIDENCE,
    use_onnx: bool = True,
) -> Path:
    """Run V3 inference on video and optionally apply temporal confirmation."""
    input_video = Path(input_video)
    if not input_video.exists():
        raise FileNotFoundError(input_video)
    if confirm_seconds <= 0:
        raise ValueError("confirm_seconds must be > 0")
    if max_gap_frames < 0:
        raise ValueError("max_gap_frames must be >= 0")
    if not 0.0 < confidence <= 1.0:
        raise ValueError("confidence must be in (0, 1]")

    model_path = get_model_path(use_onnx=use_onnx)
    model = YOLO(str(model_path), task="detect")

    output_dir = PROJECT_ROOT / "outputs" / ("temporal_logic" if temporal else "video_inference")
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "temporal_v3" if temporal else "fire_smoke_v3"
    output_video = output_dir / f"{input_video.stem}_{suffix}.mp4"

    capture = cv2.VideoCapture(str(input_video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {input_video}")

    fps = _safe_fps(capture, default=25.0)
    width = max(1, int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
    height = max(1, int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    confirm_frames = max(1, int(round(fps * confirm_seconds)))
    streak = {0: 0, 1: 0}
    gap = {0: 0, 1: 0}
    confirmed = {0: False, 1: False}
    frame_number = 0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            frame_number += 1

            result = model.predict(
                frame,
                conf=confidence,
                imgsz=IMG_SIZE,
                device=DEVICE,
                verbose=False,
            )[0]

            present = {0: False, 1: False}
            if result.boxes is not None and len(result.boxes) > 0:
                for class_id in result.boxes.cls.detach().cpu().tolist():
                    class_id = int(class_id)
                    if class_id in present:
                        present[class_id] = True

            if temporal:
                for class_id in (0, 1):
                    if present[class_id]:
                        streak[class_id] += 1
                        gap[class_id] = 0
                    else:
                        gap[class_id] += 1
                        if gap[class_id] > max_gap_frames:
                            streak[class_id] = 0
                            confirmed[class_id] = False
                    if streak[class_id] >= confirm_frames:
                        confirmed[class_id] = True

            plotted = result.plot()
            if temporal:
                if confirmed[1] and confirmed[0]:
                    status = "CONFIRMED FIRE & SMOKE"
                elif confirmed[1]:
                    status = "CONFIRMED FIRE"
                elif confirmed[0]:
                    status = "CONFIRMED SMOKE"
                elif present[1]:
                    status = "FIRE CANDIDATE"
                elif present[0]:
                    status = "SMOKE CANDIDATE"
                else:
                    status = "NORMAL"

                color = (0, 0, 255) if "CONFIRMED" in status else ((0, 215, 255) if "CANDIDATE" in status else (0, 220, 0))
                cv2.rectangle(plotted, (10, 10), (min(width - 10, 520), 55), (0, 0, 0), -1)
                cv2.putText(
                    plotted,
                    f"MetroSafe: {status}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2,
                )

            writer.write(plotted)
    finally:
        capture.release()
        writer.release()

    print("Model:", model_path)
    print("Confidence:", confidence)
    print("Temporal:", temporal)
    if temporal:
        print("Confirmation seconds:", confirm_seconds)
        print("Allowed gap frames:", max_gap_frames)
    print(f"Processed frames: {frame_number}/{total_frames}")
    print("Output:", output_video)
    return output_video


# -----------------------------------------------------------------------------
# ONNX export - run only after V3 threshold/operational settings are frozen
# -----------------------------------------------------------------------------
def export_onnx() -> Path:
    """Export the selected V3 PT model to ONNX."""
    source_model = get_model_path(use_onnx=False)
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(source_model))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=IMG_SIZE,
            simplify=True,
            dynamic=False,
            half=False,
            opset=17,
        )
    )
    if exported.resolve() != FINAL_ONNX_MODEL.resolve():
        shutil.copy2(exported, FINAL_ONNX_MODEL)
    print("ONNX:", FINAL_ONNX_MODEL)
    return FINAL_ONNX_MODEL


def verify_artifacts() -> dict:
    artifacts = {
        "V3 training best": V3_BEST_MODEL,
        "Official PT": FINAL_PT_MODEL,
        "Official ONNX": FINAL_ONNX_MODEL,
        "Config": FINAL_CONFIG_FILE,
    }
    print("=" * 70)
    print("METROSAFE - FIRE/SMOKE V3 ARTIFACTS")
    print("=" * 70)
    for name, path in artifacts.items():
        print(f'{name:<18}: {"OK" if path.exists() else "MISSING"} | {path}')
    return artifacts


if __name__ == "__main__":
    check_runtime()
    verify_artifacts()
    print("\nSafe runtime mode only. No training is executed.")
