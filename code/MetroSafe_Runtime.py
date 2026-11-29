# -*- coding: utf-8 -*-
"""
MetroSafe – Unified AI Runtime Package (MetroSafe_Runtime.py — V3.0 HIGH-PRECISION EDITION)
Integrates all 6 Frozen MetroSafe AI Modules under a single Unified Event Schema (11 Fields)
with Shared Perception Backbone Caching (yolo11s.pt & yolo11n-pose.pt), ByteTrack Reset,
Pose Quality Gate for Fall/Fainting, Safe FPS Guards, and Full MP4 + CSV + JSON Output:
  1. FireDetector              (Fire & Smoke V3 FINAL — ONNX/PT)
  2. FallDetector              (Fall & Possible Fainting V2.4 FINAL — Pose Quality Gate + deque)
  3. AbandonedLuggageDetector  (Abandoned Luggage V1.0 FINAL — MP4 + CSV + JSON)
  4. CrowdAnalyticsEngine      (Crowd Analytics V1.0 FINAL — IN/OUT, 280 Cap, Heatmap)
  5. AltercationDetector       (Physical Altercation V1.0 FINAL — Threshold 0.50)
  6. AnomalyHarassmentDetector (Harassment & Behavioral Anomaly V1.0 FINAL — 4 Cues + Crowd Guard)
"""

from __future__ import annotations
import importlib.util
import json
import math
import os
import sys
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(os.environ.get("METROSAFE_ROOT", "/content/drive/MyDrive/MetroSafe"))
CODE_DIR     = PROJECT_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_fps(cap: cv2.VideoCapture, default: float = 25.0) -> float:
    """Safely extract FPS guarding against 0, NaN, Inf, None, or corrupt metadata."""
    raw = cap.get(cv2.CAP_PROP_FPS)
    if raw is None or math.isnan(raw) or math.isinf(raw) or raw <= 0.1 or raw > 240.0:
        return float(default)
    return float(raw)


def _reset_ultralytics_tracker(model: YOLO) -> None:
    """Prevent ByteTrack ID / Kalman state leakage across consecutive videos or shared modules."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for trk in trackers:
                if hasattr(trk, "reset"):
                    trk.reset()


def make_unified_event(
    event_type: str,
    camera_id: str,
    timestamp_sec: Optional[float],
    severity: str,
    message: str,
    confidence: Optional[float] = None,
    evidence_image: Optional[str] = None,
    evidence_clip: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    event_id: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> Dict[str, Any]:
    """Canonical MetroSafe 11-Field Unified Event Schema contract for Backend / DB / WebSocket."""
    return {
        "event_id": event_id or f"evt_{event_type.lower()}_{uuid.uuid4().hex[:8]}",
        "event_type": str(event_type),
        "camera_id": str(camera_id),
        "timestamp": timestamp or _iso_now(),
        "timestamp_sec": round(float(timestamp_sec), 3) if timestamp_sec is not None else None,
        "severity": str(severity),
        "confidence": round(float(confidence), 4) if confidence is not None else None,
        "message": str(message),
        "evidence_image": str(evidence_image) if evidence_image else None,
        "evidence_clip": str(evidence_clip) if evidence_clip else None,
        "metadata": metadata or {},
    }


def _normalize_events(events: List[Dict[str, Any]], camera_id: str, default_clip: Optional[str] = None) -> List[Dict[str, Any]]:
    """Enforce strict 11-field Unified Event Schema compliance across all 6 modules."""
    normalized: List[Dict[str, Any]] = []
    for ev in events or []:
        normalized.append(
            make_unified_event(
                event_id=ev.get("event_id"),
                event_type=ev.get("event_type", "UNKNOWN"),
                camera_id=ev.get("camera_id") or camera_id,
                timestamp=ev.get("timestamp"),
                timestamp_sec=ev.get("timestamp_sec"),
                severity=ev.get("severity", "medium"),
                confidence=ev.get("confidence"),
                message=ev.get("message", ""),
                evidence_image=ev.get("evidence_image"),
                evidence_clip=ev.get("evidence_clip") or default_clip,
                metadata=ev.get("metadata") or {},
            )
        )
    return normalized


def _load_module_from_path(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Required frozen module not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save_module_json(out_dir: Path, filename: str, payload: Dict[str, Any]) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / filename
    payload.setdefault("summary", {})["result_json"] = str(jp)
    jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return str(jp)




# =============================================================================
# SHARED HIGH-PRECISION FILTERS (V3.0)
# =============================================================================
MIN_PERSON_CONF = 0.50
MIN_PERSON_AREA_RATIO = 0.015   # Reject tiny wall frames / distant ghost noise (<1.5% of frame)
MIN_PERSON_HEIGHT_PX = 60.0     # Reject micro boxes (<60px tall)


def is_valid_person_box(
    box: np.ndarray,
    frame_w: int,
    frame_h: int,
    conf: Optional[float] = None,
    min_conf: float = MIN_PERSON_CONF,
    min_area_ratio: float = MIN_PERSON_AREA_RATIO,
    min_height_px: float = MIN_PERSON_HEIGHT_PX,
) -> bool:
    """Reject tiny wall-poster/reflection ghost detections and low-confidence boxes."""
    if conf is not None and float(conf) < float(min_conf):
        return False
    bw = max(0.0, float(box[2] - box[0]))
    bh = max(0.0, float(box[3] - box[1]))
    if bh < float(min_height_px) or bw < 20.0:
        return False
    frame_area = max(1.0, float(frame_w * frame_h))
    if (bw * bh) / frame_area < float(min_area_ratio):
        return False
    return True


def _compute_roi_motion(prev_gray: Optional[np.ndarray], curr_gray: np.ndarray, box: np.ndarray) -> float:
    """Mean absolute pixel intensity change inside bounding box (rejects static plastic bags/pillows)."""
    if prev_gray is None:
        return 0.0
    h, w = curr_gray.shape[:2]
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(x1 + 1, min(w, int(box[2])))
    y2 = max(y1 + 1, min(h, int(box[3])))
    diff = cv2.absdiff(prev_gray[y1:y2, x1:x2], curr_gray[y1:y2, x1:x2])
    return float(np.mean(diff))


# =============================================================================
# 1. FIRE & SMOKE DETECTOR WRAPPER (V3 FINAL)
# =============================================================================
class FireDetector:
    VERSION = "V3.0_HIGH_PRECISION"
    CLASS_NAMES = {0: "SMOKE", 1: "FIRE"}
    IMG_SIZE = 640
    FINAL_CONFIDENCE = 0.45        # Base prediction threshold (fire >= 0.45, smoke >= 0.50)
    FIRE_CONFIDENCE = 0.45
    SMOKE_CONFIDENCE = 0.50
    SMOKE_MOTION_THRESH = 2.8      # Rejects completely static gray/white objects (bags, pillows, walls)
    CONFIRM_SECONDS = 2.5          # High-precision temporal confirmation window
    MAX_GAP_FRAMES = 3

    def __init__(self, camera_id: str = "CAM_01", use_onnx: bool = True, confidence: float = FINAL_CONFIDENCE):
        self.camera_id = camera_id
        self.use_onnx = use_onnx
        self.confidence = float(confidence)
        self.device = 0 if torch.cuda.is_available() else "cpu"

        model_dir = PROJECT_ROOT / "models/fire_smoke"
        onnx_p = model_dir / "fire_smoke_v3.onnx"
        pt_p = model_dir / "fire_smoke_v3.pt"
        best_p = PROJECT_ROOT / "runs/fire_smoke/yolov8s_fire_smoke_final_v3/weights/best.pt"

        if use_onnx and onnx_p.exists():
            self.model_path = onnx_p
        elif pt_p.exists():
            self.model_path = pt_p
        elif best_p.exists():
            self.model_path = best_p
        else:
            raise FileNotFoundError(f"Fire/Smoke V3 model weights not found in {model_dir}")

        self.model = YOLO(str(self.model_path), task="detect")

    def process_image(self, image_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/fire_smoke/final_runtime") -> Dict[str, Any]:
        img_p = Path(image_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        img = cv2.imread(str(img_p))
        if img is None:
            raise ValueError(f"Could not read image: {img_p}")

        res = self.model.predict(
            source=img, conf=self.confidence, imgsz=self.IMG_SIZE, device=self.device, verbose=False
        )[0]

        detections: List[Dict[str, Any]] = []
        if res.boxes is not None and len(res.boxes) > 0:
            for cls_id, cf in zip(res.boxes.cls.cpu().numpy().astype(int), res.boxes.conf.cpu().numpy()):
                detections.append({
                    "class_id": int(cls_id),
                    "class": self.CLASS_NAMES.get(int(cls_id), str(cls_id)),
                    "conf": round(float(cf), 4),
                })

        classes = {d["class"] for d in detections}
        final_status = (
            "FIRE & SMOKE" if {"FIRE", "SMOKE"}.issubset(classes)
            else ("FIRE" if "FIRE" in classes else ("SMOKE" if "SMOKE" in classes else "NORMAL"))
        )

        out_img = out_dir / f"{img_p.stem}_fire_v3{img_p.suffix}"
        plotted = res.plot()
        color = (0, 0, 255) if "FIRE" in classes else ((0, 165, 255) if "SMOKE" in classes else (0, 220, 0))
        cv2.rectangle(plotted, (10, 10), (min(img.shape[1] - 10, 480), 55), (0, 0, 0), -1)
        cv2.putText(plotted, f"Fire V3: {final_status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.imwrite(str(out_img), plotted)

        events: List[Dict[str, Any]] = []
        for det in detections:
            cls_name = det["class"]
            if cls_name in {"FIRE", "SMOKE"}:
                events.append(
                    make_unified_event(
                        event_type=cls_name,
                        camera_id=self.camera_id,
                        timestamp_sec=0.0,
                        severity="critical" if cls_name == "FIRE" else "high",
                        confidence=det["conf"],
                        message=f"{cls_name} detected in image frame.",
                        evidence_image=str(out_img),
                        metadata={"module_version": self.VERSION, "model_file": self.model_path.name},
                    )
                )

        payload = {
            "summary": {
                "module": "fire_smoke",
                "module_version": self.VERSION,
                "final_status": final_status,
                "detections": detections,
                "output_image": str(out_img),
            },
            "events": events,
        }
        _save_module_json(out_dir, f"{img_p.stem}_fire_v3_result.json", payload)
        return payload

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/fire_smoke/final_runtime", save_video: bool = True) -> Dict[str, Any]:
        vid_p = Path(video_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(vid_p))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {vid_p}")

        fps = _safe_fps(cap, default=25.0)
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))
        confirm_f = max(1, int(round(self.CONFIRM_SECONDS * fps)))

        out_vid: Optional[Path] = out_dir / f"{vid_p.stem}_fire_v3_runtime.mp4" if save_video else None
        writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_vid else None
        if writer is not None and not writer.isOpened():
            writer = None
            out_vid = None

        f_str = f_gap = s_str = s_gap = 0
        c_fire = c_smoke = False
        first_fire_sec: Optional[float] = None
        first_smoke_sec: Optional[float] = None
        max_fire_conf = 0.0
        max_smoke_conf = 0.0
        debug_rows = []
        frame_idx = 0
        prev_gray = None
        smoke_motion_frames = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                sec = round(frame_idx / fps, 3)
                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                pred_conf = min(self.confidence, self.FIRE_CONFIDENCE, self.SMOKE_CONFIDENCE)
                res = self.model.predict(
                    source=frame, conf=pred_conf, imgsz=self.IMG_SIZE, device=self.device, verbose=False
                )[0]

                hf = hs = False
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                    cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                    confs = res.boxes.conf.cpu().numpy()
                    for box, cid, cf in zip(boxes_xyxy, cls_ids, confs):
                        cf_f = float(cf)
                        if cid == 1 and cf_f >= max(self.confidence, self.FIRE_CONFIDENCE):
                            hf = True
                            max_fire_conf = max(max_fire_conf, cf_f)
                        elif cid == 0 and cf_f >= max(self.confidence, self.SMOKE_CONFIDENCE):
                            # Dynamic Smoke Motion Gate: real smoke drifts/expands; static bags/pillows do not
                            motion_score = _compute_roi_motion(prev_gray, curr_gray, box)
                            if motion_score >= self.SMOKE_MOTION_THRESH or cf_f >= 0.80:
                                hs = True
                                smoke_motion_frames += 1
                                max_smoke_conf = max(max_smoke_conf, cf_f)
                prev_gray = curr_gray

                f_str, f_gap = (f_str + 1, 0) if hf else (0 if f_gap + 1 > self.MAX_GAP_FRAMES else f_str, f_gap + 1)
                s_str, s_gap = (s_str + 1, 0) if hs else (0 if s_gap + 1 > self.MAX_GAP_FRAMES else s_str, s_gap + 1)

                if f_str >= confirm_f:
                    c_fire = True
                    if first_fire_sec is None:
                        first_fire_sec = sec
                if s_str >= confirm_f:
                    c_smoke = True
                    if first_smoke_sec is None:
                        first_smoke_sec = sec

                st = (
                    "CONFIRMED FIRE & SMOKE" if (c_fire and c_smoke)
                    else ("CONFIRMED FIRE" if c_fire
                    else ("CONFIRMED SMOKE" if c_smoke
                    else ("CANDIDATE" if (hf or hs) else "NORMAL")))
                )

                debug_rows.append({
                    "frame": frame_idx,
                    "sec": sec,
                    "status": st,
                    "fire_detected": int(hf),
                    "smoke_detected": int(hs),
                    "fire_streak": f_str,
                    "smoke_streak": s_str,
                })

                if writer is not None:
                    plotted = res.plot()
                    color = (0, 0, 255) if "CONFIRMED" in st else ((0, 215, 255) if st == "CANDIDATE" else (0, 220, 0))
                    cv2.rectangle(plotted, (10, 10), (min(w - 10, 520), 55), (0, 0, 0), -1)
                    cv2.putText(plotted, f"Fire V3: {st}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
                    writer.write(plotted)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        csv_p = out_dir / f"{vid_p.stem}_fire_v3_debug.csv"
        cols = ["frame", "sec", "status", "fire_detected", "smoke_detected", "fire_streak", "smoke_streak"]
        pd.DataFrame(debug_rows, columns=cols).to_csv(csv_p, index=False)

        final_status = (
            "CONFIRMED FIRE & SMOKE" if (c_fire and c_smoke)
            else ("CONFIRMED FIRE" if c_fire
            else ("CONFIRMED SMOKE" if c_smoke else "NORMAL"))
        )

        events: List[Dict[str, Any]] = []
        if c_fire:
            events.append(
                make_unified_event(
                    event_type="FIRE",
                    camera_id=self.camera_id,
                    timestamp_sec=first_fire_sec,
                    severity="critical",
                    confidence=max_fire_conf,
                    message="Confirmed fire hazard detected in video stream.",
                    evidence_clip=str(out_vid) if out_vid else None,
                    metadata={"final_status": final_status, "module_version": self.VERSION, "model_file": self.model_path.name},
                )
            )
        if c_smoke:
            events.append(
                make_unified_event(
                    event_type="SMOKE",
                    camera_id=self.camera_id,
                    timestamp_sec=first_smoke_sec,
                    severity="high",
                    confidence=max_smoke_conf,
                    message="Confirmed smoke hazard detected in video stream.",
                    evidence_clip=str(out_vid) if out_vid else None,
                    metadata={"final_status": final_status, "module_version": self.VERSION, "model_file": self.model_path.name},
                )
            )

        payload = {
            "summary": {
                "module": "fire_smoke",
                "module_version": self.VERSION,
                "frames_processed": frame_idx,
                "fps": round(fps, 2),
                "final_status": final_status,
                "confirmed_fire": int(c_fire),
                "confirmed_smoke": int(c_smoke),
                "first_confirmed_fire_sec": first_fire_sec,
                "first_confirmed_smoke_sec": first_smoke_sec,
                "output_video": str(out_vid) if out_vid else None,
                "debug_csv": str(csv_p),
            },
            "events": events,
        }
        _save_module_json(out_dir, f"{vid_p.stem}_fire_v3_result.json", payload)
        return payload


# =============================================================================
# 2. FALL & POSSIBLE FAINTING DETECTOR (V2.4 FINAL — POSE QUALITY GATE + DEQUE)
# =============================================================================
class FallStateV2_4:
    """
    Causal Fall & Fainting State Machine (V3.0 High-Precision — Backward-Compatible Class Name):
      - Full-Body Visibility Gate: requires lower-body keypoints (knees or ankles >= 0.35)
        OR confirmed vertical standing-to-down height collapse (>= 35% drop from upright baseline),
        eliminating false positives from close-up upper-body webcam shots (leaning/stretching in a chair).
      - Floor-Level & Collapse Confirmation: requires torso <= 38 deg, sustained >= 2.0s confirmation,
        and valid upright-to-horizontal transition or clear floor-level prone posture.
    """
    L_SHOULDER, R_SHOULDER = 5, 6
    L_HIP, R_HIP           = 11, 12
    L_KNEE, R_KNEE         = 13, 14
    L_ANKLE, R_ANKLE       = 15, 16

    def __init__(self, fps: float, confirm_sec: float = 2.0, down_sec: float = 4.5):
        self.fps = max(1.0, float(fps))
        self.confirm_frames = max(6, int(round(confirm_sec * self.fps)))
        self.down_frames = max(12, int(round(down_sec * self.fps)))
        self.max_pose_gap = max(3, int(round(0.40 * self.fps)))
        self.hist: deque = deque(maxlen=max(90, int(round(4.0 * self.fps))))
        self.upright_bh_baseline: float = 0.0
        self.fall_streak = 0
        self.down_streak = 0
        self.pose_valid_frames = 0
        self.lower_body_valid_frames = 0
        self.pose_gap_frames = 0
        self.last_valid_angle = 90.0
        self.peak_pose_conf = 0.0
        self.fall_confirmed = False
        self.person_down_confirmed = False
        self.first_fall_sec: Optional[float] = None
        self.first_down_sec: Optional[float] = None

    def update(self, frame_idx: int, box: np.ndarray, kxy: Optional[np.ndarray], kcf: Optional[np.ndarray], frame_h: int) -> str:
        t_sec = frame_idx / self.fps
        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        aspect = bw / bh
        bh_norm = bh / max(1.0, float(frame_h))

        pose_ok = False
        lower_body_ok = False
        sh_y = float("nan")
        hip_y = float("nan")
        torso_angle = 90.0

        if kxy is not None and kcf is not None and len(kcf) >= 13:
            s_ok = kcf[self.L_SHOULDER] >= 0.40 and kcf[self.R_SHOULDER] >= 0.40
            h_ok = kcf[self.L_HIP] >= 0.40 and kcf[self.R_HIP] >= 0.40
            if len(kcf) >= 17:
                knees_ok = (kcf[self.L_KNEE] >= 0.35) or (kcf[self.R_KNEE] >= 0.35)
                ankles_ok = (kcf[self.L_ANKLE] >= 0.35) or (kcf[self.R_ANKLE] >= 0.35)
                lower_body_ok = knees_ok or ankles_ok
            if s_ok and h_ok:
                sh_mid = 0.5 * (kxy[self.L_SHOULDER] + kxy[self.R_SHOULDER])
                hip_mid = 0.5 * (kxy[self.L_HIP] + kxy[self.R_HIP])
                sh_y = float(sh_mid[1]) / max(1.0, float(frame_h))
                hip_y = float(hip_mid[1]) / max(1.0, float(frame_h))
                # Reject hallucinated hip keypoints pinned to the very bottom edge (close-up crop)
                if hip_y <= 0.96 or lower_body_ok:
                    dx = abs(float(sh_mid[0] - hip_mid[0]))
                    dy = abs(float(sh_mid[1] - hip_mid[1]))
                    torso_angle = float(np.degrees(np.arctan2(dy, max(1e-3, dx))))
                    pose_ok = True
                    self.pose_valid_frames += 1
                    if lower_body_ok:
                        self.lower_body_valid_frames += 1
                    self.pose_gap_frames = 0
                    self.last_valid_angle = torso_angle
                    mean_kp_conf = float(np.mean([kcf[self.L_SHOULDER], kcf[self.R_SHOULDER], kcf[self.L_HIP], kcf[self.R_HIP]]))
                    self.peak_pose_conf = max(self.peak_pose_conf, mean_kp_conf)

                    # Track upright standing height baseline when torso is vertical
                    if torso_angle >= 60.0 and lower_body_ok:
                        self.upright_bh_baseline = max(self.upright_bh_baseline * 0.995, bh_norm)

        if not pose_ok:
            self.pose_gap_frames += 1

        self.hist.append({
            "sh_y": sh_y, "hip_y": hip_y, "aspect": aspect,
            "angle": torso_angle, "bh_norm": bh_norm, "pose_ok": pose_ok, "lower_body_ok": lower_body_ok,
        })
        lookback = min(len(self.hist) - 1, max(3, int(round(0.45 * self.fps))))

        rapid_drop = False
        if lookback >= 3 and pose_ok:
            prev_hip = self.hist[-1 - lookback]["hip_y"]
            if np.isfinite(prev_hip) and (hip_y - prev_hip) >= 0.10:
                rapid_drop = True

        # Check true height collapse compared to upright baseline (>= 35% drop)
        height_collapsed = (
            self.upright_bh_baseline > 0.25 and bh_norm <= (0.65 * self.upright_bh_baseline)
        )

        # Full-body / context gate: require lower-body visibility so close-up webcam upper-body shots never fire
        full_body_context = lower_body_ok or self.lower_body_valid_frames >= 5

        pose_gated_dropout_ok = (
            (not pose_ok)
            and full_body_context
            and self.pose_valid_frames >= 5
            and self.pose_gap_frames <= self.max_pose_gap
            and self.last_valid_angle <= 48.0
            and aspect >= 1.40
        )
        horizontal_pose = (pose_ok and full_body_context and torso_angle <= 38.0) or pose_gated_dropout_ok

        fall_evidence = rapid_drop or height_collapsed or self.fall_streak > 0 or (pose_ok and lower_body_ok and aspect >= 1.35 and hip_y >= 0.50)

        if horizontal_pose and fall_evidence:
            self.fall_streak += 1
            if self.fall_streak >= self.confirm_frames and self.pose_valid_frames >= 5 and not self.fall_confirmed:
                self.fall_confirmed = True
                self.first_fall_sec = round(t_sec, 3)
        else:
            self.fall_streak = max(0, self.fall_streak - 2)

        if self.fall_confirmed and horizontal_pose:
            self.down_streak += 1
            if self.down_streak >= self.down_frames and not self.person_down_confirmed:
                self.person_down_confirmed = True
                self.first_down_sec = round(t_sec, 3)
        elif not horizontal_pose and self.pose_gap_frames > self.max_pose_gap:
            self.down_streak = 0
        elif pose_ok and not horizontal_pose:
            self.down_streak = 0

        if self.person_down_confirmed:
            return "PERSON DOWN / POSSIBLE FAINTING"
        if self.fall_confirmed:
            return "CONFIRMED FALL"
        if self.fall_streak > 0:
            return "FALL CANDIDATE"
        return "NORMAL"


class FallDetector:
    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(self, camera_id: str = "CAM_01", pose_weights: str = "yolo11n-pose.pt", shared_model: Optional[YOLO] = None):
        self.camera_id = camera_id
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = shared_model if shared_model is not None else YOLO(pose_weights)

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/fall_fainting/runtime", save_video: bool = True) -> Dict[str, Any]:
        vp = Path(video_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        _reset_ultralytics_tracker(self.model)

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")

        fps = _safe_fps(cap, default=30.0)
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))

        out_video_path: Optional[Path] = out_dir / f"{vp.stem}_fall_v2_4_runtime.mp4" if save_video else None
        writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_video_path else None
        if writer is not None and not writer.isOpened():
            writer = None
            out_video_path = None

        states: Dict[int, FallStateV2_4] = {}
        debug_rows = []
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                res = self.model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    classes=[0], conf=MIN_PERSON_CONF, imgsz=640, device=self.device, verbose=False
                )[0]

                scene_status = "NORMAL"
                if res.boxes is not None and len(res.boxes) > 0:
                    boxes = res.boxes.xyxy.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy() if res.boxes.conf is not None else np.ones(len(boxes))
                    ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else list(range(len(boxes)))
                    kxy_all = res.keypoints.xy.cpu().numpy() if res.keypoints is not None else [None] * len(ids)
                    kcf_all = res.keypoints.conf.cpu().numpy() if res.keypoints is not None else [None] * len(ids)

                    for box, cf, tid, kxy, kcf in zip(boxes, confs, ids, kxy_all, kcf_all):
                        if not is_valid_person_box(box, w, h, conf=float(cf)):
                            continue
                        if tid not in states:
                            states[tid] = FallStateV2_4(fps)
                        st = states[tid].update(frame_idx, box, kxy, kcf, h)
                        if st == "PERSON DOWN / POSSIBLE FAINTING":
                            scene_status = st
                        elif st == "CONFIRMED FALL" and scene_status != "PERSON DOWN / POSSIBLE FAINTING":
                            scene_status = st
                        elif st == "FALL CANDIDATE" and scene_status == "NORMAL":
                            scene_status = st

                debug_rows.append({"frame": frame_idx, "sec": round(frame_idx / fps, 3), "status": scene_status})

                if writer is not None:
                    vis = res.plot()
                    color = (0, 0, 255) if "CONFIRMED" in scene_status or "PERSON DOWN" in scene_status else ((0, 215, 255) if "CANDIDATE" in scene_status else (0, 220, 0))
                    cv2.rectangle(vis, (10, 10), (min(w - 10, 560), 56), (0, 0, 0), -1)
                    cv2.putText(vis, f"MetroSafe Fall V2.4: {scene_status}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                    writer.write(vis)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        csv_path = out_dir / f"{vp.stem}_fall_v2_4_debug.csv"
        pd.DataFrame(debug_rows, columns=["frame", "sec", "status"]).to_csv(csv_path, index=False)

        events: List[Dict[str, Any]] = []
        for tid, st_obj in states.items():
            ev_conf = round(st_obj.peak_pose_conf, 4) if st_obj.peak_pose_conf > 0 else 0.80
            if st_obj.fall_confirmed:
                events.append(
                    make_unified_event(
                        event_type="FALL",
                        camera_id=self.camera_id,
                        timestamp_sec=st_obj.first_fall_sec,
                        severity="high",
                        confidence=ev_conf,
                        message=f"Fall confirmed for tracked person ID {tid}.",
                        evidence_clip=str(out_video_path) if out_video_path else None,
                        metadata={"track_id": int(tid), "pose_valid_frames": st_obj.pose_valid_frames, "module_version": self.VERSION},
                    )
                )
            if st_obj.person_down_confirmed:
                events.append(
                    make_unified_event(
                        event_type="PERSON_DOWN",
                        camera_id=self.camera_id,
                        timestamp_sec=st_obj.first_down_sec,
                        severity="critical",
                        confidence=ev_conf,
                        message=f"Person down / possible fainting (>=4.0s) for tracked person ID {tid}.",
                        evidence_clip=str(out_video_path) if out_video_path else None,
                        metadata={"track_id": int(tid), "pose_valid_frames": st_obj.pose_valid_frames, "module_version": self.VERSION},
                    )
                )

        summary = {
            "module": "fall_fainting",
            "module_version": self.VERSION,
            "video": vp.stem,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "predicted_fall": int(any(s.fall_confirmed for s in states.values())),
            "predicted_person_down": int(any(s.person_down_confirmed for s in states.values())),
            "output_video": str(out_video_path) if out_video_path else None,
            "debug_csv": str(csv_path),
        }
        payload = {"summary": summary, "events": events}
        _save_module_json(out_dir, f"{vp.stem}_fall_v2_4_result.json", payload)
        return payload


# =============================================================================
# 3. ABANDONED LUGGAGE DETECTOR WRAPPER (V1.0 FINAL - WITH MP4 + CSV + JSON)
# =============================================================================
class AbandonedLuggageDetector:
    VERSION = "V1.0_FINAL"

    def __init__(self, camera_id: str = "CAM_01", model_weights: str = "yolo11s.pt", shared_model: Optional[YOLO] = None):
        self.camera_id = camera_id
        self.model_weights = model_weights
        self._mod = _load_module_from_path("ms_abandoned_luggage", CODE_DIR / "MetroSafe_AbandonedLuggage_V1_FINAL.py")
        self._det = self._mod.AbandonedLuggageDetector(
            model_weights=self.model_weights, camera_id=self.camera_id, shared_model=shared_model
        )

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/abandoned_luggage/runtime", save_video: bool = True) -> Dict[str, Any]:
        vp = Path(video_path)
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        res = self._det.process_video(str(vp), out_dir=str(out_p), save_video=save_video)

        summary = dict(res.get("summary", {}))
        summary["module"] = "abandoned_luggage"
        summary["module_version"] = self.VERSION
        events = _normalize_events(res.get("events", []), self.camera_id, default_clip=summary.get("output_video"))
        payload = {"summary": summary, "events": events}
        _save_module_json(out_p, f"{vp.stem}_luggage_v1_result.json", payload)
        return payload


# =============================================================================
# 4. CROWD ANALYTICS ENGINE WRAPPER (V1.0 FINAL)
# =============================================================================
class CrowdAnalyticsEngine:
    VERSION = "V1.0_FINAL"

    def __init__(
        self,
        camera_id: str = "CAM_01",
        camera_config: Optional[Dict[str, Any]] = None,
        config_path: str = str(PROJECT_ROOT / "models/crowd/camera_crowd_config.json"),
        camera_key: str = "default",
        model_weights: str = "yolo11s.pt",
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self._mod = _load_module_from_path("ms_crowd_analytics", CODE_DIR / "MetroSafe_CrowdAnalytics_V1_FINAL.py")
        self._engine = self._mod.CrowdAnalyticsEngine(
            camera_id=camera_id,
            camera_config=camera_config,
            config_path=config_path,
            camera_key=camera_key,
            model_weights=model_weights,
            shared_model=shared_model,
        )

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/crowd/runtime", save_video: bool = True) -> Dict[str, Any]:
        vp = Path(video_path)
        out_p = Path(out_dir)
        res = self._engine.process_video(str(vp), out_dir=str(out_p), save_video=save_video)
        summary = dict(res.get("summary", {}))
        summary.pop("events", None)
        summary["module"] = "crowd_analytics"
        summary["module_version"] = self.VERSION
        events = _normalize_events(res.get("events", []), self.camera_id, default_clip=summary.get("output_video"))
        payload = {"summary": summary, "events": events}
        _save_module_json(out_p, f"{vp.stem}_crowd_v1_result.json", payload)
        return payload


# =============================================================================
# 5. PHYSICAL ALTERCATION DETECTOR WRAPPER (V1.0 FINAL)
# =============================================================================
class AltercationDetector:
    VERSION = "V1.0_FINAL"

    def __init__(
        self,
        camera_id: str = "CAM_01",
        pose_weights: str = "yolo11n-pose.pt",
        action_head_path: str = str(PROJECT_ROOT / "models/altercation/altercation_r2plus1d_head_v1.pkl"),
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self._mod = _load_module_from_path("ms_altercation", CODE_DIR / "MetroSafe_Altercation_V1_FINAL.py")
        self._det = self._mod.AltercationDetector(
            camera_id=camera_id,
            pose_weights=pose_weights,
            action_head_path=action_head_path,
            shared_model=shared_model,
        )

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/altercation/runtime", save_video: bool = True) -> Dict[str, Any]:
        vp = Path(video_path)
        out_p = Path(out_dir)
        res = self._det.process_video(str(vp), out_dir=str(out_p), save_video=save_video)
        summary = dict(res.get("summary", {}))
        summary.pop("events", None)
        summary["module"] = "altercation"
        summary["module_version"] = self.VERSION
        events = _normalize_events(res.get("events", []), self.camera_id, default_clip=summary.get("output_video"))
        payload = {"summary": summary, "events": events}
        _save_module_json(out_p, f"{vp.stem}_altercation_v1_result.json", payload)
        return payload


# =============================================================================
# 6. HARASSMENT & BEHAVIORAL ANOMALY DETECTOR WRAPPER (V1.0 FINAL)
# =============================================================================
class AnomalyHarassmentDetector:
    VERSION = "V1.0_FINAL"

    def __init__(
        self,
        camera_id: str = "CAM_01",
        pose_weights: str = "yolo11n-pose.pt",
        config_path: str = str(PROJECT_ROOT / "models/anomaly_harassment/anomaly_harassment_v1_final_config.json"),
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self._mod = _load_module_from_path("ms_anomaly_harassment", CODE_DIR / "MetroSafe_AnomalyHarassment_V1_FINAL.py")
        self._det = self._mod.AnomalyHarassmentDetector(
            camera_id=camera_id,
            pose_weights=pose_weights,
            config_path=config_path,
            shared_model=shared_model,
        )

    def process_video(self, video_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/anomaly_harassment/runtime", save_video: bool = True) -> Dict[str, Any]:
        vp = Path(video_path)
        out_p = Path(out_dir)
        res = self._det.process_video(str(vp), out_dir=str(out_p), save_video=save_video)
        summary = dict(res.get("summary", {}))
        summary["module"] = "anomaly_harassment"
        summary["module_version"] = self.VERSION
        events = _normalize_events(res.get("events", []), self.camera_id, default_clip=summary.get("output_video"))
        payload = {"summary": summary, "events": events}
        _save_module_json(out_p, f"{vp.stem}_anomaly_v1_result.json", payload)
        return payload


# =============================================================================
# 7. UNIFIED METROSAFE ORCHESTRATOR (SINGLE ENTRY POINT FOR API / BACKEND)
# =============================================================================
class MetroSafeUnifiedRuntime:
    """
    Single Backend Entry Point for MetroSafe AI Pipeline (All 6 Frozen Modules)
    with Shared Perception Backbone Caching (yolo11s.pt & yolo11n-pose.pt).
    """

    def __init__(
        self,
        camera_id: str = "CAM_01",
        enable_fire_smoke: bool = True,
        enable_fall_fainting: bool = True,
        enable_abandoned_luggage: bool = True,
        enable_crowd_analytics: bool = True,
        enable_altercation: bool = True,
        enable_anomaly_harassment: bool = True,
        crowd_camera_config: Optional[Dict[str, Any]] = None,
        share_backbones: bool = True,
    ):
        self.camera_id = camera_id
        self.share_backbones = bool(share_backbones)
        self.enabled = {
            "fire_smoke": enable_fire_smoke,
            "fall_fainting": enable_fall_fainting,
            "abandoned_luggage": enable_abandoned_luggage,
            "crowd_analytics": enable_crowd_analytics,
            "altercation": enable_altercation,
            "anomaly_harassment": enable_anomaly_harassment,
        }

        # Shared Perception Cache: prevents loading duplicate YOLO weights in GPU VRAM / RAM
        self._shared_backbones: Dict[str, YOLO] = {}
        shared_det_model: Optional[YOLO] = None
        shared_pose_model: Optional[YOLO] = None

        if self.share_backbones:
            if enable_abandoned_luggage or enable_crowd_analytics:
                shared_det_model = YOLO("yolo11s.pt")
                self._shared_backbones["yolo11s.pt"] = shared_det_model
            if enable_fall_fainting or enable_altercation or enable_anomaly_harassment:
                shared_pose_model = YOLO("yolo11n-pose.pt")
                self._shared_backbones["yolo11n-pose.pt"] = shared_pose_model

        self.fire = FireDetector(camera_id=camera_id, use_onnx=True) if enable_fire_smoke else None
        self.fall = FallDetector(camera_id=camera_id, shared_model=shared_pose_model) if enable_fall_fainting else None
        self.luggage = AbandonedLuggageDetector(camera_id=camera_id, shared_model=shared_det_model) if enable_abandoned_luggage else None
        self.crowd = CrowdAnalyticsEngine(camera_id=camera_id, camera_config=crowd_camera_config, shared_model=shared_det_model) if enable_crowd_analytics else None
        self.altercation = AltercationDetector(camera_id=camera_id, shared_model=shared_pose_model) if enable_altercation else None
        self.anomaly_harassment = AnomalyHarassmentDetector(camera_id=camera_id, shared_model=shared_pose_model) if enable_anomaly_harassment else None

    def health_check(self) -> Dict[str, Any]:
        """Return full 6-module readiness, hardware, and shared-perception diagnostics."""
        return {
            "status": "READY" if any(self.enabled.values()) else "IDLE",
            "camera_id": self.camera_id,
            "project_root": str(PROJECT_ROOT),
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "shared_perception_enabled": self.share_backbones,
            "shared_backbones_loaded": sorted(self._shared_backbones.keys()),
            "modules_enabled": dict(self.enabled),
            "artifacts": {
                "fire_smoke_onnx": (PROJECT_ROOT / "models/fire_smoke/fire_smoke_v3.onnx").exists(),
                "crowd_camera_config": (PROJECT_ROOT / "models/crowd/camera_crowd_config.json").exists(),
                "altercation_head": (PROJECT_ROOT / "models/altercation/altercation_r2plus1d_head_v1.pkl").exists(),
                "altercation_config": (PROJECT_ROOT / "models/altercation/altercation_v1_final_config.json").exists(),
                "anomaly_config": (PROJECT_ROOT / "models/anomaly_harassment/anomaly_harassment_v1_final_config.json").exists(),
            },
            "checked_at": _iso_now(),
        }

    def analyze_image(self, image_path: Union[str, Path], out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/unified_runtime") -> Dict[str, Any]:
        t0 = time.time()
        img_p = Path(image_path)
        if not img_p.exists():
            raise FileNotFoundError(img_p)

        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        summaries: Dict[str, Any] = {}
        events: List[Dict[str, Any]] = []

        if self.fire is not None:
            res = self.fire.process_image(img_p, out_dir=out_p / "fire_smoke")
            summaries["fire_smoke"] = res["summary"]
            events.extend(res["events"])

        payload = {
            "job_id": f"job_img_{uuid.uuid4().hex[:10]}",
            "camera_id": self.camera_id,
            "input_path": str(img_p),
            "input_type": "image",
            "processed_at": _iso_now(),
            "processing_time_sec": round(time.time() - t0, 3),
            "total_events": len(events),
            "events": events,
            "module_summaries": summaries,
        }
        (out_p / f"{img_p.stem}_unified_result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload

    def analyze_video(
        self,
        video_path: Union[str, Path],
        out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/unified_runtime",
        save_videos: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.time()
        vid_p = Path(video_path)
        if not vid_p.exists():
            raise FileNotFoundError(vid_p)

        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        summaries: Dict[str, Any] = {}
        all_events: List[Dict[str, Any]] = []

        if self.fire is not None:
            r = self.fire.process_video(vid_p, out_dir=out_root / "fire_smoke", save_video=save_videos)
            summaries["fire_smoke"] = r["summary"]
            all_events.extend(r["events"])

        if self.fall is not None:
            r = self.fall.process_video(vid_p, out_dir=out_root / "fall_fainting", save_video=save_videos)
            summaries["fall_fainting"] = r["summary"]
            all_events.extend(r["events"])

        if self.luggage is not None:
            r = self.luggage.process_video(vid_p, out_dir=out_root / "abandoned_luggage", save_video=save_videos)
            summaries["abandoned_luggage"] = r["summary"]
            all_events.extend(r["events"])

        if self.crowd is not None:
            r = self.crowd.process_video(vid_p, out_dir=out_root / "crowd", save_video=save_videos)
            summaries["crowd_analytics"] = r["summary"]
            all_events.extend(r["events"])

        if self.altercation is not None:
            r = self.altercation.process_video(vid_p, out_dir=out_root / "altercation", save_video=save_videos)
            summaries["altercation"] = r["summary"]
            all_events.extend(r["events"])

        if self.anomaly_harassment is not None:
            r = self.anomaly_harassment.process_video(vid_p, out_dir=out_root / "anomaly_harassment", save_video=save_videos)
            summaries["anomaly_harassment"] = r["summary"]
            all_events.extend(r["events"])

        # Cross-Module Deduplication (V3.0): if PHYSICAL_ALTERCATION is confirmed,
        # suppress overlapping HARASSMENT_ANOMALY alerts within +/- 5s to prevent duplicate alarm fatigue.
        alt_times = [e.get("timestamp_sec") for e in all_events if e.get("event_type") == "PHYSICAL_ALTERCATION" and e.get("timestamp_sec") is not None]
        if alt_times:
            filtered_events = []
            for e in all_events:
                if e.get("event_type") == "HARASSMENT_ANOMALY" and e.get("timestamp_sec") is not None:
                    if any(abs(float(e["timestamp_sec"]) - float(at)) <= 5.0 for at in alt_times):
                        continue
                filtered_events.append(e)
            all_events = filtered_events

        all_events.sort(key=lambda e: (e.get("timestamp_sec") is None, e.get("timestamp_sec") or 0.0))

        payload = {
            "job_id": f"job_vid_{uuid.uuid4().hex[:10]}",
            "camera_id": self.camera_id,
            "input_path": str(vid_p),
            "input_type": "video",
            "processed_at": _iso_now(),
            "processing_time_sec": round(time.time() - t0, 3),
            "total_events": len(all_events),
            "events": all_events,
            "module_summaries": summaries,
        }
        (out_root / f"{vid_p.stem}_unified_result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return payload


if __name__ == "__main__":
    print("MetroSafe_Runtime.py (Audited 6-Module Shared-Perception Edition) loaded successfully.")
