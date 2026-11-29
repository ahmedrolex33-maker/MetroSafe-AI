# -*- coding: utf-8 -*-
"""
MetroSafe – Physical Altercation Detection Module (V1.0 FINAL — Audited & Hardened Release)
Hybrid YOLO11n-Pose + ByteTrack Proximity Gate + R(2+1)D-18 Spatiotemporal Action Head
+ 2-Clip Temporal Persistence. Operating Point Frozen at action_prob_thresh = 0.50.
"""

from __future__ import annotations
import json
import math
import os
import pickle
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
from ultralytics import YOLO

PROJECT_ROOT = Path(os.getenv("METROSAFE_ROOT", "/content/drive/MyDrive/MetroSafe"))


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_fps(cap: cv2.VideoCapture, default: float = 25.0) -> float:
    raw = cap.get(cv2.CAP_PROP_FPS)
    if raw is None or math.isnan(raw) or math.isinf(raw) or raw <= 0.1 or raw > 240.0:
        return float(default)
    return float(raw)


def _reset_ultralytics_tracker(model: YOLO) -> None:
    """Prevent ByteTrack ID / state leakage across consecutive videos."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None:
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for trk in trackers:
                if hasattr(trk, "reset"):
                    trk.reset()


def box_edge_distance(b1, b2) -> float:
    dx = max(0.0, max(float(b1[0]) - float(b2[2]), float(b2[0]) - float(b1[2])))
    dy = max(0.0, max(float(b1[1]) - float(b2[3]), float(b2[1]) - float(b1[3])))
    return float(np.hypot(dx, dy))


class AltercationDetectorV1_6:
    """Hybrid Pose-Proximity Interaction Gate + R(2+1)D-18 Spatiotemporal Action Classifier."""
    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(
        self,
        camera_id: str = "CAM_01",
        pose_weights: str = "yolo11n-pose.pt",
        action_head_path: Optional[str] = None,
        prox_diag_ratio: float = 0.12,
        action_prob_thresh: float = 0.62,
        confirm_clips: int = 3,
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self.pose_model = shared_model if shared_model is not None else YOLO(pose_weights)
        self.prox_diag_ratio = float(prox_diag_ratio)
        self.action_prob_thresh = float(action_prob_thresh)
        self.confirm_clips = int(confirm_clips)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.yolo_device = 0 if torch.cuda.is_available() else "cpu"
        self.backbone = r2plus1d_18(weights=R2Plus1D_18_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()
        self.backbone = self.backbone.to(self.device).eval()

        self.mean = torch.tensor([0.43216, 0.394666, 0.37645], device=self.device).view(1, 3, 1, 1, 1)
        self.std = torch.tensor([0.22803, 0.22145, 0.216989], device=self.device).view(1, 3, 1, 1, 1)

        head_p = Path(action_head_path) if action_head_path else (PROJECT_ROOT / "models/altercation/altercation_r2plus1d_head_v1.pkl")
        if not head_p.exists():
            raise FileNotFoundError(f"Altercation action head weights not found: {head_p}")
        with open(head_p, "rb") as f:
            self.clf = pickle.load(f)

    def _score_clip(self, frames_list) -> float:
        idxs = np.linspace(0, len(frames_list) - 1, 16).astype(int)
        rgb = [cv2.cvtColor(cv2.resize(frames_list[i], (112, 112)), cv2.COLOR_BGR2RGB) for i in idxs]
        arr = np.stack(rgb, axis=0).astype(np.float32) / 255.0
        ten = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)
        ten = (ten - self.mean) / self.std
        with torch.no_grad():
            feat = self.backbone(ten).squeeze(0).cpu().numpy()
        feat = feat / (np.linalg.norm(feat) + 1e-8)
        return float(self.clf.predict_proba(feat.reshape(1, -1))[0, 1])

    def process_video(self, video_path: str, out_dir: Path, save_video: bool = True) -> dict:
        vp = Path(video_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        _reset_ultralytics_tracker(self.pose_model)

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")

        fps = _safe_fps(cap, default=25.0)
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))
        diag = float(np.hypot(w, h))
        prox_thresh = self.prox_diag_ratio * diag

        clip_len = max(16, int(round(1.0 * fps)))
        stride = max(6, int(round(0.4 * fps)))
        frame_buf = deque(maxlen=clip_len)
        prox_buf = deque(maxlen=clip_len)

        out_video_path: Optional[Path] = out_dir / f"{vp.stem}_alt_v1_final.mp4" if save_video else None
        writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_video_path else None
        if writer is not None and not writer.isOpened():
            writer = None
            out_video_path = None

        current_prob = 0.0
        peak_prob = 0.0
        positive_clip_streak = 0
        confirmed = False
        first_confirmed_sec: Optional[float] = None
        debug_rows = []
        frame_idx = 0
        frames_since_score = stride

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                res = self.pose_model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    classes=[0], conf=0.50, imgsz=640, device=self.yolo_device, verbose=False
                )[0]

                raw_boxes = res.boxes.xyxy.cpu().numpy() if (res.boxes is not None and len(res.boxes) > 0) else np.empty((0, 4))
                frame_area = max(1.0, float(w * h))
                valid_boxes = [
                    b for b in raw_boxes
                    if (b[3] - b[1]) >= 60.0 and ((b[2] - b[0]) * (b[3] - b[1])) / frame_area >= 0.015
                ]
                boxes = np.array(valid_boxes, dtype=np.float32) if valid_boxes else np.empty((0, 4))
                close_pair = False
                for i in range(len(boxes)):
                    for j in range(i + 1, len(boxes)):
                        if box_edge_distance(boxes[i], boxes[j]) <= prox_thresh:
                            close_pair = True
                            break
                    if close_pair:
                        break

                frame_buf.append(frame.copy())
                prox_buf.append(1 if close_pair else 0)

                if len(frame_buf) == clip_len:
                    if frames_since_score >= stride:
                        frames_since_score = 0
                        if (sum(prox_buf) / float(clip_len)) >= 0.50:
                            current_prob = self._score_clip(list(frame_buf))
                        else:
                            current_prob = 0.0

                        peak_prob = max(peak_prob, current_prob)
                        if current_prob >= self.action_prob_thresh:
                            positive_clip_streak += 1
                            if positive_clip_streak >= self.confirm_clips and not confirmed:
                                confirmed = True
                                first_confirmed_sec = round(frame_idx / fps, 3)
                        else:
                            positive_clip_streak = 0
                    else:
                        frames_since_score += 1

                status = "PHYSICAL_ALTERCATION" if confirmed else ("CANDIDATE" if current_prob >= self.action_prob_thresh else "NORMAL")
                debug_rows.append({
                    "frame": frame_idx,
                    "sec": round(frame_idx / fps, 3),
                    "persons_count": len(boxes),
                    "close_pair": int(close_pair),
                    "fight_prob": round(current_prob, 4),
                    "clip_streak": positive_clip_streak,
                    "status": status,
                })

                if writer is not None:
                    vis = res.plot()
                    color = (0, 0, 255) if confirmed else ((0, 215, 255) if status == "CANDIDATE" else (0, 220, 0))
                    cv2.rectangle(vis, (10, 10), (min(w - 10, 560), 74), (0, 0, 0), -1)
                    cv2.putText(vis, f"MetroSafe Alt V1.0 FINAL: {status}", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
                    cv2.putText(vis, f"ActionProb: {current_prob:.2f} | Streak: {positive_clip_streak}/{self.confirm_clips}", (20, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2)
                    writer.write(vis)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        csv_path = out_dir / f"{vp.stem}_alt_v1_final_debug.csv"
        cols = ["frame", "sec", "persons_count", "close_pair", "fight_prob", "clip_streak", "status"]
        pd.DataFrame(debug_rows, columns=cols).to_csv(csv_path, index=False)

        events = []
        if confirmed:
            events.append({
                "event_id": f"evt_physical_altercation_{uuid.uuid4().hex[:8]}",
                "event_type": "PHYSICAL_ALTERCATION",
                "camera_id": self.camera_id,
                "timestamp": _iso_now(),
                "timestamp_sec": first_confirmed_sec,
                "severity": "high",
                "confidence": round(peak_prob, 4),
                "message": "Physical altercation / violent interaction confirmed between individuals.",
                "evidence_image": None,
                "evidence_clip": str(out_video_path) if out_video_path else None,
                "metadata": {
                    "peak_fight_prob": round(peak_prob, 4),
                    "action_prob_thresh": self.action_prob_thresh,
                    "module_version": self.VERSION,
                },
            })

        summary = {
            "module": "altercation",
            "module_version": self.VERSION,
            "video": vp.stem,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "predicted_altercation": int(confirmed),
            "first_confirmed_sec": first_confirmed_sec,
            "peak_fight_prob": round(peak_prob, 4),
            "output_video": str(out_video_path) if out_video_path else None,
            "debug_csv": str(csv_path),
        }
        payload = {"summary": summary, "events": events}
        jp = out_dir / f"{vp.stem}_alt_v1_final_result.json"
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["result_json"] = str(jp)
        return payload


class AltercationDetector:
    """Frozen V1.0 FINAL Runtime Interface for MetroSafe Unified Event Schema."""
    VERSION = "V3.0_HIGH_PRECISION"
    FINAL_PROB_THRESH = 0.62
    FINAL_PROX_RATIO = 0.12
    FINAL_CONFIRM_CLIPS = 3

    def __init__(
        self,
        camera_id: str = "CAM_01",
        pose_weights: str = "yolo11n-pose.pt",
        action_head_path: Optional[str] = None,
        config_path: Optional[str] = None,
        shared_model: Optional[YOLO] = None,
    ):
        prob_thresh = self.FINAL_PROB_THRESH
        prox_ratio = self.FINAL_PROX_RATIO
        confirm_clips = self.FINAL_CONFIRM_CLIPS

        cfg_p = Path(config_path) if config_path else (PROJECT_ROOT / "models/altercation/altercation_v1_final_config.json")
        if cfg_p.exists():
            try:
                cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                op = cfg.get("operating_point", {})
                prob_thresh = max(self.FINAL_PROB_THRESH, float(op.get("action_prob_thresh", prob_thresh)))
                prox_ratio = float(op.get("prox_diag_ratio", prox_ratio))
                confirm_clips = max(self.FINAL_CONFIRM_CLIPS, int(op.get("confirm_clips", confirm_clips)))
            except Exception:
                pass

        self._det = AltercationDetectorV1_6(
            camera_id=camera_id,
            pose_weights=pose_weights,
            action_head_path=action_head_path,
            prox_diag_ratio=prox_ratio,
            action_prob_thresh=prob_thresh,
            confirm_clips=confirm_clips,
            shared_model=shared_model,
        )

    def process_video(
        self,
        video_path: str,
        out_dir: Optional[str] = None,
        save_video: bool = True,
    ) -> dict:
        target_out = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs/altercation/runtime")
        payload = self._det.process_video(video_path, target_out, save_video=save_video)
        for ev in payload.get("events", []):
            ev.setdefault("metadata", {})["module_version"] = self.VERSION
        return payload
