# -*- coding: utf-8 -*-
"""
MetroSafe – Crowd Analytics Engine (V1.0 FINAL — Audited & Hardened Production Release)
Shared Person Detection (yolo11s.pt) + ByteTrack + Vector Tripwire + Hysteresis
+ Occupancy State + Overcapacity Alert + Decaying Spatial Density Heatmap.
"""

from __future__ import annotations
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

PERSON_CLASS = 0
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


class CrowdAnalyticsV1_1:
    """Unified Shared-Tracking Crowd Engine (Vector Tripwire + Hysteresis + Occupancy + Overcapacity + Heatmap)."""
    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(self, cam_config: dict, model_weights: str = "yolo11s.pt", shared_model: Optional[YOLO] = None):
        self.cfg = dict(cam_config or {})
        self.camera_id = self.cfg.get("camera_id", "CAM_01")
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = shared_model if shared_model is not None else YOLO(model_weights)

    @staticmethod
    def _signed_distance_to_line(pt: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
        """Perpendicular signed distance from point `pt` to directed vector (P1 -> P2)."""
        v = p2 - p1
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            return 0.0
        w = pt - p1
        cross = v[0] * w[1] - v[1] * w[0]
        return float(cross / norm)

    def process_video(self, video_path: str, out_dir: Path, save_video: bool = True) -> dict:
        vp = Path(video_path)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        _reset_ultralytics_tracker(self.model)

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")

        fps = _safe_fps(cap, default=25.0)
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))

        p1_norm = self.cfg.get("tripwire_p1_norm", [0.50, 0.15])
        p2_norm = self.cfg.get("tripwire_p2_norm", [0.50, 0.95])
        p1 = np.array([p1_norm[0] * w, p1_norm[1] * h], dtype=np.float32)
        p2 = np.array([p2_norm[0] * w, p2_norm[1] * h], dtype=np.float32)

        in_sign = int(self.cfg.get("in_side_sign", 1))
        hyst_px = max(35.0, float(self.cfg.get("hysteresis_px", 35.0)))
        cooldown_frames = max(1, int(round(float(self.cfg.get("reentry_cooldown_sec", 3.0)) * fps)))

        max_cap = max(1, int(self.cfg.get("max_carriage_capacity", 280)))
        warn_ratio = float(self.cfg.get("warning_ratio", 0.70))
        over_ratio = float(self.cfg.get("overcapacity_ratio", 1.00))
        confirm_frames = max(1, int(round(float(self.cfg.get("overcapacity_confirm_sec", 2.0)) * fps)))

        grid_h, grid_w = self.cfg.get("heatmap_grid", [24, 32])
        decay = float(self.cfg.get("heatmap_decay", 0.995))
        heatmap_acc = np.zeros((grid_h, grid_w), dtype=np.float32)

        out_video_path: Optional[Path] = out_dir / f"{vp.stem}_crowd_v1_final.mp4" if save_video else None
        writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_video_path else None
        if writer is not None and not writer.isOpened():
            writer = None
            out_video_path = None

        stable_side: Dict[int, int] = {}
        last_cross_info: Dict[int, tuple] = {}
        last_seen_frame: Dict[int, int] = {}
        prune_after_frames = max(int(round(30.0 * fps)), 300)

        in_count, out_count = 0, 0
        occupancy = int(self.cfg.get("initial_occupancy", 0))
        over_streak = 0
        crowd_state = "NORMAL"
        overcapacity_confirmed = False
        first_over_sec: Optional[float] = None
        peak_occupancy = occupancy
        peak_visible = 0
        debug_rows = []
        frame_idx = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    classes=[PERSON_CLASS], conf=0.50, imgsz=640, device=self.device, verbose=False
                )

                heatmap_acc *= decay
                visible_now = 0

                if results and results[0].boxes is not None and len(results[0].boxes) > 0:
                    raw_boxes = results[0].boxes.xyxy.cpu().numpy()
                    frame_area = max(1.0, float(w * h))
                    keep = [
                        i for i, b in enumerate(raw_boxes)
                        if (b[3] - b[1]) >= 60.0 and ((b[2] - b[0]) * (b[3] - b[1])) / frame_area >= 0.015
                    ]
                    boxes_all = raw_boxes[keep] if keep else np.empty((0, 4))
                    visible_now = len(boxes_all)

                    if results[0].boxes.id is not None and len(keep) > 0:
                        raw_ids = results[0].boxes.id.cpu().numpy().astype(int)
                        ids = raw_ids[keep]
                        for box, tid in zip(boxes_all, ids):
                            last_seen_frame[tid] = frame_idx
                            foot_pt = np.array([0.5 * (box[0] + box[2]), box[3]], dtype=np.float32)
                            gx = min(grid_w - 1, max(0, int((foot_pt[0] / w) * grid_w)))
                            gy = min(grid_h - 1, max(0, int((foot_pt[1] / h) * grid_h)))
                            heatmap_acc[gy, gx] += 1.0

                            sdist = self._signed_distance_to_line(foot_pt, p1, p2)
                            if abs(sdist) >= hyst_px:
                                curr_side = 1 if sdist > 0 else -1
                                if tid in stable_side and stable_side[tid] != curr_side:
                                    direction = "IN" if curr_side == in_sign else "OUT"
                                    prev_dir, prev_f = last_cross_info.get(tid, (None, -999999))
                                    if prev_dir != direction or (frame_idx - prev_f) >= cooldown_frames:
                                        if direction == "IN":
                                            in_count += 1
                                            occupancy += 1
                                        else:
                                            out_count += 1
                                            occupancy = max(0, occupancy - 1)
                                        last_cross_info[tid] = (direction, frame_idx)
                                stable_side[tid] = curr_side
                    else:
                        for box in boxes_all:
                            foot_pt = np.array([0.5 * (box[0] + box[2]), box[3]], dtype=np.float32)
                            gx = min(grid_w - 1, max(0, int((foot_pt[0] / w) * grid_w)))
                            gy = min(grid_h - 1, max(0, int((foot_pt[1] / h) * grid_h)))
                            heatmap_acc[gy, gx] += 1.0

                if frame_idx > 0 and frame_idx % prune_after_frames == 0:
                    stale = [tid for tid, lf in last_seen_frame.items() if (frame_idx - lf) > prune_after_frames]
                    for tid in stale:
                        stable_side.pop(tid, None)
                        last_cross_info.pop(tid, None)
                        last_seen_frame.pop(tid, None)

                effective_occ = max(occupancy, visible_now)
                ratio_now = effective_occ / float(max_cap)
                cap_pct = round(ratio_now * 100.0, 2)
                peak_occupancy = max(peak_occupancy, effective_occ)
                peak_visible = max(peak_visible, visible_now)

                if ratio_now >= over_ratio:
                    over_streak += 1
                    if over_streak >= confirm_frames:
                        crowd_state = "OVERCAPACITY"
                        if not overcapacity_confirmed:
                            overcapacity_confirmed = True
                            first_over_sec = round(frame_idx / fps, 3)
                    else:
                        crowd_state = "CROWD_WARNING"
                elif ratio_now >= warn_ratio:
                    over_streak = 0
                    crowd_state = "CROWD_WARNING"
                else:
                    over_streak = 0
                    crowd_state = "NORMAL"

                debug_rows.append({
                    "frame": frame_idx,
                    "sec": round(frame_idx / fps, 3),
                    "visible_persons": visible_now,
                    "in_total": in_count,
                    "out_total": out_count,
                    "occupancy": effective_occ,
                    "capacity_pct": cap_pct,
                    "crowd_state": crowd_state,
                })

                if writer is not None:
                    vis = results[0].plot() if (results and len(results) > 0) else frame.copy()
                    hm_norm = cv2.normalize(heatmap_acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    hm_color = cv2.applyColorMap(cv2.resize(hm_norm, (w, h)), cv2.COLORMAP_JET)
                    vis = cv2.addWeighted(vis, 0.78, hm_color, 0.22, 0)

                    cv2.line(vis, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 255), 2)
                    color = (0, 0, 255) if crowd_state == "OVERCAPACITY" else ((0, 215, 255) if crowd_state == "CROWD_WARNING" else (0, 220, 0))
                    cv2.rectangle(vis, (10, 10), (min(w - 10, 560), 78), (0, 0, 0), -1)
                    cv2.putText(vis, f"IN:{in_count} | OUT:{out_count} | OCC:{effective_occ}/{max_cap} ({cap_pct}%)", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
                    cv2.putText(vis, f"Crowd V1.0 FINAL: {crowd_state}", (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
                    writer.write(vis)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        hm_final_img = out_dir / f"{vp.stem}_crowd_v1_final_heatmap.png"
        hm_norm = cv2.normalize(heatmap_acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(str(hm_final_img), cv2.applyColorMap(cv2.resize(hm_norm, (w, h)), cv2.COLORMAP_JET))

        csv_path = out_dir / f"{vp.stem}_crowd_v1_final_debug.csv"
        cols = ["frame", "sec", "visible_persons", "in_total", "out_total", "occupancy", "capacity_pct", "crowd_state"]
        pd.DataFrame(debug_rows, columns=cols).to_csv(csv_path, index=False)

        events = []
        if overcapacity_confirmed:
            occ_conf = round(min(1.0, peak_occupancy / float(max_cap)), 4)
            events.append({
                "event_id": f"evt_overcapacity_{uuid.uuid4().hex[:8]}",
                "event_type": "OVERCAPACITY",
                "camera_id": self.camera_id,
                "timestamp": _iso_now(),
                "timestamp_sec": first_over_sec,
                "severity": "high",
                "confidence": occ_conf,
                "message": f"Carriage capacity exceeded ({peak_occupancy}/{max_cap}).",
                "evidence_image": str(hm_final_img),
                "evidence_clip": str(out_video_path) if out_video_path else None,
                "metadata": {
                    "in_count": in_count,
                    "out_count": out_count,
                    "peak_occupancy": peak_occupancy,
                    "max_capacity": max_cap,
                    "module_version": self.VERSION,
                },
            })

        summary = {
            "module": "crowd_analytics",
            "module_version": self.VERSION,
            "video": vp.stem,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "in_count": in_count,
            "out_count": out_count,
            "peak_visible": peak_visible,
            "peak_occupancy": peak_occupancy,
            "max_capacity": max_cap,
            "overcapacity_triggered": int(overcapacity_confirmed),
            "first_overcapacity_sec": first_over_sec,
            "heatmap_image": str(hm_final_img),
            "output_video": str(out_video_path) if out_video_path else None,
            "debug_csv": str(csv_path),
        }
        payload = {"summary": summary, "events": events}
        jp = out_dir / f"{vp.stem}_crowd_v1_final_result.json"
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["result_json"] = str(jp)
        return payload


class CrowdAnalyticsEngine:
    """Frozen V1.0 FINAL Shared-Tracking Crowd Engine for MetroSafe Unified Event Schema."""
    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(
        self,
        camera_id: Optional[str] = None,
        camera_config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
        camera_key: str = "default",
        model_weights: str = "yolo11s.pt",
        shared_model: Optional[YOLO] = None,
    ):
        resolved_cfg_path = config_path or str(PROJECT_ROOT / "models/crowd/camera_crowd_config.json")
        if camera_config is not None:
            cfg = dict(camera_config)
        elif Path(resolved_cfg_path).exists():
            all_c = json.loads(Path(resolved_cfg_path).read_text(encoding="utf-8"))
            cfg = dict(all_c.get(camera_key, all_c.get("default", {})))
        else:
            cfg = {"camera_id": camera_id or camera_key, "max_carriage_capacity": 280}

        if camera_id:
            cfg["camera_id"] = camera_id

        self._engine = CrowdAnalyticsV1_1(cfg, model_weights=model_weights, shared_model=shared_model)

    def process_video(
        self,
        video_path: str,
        out_dir: Optional[str] = None,
        save_video: bool = True,
    ) -> dict:
        target_out = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs/crowd/runtime")
        return self._engine.process_video(video_path, target_out, save_video=save_video)
