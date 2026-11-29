# -*- coding: utf-8 -*-
"""
MetroSafe – Model 6: Harassment & Behavioral Anomaly Detection (V1.0 FINAL — Audited & Hardened)
Module File: MetroSafe_AnomalyHarassment_V1_FINAL.py
Runtime Class: AnomalyHarassmentDetector

Engineering Design (Human-in-the-Loop Spatiotemporal Behavioral Analysis):
  - Backbone: YOLO11n-Pose + ByteTrack multi-person tracking (shared weights with Fall/Altercation)
  - Four Behavioral & Anomaly Cues:
      1. Persistent Unwanted Proximity / Following (normalized pairwise distance + trajectory alignment)
      2. Intrusive Reach / Personal-Space Violation (wrist keypoints entering another person's torso zone)
      3. Distress / Evasive Recoil Posture (sudden retreat / asymmetric lean following close approach)
      4. Abnormal Loitering / Erratic Pacing Anomaly (high direction-reversal entropy in monitored zone)
  - Crowd-Density Guard: Suppresses proximity alerts during dense rush-hour boarding (active_persons > max_crowd_for_proximity)
  - Hardening: Shared Perception, uniform GPU/CPU device, safe FPS guard, ByteTrack reset, stale-track pruning,
    and pose-gated erratic loitering filter to prevent false positives on seated/waiting commuters.
"""

from __future__ import annotations
import json
import math
import os
import uuid
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(os.environ.get("METROSAFE_ROOT", "/content/drive/MyDrive/MetroSafe"))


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


def _make_event(
    event_type: str,
    camera_id: str,
    timestamp_sec: Optional[float],
    severity: str,
    confidence: float,
    message: str,
    evidence_clip: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "event_id": f"evt_{event_type.lower()}_{uuid.uuid4().hex[:8]}",
        "event_type": event_type,
        "camera_id": camera_id,
        "timestamp": _iso_now(),
        "timestamp_sec": round(float(timestamp_sec), 3) if timestamp_sec is not None else None,
        "severity": severity,
        "confidence": round(float(confidence), 4),
        "message": message,
        "evidence_image": None,
        "evidence_clip": str(evidence_clip) if evidence_clip else None,
        "metadata": metadata or {},
    }


class AnomalyHarassmentStateV1_0:
    """
    Causal Spatiotemporal State Machine for Harassment & Behavioral Anomaly Detection.
    Evaluates pairwise interactions and single-person erratic behavior over sliding time windows.
    """
    VERSION = "V3.0_HIGH_PRECISION"

    # COCO-17 Keypoint indices
    L_SHOULDER, R_SHOULDER = 5, 6
    L_WRIST, R_WRIST = 9, 10
    L_HIP, R_HIP = 11, 12

    def __init__(
        self,
        fps: float,
        norm_dist_thresh: float = 0.85,
        proximity_confirm_sec: float = 3.5,
        loitering_sec: float = 60.0,
        max_gap_frames: int = 4,
        max_crowd_for_proximity: int = 12,
        anomaly_score_thresh: float = 0.72,
    ):
        self.fps = max(1.0, float(fps))
        self.norm_dist_thresh = float(norm_dist_thresh)
        self.proximity_confirm_frames = max(4, int(round(proximity_confirm_sec * self.fps)))
        self.loitering_frames = max(15, int(round(loitering_sec * self.fps)))
        self.max_gap_frames = int(max_gap_frames)
        self.max_crowd_for_proximity = int(max_crowd_for_proximity)
        self.anomaly_score_thresh = float(anomaly_score_thresh)
        self.prune_after_frames = max(300, int(round(30.0 * self.fps)))

        # Per-person trajectory & posture history (bounded memory)
        self.person_hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=max(60, int(round(15.0 * self.fps)))))
        self.person_first_seen: Dict[int, int] = {}
        self.person_last_seen: Dict[int, int] = {}
        self.person_anchor: Dict[int, np.ndarray] = {}
        self.loiter_streak: Dict[int, int] = defaultdict(int)
        self.loiter_confirmed: Dict[int, bool] = defaultdict(bool)
        self.loiter_first_sec: Dict[int, float] = {}

        # Pairwise interaction state: key = (min_id, max_id)
        self.pair_streak: Dict[Tuple[int, int], int] = defaultdict(int)
        self.pair_gap: Dict[Tuple[int, int], int] = defaultdict(int)
        self.pair_last_seen: Dict[Tuple[int, int], int] = {}
        self.pair_peak_score: Dict[Tuple[int, int], float] = defaultdict(float)
        self.pair_cues: Dict[Tuple[int, int], set] = defaultdict(set)
        self.pair_confirmed: Dict[Tuple[int, int], bool] = defaultdict(bool)
        self.pair_first_sec: Dict[Tuple[int, int], float] = {}

    def _extract_person_features(
        self, tid: int, frame_idx: int, box: np.ndarray, kxy: Optional[np.ndarray], kcf: Optional[np.ndarray]
    ) -> Dict[str, Any]:
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

        wrists: List[np.ndarray] = []
        torso_center = np.array([cx, cy], dtype=np.float32)
        torso_angle = 90.0
        pose_ok = False

        if kxy is not None and kcf is not None and len(kcf) >= 13:
            for w_idx in (self.L_WRIST, self.R_WRIST):
                if kcf[w_idx] >= 0.30:
                    wrists.append(kxy[w_idx].astype(np.float32))
            if kcf[self.L_SHOULDER] >= 0.30 and kcf[self.R_SHOULDER] >= 0.30 and kcf[self.L_HIP] >= 0.30 and kcf[self.R_HIP] >= 0.30:
                sh_mid = 0.5 * (kxy[self.L_SHOULDER] + kxy[self.R_SHOULDER])
                hip_mid = 0.5 * (kxy[self.L_HIP] + kxy[self.R_HIP])
                torso_center = 0.5 * (sh_mid + hip_mid)
                dx = abs(float(sh_mid[0] - hip_mid[0]))
                dy = abs(float(sh_mid[1] - hip_mid[1]))
                torso_angle = float(np.degrees(np.arctan2(dy, max(1e-3, dx))))
                pose_ok = True

        vel = np.array([0.0, 0.0], dtype=np.float32)
        hist = self.person_hist[tid]
        if len(hist) > 0:
            prev = hist[-1]
            vel = np.array([cx - prev["cx"], cy - prev["cy"]], dtype=np.float32) / bh

        feat = {
            "frame": frame_idx,
            "box": (x1, y1, x2, y2),
            "cx": cx,
            "cy": cy,
            "bw": bw,
            "bh": bh,
            "torso": torso_center,
            "wrists": wrists,
            "torso_angle": torso_angle,
            "pose_ok": pose_ok,
            "vel": vel,
            "speed": float(np.linalg.norm(vel)),
        }
        hist.append(feat)
        self.person_last_seen[tid] = frame_idx
        if tid not in self.person_first_seen:
            self.person_first_seen[tid] = frame_idx
            self.person_anchor[tid] = np.array([cx, cy], dtype=np.float32)
        return feat

    def _compute_heading_reversals(self, tid: int) -> int:
        """Compute genuine horizontal pacing reversals using 0.5s stride to ignore YOLO bbox jitter."""
        hist = list(self.person_hist[tid])
        step = max(5, int(round(0.5 * self.fps)))
        if len(hist) < step * 3:
            return 0
        window = hist[-int(round(10.0 * self.fps)):]
        sampled = window[::step]
        reversals = 0
        prev_dx = 0.0
        for i in range(1, len(sampled)):
            bh = max(1.0, float(sampled[i]["bh"]))
            dx = float(sampled[i]["cx"] - sampled[i - 1]["cx"]) / bh
            if abs(dx) > 0.06:  # Must move >6% of body height in 0.5s (eliminates seated/standing jitter)
                if prev_dx != 0.0 and (dx * prev_dx) < 0:
                    reversals += 1
                prev_dx = dx
        return reversals

    def _prune_stale_state(self, frame_idx: int) -> None:
        """Prevent unbounded dictionary growth on long 24/7 metro camera streams."""
        stale_pids = [
            tid for tid, lf in self.person_last_seen.items()
            if (frame_idx - lf) > self.prune_after_frames and not self.loiter_confirmed.get(tid, False)
        ]
        for tid in stale_pids:
            self.person_hist.pop(tid, None)
            self.person_first_seen.pop(tid, None)
            self.person_last_seen.pop(tid, None)
            self.person_anchor.pop(tid, None)
            self.loiter_streak.pop(tid, None)

        stale_pairs = [
            pk for pk, lf in self.pair_last_seen.items()
            if (frame_idx - lf) > self.prune_after_frames and not self.pair_confirmed.get(pk, False)
        ]
        for pk in stale_pairs:
            self.pair_streak.pop(pk, None)
            self.pair_gap.pop(pk, None)
            self.pair_last_seen.pop(pk, None)
            self.pair_peak_score.pop(pk, None)
            self.pair_cues.pop(pk, None)

    def update(
        self,
        frame_idx: int,
        boxes: np.ndarray,
        ids: List[int],
        kxy_all: List[Optional[np.ndarray]],
        kcf_all: List[Optional[np.ndarray]],
    ) -> Dict[str, Any]:
        sec = round(frame_idx / self.fps, 3)
        active_persons = len(ids)
        crowd_guard_active = active_persons > self.max_crowd_for_proximity
        feats: Dict[int, Dict[str, Any]] = {}

        for box, tid, kxy, kcf in zip(boxes, ids, kxy_all, kcf_all):
            feats[tid] = self._extract_person_features(tid, frame_idx, box, kxy, kcf)

        # 1. Single-person Behavioral Anomaly (Erratic Pacing / Loitering in place)
        # Hardened: require pacing reversals >= 4, OR (pose_ok + bent posture < 50 deg + reversals >= 2)
        # so calmly seated/waiting commuters do not trigger false-positive loitering alerts.
        loitering_ids: List[int] = []
        for tid, f in feats.items():
            pos = np.array([f["cx"], f["cy"]], dtype=np.float32)
            disp_from_anchor = float(np.linalg.norm(pos - self.person_anchor[tid])) / f["bh"]
            reversals = self._compute_heading_reversals(tid)
            erratic_motion = (reversals >= 4) or (f["pose_ok"] and f["torso_angle"] < 50.0 and reversals >= 2)
            if disp_from_anchor < 1.35 and erratic_motion:
                self.loiter_streak[tid] += 1
                if self.loiter_streak[tid] >= self.loitering_frames:
                    if not self.loiter_confirmed[tid]:
                        self.loiter_confirmed[tid] = True
                        self.loiter_first_sec[tid] = sec
                    loitering_ids.append(tid)
            else:
                self.loiter_streak[tid] = max(0, self.loiter_streak[tid] - 1)
                if disp_from_anchor >= 2.2:
                    self.person_anchor[tid] = pos

        # 2. Pairwise Harassment / Intrusive Proximity Evaluation (with Crowd-Density Guard)
        active_pairs = set()
        max_frame_score = 0.0
        flagged_pairs: List[Tuple[int, int]] = []

        if 2 <= active_persons <= self.max_crowd_for_proximity:
            sorted_ids = sorted(feats.keys())
            for i in range(len(sorted_ids)):
                for j in range(i + 1, len(sorted_ids)):
                    id_a, id_b = sorted_ids[i], sorted_ids[j]
                    pair_key = (id_a, id_b)
                    active_pairs.add(pair_key)
                    self.pair_last_seen[pair_key] = frame_idx

                    fa, fb = feats[id_a], feats[id_b]
                    mean_h = 0.5 * (fa["bh"] + fb["bh"])
                    dist = float(np.linalg.norm(fa["torso"] - fb["torso"])) / max(1.0, mean_h)

                    cues_now = []
                    score = 0.0

                    # Cue A: Close personal-space intrusion
                    if dist < self.norm_dist_thresh:
                        proximity_strength = min(1.0, (self.norm_dist_thresh - dist) / max(0.15, self.norm_dist_thresh))
                        score += 0.45 * (0.5 + 0.5 * proximity_strength)
                        cues_now.append("PERSISTENT_PROXIMITY")

                    # Cue B: Coordinated following (similar velocity direction while close)
                    if dist < self.norm_dist_thresh * 1.15 and fa["speed"] > 0.01 and fb["speed"] > 0.01:
                        cos_sim = float(np.dot(fa["vel"], fb["vel"]) / (fa["speed"] * fb["speed"] + 1e-6))
                        if cos_sim > 0.65:
                            score += 0.25
                            cues_now.append("SYNCHRONIZED_FOLLOWING")

                    # Cue C: Wrist intrusion into other person's torso box
                    bx1, by1, bx2, by2 = fb["box"]
                    ax1, ay1, ax2, ay2 = fa["box"]
                    wrist_intrusion = any(
                        (bx1 + 0.12 * fb["bw"] <= w[0] <= bx2 - 0.12 * fb["bw"]) and (by1 + 0.15 * fb["bh"] <= w[1] <= by2 - 0.15 * fb["bh"])
                        for w in fa["wrists"]
                    ) or any(
                        (ax1 + 0.12 * fa["bw"] <= w[0] <= ax2 - 0.12 * fa["bw"]) and (ay1 + 0.15 * fa["bh"] <= w[1] <= ay2 - 0.15 * fa["bh"])
                        for w in fb["wrists"]
                    )
                    if wrist_intrusion and dist < 1.05:
                        score += 0.35
                        cues_now.append("INTRUSIVE_CONTACT")

                    # Cue D: Asymmetric recoil / evasive lean (requires valid pose on leaning person)
                    a_lean = fa["pose_ok"] and (fa["torso_angle"] < 62.0)
                    b_lean = fb["pose_ok"] and (fb["torso_angle"] < 62.0)
                    if dist < 1.0 and (a_lean ^ b_lean):
                        score += 0.20
                        cues_now.append("EVASIVE_RECOIL")

                    score = min(1.0, score)
                    max_frame_score = max(max_frame_score, score)

                    if score >= self.anomaly_score_thresh:
                        self.pair_streak[pair_key] += 1
                        self.pair_gap[pair_key] = 0
                        self.pair_peak_score[pair_key] = max(self.pair_peak_score[pair_key], score)
                        self.pair_cues[pair_key].update(cues_now)

                        if self.pair_streak[pair_key] >= self.proximity_confirm_frames:
                            if not self.pair_confirmed[pair_key]:
                                self.pair_confirmed[pair_key] = True
                                self.pair_first_sec[pair_key] = sec
                            flagged_pairs.append(pair_key)
                    else:
                        self.pair_gap[pair_key] += 1
                        if self.pair_gap[pair_key] > self.max_gap_frames:
                            self.pair_streak[pair_key] = 0

        # Decay inactive pairs
        for pk in list(self.pair_streak.keys()):
            if pk not in active_pairs:
                self.pair_gap[pk] += 1
                if self.pair_gap[pk] > self.max_gap_frames:
                    self.pair_streak[pk] = 0

        if frame_idx > 0 and frame_idx % self.prune_after_frames == 0:
            self._prune_stale_state(frame_idx)

        if any(self.pair_confirmed.values()):
            status = "CONFIRMED HARASSMENT / INTRUSION ALERT"
        elif any(self.loiter_confirmed.values()):
            status = "CONFIRMED BEHAVIORAL ANOMALY"
        elif max_frame_score >= self.anomaly_score_thresh or any(v > 0 for v in self.loiter_streak.values()):
            status = "ANOMALY CANDIDATE"
        else:
            status = "NORMAL"

        return {
            "status": status,
            "active_persons": active_persons,
            "crowd_guard_active": crowd_guard_active,
            "max_anomaly_score": round(max_frame_score, 4),
            "flagged_pairs": flagged_pairs,
            "loitering_ids": loitering_ids,
        }


class AnomalyHarassmentDetector:
    """
    Unified MetroSafe Runtime Class for Harassment & Behavioral Anomaly Detection (V1.0 FINAL).
    Produces annotated MP4, frame-level CSV, standalone module JSON, and Unified Event Schema events.
    """
    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(
        self,
        camera_id: str = "CAM_01",
        pose_weights: str = "yolo11n-pose.pt",
        config_path: Optional[Union[str, Path]] = None,
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self.pose_weights = pose_weights
        self.device = 0 if torch.cuda.is_available() else "cpu"
        cfg_file = Path(config_path) if config_path else (PROJECT_ROOT / "models/anomaly_harassment/anomaly_harassment_v1_final_config.json")
        self.config: Dict[str, Any] = {
            "norm_dist_thresh": 0.85,
            "proximity_confirm_sec": 3.5,
            "loitering_sec": 60.0,
            "max_gap_frames": 4,
            "max_crowd_for_proximity": 12,
            "anomaly_score_thresh": 0.72,
            "person_conf": 0.50,
            "imgsz": 640,
        }
        if cfg_file.exists():
            try:
                loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
                self.config.update({k: v for k, v in loaded.items() if k in self.config})
            except Exception:
                pass

        self.model = shared_model if shared_model is not None else YOLO(self.pose_weights)

    def process_video(
        self,
        video_path: Union[str, Path],
        out_dir: Union[str, Path] = PROJECT_ROOT / "outputs/anomaly_harassment/runtime",
        save_video: bool = True,
    ) -> Dict[str, Any]:
        vp = Path(video_path)
        if not vp.exists():
            raise FileNotFoundError(f"Video not found: {vp}")

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        _reset_ultralytics_tracker(self.model)

        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {vp}")

        fps = _safe_fps(cap, default=25.0)
        w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
        h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))

        out_video_path: Optional[Path] = out_dir / f"{vp.stem}_anomaly_v1_runtime.mp4" if save_video else None
        writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_video_path else None
        if writer is not None and not writer.isOpened():
            writer = None
            out_video_path = None

        state = AnomalyHarassmentStateV1_0(
            fps=fps,
            norm_dist_thresh=self.config["norm_dist_thresh"],
            proximity_confirm_sec=self.config["proximity_confirm_sec"],
            loitering_sec=self.config["loitering_sec"],
            max_gap_frames=self.config["max_gap_frames"],
            max_crowd_for_proximity=self.config["max_crowd_for_proximity"],
            anomaly_score_thresh=self.config["anomaly_score_thresh"],
        )

        debug_rows: List[Dict[str, Any]] = []
        frame_idx = 0
        peak_score = 0.0
        crowd_guard_frames = 0

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                res = self.model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=[0],
                    conf=self.config["person_conf"],
                    imgsz=self.config["imgsz"],
                    device=self.device,
                    verbose=False,
                )[0]

                if res.boxes is not None and len(res.boxes) > 0:
                    raw_boxes = res.boxes.xyxy.cpu().numpy()
                    raw_ids = (
                        res.boxes.id.cpu().numpy().astype(int).tolist()
                        if res.boxes.id is not None
                        else list(range(len(raw_boxes)))
                    )
                    raw_kxy = list(res.keypoints.xy.cpu().numpy()) if res.keypoints is not None else [None] * len(raw_ids)
                    raw_kcf = list(res.keypoints.conf.cpu().numpy()) if res.keypoints is not None else [None] * len(raw_ids)
                    frame_area = max(1.0, float(w * h))
                    keep = [
                        i for i, b in enumerate(raw_boxes)
                        if (b[3] - b[1]) >= 60.0 and ((b[2] - b[0]) * (b[3] - b[1])) / frame_area >= 0.015
                    ]
                    boxes = raw_boxes[keep] if keep else np.empty((0, 4))
                    ids = [raw_ids[i] for i in keep]
                    kxy_all = [raw_kxy[i] for i in keep]
                    kcf_all = [raw_kcf[i] for i in keep]
                else:
                    boxes = np.empty((0, 4), dtype=np.float32)
                    ids, kxy_all, kcf_all = [], [], []

                step_out = state.update(frame_idx, boxes, ids, kxy_all, kcf_all)
                peak_score = max(peak_score, step_out["max_anomaly_score"])
                if step_out["crowd_guard_active"]:
                    crowd_guard_frames += 1

                debug_rows.append({
                    "frame": frame_idx,
                    "sec": round(frame_idx / fps, 3),
                    "status": step_out["status"],
                    "active_persons": step_out["active_persons"],
                    "crowd_guard_active": int(step_out["crowd_guard_active"]),
                    "max_anomaly_score": step_out["max_anomaly_score"],
                    "flagged_pairs": str(step_out["flagged_pairs"]),
                    "loitering_ids": str(step_out["loitering_ids"]),
                })

                if writer is not None:
                    vis = res.plot()
                    st = step_out["status"]
                    color = (0, 0, 255) if "CONFIRMED" in st else ((0, 215, 255) if "CANDIDATE" in st else (0, 220, 0))
                    cv2.rectangle(vis, (10, 10), (min(w - 10, 620), 62), (0, 0, 0), -1)
                    cv2.putText(
                        vis,
                        f"MetroSafe Anomaly/Harassment V1.0: {st}",
                        (18, 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.60,
                        color,
                        2,
                    )
                    id_to_box = {tid: b for tid, b in zip(ids, boxes)}
                    for id_a, id_b in step_out["flagged_pairs"]:
                        if id_a in id_to_box and id_b in id_to_box:
                            ba, bb = id_to_box[id_a], id_to_box[id_b]
                            ca = (int(0.5 * (ba[0] + ba[2])), int(0.5 * (ba[1] + ba[3])))
                            cb = (int(0.5 * (bb[0] + bb[2])), int(0.5 * (bb[1] + bb[3])))
                            cv2.line(vis, ca, cb, (0, 0, 255), 3)
                    writer.write(vis)

                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        csv_path = out_dir / f"{vp.stem}_anomaly_v1_debug.csv"
        cols = ["frame", "sec", "status", "active_persons", "crowd_guard_active", "max_anomaly_score", "flagged_pairs", "loitering_ids"]
        pd.DataFrame(debug_rows, columns=cols).to_csv(csv_path, index=False)

        events: List[Dict[str, Any]] = []
        for pair_key, confirmed in state.pair_confirmed.items():
            if confirmed:
                cues_list = sorted(state.pair_cues[pair_key])
                events.append(
                    _make_event(
                        event_type="HARASSMENT_ANOMALY",
                        camera_id=self.camera_id,
                        timestamp_sec=state.pair_first_sec.get(pair_key),
                        severity="high",
                        confidence=state.pair_peak_score[pair_key],
                        message=f"Persistent intrusive proximity / potential harassment alert between Track {pair_key[0]} and Track {pair_key[1]} (Human-in-the-Loop review).",
                        evidence_clip=str(out_video_path) if out_video_path else None,
                        metadata={
                            "track_pair": [int(pair_key[0]), int(pair_key[1])],
                            "cues": cues_list,
                            "human_in_the_loop_required": True,
                            "module_version": self.VERSION,
                        },
                    )
                )

        for tid, confirmed in state.loiter_confirmed.items():
            if confirmed:
                events.append(
                    _make_event(
                        event_type="BEHAVIORAL_ANOMALY",
                        camera_id=self.camera_id,
                        timestamp_sec=state.loiter_first_sec.get(tid),
                        severity="medium",
                        confidence=0.75,
                        message=f"Abnormal stationary loitering / erratic pacing detected for Track {tid}.",
                        evidence_clip=str(out_video_path) if out_video_path else None,
                        metadata={
                            "track_id": int(tid),
                            "cue": "ABNORMAL_LOITERING_ANOMALY",
                            "human_in_the_loop_required": True,
                            "module_version": self.VERSION,
                        },
                    )
                )

        predicted_harassment = int(any(state.pair_confirmed.values()))
        predicted_anomaly = int(any(state.loiter_confirmed.values()) or predicted_harassment)
        final_status = (
            "CONFIRMED HARASSMENT / INTRUSION ALERT"
            if predicted_harassment
            else ("CONFIRMED BEHAVIORAL ANOMALY" if predicted_anomaly else "NORMAL")
        )

        summary = {
            "module": "anomaly_harassment",
            "module_version": self.VERSION,
            "video": vp.stem,
            "frames_processed": frame_idx,
            "fps": round(fps, 2),
            "final_status": final_status,
            "predicted_harassment_alert": predicted_harassment,
            "predicted_behavioral_anomaly": predicted_anomaly,
            "confirmed_pair_count": sum(1 for v in state.pair_confirmed.values() if v),
            "confirmed_loitering_count": sum(1 for v in state.loiter_confirmed.values() if v),
            "crowd_guard_frames": crowd_guard_frames,
            "peak_anomaly_score": round(peak_score, 4),
            "output_video": str(out_video_path) if out_video_path else None,
            "debug_csv": str(csv_path),
        }

        result_payload = {"summary": summary, "events": events}
        json_path = out_dir / f"{vp.stem}_anomaly_v1_result.json"
        json_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["result_json"] = str(json_path)

        return result_payload


if __name__ == "__main__":
    print("MetroSafe_AnomalyHarassment_V1_FINAL.py loaded successfully.")
