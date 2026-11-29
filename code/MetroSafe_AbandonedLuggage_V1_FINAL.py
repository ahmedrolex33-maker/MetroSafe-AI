# -*- coding: utf-8 -*-
"""
MetroSafe – Abandoned Luggage Detection Module (V1.0 FINAL — Audited & Hardened)
Shared Person/Bag Detection (yolo11s.pt) + ByteTrack + Causal Owner-Association
& Stationarity State Machine (AbandonedBagStateV1_7) + Passerby Pause Guard
+ Annotated MP4 + Frame-level CSV + JSON + Unified Event Schema (11 Fields).
"""

from __future__ import annotations
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

PERSON_CLASS = 0
BAG_CLASSES = {24, 26, 28}  # backpack, handbag, suitcase
PROJECT_ROOT = Path(os.environ.get("METROSAFE_ROOT", "/content/drive/MyDrive/MetroSafe"))


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_fps(cap: cv2.VideoCapture, default: float = 30.0) -> float:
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


def bbox_edge_distance(box_a, box_b) -> float:
    dx = max(0.0, max(float(box_a[0]) - float(box_b[2]), float(box_b[0]) - float(box_a[2])))
    dy = max(0.0, max(float(box_a[1]) - float(box_b[3]), float(box_b[1]) - float(box_a[3])))
    return float(np.hypot(dx, dy))


def preprocess_illumination(frame: np.ndarray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 85.0:
        table = np.array([((i / 255.0) ** (1.0 / 1.75)) * 255 for i in range(256)], dtype=np.uint8)
        frame = cv2.LUT(frame, table)
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8)).apply(l)
        return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR), True
    return frame, False


class AbandonedBagStateV1_7:
    """Causal per-(camera_id, spatial_bag_entity) state machine for Abandoned Luggage."""

    def __init__(self, camera_id: str, entity_id: int, fps: float, diag: float):
        self.key = f"{camera_id}/bag_entity_{entity_id}"
        self.entity_id = entity_id
        self.active_track_ids = {entity_id}
        self.state = "NORMAL"
        self.near_streak_by_pid: Dict[int, int] = {}
        self.associated_owners: set = set()
        self.reclaim_streak = 0
        self.stationary_frames = 0
        self.unattended_frames = 0
        self.orphan_unattended_frames = 0
        self.missing_streak = 0
        self.anchor_center: Optional[np.ndarray] = None
        self.last_center: Optional[np.ndarray] = None
        self.first_trigger_sec: Optional[float] = None
        self.confirmed_sec: Optional[float] = None

        self.fps = max(float(fps), 1.0)
        self.diag = max(float(diag), 1.0)
        self.assoc_edge_thresh = 0.080 * self.diag
        self.sep_edge_thresh = 0.095 * self.diag
        self.move_tol = 0.042 * self.diag
        self.relocate_thresh = 0.13 * self.diag

        self.min_assoc_frames = max(1, int(0.30 * self.fps))
        self.reclaim_frames = max(1, int(1.8 * self.fps))
        self.confirm_frames = max(1, int(8.0 * self.fps))
        self.orphan_confirm_frames = max(1, int(15.0 * self.fps))
        self.max_missing_unowned = int(3.0 * self.fps)

    def update(self, frame_idx: int, bag_box, persons: dict, person_moved: dict) -> str:
        ts_sec = frame_idx / self.fps
        if bag_box is None:
            self.missing_streak += 1
            if not self.associated_owners and self.stationary_frames < int(2.0 * self.fps) and self.missing_streak > self.max_missing_unowned:
                self.state = "CLEARED"
            elif self.state in {"SEPARATED", "UNATTENDED_CANDIDATE"} and self.missing_streak <= int(20.0 * self.fps):
                if self.associated_owners:
                    self.unattended_frames += 1
                    if self.unattended_frames >= self.confirm_frames and self.state != "ABANDONED_CONFIRMED":
                        self.state = "ABANDONED_CONFIRMED"
                        self.confirmed_sec = round(ts_sec, 3)
            return self.state

        self.missing_streak = 0
        b_center = np.array([0.5 * (bag_box[0] + bag_box[2]), 0.5 * (bag_box[1] + bag_box[3])])
        self.last_center = b_center

        if self.state == "NORMAL" or self.anchor_center is None:
            self.state = "BAG_TRACKED"
            self.anchor_center = b_center.copy()

        disp = float(np.linalg.norm(b_center - self.anchor_center))
        if disp <= self.move_tol:
            self.stationary_frames += 1
            self.anchor_center = 0.90 * self.anchor_center + 0.10 * b_center
        elif disp > self.relocate_thresh:
            self.anchor_center = b_center.copy()
            self.stationary_frames = 0
            self.unattended_frames = 0
            self.orphan_unattended_frames = 0
            if self.state in {"SEPARATED", "UNATTENDED_CANDIDATE"}:
                self.state = "OWNER_ASSOCIATED" if self.associated_owners else "BAG_TRACKED"

        has_moving_person = any(person_moved.values())
        min_edge_dist = float("inf")
        nearest_pid = None
        for pid, pbox in persons.items():
            d = bbox_edge_distance(bag_box, pbox)
            # Track nearest real person for passerby pause protection regardless of motion
            if d < min_edge_dist:
                min_edge_dist = d
                nearest_pid = pid
            # For new owner association, prefer moving persons when motion exists in scene
            if has_moving_person and not person_moved.get(pid, False) and pid not in self.associated_owners:
                continue
            if d <= self.assoc_edge_thresh:
                self.near_streak_by_pid[pid] = self.near_streak_by_pid.get(pid, 0) + 1
                if self.near_streak_by_pid[pid] >= self.min_assoc_frames and self.stationary_frames <= int(3.0 * self.fps):
                    self.associated_owners.add(pid)
                    if self.state == "BAG_TRACKED":
                        self.state = "OWNER_ASSOCIATED"

        if self.associated_owners:
            min_owner_dist = float("inf")
            for oid in self.associated_owners:
                if oid in persons:
                    min_owner_dist = min(min_owner_dist, bbox_edge_distance(bag_box, persons[oid]))

            if min_owner_dist <= self.assoc_edge_thresh:
                self.reclaim_streak += 1
                if self.reclaim_streak >= self.reclaim_frames:
                    if self.state in {"SEPARATED", "UNATTENDED_CANDIDATE"}:
                        self.state = "CLEARED"
                    self.unattended_frames = 0
            elif min_owner_dist > self.sep_edge_thresh:
                self.reclaim_streak = 0
                # Pause unattended counter when a passerby is immediately next to/occluding the bag
                if nearest_pid is not None and min_edge_dist <= (0.030 * self.diag):
                    pass
                else:
                    if self.state != "ABANDONED_CONFIRMED":
                        self.state = "UNATTENDED_CANDIDATE"
                        if self.first_trigger_sec is None:
                            self.first_trigger_sec = round(ts_sec, 3)
                    if self.stationary_frames >= int(0.5 * self.fps):
                        self.unattended_frames += 1
                        if self.unattended_frames >= self.confirm_frames and self.state != "ABANDONED_CONFIRMED":
                            self.state = "ABANDONED_CONFIRMED"
                            self.confirmed_sec = round(ts_sec, 3)
        else:
            if self.stationary_frames >= int(2.0 * self.fps) and (nearest_pid is None or min_edge_dist > self.sep_edge_thresh):
                if self.state != "ABANDONED_CONFIRMED":
                    self.state = "UNATTENDED_CANDIDATE"
                    if self.first_trigger_sec is None:
                        self.first_trigger_sec = round(ts_sec, 3)
                self.orphan_unattended_frames += 1
                if self.orphan_unattended_frames >= self.orphan_confirm_frames and self.state != "ABANDONED_CONFIRMED":
                    self.state = "ABANDONED_CONFIRMED"
                    self.confirmed_sec = round(ts_sec, 3)
            elif nearest_pid is not None and min_edge_dist <= self.assoc_edge_thresh:
                self.orphan_unattended_frames = 0

        return self.state


def run_abandoned_luggage_v1_7(
    video_path: Union[str, Path],
    model: YOLO,
    camera_id: str = "CAM_01",
    out_dir: Optional[Union[str, Path]] = None,
    save_video: bool = True,
    save_debug_csv: Optional[str] = None,
    device: Optional[Union[int, str]] = None,
) -> Dict[str, Any]:
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")

    _reset_ultralytics_tracker(model)
    infer_device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    target_dir: Optional[Path] = Path(out_dir) if out_dir is not None else None
    if target_dir is not None:
        target_dir.mkdir(parents=True, exist_ok=True)
    elif save_debug_csv:
        Path(save_debug_csv).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {vp}")

    fps = _safe_fps(cap, default=30.0)
    w = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640))
    h = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480))
    diag = float(np.hypot(w, h))
    reassoc_radius = 0.14 * diag

    out_video_path: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None
    if save_video and target_dir is not None:
        out_video_path = target_dir / f"{vp.stem}_luggage_v1_final.mp4"
        writer = cv2.VideoWriter(str(out_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            writer = None
            out_video_path = None

    csv_path_str = save_debug_csv or (str(target_dir / f"{vp.stem}_luggage_v1_debug.csv") if target_dir is not None else None)

    entities: Dict[int, AbandonedBagStateV1_7] = {}
    track_to_entity: Dict[int, int] = {}
    person_init_center: Dict[int, np.ndarray] = {}
    person_moved: Dict[int, bool] = {}
    debug_rows: List[Dict[str, Any]] = []
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            proc_frame, is_dark = preprocess_illumination(frame)
            infer_size = 960 if is_dark else 640
            bag_thr = 0.08 if is_dark else 0.12

            results = model.track(
                proc_frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0, 24, 26, 28],
                conf=bag_thr,
                imgsz=infer_size,
                device=infer_device,
                verbose=False,
            )

            persons: Dict[int, np.ndarray] = {}
            bags: Dict[int, np.ndarray] = {}
            if results and results[0].boxes is not None and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                clss = results[0].boxes.cls.cpu().numpy().astype(int)
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                confs = results[0].boxes.conf.cpu().numpy()
                for box, cls_id, tid, cf in zip(boxes, clss, ids, confs):
                    if cls_id == PERSON_CLASS and cf >= 0.25:
                        persons[tid] = box
                        pc = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])
                        if tid not in person_init_center:
                            person_init_center[tid] = pc
                            person_moved[tid] = False
                        elif np.linalg.norm(pc - person_init_center[tid]) > 0.035 * diag:
                            person_moved[tid] = True
                    elif cls_id in BAG_CLASSES and cf >= bag_thr:
                        bags[tid] = box

            entity_boxes: Dict[int, np.ndarray] = {}
            for tid, box in bags.items():
                if tid not in track_to_entity:
                    b_center = np.array([0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])])
                    matched_eid, best_d = None, reassoc_radius
                    for eid, ent in entities.items():
                        if ent.last_center is not None and ent.state != "CLEARED":
                            d = float(np.linalg.norm(b_center - ent.last_center))
                            if d <= best_d:
                                best_d, matched_eid = d, eid
                    if matched_eid is not None:
                        track_to_entity[tid] = matched_eid
                        entities[matched_eid].active_track_ids.add(tid)
                    else:
                        entities[tid] = AbandonedBagStateV1_7(camera_id, tid, fps, diag)
                        track_to_entity[tid] = tid
                eid = track_to_entity[tid]
                entity_boxes[eid] = box

            scene_status = "NORMAL"
            for eid, ent in entities.items():
                st = ent.update(frame_idx, entity_boxes.get(eid), persons, person_moved)
                if st == "ABANDONED_CONFIRMED":
                    scene_status = st
                elif st == "UNATTENDED_CANDIDATE" and scene_status != "ABANDONED_CONFIRMED":
                    scene_status = st

                if csv_path_str:
                    debug_rows.append({
                        "frame": frame_idx,
                        "sec": round(frame_idx / fps, 3),
                        "entity_id": eid,
                        "owners": str(sorted(ent.associated_owners)),
                        "state": st,
                        "stationary_frames": ent.stationary_frames,
                        "unattended_frames": max(ent.unattended_frames, ent.orphan_unattended_frames),
                    })

            if writer is not None:
                vis = frame.copy()
                for pid, pbox in persons.items():
                    x1, y1, x2, y2 = [int(v) for v in pbox]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 180, 0), 2)
                    cv2.putText(vis, f"P:{pid}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)

                for eid, bbox in entity_boxes.items():
                    ent = entities[eid]
                    x1, y1, x2, y2 = [int(v) for v in bbox]
                    b_col = (
                        (0, 0, 255) if ent.state == "ABANDONED_CONFIRMED"
                        else ((0, 215, 255) if ent.state == "UNATTENDED_CANDIDATE" else (0, 220, 0))
                    )
                    cv2.rectangle(vis, (x1, y1), (x2, y2), b_col, 2)
                    cv2.putText(vis, f"BAG {eid}: {ent.state}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, b_col, 2)

                hud_col = (0, 0, 255) if scene_status == "ABANDONED_CONFIRMED" else ((0, 215, 255) if scene_status == "UNATTENDED_CANDIDATE" else (0, 220, 0))
                cv2.rectangle(vis, (10, 10), (min(w - 10, 580), 56), (0, 0, 0), -1)
                cv2.putText(vis, f"MetroSafe Luggage V1.0: {scene_status}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, hud_col, 2)
                writer.write(vis)

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if csv_path_str:
        cols = ["frame", "sec", "entity_id", "owners", "state", "stationary_frames", "unattended_frames"]
        pd.DataFrame(debug_rows, columns=cols).to_csv(csv_path_str, index=False)

    confirmed = [s for s in entities.values() if s.state == "ABANDONED_CONFIRMED"]
    first_conf = min((s.confirmed_sec for s in confirmed if s.confirmed_sec is not None), default=None)
    return {
        "module": "abandoned_luggage",
        "video": vp.stem,
        "frames_processed": frame_idx,
        "fps": round(fps, 2),
        "tracked_entities": len(entities),
        "predicted_abandoned": int(len(confirmed) > 0),
        "confirmed_bag_count": len(confirmed),
        "first_confirmed_sec": first_conf,
        "output_video": str(out_video_path) if out_video_path else None,
        "debug_csv": csv_path_str,
    }


class AbandonedLuggageDetector:
    """Frozen V1.0 FINAL Runtime Interface for MetroSafe Unified Event Schema."""

    VERSION = "V3.0_HIGH_PRECISION"

    def __init__(
        self,
        model_weights: str = "yolo11s.pt",
        camera_id: str = "CAM_01",
        shared_model: Optional[YOLO] = None,
    ):
        self.camera_id = camera_id
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = shared_model if shared_model is not None else YOLO(model_weights)

    def process_video(
        self,
        video_path: Union[str, Path],
        out_dir: Optional[Union[str, Path]] = None,
        save_video: bool = True,
        save_debug_csv: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_out = Path(out_dir) if out_dir else (PROJECT_ROOT / "outputs/abandoned_luggage/runtime")
        target_out.mkdir(parents=True, exist_ok=True)
        raw = run_abandoned_luggage_v1_7(
            video_path=video_path,
            model=self.model,
            camera_id=self.camera_id,
            out_dir=target_out,
            save_video=save_video,
            save_debug_csv=save_debug_csv,
            device=self.device,
        )
        raw["module_version"] = self.VERSION

        events: List[Dict[str, Any]] = []
        if raw["predicted_abandoned"] == 1:
            events.append({
                "event_id": f"evt_abandoned_luggage_{uuid.uuid4().hex[:8]}",
                "event_type": "ABANDONED_LUGGAGE",
                "camera_id": self.camera_id,
                "timestamp": _iso_now(),
                "timestamp_sec": raw["first_confirmed_sec"],
                "severity": "high",
                "confidence": 0.90,
                "message": "Abandoned luggage confirmed after owner separation and stationarity.",
                "evidence_image": None,
                "evidence_clip": raw.get("output_video"),
                "metadata": {
                    "tracked_entities": raw["tracked_entities"],
                    "confirmed_bag_count": raw["confirmed_bag_count"],
                    "module_version": self.VERSION,
                },
            })

        payload = {"summary": raw, "events": events}
        jp = target_out / f"{Path(video_path).stem}_luggage_v1_result.json"
        jp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        raw["result_json"] = str(jp)
        return payload
