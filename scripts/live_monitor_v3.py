# -*- coding: utf-8 -*-
"""
MetroSafe AI — Live 24/7 Camera Monitor (V3.0 High-Precision Edition)
Fixes from V2:
  1. Uses real measured monotonic time instead of hardcoded 25 FPS.
  2. Separates FIRE (>=0.45) and SMOKE (>=0.50 + Dynamic Motion Gate) with 2.5s confirmation.
  3. Applies Person Quality Filter (conf >= 0.50, min area >= 1.5%, min height >= 60px).
  4. Uses upgraded FallStateV2_4 (V3.0 Full-Body + Height-Collapse Gate, 2.0s confirmation).
"""
import sys
import time
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path("code").resolve()))
from MetroSafe_Runtime import (
    FallStateV2_4,
    FireDetector,
    MIN_PERSON_CONF,
    _compute_roi_motion,
    is_valid_person_box,
    make_unified_event,
)

CAMERA_SOURCE = 0  # 0 for laptop webcam, or RTSP URL e.g. "rtsp://admin:pass@192.168.1.50:554/stream1"
CAMERA_ID = "CAM_METRO_LIVE_01"
COOLDOWN_SEC = 15.0
PRE_EVENT_SEC = 10.0
POST_EVENT_SEC = 5.0
FIRE_CONFIRM_SEC = FireDetector.CONFIRM_SECONDS  # 2.5s

OUT_EVIDENCE = Path("outputs/live_incidents")
OUT_EVIDENCE.mkdir(parents=True, exist_ok=True)


class ThreadedLiveCamera:
    """Non-blocking camera capture thread preventing frame queue lag."""
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        raw_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(raw_fps) if (raw_fps and 5.0 <= raw_fps <= 60.0) else 25.0
        self.ret, self.frame = self.cap.read()
        self.running = True
        threading.Thread(target=self._update, daemon=True).start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.ret, self.frame = ret, frame
            else:
                time.sleep(0.01)

    def read(self):
        return self.ret, (self.frame.copy() if self.frame is not None else None)

    def stop(self):
        self.running = False
        self.cap.release()


def save_incident_clip(frames_list, event_name: str, fps: float):
    if not frames_list:
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_path = OUT_EVIDENCE / f"{event_name}_{stamp}.mp4"
    h, w = frames_list[0].shape[:2]
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_list:
        writer.write(f)
    writer.release()
    print(f"Evidence clip saved: {clip_path}")


def main():
    pose_model = YOLO("yolo11n-pose.pt")
    fire_model = YOLO("models/fire_smoke/fire_smoke_v3.onnx", task="detect")

    cam = ThreadedLiveCamera(CAMERA_SOURCE)
    fps = cam.fps
    ring_buffer = deque(maxlen=max(30, int(round(fps * PRE_EVENT_SEC))))
    fall_states = {}
    fire_start_ts = None
    smoke_start_ts = None
    prev_gray = None
    last_alert_by_type = {}

    frame_idx = 0
    post_event_frames = []
    recording_incident = None
    target_clip_frames = int(round(fps * (PRE_EVENT_SEC + POST_EVENT_SEC)))

    print(f"MetroSafe Live V3.0 High-Precision started on {CAMERA_ID} (~{fps:.1f} FPS). Press Q to stop.")

    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            ring_buffer.append(frame)
            h, w = frame.shape[:2]
            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            triggered_event = None

            # --- 1. High-Precision Fire & Smoke Check (Separate Classes + Dynamic Smoke Motion Gate) ---
            f_res = fire_model.predict(frame, conf=FireDetector.FIRE_CONFIDENCE, imgsz=640, verbose=False)[0]
            has_fire = False
            has_smoke = False
            max_fire_cf = 0.0
            max_smoke_cf = 0.0
            if f_res.boxes is not None and len(f_res.boxes) > 0:
                for box, cid, cf in zip(
                    f_res.boxes.xyxy.cpu().numpy(),
                    f_res.boxes.cls.cpu().numpy().astype(int),
                    f_res.boxes.conf.cpu().numpy(),
                ):
                    cf_f = float(cf)
                    if cid == 1 and cf_f >= FireDetector.FIRE_CONFIDENCE:
                        has_fire = True
                        max_fire_cf = max(max_fire_cf, cf_f)
                    elif cid == 0 and cf_f >= FireDetector.SMOKE_CONFIDENCE:
                        if _compute_roi_motion(prev_gray, curr_gray, box) >= FireDetector.SMOKE_MOTION_THRESH or cf_f >= 0.80:
                            has_smoke = True
                            max_smoke_cf = max(max_smoke_cf, cf_f)
            prev_gray = curr_gray

            fire_start_ts = (fire_start_ts or now) if has_fire else None
            smoke_start_ts = (smoke_start_ts or now) if has_smoke else None

            if fire_start_ts and (now - fire_start_ts) >= FIRE_CONFIRM_SEC:
                triggered_event = ("FIRE", "critical", max_fire_cf)
            elif smoke_start_ts and (now - smoke_start_ts) >= FIRE_CONFIRM_SEC:
                triggered_event = ("SMOKE", "high", max_smoke_cf)

            # --- 2. High-Precision Fall & Fainting Check (Person Quality Filter + Full-Body Gate) ---
            p_res = pose_model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                classes=[0], conf=MIN_PERSON_CONF, verbose=False
            )[0]
            if p_res.boxes is not None and len(p_res.boxes) > 0:
                boxes = p_res.boxes.xyxy.cpu().numpy()
                confs = p_res.boxes.conf.cpu().numpy() if p_res.boxes.conf is not None else np.ones(len(boxes))
                ids = p_res.boxes.id.cpu().numpy().astype(int) if p_res.boxes.id is not None else range(len(boxes))
                kxy_all = p_res.keypoints.xy.cpu().numpy() if p_res.keypoints is not None else [None] * len(ids)
                kcf_all = p_res.keypoints.conf.cpu().numpy() if p_res.keypoints is not None else [None] * len(ids)

                for box, cf, tid, kxy, kcf in zip(boxes, confs, ids, kxy_all, kcf_all):
                    if not is_valid_person_box(box, w, h, conf=float(cf)):
                        continue
                    tid = int(tid)
                    if tid not in fall_states:
                        fall_states[tid] = FallStateV2_4(fps)
                    st = fall_states[tid].update(frame_idx, box, kxy, kcf, h)
                    if st in {"CONFIRMED FALL", "PERSON DOWN / POSSIBLE FAINTING"}:
                        triggered_event = ("FALL", "high", fall_states[tid].peak_pose_conf or 0.90)

            # --- 3. Alert Trigger & Evidence Clip Recording ---
            if triggered_event and recording_incident is None:
                ev_type, sev, conf = triggered_event
                if (now - last_alert_by_type.get(ev_type, -1e9)) >= COOLDOWN_SEC:
                    last_alert_by_type[ev_type] = now
                    event_json = make_unified_event(
                        event_type=ev_type,
                        camera_id=CAMERA_ID,
                        timestamp_sec=round(frame_idx / fps, 2),
                        severity=sev,
                        confidence=conf,
                        message=f"Live V3.0 High-Precision alert: {ev_type} confirmed!",
                    )
                    print("\n[ALERT]:", event_json)
                    recording_incident = ev_type
                    post_event_frames = list(ring_buffer)

            if recording_incident is not None:
                post_event_frames.append(frame)
                if len(post_event_frames) >= target_clip_frames:
                    threading.Thread(
                        target=save_incident_clip,
                        args=(post_event_frames, recording_incident, fps),
                        daemon=True,
                    ).start()
                    recording_incident = None
                    post_event_frames = []

            cv2.imshow("MetroSafe Live 24/7 Monitor (V3.0 High-Precision)", p_res.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            frame_idx += 1
    finally:
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
