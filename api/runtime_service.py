# -*- coding: utf-8 -*-
"""
MetroSafe AI — Thread-Safe Runtime Orchestrator Service (V2.2 Wrapper).

Wraps the Frozen & Audited V2.1 `MetroSafeUnifiedRuntime` WITHOUT altering any model
weights, architectures, or SHA-256 hashes, while adding production API capabilities:
  1. Automatic Windows ASCII-safe relative path handling (fixes Arabic folder cv2/ONNX issues).
  2. Automatic `evidence_image` JPG snapshot extraction at `timestamp_sec` for every video event!
  3. Selective module execution per request + fast mode (`save_videos=False`).
  4. Dynamic per-request `camera_id` stamping.
  5. Thread-safe inference lock (prevents ByteTrack state corruption on concurrent requests).
  6. Automatic HTTP `/media/...` URL enrichment for Web Dashboard & Mobile App.
"""
from __future__ import annotations
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2

from api import config

ALL_MODULES = [
    "fire_smoke",
    "fall_fainting",
    "abandoned_luggage",
    "crowd_analytics",
    "altercation",
    "anomaly_harassment",
]

MODULE_CATALOG = [
    {
        "id": "fire_smoke",
        "name": "Fire & Smoke Detection",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "YOLOv8s (640x640 ONNX) + High-Precision (Fire>=0.45, Smoke>=0.50 + Motion Gate, 2.5s)",
        "event_types": ["FIRE", "SMOKE"],
    },
    {
        "id": "fall_fainting",
        "name": "Fall & Possible Fainting",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "Shared YOLO11n-Pose + ByteTrack + FallStateV2_4 V3.0 (Full-Body + Height-Collapse Gate, 2.0s)",
        "event_types": ["FALL", "PERSON_DOWN"],
    },
    {
        "id": "abandoned_luggage",
        "name": "Abandoned Luggage",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "Shared YOLO11s + ByteTrack + Gamma/CLAHE + AbandonedBagStateV1_7",
        "event_types": ["ABANDONED_LUGGAGE"],
    },
    {
        "id": "crowd_analytics",
        "name": "Crowd Analytics Engine",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "Shared YOLO11s + ByteTrack + Vector Tripwire + Occupancy (280) + Heatmap",
        "event_types": ["OVERCAPACITY"],
    },
    {
        "id": "altercation",
        "name": "Physical Altercation",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "Shared YOLO11n-Pose Proximity Gate + R(2+1)D-18 Head (0.62) + 3-Clip + Person Quality Filter",
        "event_types": ["PHYSICAL_ALTERCATION"],
    },
    {
        "id": "anomaly_harassment",
        "name": "Harassment & Behavioral Anomaly",
        "version": "V3.0_HIGH_PRECISION",
        "status": "FROZEN / AUDITED",
        "architecture": "Shared YOLO11n-Pose + ByteTrack + 4 Behavioral Cues (EMA Pacing + 60s Loitering + Score 0.72)",
        "event_types": ["HARASSMENT_ANOMALY", "BEHAVIORAL_ANOMALY"],
    },
]


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_media_url(path_str: Optional[str]) -> Optional[str]:
    """Convert a local path inside outputs/ into a browser-accessible /media/... URL."""
    if not path_str:
        return None
    p = Path(path_str)
    try:
        rel = p.resolve().relative_to((config.PROJECT_ROOT / "outputs").resolve())
        return "/media/" + rel.as_posix()
    except Exception:
        norm = str(path_str).replace("\\", "/")
        if "outputs/" in norm:
            return "/media/" + norm.split("outputs/", 1)[1]
        return None


def _extract_event_snapshot(
    video_source: Path,
    timestamp_sec: Optional[float],
    event_id: str,
    snapshots_dir: Path,
) -> Optional[str]:
    """
    Extract a single JPG evidence frame at `timestamp_sec` for instant Dashboard & Mobile
    Push Notifications. Uses ASCII-safe relative paths and imencode/write_bytes.
    """
    if not video_source or not video_source.exists():
        return None

    snapshots_dir.mkdir(parents=True, exist_ok=True)
    out_path = snapshots_dir / f"{event_id}.jpg"

    cap = cv2.VideoCapture(str(video_source))
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0.1 or fps > 240.0:
            fps = 25.0
        target_frame = max(0, int(round((timestamp_sec or 0.0) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if ok and frame is not None:
            ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_enc:
                out_path.write_bytes(buf.tobytes())
                return str(out_path)
    finally:
        cap.release()
    return None


class MetroSafeRuntimeService:
    """Singleton service managing MetroSafeUnifiedRuntime safely inside FastAPI."""

    def __init__(self) -> None:
        self._runtime = None
        self._inference_lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._startup_error: Optional[str] = None
        self._loaded_at: Optional[str] = None

    def initialize(self) -> None:
        """Load MetroSafeUnifiedRuntime once (idempotent)."""
        if self._runtime is not None:
            return
        with self._init_lock:
            if self._runtime is not None:
                return
            try:
                config.configure_runtime_environment()
                config.UNIFIED_OUT_DIR.mkdir(parents=True, exist_ok=True)
                config.SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
                config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

                from MetroSafe_Runtime import MetroSafeUnifiedRuntime  # type: ignore

                self._runtime = MetroSafeUnifiedRuntime(
                    camera_id=config.DEFAULT_CAMERA_ID,
                    enable_fire_smoke=config.ENABLE_FIRE_SMOKE,
                    enable_fall_fainting=config.ENABLE_FALL_FAINTING,
                    enable_abandoned_luggage=config.ENABLE_ABANDONED_LUGGAGE,
                    enable_crowd_analytics=config.ENABLE_CROWD_ANALYTICS,
                    enable_altercation=config.ENABLE_ALTERCATION,
                    enable_anomaly_harassment=config.ENABLE_ANOMALY_HARASSMENT,
                    share_backbones=config.SHARE_BACKBONES,
                )
                self._loaded_at = _iso_now()
                self._startup_error = None
            except Exception as exc:
                self._startup_error = f"{type(exc).__name__}: {exc}"
                raise

    @property
    def is_ready(self) -> bool:
        return self._runtime is not None

    def health(self) -> Dict[str, Any]:
        if self._runtime is None:
            return {
                "status": "NOT_INITIALIZED",
                "project_root": str(config.PROJECT_ROOT),
                "startup_error": self._startup_error,
                "checked_at": _iso_now(),
            }
        info = self._runtime.health_check()
        info["api_version"] = config.API_VERSION
        info["resolved_project_root"] = str(config.PROJECT_ROOT)
        info["loaded_at"] = self._loaded_at
        return info

    def _enrich_events(
        self,
        events: List[Dict[str, Any]],
        camera_id: str,
        fallback_video: Optional[Path] = None,
        heatmap_image: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Stamp per-request camera_id, generate missing evidence_image snapshots, and add HTTP URLs."""
        enriched: List[Dict[str, Any]] = []
        for raw_ev in events:
            ev = dict(raw_ev)
            ev["camera_id"] = camera_id

            # Populate evidence_image automatically if missing (fixes null snapshot gap in V2.1!)
            if not ev.get("evidence_image"):
                if ev.get("event_type") == "OVERCAPACITY" and heatmap_image and Path(heatmap_image).exists():
                    ev["evidence_image"] = heatmap_image
                else:
                    clip_candidate = Path(ev["evidence_clip"]) if ev.get("evidence_clip") else None
                    source_vid = (
                        clip_candidate
                        if (clip_candidate is not None and clip_candidate.exists())
                        else fallback_video
                    )
                    if source_vid is not None:
                        snap = _extract_event_snapshot(
                            video_source=source_vid,
                            timestamp_sec=ev.get("timestamp_sec"),
                            event_id=ev["event_id"],
                            snapshots_dir=config.SNAPSHOTS_DIR,
                        )
                        if snap:
                            ev["evidence_image"] = snap

            ev["evidence_image_url"] = _to_media_url(ev.get("evidence_image"))
            ev["evidence_clip_url"] = _to_media_url(ev.get("evidence_clip"))
            ev.setdefault("acknowledged", False)
            ev.setdefault("review_status", "pending")
            enriched.append(ev)
        return enriched

    def analyze_image(self, image_path: Path, camera_id: str) -> Dict[str, Any]:
        self.initialize()
        with self._inference_lock:
            config.configure_runtime_environment()
            self._runtime.camera_id = camera_id
            if self._runtime.fire is not None:
                self._runtime.fire.camera_id = camera_id

            result = self._runtime.analyze_image(
                image_path=image_path,
                out_dir=config.UNIFIED_OUT_DIR,
            )
            result["camera_id"] = camera_id
            result["events"] = self._enrich_events(result.get("events", []), camera_id=camera_id)
            result["total_events"] = len(result["events"])

            # Enrich summary URLs
            for mod_sum in result.get("module_summaries", {}).values():
                if isinstance(mod_sum, dict) and mod_sum.get("output_image"):
                    mod_sum["output_image_url"] = _to_media_url(mod_sum["output_image"])
            return result

    def analyze_video(
        self,
        video_path: Path,
        camera_id: str,
        save_videos: bool = True,
        modules: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Run all 6 modules (or a requested subset) safely under a lock, extract instant
        evidence_image snapshots for every detected event, and return the enriched payload.
        """
        self.initialize()
        selected = set(modules) if modules else set(ALL_MODULES)
        invalid = selected - set(ALL_MODULES)
        if invalid:
            raise ValueError(f"Unknown module(s): {sorted(invalid)}. Allowed: {ALL_MODULES}")

        t0 = time.time()
        with self._inference_lock:
            config.configure_runtime_environment()
            rt = self._runtime
            out_root = config.UNIFIED_OUT_DIR
            out_root.mkdir(parents=True, exist_ok=True)

            # Update camera_id across wrappers
            rt.camera_id = camera_id
            for attr in ("fire", "fall", "luggage", "crowd", "altercation", "anomaly_harassment"):
                mod_obj = getattr(rt, attr, None)
                if mod_obj is not None:
                    mod_obj.camera_id = camera_id

            summaries: Dict[str, Any] = {}
            all_events: List[Dict[str, Any]] = []

            run_plan = [
                ("fire_smoke", rt.fire, out_root / "fire_smoke"),
                ("fall_fainting", rt.fall, out_root / "fall_fainting"),
                ("abandoned_luggage", rt.luggage, out_root / "abandoned_luggage"),
                ("crowd_analytics", rt.crowd, out_root / "crowd"),
                ("altercation", rt.altercation, out_root / "altercation"),
                ("anomaly_harassment", rt.anomaly_harassment, out_root / "anomaly_harassment"),
            ]

            for key, detector, mod_out_dir in run_plan:
                if key in selected and detector is not None:
                    res = detector.process_video(video_path, out_dir=mod_out_dir, save_video=save_videos)
                    summary = dict(res.get("summary", {}))
                    if summary.get("output_video"):
                        summary["output_video_url"] = _to_media_url(summary["output_video"])
                    if summary.get("heatmap_image"):
                        summary["heatmap_image_url"] = _to_media_url(summary["heatmap_image"])
                    summaries[key] = summary
                    all_events.extend(res.get("events", []))

            all_events.sort(key=lambda e: (e.get("timestamp_sec") is None, e.get("timestamp_sec") or 0.0))
            heatmap_path = summaries.get("crowd_analytics", {}).get("heatmap_image")
            enriched_events = self._enrich_events(
                all_events,
                camera_id=camera_id,
                fallback_video=video_path,
                heatmap_image=heatmap_path,
            )

            payload = {
                "job_id": f"job_vid_{uuid.uuid4().hex[:10]}",
                "camera_id": camera_id,
                "input_path": str(video_path),
                "input_type": "video",
                "processed_at": _iso_now(),
                "processing_time_sec": round(time.time() - t0, 3),
                "total_events": len(enriched_events),
                "events": enriched_events,
                "module_summaries": summaries,
            }

            (out_root / f"{video_path.stem}_unified_result.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return payload
