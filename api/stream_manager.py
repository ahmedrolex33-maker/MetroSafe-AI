# -*- coding: utf-8 -*-
"""
MetroSafe AI — ThreadedCamera Live Ingestion Manager (RTSP / Webcam).

Implements Step 01 from MetroSafe Architecture:
  - Non-blocking ThreadedCamera frame capture (prevents OpenCV buffer lag).
  - Records rolling chunks (default 15s) to ASCII-safe temp MP4 files.
  - Feeds each chunk into MetroSafeRuntimeService, saves confirmed events to SQLite,
    and broadcasts them immediately to connected WebSocket clients.
"""
from __future__ import annotations
import asyncio
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2

from api import config
from api.database import MetroSafeDatabase
from api.runtime_service import MetroSafeRuntimeService
from api.ws_manager import AlertConnectionManager


class CameraStreamWorker:
    def __init__(
        self,
        camera_id: str,
        source: str,
        chunk_seconds: int,
        save_videos: bool,
        modules: Optional[List[str]],
        runtime_service: MetroSafeRuntimeService,
        db: MetroSafeDatabase,
        ws_manager: AlertConnectionManager,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.camera_id = camera_id
        self.source = int(source) if source.isdigit() else source
        self.chunk_seconds = chunk_seconds
        self.save_videos = save_videos
        self.modules = modules
        self.runtime_service = runtime_service
        self.db = db
        self.ws_manager = ws_manager
        self.loop = loop

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.started_at = datetime.now(timezone.utc).isoformat()
        self.chunks_processed = 0
        self.events_detected = 0
        self.last_error: Optional[str] = None
        self.status = "starting"
        self._last_event_ts: Dict[str, float] = {}
        self.alert_cooldown_sec: float = 15.0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_loop, name=f"stream-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.status = "stopping"

    def info(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "source": str(self.source),
            "status": self.status,
            "chunk_seconds": self.chunk_seconds,
            "started_at": self.started_at,
            "chunks_processed": self.chunks_processed,
            "events_detected": self.events_detected,
            "last_error": self.last_error,
        }

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.status = "error"
            self.last_error = f"Cannot open camera/RTSP source: {self.source}"
            return

        self.status = "running"
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        if fps <= 1.0 or fps > 60.0:
            fps = 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

        stream_dir = config.UPLOADS_DIR / "live_chunks"
        stream_dir.mkdir(parents=True, exist_ok=True)

        try:
            while not self._stop_event.is_set():
                chunk_path = stream_dir / f"{self.camera_id}_{uuid.uuid4().hex[:8]}.mp4"
                writer = cv2.VideoWriter(str(chunk_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                t_start = time.time()
                frame_count = 0

                while not self._stop_event.is_set() and (time.time() - t_start) < self.chunk_seconds:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        time.sleep(0.05)
                        continue
                    writer.write(frame)
                    frame_count += 1

                writer.release()
                if frame_count < 10:
                    chunk_path.unlink(missing_ok=True)
                    continue

                try:
                    res = self.runtime_service.analyze_video(
                        video_path=chunk_path,
                        camera_id=self.camera_id,
                        save_videos=self.save_videos,
                        modules=self.modules,
                    )
                    self.chunks_processed += 1
                    raw_events = res.get("events", [])
                    now_ts = time.monotonic()
                    events = []
                    for ev in raw_events:
                        ev_key = str(ev.get("event_type", "UNKNOWN"))
                        if (now_ts - self._last_event_ts.get(ev_key, -1e9)) >= self.alert_cooldown_sec:
                            self._last_event_ts[ev_key] = now_ts
                            events.append(ev)
                    if events:
                        self.events_detected += len(events)
                        self.db.save_events(events, job_id=res.get("job_id"))
                        for ev in events:
                            asyncio.run_coroutine_threadsafe(
                                self.ws_manager.broadcast_event(ev),
                                self.loop,
                            )
                except Exception as exc:
                    self.last_error = f"{type(exc).__name__}: {exc}"
                finally:
                    chunk_path.unlink(missing_ok=True)
        finally:
            cap.release()
            self.status = "stopped"


class StreamManager:
    def __init__(
        self,
        runtime_service: MetroSafeRuntimeService,
        db: MetroSafeDatabase,
        ws_manager: AlertConnectionManager,
    ) -> None:
        self._workers: Dict[str, CameraStreamWorker] = {}
        self.runtime_service = runtime_service
        self.db = db
        self.ws_manager = ws_manager

    def start_stream(
        self,
        camera_id: str,
        source: str,
        chunk_seconds: int,
        save_videos: bool,
        modules: Optional[List[str]],
        loop: asyncio.AbstractEventLoop,
    ) -> Dict[str, Any]:
        if camera_id in self._workers and self._workers[camera_id].status == "running":
            raise ValueError(f"Stream for camera '{camera_id}' is already running.")
        worker = CameraStreamWorker(
            camera_id=camera_id,
            source=source,
            chunk_seconds=chunk_seconds,
            save_videos=save_videos,
            modules=modules,
            runtime_service=self.runtime_service,
            db=self.db,
            ws_manager=self.ws_manager,
            loop=loop,
        )
        self._workers[camera_id] = worker
        worker.start()
        return worker.info()

    def stop_stream(self, camera_id: str) -> Dict[str, Any]:
        worker = self._workers.get(camera_id)
        if not worker:
            raise KeyError(f"No active stream for camera '{camera_id}'.")
        worker.stop()
        return worker.info()

    def stop_all(self) -> None:
        for w in self._workers.values():
            w.stop()

    def list_streams(self) -> List[Dict[str, Any]]:
        return [w.info() for w in self._workers.values()]
