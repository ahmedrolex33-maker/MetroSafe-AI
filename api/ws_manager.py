# -*- coding: utf-8 -*-
"""
MetroSafe AI — Real-Time WebSocket Alert Broadcaster.
Supports:
  - /ws/alerts             -> Receives alerts from ALL metro cameras
  - /ws/alerts/{camera_id} -> Receives alerts for a specific camera only
"""
from __future__ import annotations
import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Set
from fastapi import WebSocket


class AlertConnectionManager:
    def __init__(self) -> None:
        self._global_clients: Set[WebSocket] = set()
        self._camera_clients: Dict[str, Set[WebSocket]] = {}
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket, camera_id: Optional[str] = None) -> None:
        await websocket.accept()
        async with self._lock:
            if camera_id:
                self._camera_clients.setdefault(camera_id, set()).add(websocket)
            else:
                self._global_clients.add(websocket)

        await websocket.send_json(
            {
                "type": "connection_ack",
                "channel": camera_id or "ALL_CAMERAS",
                "connected_at": datetime.now(timezone.utc).isoformat(),
                "message": "Connected to MetroSafe AI real-time alert stream.",
            }
        )

    async def disconnect(self, websocket: WebSocket, camera_id: Optional[str] = None) -> None:
        async with self._lock:
            if camera_id and camera_id in self._camera_clients:
                self._camera_clients[camera_id].discard(websocket)
                if not self._camera_clients[camera_id]:
                    self._camera_clients.pop(camera_id, None)
            self._global_clients.discard(websocket)

    async def broadcast_event(self, event: Dict[str, Any]) -> int:
        """Broadcast a single 11-field Unified Event to global + matching camera subscribers."""
        cam_id = str(event.get("camera_id") or "")
        payload = {
            "type": "alert",
            "sent_at": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        return await self._send_to_targets(payload, cam_id)

    async def broadcast_job_update(self, job_id: str, status: str, camera_id: str, total_events: int = 0) -> int:
        payload = {
            "type": "job_status",
            "job_id": job_id,
            "status": status,
            "camera_id": camera_id,
            "total_events": total_events,
            "sent_at": datetime.now(timezone.utc).isoformat(),
        }
        return await self._send_to_targets(payload, camera_id)

    async def _send_to_targets(self, payload: Dict[str, Any], camera_id: str) -> int:
        async with self._lock:
            targets = list(self._global_clients)
            if camera_id and camera_id in self._camera_clients:
                targets.extend(self._camera_clients[camera_id])

        sent = 0
        dead: list[tuple[WebSocket, Optional[str]]] = []
        for ws in targets:
            try:
                await ws.send_json(payload)
                sent += 1
            except Exception:
                dead.append((ws, camera_id if ws in self._camera_clients.get(camera_id, set()) else None))

        for ws, cid in dead:
            await self.disconnect(ws, cid)
        return sent

    def active_counts(self) -> Dict[str, Any]:
        per_cam = {k: len(v) for k, v in self._camera_clients.items()}
        return {
            "global_subscribers": len(self._global_clients),
            "camera_subscribers": per_cam,
            "total_connections": len(self._global_clients) + sum(per_cam.values()),
        }
