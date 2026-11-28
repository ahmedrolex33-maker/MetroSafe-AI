# -*- coding: utf-8 -*-
"""
MetroSafe AI — FastAPI Production Server (V2.2).
Connects all 6 Frozen & Audited AI Modules (MetroSafeUnifiedRuntime) to:
  - REST Endpoints (Image/Video Analysis, Background Jobs, Audit Log, HITL Review, Stats)
  - Real-Time WebSockets (/ws/alerts and /ws/alerts/{camera_id})
  - Live RTSP/Webcam Ingestion Manager (/api/v1/streams/*)
  - Static Evidence Server (/media/* for MP4 clips, JPG snapshots, and Crowd Heatmaps)
  - Built-in Operations Test Dashboard (/)
"""
from __future__ import annotations
import asyncio
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api import config
from api.database import MetroSafeDatabase
from api.runtime_service import ALL_MODULES, MODULE_CATALOG, MetroSafeRuntimeService
from api.schemas import (
    EventAckRequest,
    StreamStartRequest,
    StreamStopRequest,
)
from api.stream_manager import StreamManager
from api.ws_manager import AlertConnectionManager

# Configure safe ASCII relative environment before loading runtime
config.configure_runtime_environment()
config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
config.UNIFIED_OUT_DIR.mkdir(parents=True, exist_ok=True)
config.SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
config.UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

runtime_service = MetroSafeRuntimeService()
db = MetroSafeDatabase(config.DB_PATH)
ws_manager = AlertConnectionManager()
stream_manager = StreamManager(runtime_service, db, ws_manager)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if config.PRELOAD_ON_STARTUP:
        try:
            await asyncio.to_thread(runtime_service.initialize)
        except Exception as exc:
            # Server still starts so /api/v1/health exposes exact diagnostic message
            print(f"[MetroSafe API] Startup preload warning: {exc}")
    yield
    stream_manager.stop_all()


app = FastAPI(
    title=config.API_TITLE,
    version=config.API_VERSION,
    description=(
        "Production REST + WebSocket backend for MetroSafe AI (6 Frozen & Audited Modules "
        "under Shared Perception & 11-Field Unified Event Schema)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount outputs/ as /media so Dashboard & Mobile App can render snapshots, clips & heatmaps
app.mount("/media", StaticFiles(directory=str(config.OUTPUTS_DIR)), name="media")


async def _save_upload_file(upload: UploadFile, allowed_exts: set[str], prefix: str) -> Path:
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed: {sorted(allowed_exts)}",
        )
    # Pure ASCII filename inside outputs/api_uploads/ prevents OpenCV Windows Unicode bugs
    safe_name = f"{prefix}_{uuid.uuid4().hex[:10]}{suffix}"
    dest = config.UPLOADS_DIR / safe_name
    max_bytes = config.MAX_UPLOAD_MB * 1024 * 1024
    total = 0
    with dest.open("wb") as out_f:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out_f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds MAX_UPLOAD_MB ({config.MAX_UPLOAD_MB} MB).",
                )
            out_f.write(chunk)
    return dest


def _parse_modules(modules_str: Optional[str]) -> Optional[List[str]]:
    if not modules_str or modules_str.strip().lower() in {"all", "*"}:
        return None
    items = [m.strip() for m in modules_str.split(",") if m.strip()]
    invalid = [m for m in items if m not in ALL_MODULES]
    if invalid:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown module(s): {invalid}. Allowed: {ALL_MODULES}",
        )
    return items


# =============================================================================
# 1. BUILT-IN LIVE DASHBOARD & HEALTH / METADATA ENDPOINTS
# =============================================================================
@app.get("/", include_in_schema=False)
async def root_dashboard():
    dashboard_path = config.PROJECT_ROOT / "api" / "static" / "dashboard.html"
    if dashboard_path.exists():
        return FileResponse(str(dashboard_path))
    return {"message": "MetroSafe AI API is running. Visit /docs for Swagger UI."}


@app.get("/api/v1/health", tags=["System"])
async def get_health():
    health_data = runtime_service.health()
    health_data["websockets"] = ws_manager.active_counts()
    health_data["database"] = db.get_stats()
    health_data["active_streams"] = len(stream_manager.list_streams())
    return health_data


@app.get("/api/v1/modules", tags=["System"])
async def list_modules():
    health_data = runtime_service.health()
    enabled_map = health_data.get("modules_enabled", {})
    items = []
    for mod in MODULE_CATALOG:
        m = dict(mod)
        m["enabled"] = enabled_map.get(mod["id"], True)
        items.append(m)
    return {"total_modules": len(items), "modules": items}


# =============================================================================
# 2. AI INFERENCE ENDPOINTS (IMAGE & VIDEO)
# =============================================================================
@app.post("/api/v1/analyze/image", tags=["Inference"])
async def analyze_image_endpoint(
    file: UploadFile = File(..., description="Image frame (.jpg, .png, .webp)"),
    camera_id: str = Form(default=config.DEFAULT_CAMERA_ID),
    broadcast_ws: bool = Form(default=True),
):
    saved_path = await _save_upload_file(file, config.ALLOWED_IMAGE_EXTS, prefix="img")
    try:
        result = await asyncio.to_thread(runtime_service.analyze_image, saved_path, camera_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image inference failed: {exc}") from exc

    events = result.get("events", [])
    db.save_events(events, job_id=result.get("job_id"))
    db.upsert_job(result["job_id"], "completed", camera_id, "image", result=result)

    if broadcast_ws:
        for ev in events:
            await ws_manager.broadcast_event(ev)

    return result


async def _run_video_background_job(
    job_id: str,
    video_path: Path,
    camera_id: str,
    save_videos: bool,
    selected_modules: Optional[List[str]],
    broadcast_ws: bool,
) -> None:
    db.upsert_job(job_id, "processing", camera_id, "video")
    await ws_manager.broadcast_job_update(job_id, "processing", camera_id)
    try:
        result = await asyncio.to_thread(
            runtime_service.analyze_video,
            video_path,
            camera_id,
            save_videos,
            selected_modules,
        )
        result["job_id"] = job_id
        events = result.get("events", [])
        db.save_events(events, job_id=job_id)
        db.upsert_job(job_id, "completed", camera_id, "video", result=result)
        if broadcast_ws:
            for ev in events:
                await ws_manager.broadcast_event(ev)
        await ws_manager.broadcast_job_update(job_id, "completed", camera_id, total_events=len(events))
    except Exception as exc:
        db.upsert_job(job_id, "failed", camera_id, "video", error=str(exc))
        await ws_manager.broadcast_job_update(job_id, "failed", camera_id)


@app.post("/api/v1/analyze/video", tags=["Inference"])
async def analyze_video_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="Video clip (.mp4, .avi, .mov, .mkv) — 15-20s recommended"),
    camera_id: str = Form(default=config.DEFAULT_CAMERA_ID),
    save_videos: bool = Form(default=True, description="Set False for Fast API Mode (no MP4 re-encoding)"),
    modules: str = Form(
        default="all",
        description="Comma-separated modules or 'all' (fire_smoke,fall_fainting,abandoned_luggage,crowd_analytics,altercation,anomaly_harassment)",
    ),
    async_mode: bool = Form(default=False, description="Set True to run in background and poll /api/v1/jobs/{job_id}"),
    broadcast_ws: bool = Form(default=True),
):
    selected_modules = _parse_modules(modules)
    saved_path = await _save_upload_file(file, config.ALLOWED_VIDEO_EXTS, prefix="vid")

    if async_mode:
        job_id = f"job_vid_{uuid.uuid4().hex[:10]}"
        db.upsert_job(job_id, "queued", camera_id, "video")
        background_tasks.add_task(
            _run_video_background_job,
            job_id,
            saved_path,
            camera_id,
            save_videos,
            selected_modules,
            broadcast_ws,
        )
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "queued",
                "camera_id": camera_id,
                "filename": file.filename,
                "message": "Video queued for 6-module AI analysis. Subscribe to /ws/alerts or poll poll_url.",
                "poll_url": f"/api/v1/jobs/{job_id}",
            },
        )

    try:
        result = await asyncio.to_thread(
            runtime_service.analyze_video,
            saved_path,
            camera_id,
            save_videos,
            selected_modules,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video inference failed: {exc}") from exc

    events = result.get("events", [])
    db.save_events(events, job_id=result.get("job_id"))
    db.upsert_job(result["job_id"], "completed", camera_id, "video", result=result)

    if broadcast_ws:
        for ev in events:
            await ws_manager.broadcast_event(ev)

    return result


@app.get("/api/v1/jobs/{job_id}", tags=["Inference"])
async def get_job_status(job_id: str):
    job = db.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


# =============================================================================
# 3. EVENTS AUDIT LOG & HUMAN-IN-THE-LOOP (HITL) REVIEW ENDPOINTS
# =============================================================================
@app.get("/api/v1/events", tags=["Events & Audit Log"])
async def list_events(
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    acknowledged: Optional[bool] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    return db.list_events(
        camera_id=camera_id,
        event_type=event_type,
        severity=severity,
        acknowledged=acknowledged,
        limit=limit,
        offset=offset,
    )


@app.get("/api/v1/events/{event_id}", tags=["Events & Audit Log"])
async def get_event_detail(event_id: str):
    ev = db.get_event(event_id)
    if not ev:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    return ev


@app.patch("/api/v1/events/{event_id}/ack", tags=["Events & Audit Log"])
async def acknowledge_event(event_id: str, payload: EventAckRequest):
    updated = db.acknowledge_event(
        event_id=event_id,
        acknowledged=payload.acknowledged,
        review_status=payload.review_status,
        reviewer=payload.reviewer,
        review_notes=payload.review_notes,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    await ws_manager.broadcast_event(updated)
    return updated


@app.get("/api/v1/stats", tags=["Events & Audit Log"])
async def get_dashboard_stats():
    return db.get_stats()


# =============================================================================
# 4. LIVE RTSP / WEBCAM STREAMING ENDPOINTS
# =============================================================================
@app.post("/api/v1/streams/start", tags=["Live Streams"])
async def start_live_stream(req: StreamStartRequest):
    loop = asyncio.get_running_loop()
    try:
        return stream_manager.start_stream(
            camera_id=req.camera_id,
            source=req.source,
            chunk_seconds=req.chunk_seconds,
            save_videos=req.save_videos,
            modules=req.modules,
            loop=loop,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/v1/streams/stop", tags=["Live Streams"])
async def stop_live_stream(req: StreamStopRequest):
    try:
        return stream_manager.stop_stream(req.camera_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v1/streams", tags=["Live Streams"])
async def list_live_streams():
    return {"streams": stream_manager.list_streams()}


# =============================================================================
# 5. REAL-TIME WEBSOCKETS (DASHBOARD & MOBILE APP PUSH ALERTS)
# =============================================================================
@app.websocket("/ws/alerts")
async def ws_all_alerts(websocket: WebSocket):
    await ws_manager.connect(websocket, camera_id=None)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, camera_id=None)


@app.websocket("/ws/alerts/{camera_id}")
async def ws_camera_alerts(websocket: WebSocket, camera_id: str):
    await ws_manager.connect(websocket, camera_id=camera_id)
    try:
        while True:
            msg = await websocket.receive_text()
            if msg.strip().lower() == "ping":
                await websocket.send_json({"type": "pong", "camera_id": camera_id})
    except WebSocketDisconnect:
        await ws_manager.disconnect(websocket, camera_id=camera_id)
