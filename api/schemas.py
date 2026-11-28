# -*- coding: utf-8 -*-
"""
MetroSafe AI — Pydantic v2 Request & Response Schemas.
Strictly enforces the canonical 11-Field Unified Event Schema plus API media URLs.
"""
from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class UnifiedEvent(BaseModel):
    """Canonical 11-Field Unified Event Schema + optional API delivery fields."""
    event_id: str
    event_type: str
    camera_id: str
    timestamp: str
    timestamp_sec: Optional[float] = None
    severity: str = "medium"
    confidence: Optional[float] = None
    message: str
    evidence_image: Optional[str] = None
    evidence_clip: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # Extra HTTP URLs for Web Dashboard & Mobile App consumption
    evidence_image_url: Optional[str] = None
    evidence_clip_url: Optional[str] = None
    acknowledged: bool = False
    review_status: str = "pending"
    reviewer: Optional[str] = None
    review_notes: Optional[str] = None


class AnalysisResponse(BaseModel):
    job_id: str
    camera_id: str
    input_path: str
    input_type: Literal["image", "video"]
    processed_at: str
    processing_time_sec: float
    total_events: int
    events: List[UnifiedEvent]
    module_summaries: Dict[str, Any] = Field(default_factory=dict)


class BackgroundJobCreated(BaseModel):
    job_id: str
    status: Literal["queued", "processing", "completed", "failed"] = "queued"
    camera_id: str
    filename: str
    message: str
    poll_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    camera_id: str
    input_type: str
    created_at: str
    updated_at: str
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None


class EventAckRequest(BaseModel):
    """Human-in-the-Loop (HITL) review payload for Security Operators."""
    acknowledged: bool = True
    review_status: Literal["confirmed", "false_positive", "investigating", "resolved"] = "confirmed"
    reviewer: Optional[str] = Field(default="control_room_operator", max_length=100)
    review_notes: Optional[str] = Field(default=None, max_length=500)


class StreamStartRequest(BaseModel):
    """Start live RTSP / Webcam ingestion stream."""
    camera_id: str = Field(default="CAM_LIVE_01", examples=["CAM_STATION_01"])
    source: str = Field(
        default="0",
        description="Webcam index ('0') or RTSP URL ('rtsp://user:pass@ip:554/stream')",
    )
    chunk_seconds: int = Field(default=15, ge=5, le=60, description="Rolling analysis clip duration in seconds")
    save_videos: bool = Field(default=True, description="Save annotated MP4 clips when events are detected")
    modules: Optional[List[str]] = Field(
        default=None,
        description="Optional subset of modules: fire_smoke, fall_fainting, abandoned_luggage, crowd_analytics, altercation, anomaly_harassment",
    )


class StreamStopRequest(BaseModel):
    camera_id: str
