"""Core Pydantic data models for telemetry, VLM detections, indexing, and alerts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ZoneType(str, Enum):
    """Named geofenced zones on the monitored property."""

    DOCK = "DOCK"
    MAIN_GATE = "MAIN_GATE"
    GARAGE = "GARAGE"
    PERIMETER_NORTH = "PERIMETER_NORTH"
    LOADING_BAY = "LOADING_BAY"
    COURTYARD = "COURTYARD"


class DockState(str, Enum):
    """Operational state of the docked autonomous drone."""

    DOCKED = "DOCKED"
    TAKING_OFF = "TAKING_OFF"
    PATROLLING = "PATROLLING"
    HOVERING = "HOVERING"
    RETURNING_TO_DOCK = "RETURNING_TO_DOCK"


class AlertSeverity(str, Enum):
    """Security and operational alert severity levels."""

    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class DroneActionType(str, Enum):
    """Recommended autonomous or operator-approved drone actions."""

    CONTINUE_PATROL = "CONTINUE_PATROL"
    HOVER_AND_ZOOM = "HOVER_AND_ZOOM"
    DESCEND_TO_INSPECT = "DESCEND_TO_INSPECT"
    ORBIT_PERIMETER = "ORBIT_PERIMETER"
    ACTIVATE_SPOTLIGHT = "ACTIVATE_SPOTLIGHT"
    DISPATCH_SECURITY = "DISPATCH_SECURITY"
    RETURN_TO_DOCK = "RETURN_TO_DOCK"


class TelemetryPacket(BaseModel):
    """Live telemetry snapshot synchronized with a video frame."""

    patrol_id: str
    frame_id: int
    timestamp: datetime
    lat: float
    lon: float
    alt_m: float = Field(ge=0.0)
    speed_mps: float = Field(ge=0.0)
    heading_deg: float = Field(ge=0.0, le=360.0)
    gimbal_pitch_deg: float = Field(ge=-90.0, le=30.0, default=-45.0)
    battery_pct: float = Field(ge=0.0, le=100.0)
    zone: ZoneType
    dock_state: DockState = DockState.PATROLLING


class DetectedObject(BaseModel):
    """Structured object/activity entity extracted by the VLM."""

    object_type: str = Field(description="Category: vehicle, person, package, animal, drone, etc.")
    label: str = Field(description="Descriptive label e.g. 'blue Ford F150', 'person in dark hoodie'")
    color: str | None = None
    make_model: str | None = None
    activity: str = Field(default="present", description="e.g. entering, parked, loitering, walking, climbing")
    confidence: float = Field(ge=0.0, le=1.0, default=0.9)
    canonical_signature: str = Field(
        default="",
        description="Normalized identifier for cross-frame recurrence matching (e.g. 'vehicle:blue_ford_f150')",
    )

    def model_post_init(self, __context: Any) -> None:
        if not self.canonical_signature:
            norm_label = "_".join(self.label.lower().strip().split())
            self.canonical_signature = f"{self.object_type.lower()}:{norm_label}"


class VLMFrameAnalysis(BaseModel):
    """Structured output returned by any VLM provider for a single keyframe."""

    frame_id: int
    provider: str
    caption: str
    objects: list[DetectedObject] = Field(default_factory=list)
    scene_risk_hint: str = Field(default="normal")
    latency_ms: float = 0.0
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class FrameInput(BaseModel):
    """Combined frame + telemetry input unit (image path and/or simulated scene descriptor)."""

    telemetry: TelemetryPacket
    image_path: str | None = None
    simulated_scene_hint: str | None = None
    simulated_objects: list[DetectedObject] = Field(default_factory=list)


class MotionGateDecision(BaseModel):
    """Result of the adaptive motion/keyframe filter."""

    frame_id: int
    should_analyze: bool
    reason: str
    diff_score: float = 0.0


class SecurityAlert(BaseModel):
    """Real-time alert triggered by deterministic rules + contextual memory."""

    alert_id: str
    patrol_id: str
    frame_id: int
    timestamp: datetime
    zone: ZoneType
    rule_id: str
    severity: AlertSeverity
    title: str
    description: str
    recommended_action: DroneActionType
    evidence_frame_ids: list[int] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IndexedFrameRecord(BaseModel):
    """Persisted record in the frame-by-frame SQLite + FTS5 index."""

    patrol_id: str
    frame_id: int
    timestamp: datetime
    zone: ZoneType
    alt_m: float
    battery_pct: float
    caption: str
    objects_json: str
    object_types: str
    signatures: str
    gate_reason: str
    vlm_provider: str
    image_path: str | None = None


class PatrolLogEntry(BaseModel):
    """Human-readable log entry matching expected property-owner format."""

    frame_id: int
    timestamp: datetime
    zone: ZoneType
    message: str


class PatrolExecutionSummary(BaseModel):
    """Complete output of analyzing a patrol run."""

    patrol_id: str
    scenario_name: str
    total_frames: int
    analyzed_frames: int
    skipped_frames: int
    gate_reduction_pct: float
    total_processing_ms: float
    vlm_provider: str
    llm_provider: str
    logs: list[PatrolLogEntry] = Field(default_factory=list)
    alerts: list[SecurityAlert] = Field(default_factory=list)
    one_sentence_summary: str = ""
    detailed_brief: str = ""
    recommendations: list[str] = Field(default_factory=list)
