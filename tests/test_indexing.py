"""Tests for SQLite + FTS5 cross-domain frame-by-frame indexing and querying."""

from datetime import datetime
from pathlib import Path

from src.indexing.frame_store import FrameIndexStore
from src.schemas import DetectedObject, DockState, TelemetryPacket, VLMFrameAnalysis, ZoneType


def test_index_and_query_by_object_zone_and_time(tmp_path: Path) -> None:
    store = FrameIndexStore(tmp_path / "test_index.db")
    try:
        t1 = TelemetryPacket(
            patrol_id="p1",
            frame_id=10,
            timestamp=datetime(2026, 12, 2, 12, 0, 0),
            lat=18.55,
            lon=73.78,
            alt_m=24.0,
            speed_mps=3.0,
            heading_deg=90.0,
            battery_pct=88.0,
            zone=ZoneType.GARAGE,
            dock_state=DockState.PATROLLING,
        )
        a1 = VLMFrameAnalysis(
            frame_id=10,
            provider="simulated",
            caption="Blue Ford F150 pickup truck parked outside the garage.",
            objects=[
                DetectedObject(
                    object_type="vehicle",
                    label="blue Ford F150",
                    color="blue",
                    make_model="Ford F150",
                    activity="parked",
                )
            ],
        )

        t2 = TelemetryPacket(
            patrol_id="p1",
            frame_id=28,
            timestamp=datetime(2026, 12, 3, 0, 1, 0),
            lat=18.55,
            lon=73.78,
            alt_m=20.0,
            speed_mps=0.0,
            heading_deg=180.0,
            battery_pct=42.0,
            zone=ZoneType.MAIN_GATE,
            dock_state=DockState.HOVERING,
        )
        a2 = VLMFrameAnalysis(
            frame_id=28,
            provider="simulated",
            caption="Person loitering near main gate at midnight.",
            objects=[
                DetectedObject(
                    object_type="person",
                    label="person in dark jacket",
                    activity="loitering",
                )
            ],
        )

        store.index_frame(t1, a1, gate_reason="visual_motion")
        store.index_frame(t2, a2, gate_reason="zone_transition")

        truck_hits = store.query_frames(query="truck", patrol_id="p1")
        assert len(truck_hits) == 1
        assert truck_hits[0]["frame_id"] == 10
        assert truck_hits[0]["zone"] == "GARAGE"

        gate_hits = store.query_frames(zone="MAIN_GATE", object_type="person", patrol_id="p1")
        assert len(gate_hits) == 1
        assert gate_hits[0]["frame_id"] == 28

        night_hits = store.query_frames(start_time="2026-12-03T00:00:00", patrol_id="p1")
        assert len(night_hits) == 1
        assert night_hits[0]["frame_id"] == 28
    finally:
        store.close()
