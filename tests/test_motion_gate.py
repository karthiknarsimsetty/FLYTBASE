"""Tests for adaptive motion and telemetry keyframe gating."""

from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from src.pipeline.motion_gate import MotionKeyframeGate
from src.schemas import DockState, FrameInput, TelemetryPacket, ZoneType


def _make_frame(
    frame_id: int,
    zone: ZoneType = ZoneType.COURTYARD,
    battery: float = 90.0,
    image_path: str | None = None,
    hint: str = "Empty courtyard",
) -> FrameInput:
    return FrameInput(
        telemetry=TelemetryPacket(
            patrol_id="gate_test",
            frame_id=frame_id,
            timestamp=datetime(2026, 12, 2, 12, 0, 0) + timedelta(seconds=frame_id * 5),
            lat=18.559,
            lon=73.786,
            alt_m=25.0,
            speed_mps=3.0,
            heading_deg=90.0,
            battery_pct=battery,
            zone=zone,
            dock_state=DockState.PATROLLING,
        ),
        image_path=image_path,
        simulated_scene_hint=hint,
    )


def test_motion_gate_skips_static_frames_and_triggers_heartbeat(tmp_path: Path) -> None:
    gate = MotionKeyframeGate(diff_threshold=0.02, heartbeat_interval=5)
    static_img = np.full((240, 320, 3), 100, dtype=np.uint8)
    static_path = tmp_path / "static.png"
    cv2.imwrite(str(static_path), static_img)

    decisions = [gate.evaluate(_make_frame(i, image_path=str(static_path))) for i in range(7)]
    assert decisions[0].should_analyze is True
    assert decisions[0].reason == "initial_frame"
    assert decisions[1].should_analyze is False
    assert decisions[5].should_analyze is True
    assert decisions[5].reason == "periodic_heartbeat"


def test_motion_gate_triggers_on_visual_motion_zone_change_and_low_battery(tmp_path: Path) -> None:
    gate = MotionKeyframeGate(diff_threshold=0.02, heartbeat_interval=20)
    img1 = np.full((240, 320, 3), 80, dtype=np.uint8)
    img2 = img1.copy()
    cv2.rectangle(img2, (80, 80), (200, 180), (240, 240, 240), -1)

    p1 = tmp_path / "f0.png"
    p2 = tmp_path / "f1.png"
    cv2.imwrite(str(p1), img1)
    cv2.imwrite(str(p2), img2)

    d0 = gate.evaluate(_make_frame(0, zone=ZoneType.COURTYARD, image_path=str(p1)))
    d1 = gate.evaluate(_make_frame(1, zone=ZoneType.COURTYARD, image_path=str(p2)))
    d2 = gate.evaluate(_make_frame(2, zone=ZoneType.MAIN_GATE, image_path=str(p2)))
    d3 = gate.evaluate(_make_frame(3, zone=ZoneType.MAIN_GATE, battery=15.0, image_path=str(p2)))

    assert d0.should_analyze is True
    assert d1.should_analyze is True and d1.reason.startswith("visual_motion:")
    assert d2.should_analyze is True and d2.reason.startswith("zone_transition:")
    assert d3.should_analyze is True and d3.reason == "low_battery_telemetry"
