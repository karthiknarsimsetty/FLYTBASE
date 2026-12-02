"""Generates synthetic aerial drone patrol videos (MP4), frames (PNG), and synchronized telemetry."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from src.schemas import DetectedObject, DockState, FrameInput, TelemetryPacket, ZoneType


ScenarioName = Literal["daily_patrol", "midnight_emergency", "quiet_baseline"]

# Base GPS anchor for a synthetic commercial/residential property (Pune / FlytBase campus style)
BASE_LAT = 18.5590
BASE_LON = 73.7868

ZONE_COORDS: dict[ZoneType, tuple[float, float, int, int]] = {
    ZoneType.DOCK: (0.0, 0.0, 320, 260),
    ZoneType.MAIN_GATE: (0.00045, -0.00030, 140, 380),
    ZoneType.GARAGE: (0.00020, 0.00035, 500, 310),
    ZoneType.LOADING_BAY: (-0.00030, 0.00040, 520, 120),
    ZoneType.PERIMETER_NORTH: (0.00055, 0.00005, 320, 65),
    ZoneType.COURTYARD: (0.00010, 0.00000, 320, 200),
}


@dataclass
class ScriptedEvent:
    """One scripted event inside a simulated patrol timeline."""

    start_frame: int
    end_frame: int
    timestamp: datetime
    sec_per_frame: float
    zone: ZoneType
    alt_m: float
    battery_pct: float
    dock_state: DockState
    scene_hint: str
    objects: list[DetectedObject]
    entity_kind: Literal["none", "truck_blue", "van_white", "sedan_dark", "person_loiter", "person_fence"]
    is_night: bool = False


@dataclass
class PatrolScenarioSpec:
    """Metadata and frame inputs produced by generating a scenario."""

    patrol_id: str
    scenario_name: str
    output_dir: Path
    video_path: Path | None
    telemetry_path: Path
    frames: list[FrameInput]


def _build_daily_patrol_events(base_date: datetime) -> list[ScriptedEvent]:
    """24-hour compressed patrol covering quiet periods, repeat F150, delivery van, midnight loiterer, and low battery."""
    d0 = base_date.replace(hour=8, minute=0, second=0, microsecond=0)
    d12 = base_date.replace(hour=12, minute=0, second=0, microsecond=0)
    d14 = base_date.replace(hour=14, minute=5, second=0, microsecond=0)
    d16 = base_date.replace(hour=16, minute=15, second=0, microsecond=0)
    n00 = (base_date + timedelta(days=1)).replace(hour=0, minute=1, second=0, microsecond=0)
    n02 = (base_date + timedelta(days=1)).replace(hour=2, minute=30, second=0, microsecond=0)

    blue_f150 = DetectedObject(
        object_type="vehicle",
        label="blue Ford F150",
        color="blue",
        make_model="Ford F150",
        activity="entering",
        confidence=0.95,
        canonical_signature="vehicle:blue_ford_f150",
    )
    blue_f150_parked = DetectedObject(
        object_type="vehicle",
        label="blue Ford F150",
        color="blue",
        make_model="Ford F150",
        activity="parked",
        confidence=0.96,
        canonical_signature="vehicle:blue_ford_f150",
    )
    delivery_van = DetectedObject(
        object_type="vehicle",
        label="white delivery van",
        color="white",
        make_model="Sprinter Van",
        activity="unloading",
        confidence=0.92,
        canonical_signature="vehicle:white_delivery_van",
    )
    loiterer = DetectedObject(
        object_type="person",
        label="person in dark jacket",
        color="dark",
        activity="loitering",
        confidence=0.91,
        canonical_signature="person:unknown_gate_loiterer",
    )
    fence_intruder = DetectedObject(
        object_type="person",
        label="person near fence",
        color="dark",
        activity="prowling",
        confidence=0.89,
        canonical_signature="person:unknown_fence_intruder",
    )

    return [
        # 1. Morning quiet courtyard baseline (frames 0..9)
        ScriptedEvent(
            start_frame=0,
            end_frame=9,
            timestamp=d0,
            sec_per_frame=5.0,
            zone=ZoneType.COURTYARD,
            alt_m=30.0,
            battery_pct=98.0,
            dock_state=DockState.PATROLLING,
            scene_hint="Empty paved courtyard and driveway in clear morning daylight, no vehicles or people.",
            objects=[],
            entity_kind="none",
            is_night=False,
        ),
        # 2. 12:00 Blue Ford F150 spotted at Garage (frames 10..15)
        ScriptedEvent(
            start_frame=10,
            end_frame=15,
            timestamp=d12,
            sec_per_frame=4.0,
            zone=ZoneType.GARAGE,
            alt_m=24.0,
            battery_pct=86.0,
            dock_state=DockState.PATROLLING,
            scene_hint="Blue Ford F150 pickup truck spotted arriving and parking outside the property garage.",
            objects=[blue_f150_parked],
            entity_kind="truck_blue",
            is_night=False,
        ),
        # 3. 14:05 White delivery van at Loading Bay (frames 16..21)
        ScriptedEvent(
            start_frame=16,
            end_frame=21,
            timestamp=d14,
            sec_per_frame=5.0,
            zone=ZoneType.LOADING_BAY,
            alt_m=26.0,
            battery_pct=74.0,
            dock_state=DockState.PATROLLING,
            scene_hint="White commercial delivery van stopped at the loading bay during afternoon service hours.",
            objects=[delivery_van],
            entity_kind="van_white",
            is_night=False,
        ),
        # 4. 16:15 Blue Ford F150 re-enters at Main Gate (frames 22..27) -> 2nd visit today!
        ScriptedEvent(
            start_frame=22,
            end_frame=27,
            timestamp=d16,
            sec_per_frame=4.0,
            zone=ZoneType.MAIN_GATE,
            alt_m=22.0,
            battery_pct=61.0,
            dock_state=DockState.PATROLLING,
            scene_hint="Blue Ford F150 pickup truck entering through the main gate again in late afternoon.",
            objects=[blue_f150],
            entity_kind="truck_blue",
            is_night=False,
        ),
        # 5. 00:01 Person loitering at Main Gate across 6 frames x 8s = 40s+ dwell (frames 28..35)
        ScriptedEvent(
            start_frame=28,
            end_frame=35,
            timestamp=n00,
            sec_per_frame=8.0,
            zone=ZoneType.MAIN_GATE,
            alt_m=20.0,
            battery_pct=42.0,
            dock_state=DockState.HOVERING,
            scene_hint="Person in dark jacket pacing and loitering near the main gate under floodlights at midnight.",
            objects=[loiterer],
            entity_kind="person_loiter",
            is_night=True,
        ),
        # 6. 02:30 Perimeter fence prowler + low battery RTH safety trigger (frames 36..41)
        ScriptedEvent(
            start_frame=36,
            end_frame=41,
            timestamp=n02,
            sec_per_frame=6.0,
            zone=ZoneType.PERIMETER_NORTH,
            alt_m=28.0,
            battery_pct=17.5,
            dock_state=DockState.RETURNING_TO_DOCK,
            scene_hint="Person spotted crouching near north perimeter fence at night while drone battery drops below threshold.",
            objects=[fence_intruder],
            entity_kind="person_fence",
            is_night=True,
        ),
    ]


def _build_midnight_emergency_events(base_date: datetime) -> list[ScriptedEvent]:
    """Focused nighttime emergency scenario."""
    n00 = base_date.replace(hour=0, minute=1, second=0, microsecond=0)
    loiterer = DetectedObject(
        object_type="person",
        label="person in dark hoodie",
        color="black",
        activity="loitering",
        confidence=0.93,
        canonical_signature="person:midnight_gate_intruder",
    )
    sedan = DetectedObject(
        object_type="vehicle",
        label="dark sedan",
        color="black",
        make_model="Sedan",
        activity="idling",
        confidence=0.88,
        canonical_signature="vehicle:dark_sedan",
    )
    return [
        ScriptedEvent(
            start_frame=0,
            end_frame=3,
            timestamp=n00 - timedelta(minutes=2),
            sec_per_frame=5.0,
            zone=ZoneType.COURTYARD,
            alt_m=25.0,
            battery_pct=88.0,
            dock_state=DockState.PATROLLING,
            scene_hint="Quiet property courtyard at midnight, perimeter lights active.",
            objects=[],
            entity_kind="none",
            is_night=True,
        ),
        ScriptedEvent(
            start_frame=4,
            end_frame=11,
            timestamp=n00,
            sec_per_frame=8.0,
            zone=ZoneType.MAIN_GATE,
            alt_m=18.0,
            battery_pct=80.0,
            dock_state=DockState.HOVERING,
            scene_hint="Dark sedan idling outside main gate while person in dark hoodie loiters near gate keypad.",
            objects=[loiterer, sedan],
            entity_kind="person_loiter",
            is_night=True,
        ),
    ]


def _build_quiet_baseline_events(base_date: datetime) -> list[ScriptedEvent]:
    """Quiet daytime patrol with zero anomalies (tests false-positive suppression)."""
    d10 = base_date.replace(hour=10, minute=0, second=0, microsecond=0)
    return [
        ScriptedEvent(
            start_frame=0,
            end_frame=19,
            timestamp=d10,
            sec_per_frame=5.0,
            zone=ZoneType.COURTYARD,
            alt_m=32.0,
            battery_pct=92.0,
            dock_state=DockState.PATROLLING,
            scene_hint="Empty sunlit property courtyard and perimeter fence, routine patrol with no activity.",
            objects=[],
            entity_kind="none",
            is_night=False,
        )
    ]


def _render_synthetic_frame(
    event: ScriptedEvent,
    frame_idx: int,
    telemetry: TelemetryPacket,
    draw_hud: bool = True,
) -> np.ndarray:
    """Render a realistic 640x480 aerial surveillance frame with OpenCV."""
    h, w = 480, 640
    # Background surface: grass + asphalt
    if event.is_night:
        img = np.full((h, w, 3), (26, 22, 18), dtype=np.uint8)  # dark night ground (BGR)
        road_col = (44, 44, 48)
        roof_col = (55, 58, 64)
        fence_col = (80, 120, 110)
    else:
        img = np.full((h, w, 3), (62, 112, 68), dtype=np.uint8)  # daylight grass (BGR)
        road_col = (95, 95, 100)
        roof_col = (155, 160, 170)
        fence_col = (180, 200, 190)

    # Perimeter fence border
    cv2.rectangle(img, (24, 24), (w - 24, h - 24), fence_col, 2)

    # Driveway & courtyard asphalt
    cv2.rectangle(img, (60, 330), (560, 420), road_col, -1)  # Main gate road
    cv2.rectangle(img, (440, 90), (560, 350), road_col, -1)  # Garage/Loading lane
    cv2.rectangle(img, (220, 160), (420, 300), (80, 82, 86) if not event.is_night else (38, 40, 44), -1)

    # Buildings: Garage & Warehouse/Dock
    cv2.rectangle(img, (455, 255), (555, 325), roof_col, -1)
    cv2.putText(img, "GARAGE", (465, 295), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
    cv2.rectangle(img, (455, 85), (555, 155), roof_col, -1)
    cv2.putText(img, "LOADING", (465, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)

    # Drone Dock pad
    cv2.circle(img, (320, 240), 22, (0, 165, 255) if not event.is_night else (0, 110, 170), 2)
    cv2.putText(img, "H", (313, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Main Gate markers
    cv2.rectangle(img, (90, 330), (105, 420), (0, 200, 255), 2)
    cv2.putText(img, "MAIN GATE", (65, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    cv2.putText(img, "NORTH PERIMETER", (245, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 220, 200), 1)

    # Night spotlight cone near Main Gate
    if event.is_night:
        overlay = img.copy()
        pts = np.array([[100, 330], [210, 340], [210, 415], [100, 415]], np.int32)
        cv2.fillPoly(overlay, [pts], (90, 95, 70))
        img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    rel = frame_idx - event.start_frame

    # Render moving entity
    if event.entity_kind == "truck_blue":
        if event.zone == ZoneType.GARAGE:
            tx, ty = 465 - min(rel * 4, 16), 348
        else:
            tx, ty = 115 + rel * 18, 360
        # Blue Ford F150 pickup silhouette (BGR: bright/medium blue)
        cv2.rectangle(img, (tx, ty), (tx + 68, ty + 32), (210, 110, 25), -1)
        cv2.rectangle(img, (tx + 38, ty + 3), (tx + 64, ty + 29), (245, 160, 70), -1)  # cab
        cv2.rectangle(img, (tx + 4, ty + 4), (tx + 34, ty + 28), (120, 60, 15), -1)   # truck bed
        cv2.putText(img, "F150", (tx + 8, ty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 230, 160), 1)

    elif event.entity_kind == "van_white":
        vx, vy = 472, 168 + (rel % 3) * 2
        cv2.rectangle(img, (vx, vy), (vx + 44, vy + 76), (235, 235, 240), -1)
        cv2.rectangle(img, (vx + 4, vy + 8), (vx + 40, vy + 24), (170, 185, 200), -1)
        cv2.putText(img, "VAN", (vx + 6, vy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    elif event.entity_kind == "person_loiter":
        # Person pacing slowly back & forth near Main Gate
        px = int(145 + 14 * math.sin(rel * 0.9))
        py = int(375 + 6 * math.cos(rel * 0.7))
        cv2.circle(img, (px, py), 9, (40, 40, 230), 2)  # tracking ring
        cv2.circle(img, (px, py), 5, (210, 210, 230), -1)
        cv2.putText(img, "PERSON", (px - 22, py - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (120, 140, 255), 1)

    elif event.entity_kind == "person_fence":
        px = 290 + rel * 8
        py = 52 + (rel % 2) * 3
        cv2.circle(img, (px, py), 9, (0, 100, 255), 2)
        cv2.circle(img, (px, py), 5, (220, 220, 220), -1)
        cv2.putText(img, "INTRUDER", (px - 24, py + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 130, 255), 1)

    # Subtle sensor noise so consecutive static frames have tiny non-zero diff
    rng = np.random.default_rng(seed=frame_idx + 101)
    noise = rng.integers(-2, 3, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    if draw_hud:
        cv2.rectangle(img, (0, 0), (w, 28), (15, 18, 24), -1)
        hud_top = (
            f"FLYTGUARD | F:{frame_idx:04d} | {telemetry.timestamp.strftime('%H:%M:%S')} | "
            f"{telemetry.zone.value} | ALT:{telemetry.alt_m:.1f}m | BAT:{telemetry.battery_pct:.1f}%"
        )
        cv2.putText(img, hud_top, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 245, 190), 1)

    return img


def generate_patrol_dataset(
    scenario: ScenarioName = "daily_patrol",
    output_dir: Path | str = Path("data/generated"),
    render_video: bool = True,
    render_frames: bool = True,
    patrol_id: str | None = None,
) -> PatrolScenarioSpec:
    """Generate synchronized synthetic frames, optional MP4 video, and JSONL telemetry."""
    base_date = datetime(2026, 12, 2, 0, 0, 0)
    if scenario == "daily_patrol":
        events = _build_daily_patrol_events(base_date)
    elif scenario == "midnight_emergency":
        events = _build_midnight_emergency_events(base_date)
    else:
        events = _build_quiet_baseline_events(base_date)

    pid = patrol_id or f"patrol_{scenario}_{base_date.strftime('%Y%m%d')}"
    out_root = Path(output_dir) / pid
    frames_dir = out_root / "frames"
    out_root.mkdir(parents=True, exist_ok=True)
    if render_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    video_path = out_root / f"{pid}.mp4" if render_video else None
    telemetry_path = out_root / "telemetry.jsonl"

    writer = None
    if render_video and video_path is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 4.0, (640, 480))

    frame_inputs: list[FrameInput] = []
    with telemetry_path.open("w", encoding="utf-8") as tf:
        for ev in events:
            lat_off, lon_off, _, _ = ZONE_COORDS[ev.zone]
            for f_idx in range(ev.start_frame, ev.end_frame + 1):
                rel = f_idx - ev.start_frame
                ts = ev.timestamp + timedelta(seconds=rel * ev.sec_per_frame)
                bat = max(5.0, ev.battery_pct - rel * 0.25)
                telem = TelemetryPacket(
                    patrol_id=pid,
                    frame_id=f_idx,
                    timestamp=ts,
                    lat=round(BASE_LAT + lat_off + rel * 0.000002, 6),
                    lon=round(BASE_LON + lon_off + rel * 0.000002, 6),
                    alt_m=ev.alt_m,
                    speed_mps=0.0 if ev.dock_state == DockState.HOVERING else 4.5,
                    heading_deg=float((f_idx * 12) % 360),
                    gimbal_pitch_deg=-45.0,
                    battery_pct=round(bat, 2),
                    zone=ev.zone,
                    dock_state=ev.dock_state,
                )
                tf.write(telem.model_dump_json() + "\n")

                img_path_str: str | None = None
                if render_frames or writer is not None:
                    img = _render_synthetic_frame(ev, f_idx, telem)
                    if writer is not None:
                        writer.write(img)
                    if render_frames:
                        img_file = frames_dir / f"frame_{f_idx:04d}.png"
                        cv2.imwrite(str(img_file), img)
                        img_path_str = str(img_file)

                frame_inputs.append(
                    FrameInput(
                        telemetry=telem,
                        image_path=img_path_str,
                        simulated_scene_hint=ev.scene_hint,
                        simulated_objects=ev.objects,
                    )
                )

    if writer is not None:
        writer.release()

    return PatrolScenarioSpec(
        patrol_id=pid,
        scenario_name=scenario,
        output_dir=out_root,
        video_path=video_path,
        telemetry_path=telemetry_path,
        frames=frame_inputs,
    )


def load_external_video_as_frames(
    video_path: Path | str,
    output_dir: Path | str = Path("data/generated"),
    sample_every_n_frames: int = 15,
    max_frames: int = 60,
    start_time: datetime | None = None,
    zone_cycle: list[ZoneType] | None = None,
) -> PatrolScenarioSpec:
    """Extract frames from any user-uploaded MP4/AVI video and pair with simulated drone telemetry."""
    vpath = Path(video_path)
    if not vpath.exists():
        raise FileNotFoundError(f"Video file not found: {vpath}")

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {vpath}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pid = f"upload_{vpath.stem}"
    out_root = Path(output_dir) / pid
    frames_dir = out_root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = out_root / "telemetry.jsonl"

    t0 = start_time or datetime(2026, 12, 2, 12, 0, 0)
    zones = zone_cycle or [ZoneType.MAIN_GATE]

    frame_inputs: list[FrameInput] = []
    raw_idx = 0
    saved_idx = 0

    with telemetry_path.open("w", encoding="utf-8") as tf:
        while saved_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_idx % max(1, sample_every_n_frames) == 0:
                zone = zones[(saved_idx // 25) % len(zones)]
                lat_off, lon_off, _, _ = ZONE_COORDS[zone]
                ts = t0 + timedelta(seconds=raw_idx / fps)
                telem = TelemetryPacket(
                    patrol_id=pid,
                    frame_id=saved_idx,
                    timestamp=ts,
                    lat=round(BASE_LAT + lat_off, 6),
                    lon=round(BASE_LON + lon_off, 6),
                    alt_m=24.0,
                    speed_mps=3.5,
                    heading_deg=float((saved_idx * 15) % 360),
                    gimbal_pitch_deg=-45.0,
                    battery_pct=round(max(25.0, 95.0 - saved_idx * 0.5), 2),
                    zone=zone,
                    dock_state=DockState.PATROLLING,
                )
                tf.write(telem.model_dump_json() + "\n")
                img_file = frames_dir / f"frame_{saved_idx:04d}.png"
                cv2.imwrite(str(img_file), frame)
                frame_inputs.append(
                    FrameInput(
                        telemetry=telem,
                        image_path=str(img_file),
                        simulated_scene_hint=None,
                        simulated_objects=[],
                    )
                )
                saved_idx += 1
            raw_idx += 1

    cap.release()
    return PatrolScenarioSpec(
        patrol_id=pid,
        scenario_name=f"external:{vpath.name}",
        output_dir=out_root,
        video_path=vpath,
        telemetry_path=telemetry_path,
        frames=frame_inputs,
    )
