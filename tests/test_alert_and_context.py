"""Tests for temporal context management (episodes & recurrence) and deterministic alert rules."""

from datetime import datetime, timedelta

from src.config import Settings
from src.pipeline.alert_engine import AlertEngine
from src.pipeline.context_manager import ContextManager
from src.schemas import (
    AlertSeverity,
    DetectedObject,
    DockState,
    DroneActionType,
    TelemetryPacket,
    VLMFrameAnalysis,
    ZoneType,
)


def _telem(frame_id: int, ts: datetime, zone: ZoneType, battery: float = 80.0) -> TelemetryPacket:
    return TelemetryPacket(
        patrol_id="ctx_test",
        frame_id=frame_id,
        timestamp=ts,
        lat=18.55,
        lon=73.78,
        alt_m=22.0,
        speed_mps=2.0,
        heading_deg=0.0,
        battery_pct=battery,
        zone=zone,
        dock_state=DockState.PATROLLING,
    )


def test_truck_logged_and_repeat_entry_detected() -> None:
    settings = Settings()
    ctx = ContextManager(episode_gap_seconds=180.0)
    engine = AlertEngine(settings)

    truck = DetectedObject(
        object_type="vehicle",
        label="blue Ford F150",
        color="blue",
        make_model="Ford F150",
        activity="entering",
        canonical_signature="vehicle:blue_ford_f150",
    )

    # Visit 1 at 12:00 (2 consecutive frames -> counts as ONE visit!)
    t0 = datetime(2026, 12, 2, 12, 0, 0)
    for i in range(2):
        telem = _telem(10 + i, t0 + timedelta(seconds=i * 5), ZoneType.GARAGE)
        ana = VLMFrameAnalysis(frame_id=10 + i, provider="simulated", caption="Blue Ford F150 at garage.", objects=[truck])
        res = ctx.update(telem, ana)
        alerts = engine.evaluate(telem, ana, res)
        assert alerts == []
        if i == 0:
            assert res.log_entries[0].message == "Blue Ford F150 spotted at garage, 12:00."

    # Visit 2 at 16:15 (4h later -> counts as visit #2 and triggers REPEAT_VEHICLE_ENTRY!)
    t1 = datetime(2026, 12, 2, 16, 15, 0)
    telem2 = _telem(22, t1, ZoneType.MAIN_GATE)
    ana2 = VLMFrameAnalysis(frame_id=22, provider="simulated", caption="Blue Ford F150 entering gate.", objects=[truck])
    res2 = ctx.update(telem2, ana2)
    alerts2 = engine.evaluate(telem2, ana2, res2)

    assert res2.visit_counts_today["vehicle:blue_ford_f150"] == 2
    assert len(alerts2) == 1
    assert alerts2[0].rule_id == "REPEAT_VEHICLE_ENTRY"
    assert alerts2[0].severity == AlertSeverity.MEDIUM


def test_midnight_loitering_and_low_battery_alerts() -> None:
    settings = Settings(loitering_threshold_sec=20.0)
    ctx = ContextManager()
    engine = AlertEngine(settings)

    loiterer = DetectedObject(
        object_type="person",
        label="person in dark jacket",
        activity="loitering",
        canonical_signature="person:gate_loiterer",
    )
    t_night = datetime(2026, 12, 3, 0, 1, 0)
    triggered = []
    for i in range(4):
        telem = _telem(
            30 + i,
            t_night + timedelta(seconds=i * 10),
            ZoneType.MAIN_GATE,
            battery=18.0 if i == 3 else 50.0,
        )
        ana = VLMFrameAnalysis(frame_id=30 + i, provider="simulated", caption="Person loitering at gate.", objects=[loiterer])
        res = ctx.update(telem, ana)
        triggered.extend(engine.evaluate(telem, ana, res))

    rule_ids = {a.rule_id for a in triggered}
    assert "NIGHT_LOITERING" in rule_ids
    assert "DRONE_LOW_BATTERY" in rule_ids

    loiter_alert = next(a for a in triggered if a.rule_id == "NIGHT_LOITERING")
    assert loiter_alert.severity == AlertSeverity.CRITICAL
    assert loiter_alert.recommended_action == DroneActionType.ACTIVATE_SPOTLIGHT
    assert "00:01" in loiter_alert.title

    bat_alert = next(a for a in triggered if a.rule_id == "DRONE_LOW_BATTERY")
    assert bat_alert.recommended_action == DroneActionType.RETURN_TO_DOCK
