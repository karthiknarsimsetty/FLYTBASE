"""Real-time security and drone-safety rule engine with alert deduplication."""

from __future__ import annotations

from src.config import Settings
from src.pipeline.context_manager import ContextUpdateResult
from src.schemas import (
    AlertSeverity,
    DockState,
    DroneActionType,
    SecurityAlert,
    TelemetryPacket,
    VLMFrameAnalysis,
    ZoneType,
)


def is_curfew_hour(hour: int, start_hour: int = 22, end_hour: int = 5) -> bool:
    """Return True if hour falls within overnight curfew window (handles midnight wrap)."""
    if start_hour > end_hour:
        return hour >= start_hour or hour < end_hour
    return start_hour <= hour < end_hour


class AlertEngine:
    """Evaluates telemetry + VLM detections + temporal context against security/safety rules."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # Deduplication key -> emitted SecurityAlert
        self._emitted_keys: set[str] = set()

    def reset(self) -> None:
        self._emitted_keys.clear()

    def evaluate(
        self,
        telemetry: TelemetryPacket,
        analysis: VLMFrameAnalysis,
        context: ContextUpdateResult,
    ) -> list[SecurityAlert]:
        """Evaluate all rules for the current frame and return newly triggered alerts."""
        alerts: list[SecurityAlert] = []
        curfew = is_curfew_hour(
            telemetry.timestamp.hour,
            self.settings.curfew_start_hour,
            self.settings.curfew_end_hour,
        )
        zone_nice = telemetry.zone.value.replace("_", " ").lower()
        time_str = telemetry.timestamp.strftime("%H:%M")

        for ep in context.active_episodes:
            # Rule 1: Night Loitering (CRITICAL) — interior/entry zones (perimeter handled by Rule 2)
            if (
                ep.object_type == "person"
                and telemetry.zone != ZoneType.PERIMETER_NORTH
                and curfew
                and (
                    ep.dwell_seconds >= self.settings.loitering_threshold_sec
                    or ("loitering" in ep.activities and ep.dwell_seconds >= 12.0)
                )
            ):
                dedup = f"NIGHT_LOITERING:{ep.signature}:{ep.episode_id}"
                if dedup not in self._emitted_keys:
                    self._emitted_keys.add(dedup)
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-LOITER",
                            patrol_id=telemetry.patrol_id,
                            frame_id=telemetry.frame_id,
                            timestamp=telemetry.timestamp,
                            zone=telemetry.zone,
                            rule_id="NIGHT_LOITERING",
                            severity=AlertSeverity.CRITICAL,
                            title=f"Person loitering at {zone_nice}, {time_str}.",
                            description=(
                                f"{ep.label.capitalize()} observed lingering near {zone_nice} "
                                f"for {ep.dwell_seconds:.0f}s during curfew hours ({time_str})."
                            ),
                            recommended_action=DroneActionType.ACTIVATE_SPOTLIGHT,
                            evidence_frame_ids=list(ep.frame_ids),
                            metadata={"dwell_seconds": round(ep.dwell_seconds, 1)},
                        )
                    )

            # Rule 2: Perimeter Intrusion (HIGH)
            if ep.object_type == "person" and telemetry.zone == ZoneType.PERIMETER_NORTH:
                if curfew or any(a in {"prowling", "climbing"} for a in ep.activities):
                    dedup = f"PERIMETER_INTRUSION:{ep.signature}:{ep.episode_id}"
                    if dedup not in self._emitted_keys:
                        self._emitted_keys.add(dedup)
                        alerts.append(
                            SecurityAlert(
                                alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-PERIM",
                                patrol_id=telemetry.patrol_id,
                                frame_id=telemetry.frame_id,
                                timestamp=telemetry.timestamp,
                                zone=telemetry.zone,
                                rule_id="PERIMETER_INTRUSION",
                                severity=AlertSeverity.HIGH,
                                title=f"Perimeter intrusion detected at {zone_nice}, {time_str}.",
                                description=(
                                    f"Unauthorized person detected along {zone_nice} "
                                    f"(activity: {', '.join(ep.activities)})."
                                ),
                                recommended_action=DroneActionType.DISPATCH_SECURITY,
                                evidence_frame_ids=list(ep.frame_ids),
                            )
                        )

            # Rule 3: Repeat Vehicle Entry (MEDIUM)
            visits = context.visit_counts_today.get(ep.signature, 1)
            if ep.object_type == "vehicle" and visits >= 2:
                dedup = f"REPEAT_VEHICLE:{ep.signature}:{visits}"
                if dedup not in self._emitted_keys:
                    self._emitted_keys.add(dedup)
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-REPEAT",
                            patrol_id=telemetry.patrol_id,
                            frame_id=telemetry.frame_id,
                            timestamp=telemetry.timestamp,
                            zone=telemetry.zone,
                            rule_id="REPEAT_VEHICLE_ENTRY",
                            severity=AlertSeverity.MEDIUM,
                            title=f"Repeat vehicle entry: {ep.label} ({visits}x today).",
                            description=(
                                f"A {ep.label} has been observed {visits} times today; "
                                f"latest sighting at {zone_nice} ({time_str})."
                            ),
                            recommended_action=DroneActionType.HOVER_AND_ZOOM,
                            evidence_frame_ids=list(ep.frame_ids),
                            metadata={"visit_count": visits},
                        )
                    )

            # Rule 4: Unauthorized After-Hours Vehicle (HIGH)
            if ep.object_type == "vehicle" and curfew:
                dedup = f"AFTER_HOURS_VEHICLE:{ep.signature}:{ep.episode_id}"
                if dedup not in self._emitted_keys:
                    self._emitted_keys.add(dedup)
                    alerts.append(
                        SecurityAlert(
                            alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-NIGHTVEH",
                            patrol_id=telemetry.patrol_id,
                            frame_id=telemetry.frame_id,
                            timestamp=telemetry.timestamp,
                            zone=telemetry.zone,
                            rule_id="AFTER_HOURS_VEHICLE",
                            severity=AlertSeverity.HIGH,
                            title=f"After-hours vehicle at {zone_nice}, {time_str}.",
                            description=f"Vehicle ({ep.label}) detected during curfew at {zone_nice}.",
                            recommended_action=DroneActionType.HOVER_AND_ZOOM,
                            evidence_frame_ids=list(ep.frame_ids),
                        )
                    )

        # Rule 5: Drone Operational Safety — Low Battery RTH (HIGH)
        if (
            telemetry.battery_pct < self.settings.low_battery_threshold_pct
            and telemetry.dock_state != DockState.DOCKED
        ):
            dedup = f"DRONE_LOW_BATTERY:{telemetry.patrol_id}"
            if dedup not in self._emitted_keys:
                self._emitted_keys.add(dedup)
                alerts.append(
                    SecurityAlert(
                        alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-BAT",
                        patrol_id=telemetry.patrol_id,
                        frame_id=telemetry.frame_id,
                        timestamp=telemetry.timestamp,
                        zone=telemetry.zone,
                        rule_id="DRONE_LOW_BATTERY",
                        severity=AlertSeverity.HIGH,
                        title=f"Drone low battery ({telemetry.battery_pct:.1f}%) — RTH required.",
                        description=(
                            f"Battery dropped below {self.settings.low_battery_threshold_pct:.0f}% "
                            f"over {zone_nice}. Initiating Return-To-Dock handoff."
                        ),
                        recommended_action=DroneActionType.RETURN_TO_DOCK,
                        evidence_frame_ids=[telemetry.frame_id],
                        metadata={"battery_pct": telemetry.battery_pct},
                    )
                )

        # Rule 6: Telemetry-Grounded Altitude Check (LOW)
        if (
            telemetry.alt_m > self.settings.high_altitude_threshold_m
            and len(analysis.objects) > 0
        ):
            dedup = f"HIGH_ALT_INSPECT:{telemetry.patrol_id}:{telemetry.zone.value}"
            if dedup not in self._emitted_keys:
                self._emitted_keys.add(dedup)
                alerts.append(
                    SecurityAlert(
                        alert_id=f"ALT-{telemetry.patrol_id}-F{telemetry.frame_id}-ALT",
                        patrol_id=telemetry.patrol_id,
                        frame_id=telemetry.frame_id,
                        timestamp=telemetry.timestamp,
                        zone=telemetry.zone,
                        rule_id="HIGH_ALTITUDE_INSPECTION",
                        severity=AlertSeverity.LOW,
                        title=f"High-altitude detection ({telemetry.alt_m:.0f}m) at {zone_nice}.",
                        description=(
                            f"Objects detected at {telemetry.alt_m:.1f}m altitude; "
                            "descend to 20m for clearer visual verification."
                        ),
                        recommended_action=DroneActionType.DESCEND_TO_INSPECT,
                        evidence_frame_ids=[telemetry.frame_id],
                    )
                )

        return alerts
