"""Multi-tier temporal context management: dwell tracking and daily recurrence episodes."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from src.schemas import DetectedObject, PatrolLogEntry, TelemetryPacket, VLMFrameAnalysis, ZoneType


@dataclass
class VisitEpisode:
    """Represents one continuous observation episode of an entity in a zone."""

    episode_id: int
    signature: str
    object_type: str
    label: str
    zone: ZoneType
    first_seen: datetime
    last_seen: datetime
    frame_ids: list[int] = field(default_factory=list)
    activities: list[str] = field(default_factory=list)

    @property
    def dwell_seconds(self) -> float:
        return max(0.0, (self.last_seen - self.first_seen).total_seconds())


@dataclass
class ContextUpdateResult:
    """Contextual insights computed after ingesting one analyzed frame."""

    active_episodes: list[VisitEpisode]
    visit_counts_today: dict[str, int]
    new_visit_signatures: list[str]
    log_entries: list[PatrolLogEntry]


class ContextManager:
    """Maintains short-term sliding window + entity dwell sessions + 24h visit recurrence."""

    def __init__(
        self,
        window_size: int = 20,
        episode_gap_seconds: float = 180.0,
    ) -> None:
        self.window_size = window_size
        self.episode_gap_seconds = episode_gap_seconds
        self.recent_observations: deque[tuple[TelemetryPacket, VLMFrameAnalysis]] = deque(
            maxlen=window_size
        )
        # (signature, date_str) -> list of VisitEpisode
        self._episodes_by_entity: dict[tuple[str, str], list[VisitEpisode]] = {}
        self._logged_episode_ids: set[tuple[str, int]] = set()
        self._next_episode_id: int = 1

    def reset(self) -> None:
        self.recent_observations.clear()
        self._episodes_by_entity.clear()
        self._logged_episode_ids.clear()
        self._next_episode_id = 1

    def update(
        self, telemetry: TelemetryPacket, analysis: VLMFrameAnalysis
    ) -> ContextUpdateResult:
        """Ingest one analyzed frame and update dwell & recurrence context."""
        self.recent_observations.append((telemetry, analysis))
        date_str = telemetry.timestamp.strftime("%Y-%m-%d")

        active_episodes: list[VisitEpisode] = []
        visit_counts_today: dict[str, int] = {}
        new_visit_signatures: list[str] = []
        log_entries: list[PatrolLogEntry] = []

        for obj in analysis.objects:
            sig = obj.canonical_signature
            key = (sig, date_str)
            episodes = self._episodes_by_entity.setdefault(key, [])

            matched: VisitEpisode | None = None
            if episodes:
                last_ep = episodes[-1]
                gap = (telemetry.timestamp - last_ep.last_seen).total_seconds()
                # Merge contiguous tracking across adjacent frames (even across brief zone crossings)
                if gap <= self.episode_gap_seconds and (
                    last_ep.zone == telemetry.zone or gap <= 30.0
                ):
                    matched = last_ep

            if matched is not None:
                matched.last_seen = telemetry.timestamp
                if telemetry.frame_id not in matched.frame_ids:
                    matched.frame_ids.append(telemetry.frame_id)
                if obj.activity not in matched.activities:
                    matched.activities.append(obj.activity)
                ep = matched
            else:
                ep = VisitEpisode(
                    episode_id=self._next_episode_id,
                    signature=sig,
                    object_type=obj.object_type,
                    label=obj.label,
                    zone=telemetry.zone,
                    first_seen=telemetry.timestamp,
                    last_seen=telemetry.timestamp,
                    frame_ids=[telemetry.frame_id],
                    activities=[obj.activity],
                )
                self._next_episode_id += 1
                episodes.append(ep)
                new_visit_signatures.append(sig)

            active_episodes.append(ep)
            visit_counts_today[sig] = len(episodes)

            # Emit concise human-readable log once per new visit episode
            log_key = (sig, ep.episode_id)
            if log_key not in self._logged_episode_ids:
                self._logged_episode_ids.add(log_key)
                zone_nice = telemetry.zone.value.replace("_", " ").lower()
                time_str = telemetry.timestamp.strftime("%H:%M")
                label_cap = obj.label[0].upper() + obj.label[1:] if obj.label else obj.object_type
                count_suffix = (
                    f" (visit #{len(episodes)} today)" if len(episodes) > 1 else ""
                )
                log_entries.append(
                    PatrolLogEntry(
                        frame_id=telemetry.frame_id,
                        timestamp=telemetry.timestamp,
                        zone=telemetry.zone,
                        message=f"{label_cap} spotted at {zone_nice}, {time_str}.{count_suffix}",
                    )
                )

        return ContextUpdateResult(
            active_episodes=active_episodes,
            visit_counts_today=visit_counts_today,
            new_visit_signatures=new_visit_signatures,
            log_entries=log_entries,
        )

    def get_entity_summary(self) -> dict[str, dict]:
        """Aggregate all observed entities, total visits, and max dwell times."""
        summary: dict[str, dict] = {}
        for (sig, date_str), eps in self._episodes_by_entity.items():
            entry = summary.setdefault(
                sig,
                {
                    "signature": sig,
                    "object_type": eps[0].object_type,
                    "label": eps[0].label,
                    "visits": 0,
                    "zones": [],
                    "timestamps": [],
                    "max_dwell_sec": 0.0,
                    "frame_ids": [],
                },
            )
            for ep in eps:
                entry["visits"] += 1
                if ep.zone.value not in entry["zones"]:
                    entry["zones"].append(ep.zone.value)
                entry["timestamps"].append(ep.first_seen.strftime("%Y-%m-%d %H:%M:%S"))
                entry["max_dwell_sec"] = max(entry["max_dwell_sec"], round(ep.dwell_seconds, 1))
                entry["frame_ids"].extend(ep.frame_ids)
        return summary

    def format_context_window(self, max_items: int = 8) -> str:
        """Render recent analyzed observations for LLM/agent reasoning."""
        items = list(self.recent_observations)[-max_items:]
        if not items:
            return "No observations recorded yet."
        lines = []
        for telem, analysis in items:
            objs = ", ".join(f"{o.label} ({o.activity})" for o in analysis.objects) or "none"
            lines.append(
                f"[F{telem.frame_id:04d} @ {telem.timestamp.strftime('%H:%M:%S')} | "
                f"{telem.zone.value} | alt={telem.alt_m:.1f}m] {analysis.caption} | Objects: {objs}"
            )
        return "\n".join(lines)
