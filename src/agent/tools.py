"""LangChain tools exposing frame-by-frame index, entity recurrence, alerts, and drone actions."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from src.indexing.frame_store import FrameIndexStore
from src.pipeline.context_manager import ContextManager


def build_security_tools(
    index_store: FrameIndexStore,
    context_manager: ContextManager,
    patrol_id: str | None = None,
) -> list[Any]:
    """Build LangChain @tool functions bound to the active FrameIndexStore and ContextManager."""

    @tool
    def query_indexed_frames(
        query: str = "",
        zone: str = "",
        object_type: str = "",
        start_time: str = "",
        end_time: str = "",
        limit: int = 15,
    ) -> str:
        """Search indexed drone video frames by keyword, zone, object type (vehicle/person), or time range.
        Examples: query='truck', query='Ford F150', zone='MAIN_GATE', object_type='person'."""
        rows = index_store.query_frames(
            query=query or None,
            patrol_id=patrol_id,
            zone=zone or None,
            object_type=object_type or None,
            start_time=start_time or None,
            end_time=end_time or None,
            limit=limit,
        )
        if not rows:
            return "No matching indexed frames found."
        compact = [
            {
                "frame_id": r["frame_id"],
                "timestamp": r["timestamp"],
                "zone": r["zone"],
                "alt_m": r["alt_m"],
                "caption": r["caption"],
                "objects": [o.get("label") for o in r["objects"]],
            }
            for r in rows
        ]
        return json.dumps(compact, indent=2)

    @tool
    def get_entity_recurrence_summary() -> str:
        """Return all unique vehicles and people observed across the patrol, including visit counts,
        zones visited, timestamps, and maximum dwell durations in seconds."""
        summary = context_manager.get_entity_summary()
        if not summary:
            # Reconstruct lightweight summary from index store if context_manager is cold
            frames = index_store.query_frames(patrol_id=patrol_id, limit=500)
            reconstructed: dict[str, dict[str, Any]] = {}
            for fr in frames:
                for obj in fr.get("objects", []):
                    sig = obj.get("canonical_signature") or obj.get("label", "unknown")
                    entry = reconstructed.setdefault(
                        sig,
                        {
                            "signature": sig,
                            "object_type": obj.get("object_type", "unknown"),
                            "label": obj.get("label", sig),
                            "zones": [],
                            "timestamps": [],
                            "frame_ids": [],
                        },
                    )
                    if fr["zone"] not in entry["zones"]:
                        entry["zones"].append(fr["zone"])
                    entry["timestamps"].append(fr["timestamp"])
                    entry["frame_ids"].append(fr["frame_id"])
            return json.dumps(list(reconstructed.values()), indent=2) if reconstructed else "No entities observed."
        return json.dumps(list(summary.values()), indent=2)

    @tool
    def get_security_alerts(severity: str = "", zone: str = "") -> str:
        """Retrieve triggered security and drone operational alerts, optionally filtered by severity
        (CRITICAL, HIGH, MEDIUM, LOW) or zone (MAIN_GATE, GARAGE, PERIMETER_NORTH, etc.)."""
        alerts = index_store.get_alerts(
            patrol_id=patrol_id,
            severity=severity or None,
            zone=zone or None,
        )
        if not alerts:
            return "No security or operational alerts recorded."
        return json.dumps(alerts, indent=2)

    @tool
    def get_patrol_telemetry_overview() -> str:
        """Summarize drone telemetry statistics across the indexed patrol (frame count, zones covered,
        altitude range, and minimum battery level)."""
        frames = index_store.query_frames(patrol_id=patrol_id, limit=5000)
        if not frames:
            return "No patrol telemetry available."
        zones = sorted({f["zone"] for f in frames})
        alts = [f["alt_m"] for f in frames]
        bats = [f["battery_pct"] for f in frames]
        overview = {
            "patrol_id": patrol_id or frames[0]["patrol_id"],
            "indexed_frames": len(frames),
            "start_time": frames[0]["timestamp"],
            "end_time": frames[-1]["timestamp"],
            "zones_covered": zones,
            "min_alt_m": min(alts),
            "max_alt_m": max(alts),
            "min_battery_pct": min(bats),
        }
        return json.dumps(overview, indent=2)

    return [
        query_indexed_frames,
        get_entity_recurrence_summary,
        get_security_alerts,
        get_patrol_telemetry_overview,
    ]
