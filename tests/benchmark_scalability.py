"""Scalability benchmark across 500, 1000, 2000, and 5000 frames; outputs JSON metrics."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings
from src.orchestrator import DroneSecurityOrchestrator
from src.schemas import DetectedObject, DockState, FrameInput, TelemetryPacket, ZoneType


def run_benchmark(counts: list[int] | None = None) -> list[dict]:
    counts = counts or [500, 1000, 2000, 5000]
    t0 = datetime(2026, 12, 2, 0, 0, 0)
    zones = list(ZoneType)
    results = []

    for n in counts:
        frames: list[FrameInput] = []
        for i in range(n):
            z = zones[(i // 50) % len(zones)]
            has_truck = (i % 200) in {10, 11, 12}
            has_person = (i % 500) in {30, 31, 32, 33, 34}
            objs = []
            hint = f"Empty routine view of {z.value}."
            if has_truck:
                objs = [DetectedObject(object_type="vehicle", label="blue Ford F150", activity="entering")]
                hint = "Blue Ford F150 spotted moving near driveway."
            elif has_person:
                objs = [DetectedObject(object_type="person", label="person in dark jacket", activity="loitering")]
                hint = "Person loitering near main gate at night."

            frames.append(
                FrameInput(
                    telemetry=TelemetryPacket(
                        patrol_id=f"bench_{n}",
                        frame_id=i,
                        timestamp=t0 + timedelta(seconds=i * 5),
                        lat=18.559,
                        lon=73.786,
                        alt_m=24.0,
                        speed_mps=4.0,
                        heading_deg=90.0,
                        battery_pct=max(15.0, 99.0 - (i / n) * 85.0),
                        zone=z,
                        dock_state=DockState.PATROLLING,
                    ),
                    simulated_scene_hint=hint,
                    simulated_objects=objs,
                )
            )

        db_path = Path(f"data/db/bench_{n}.db")
        if db_path.exists():
            db_path.unlink()

        orch = DroneSecurityOrchestrator(
            settings=Settings(),
            db_path=db_path,
            vlm_override="simulated",
            llm_override="simulated",
        )
        try:
            summary, _ = orch.process_patrol(frames, patrol_id=f"bench_{n}", scenario_name=f"bench_{n}")
            q0 = time.perf_counter()
            hits = orch.index_store.query_frames(query="Ford F150", patrol_id=f"bench_{n}", limit=25)
            q_ms = (time.perf_counter() - q0) * 1000.0
            fps = n / (summary.total_processing_ms / 1000.0)
            results.append(
                {
                    "total_frames": n,
                    "analyzed_frames": summary.analyzed_frames,
                    "gate_reduction_pct": summary.gate_reduction_pct,
                    "total_ms": round(summary.total_processing_ms, 2),
                    "throughput_fps": round(fps, 1),
                    "alerts": len(summary.alerts),
                    "fts_query_ms": round(q_ms, 3),
                    "fts_hits": len(hits),
                }
            )
        finally:
            orch.close()
            if db_path.exists():
                db_path.unlink()

    out_path = Path("data/db/benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
