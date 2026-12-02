"""Simulated drone patrol video, frame, and telemetry generators."""

from src.simulation.patrol_generator import (
    PatrolScenarioSpec,
    generate_patrol_dataset,
    load_external_video_as_frames,
)

__all__ = [
    "PatrolScenarioSpec",
    "generate_patrol_dataset",
    "load_external_video_as_frames",
]
