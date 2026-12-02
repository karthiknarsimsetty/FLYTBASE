"""Tests for synthetic drone patrol generation and external MP4 frame extraction."""

from pathlib import Path

from src.simulation.patrol_generator import (
    generate_patrol_dataset,
    load_external_video_as_frames,
)


def test_generate_daily_patrol_creates_video_frames_and_telemetry(tmp_path: Path) -> None:
    spec = generate_patrol_dataset(
        scenario="daily_patrol",
        output_dir=tmp_path,
        render_video=True,
        render_frames=True,
    )
    assert len(spec.frames) == 42
    assert spec.telemetry_path.exists()
    assert spec.video_path is not None and spec.video_path.exists()
    assert spec.video_path.stat().st_size > 1000
    assert Path(spec.frames[0].image_path).exists()

    lines = spec.telemetry_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 42


def test_load_external_video_roundtrip(tmp_path: Path) -> None:
    spec = generate_patrol_dataset(
        scenario="midnight_emergency",
        output_dir=tmp_path,
        render_video=True,
        render_frames=False,
    )
    assert spec.video_path is not None
    extracted = load_external_video_as_frames(
        video_path=spec.video_path,
        output_dir=tmp_path / "reloaded",
        sample_every_n_frames=2,
        max_frames=10,
    )
    assert len(extracted.frames) > 0
    assert Path(extracted.frames[0].image_path).exists()
