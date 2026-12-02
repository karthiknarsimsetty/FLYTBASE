"""End-to-end pipeline, OpenCV heuristic VLM fallback, and LangChain/Agent Q&A tests."""

from pathlib import Path

from src.config import Settings
from src.orchestrator import DroneSecurityOrchestrator
from src.pipeline.vlm_engine import SimulatedVLMProvider
from src.simulation.patrol_generator import generate_patrol_dataset


def test_end_to_end_daily_patrol_and_bonus_features(tmp_path: Path) -> None:
    spec = generate_patrol_dataset(
        scenario="daily_patrol",
        output_dir=tmp_path / "gen",
        render_video=False,
        render_frames=True,
    )
    orch = DroneSecurityOrchestrator(
        settings=Settings(),
        db_path=tmp_path / "e2e.db",
        vlm_override="simulated",
        llm_override="simulated",
    )
    try:
        summary, agent = orch.process_patrol(
            frames=spec.frames,
            patrol_id=spec.patrol_id,
            scenario_name="daily_patrol",
        )
        assert summary.total_frames == 42
        assert summary.analyzed_frames < summary.total_frames
        assert summary.gate_reduction_pct > 0

        # Expected log & alert semantics
        log_msgs = " | ".join(l.message for l in summary.logs)
        assert "Blue Ford F150 spotted at garage, 12:00." in log_msgs

        rule_ids = {a.rule_id for a in summary.alerts}
        assert {"REPEAT_VEHICLE_ENTRY", "NIGHT_LOITERING", "PERIMETER_INTRUSION", "DRONE_LOW_BATTERY"} <= rule_ids

        # Bonus #1: 1-sentence summary
        assert len(summary.one_sentence_summary) > 20
        assert "\n" not in summary.one_sentence_summary

        # Bonus #2: Follow-up Q&A
        ans_objects = agent.answer_followup_question("What objects were in the video?")
        assert "blue Ford F150" in ans_objects
        assert "white delivery van" in ans_objects

        ans_trucks = agent.answer_followup_question("Show all truck events")
        assert "F150" in ans_trucks

        ans_alerts = agent.answer_followup_question("What alerts triggered at midnight?")
        assert "NIGHT_LOITERING" in ans_alerts
    finally:
        orch.close()


def test_quiet_baseline_has_zero_false_positives(tmp_path: Path) -> None:
    spec = generate_patrol_dataset(
        scenario="quiet_baseline",
        output_dir=tmp_path / "gen_quiet",
        render_video=False,
        render_frames=True,
    )
    orch = DroneSecurityOrchestrator(
        settings=Settings(),
        db_path=tmp_path / "quiet.db",
        vlm_override="simulated",
        llm_override="simulated",
    )
    try:
        summary, _ = orch.process_patrol(
            frames=spec.frames,
            patrol_id=spec.patrol_id,
            scenario_name="quiet_baseline",
        )
        assert summary.alerts == []
        assert summary.logs == []
        assert summary.gate_reduction_pct >= 75.0
    finally:
        orch.close()


def test_simulated_vlm_opencv_pixel_fallback_without_hints(tmp_path: Path) -> None:
    spec = generate_patrol_dataset(
        scenario="daily_patrol",
        output_dir=tmp_path / "gen_cv",
        render_video=False,
        render_frames=True,
    )
    # Strip simulated hints from frame 10 (blue Ford F150) to test OpenCV pixel analysis
    f10 = spec.frames[10].model_copy(deep=True)
    f10.simulated_scene_hint = None
    f10.simulated_objects = []

    vlm = SimulatedVLMProvider()
    res = vlm.analyze_frame(f10)
    assert any("blue" in o.label.lower() for o in res.objects)
