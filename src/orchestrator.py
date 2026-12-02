"""End-to-end orchestrator tying together MotionGate -> VLM -> Context -> Alerts -> FrameIndex -> Agent."""

from __future__ import annotations

import time
from pathlib import Path

from src.agent.analyst_agent import DroneSecurityAnalystAgent
from src.config import Settings, get_settings
from src.indexing.frame_store import FrameIndexStore
from src.pipeline.alert_engine import AlertEngine
from src.pipeline.context_manager import ContextManager
from src.pipeline.motion_gate import MotionKeyframeGate
from src.pipeline.vlm_engine import BaseVLMProvider, create_vlm_provider
from src.schemas import FrameInput, PatrolExecutionSummary, PatrolLogEntry, SecurityAlert


class DroneSecurityOrchestrator:
    """Processes a stream or batch of drone video frames + telemetry end-to-end."""

    def __init__(
        self,
        settings: Settings | None = None,
        db_path: Path | str | None = None,
        vlm_provider: BaseVLMProvider | None = None,
        vlm_override: str | None = None,
        llm_override: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        resolved_db = db_path or self.settings.db_path
        self.index_store = FrameIndexStore(resolved_db)
        self.motion_gate = MotionKeyframeGate(
            diff_threshold=self.settings.motion_diff_threshold,
            heartbeat_interval=self.settings.heartbeat_interval_frames,
        )
        self.vlm = vlm_provider or create_vlm_provider(self.settings, override=vlm_override)
        self.context_manager = ContextManager()
        self.alert_engine = AlertEngine(self.settings)
        self.llm_override = llm_override

    def close(self) -> None:
        self.index_store.close()

    def process_patrol(
        self,
        frames: list[FrameInput],
        patrol_id: str,
        scenario_name: str = "custom",
        clear_existing: bool = True,
        disable_motion_gate: bool = False,
    ) -> tuple[PatrolExecutionSummary, DroneSecurityAnalystAgent]:
        """Run the complete analysis pipeline on a sequence of frames + telemetry."""
        t_start = time.perf_counter()
        self.motion_gate.reset()
        self.context_manager.reset()
        self.alert_engine.reset()
        if clear_existing:
            self.index_store.clear_patrol(patrol_id)

        analyzed_count = 0
        skipped_count = 0
        all_logs: list[PatrolLogEntry] = []
        all_alerts: list[SecurityAlert] = []
        batch_rows = []

        for frame in frames:
            if disable_motion_gate:
                should_run = True
                reason = "gate_disabled"
            else:
                decision = self.motion_gate.evaluate(frame)
                should_run = decision.should_analyze
                reason = decision.reason

            if not should_run:
                skipped_count += 1
                continue

            analyzed_count += 1
            analysis = self.vlm.analyze_frame(frame)
            ctx_res = self.context_manager.update(frame.telemetry, analysis)
            all_logs.extend(ctx_res.log_entries)

            new_alerts = self.alert_engine.evaluate(frame.telemetry, analysis, ctx_res)
            for alert in new_alerts:
                self.index_store.save_alert(alert, commit=False)
                all_alerts.append(alert)

            batch_rows.append((frame.telemetry, analysis, reason, frame.image_path))

        if batch_rows:
            self.index_store.index_frames_batch(batch_rows)
        else:
            self.index_store._conn.commit()

        agent = DroneSecurityAnalystAgent(
            settings=self.settings,
            index_store=self.index_store,
            context_manager=self.context_manager,
            patrol_id=patrol_id,
            llm_override=self.llm_override,
        )

        total = len(frames)
        reduction = ((skipped_count / total) * 100.0) if total > 0 else 0.0
        one_sentence = agent.generate_one_sentence_summary(total, analyzed_count, all_alerts)
        recs = agent.generate_recommendations(all_alerts)
        detailed_brief = self.context_manager.format_context_window(max_items=12)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        summary = PatrolExecutionSummary(
            patrol_id=patrol_id,
            scenario_name=scenario_name,
            total_frames=total,
            analyzed_frames=analyzed_count,
            skipped_frames=skipped_count,
            gate_reduction_pct=round(reduction, 1),
            total_processing_ms=round(elapsed_ms, 2),
            vlm_provider=self.vlm.name,
            llm_provider=agent.provider_name,
            logs=all_logs,
            alerts=all_alerts,
            one_sentence_summary=one_sentence,
            detailed_brief=detailed_brief,
            recommendations=recs,
        )
        return summary, agent
