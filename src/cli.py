"""Typer + Rich CLI for running patrols, querying the frame index, Q&A, and scalability benchmarks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.config import get_settings
from src.orchestrator import DroneSecurityOrchestrator
from src.schemas import DetectedObject, DockState, FrameInput, TelemetryPacket, ZoneType
from src.simulation.patrol_generator import generate_patrol_dataset, load_external_video_as_frames
from datetime import datetime, timedelta

app = typer.Typer(help="FlytGuard — Drone Security Analyst Agent CLI")
console = Console()


@app.command()
def demo(
    scenario: str = typer.Option("daily_patrol", help="daily_patrol | midnight_emergency | quiet_baseline"),
    vlm: str = typer.Option("auto", help="auto | simulated | gemini | anthropic | ollama | huggingface"),
    llm: str = typer.Option("auto", help="auto | simulated | gemini | anthropic | ollama"),
    question: Optional[str] = typer.Option(None, help="Optional follow-up question after patrol analysis"),
) -> None:
    """Generate a synthetic patrol (MP4 + frames + telemetry) and run the full Security Analyst pipeline."""
    settings = get_settings()
    console.print(f"[bold cyan]Generating scenario '{scenario}'...[/bold cyan]")
    spec = generate_patrol_dataset(scenario=scenario, output_dir=settings.generated_dir)  # type: ignore[arg-type]

    orch = DroneSecurityOrchestrator(settings=settings, vlm_override=vlm, llm_override=llm)
    try:
        summary, agent = orch.process_patrol(
            frames=spec.frames,
            patrol_id=spec.patrol_id,
            scenario_name=scenario,
        )

        console.print(
            Panel.fit(
                f"[bold green]1-Sentence Summary:[/bold green] {summary.one_sentence_summary}\n"
                f"[dim]Patrol ID:[/dim] {summary.patrol_id} | "
                f"[dim]VLM:[/dim] {summary.vlm_provider} | [dim]LLM:[/dim] {summary.llm_provider}\n"
                f"[dim]Frames:[/dim] {summary.total_frames} total -> {summary.analyzed_frames} analyzed "
                f"({summary.gate_reduction_pct}% skipped by motion gate) in {summary.total_processing_ms} ms",
                title="FlytGuard Patrol Report",
            )
        )

        log_table = Table(title="Property Security Logs")
        log_table.add_column("Frame", style="cyan")
        log_table.add_column("Time", style="magenta")
        log_table.add_column("Zone", style="green")
        log_table.add_column("Event")
        for entry in summary.logs:
            log_table.add_row(
                f"F{entry.frame_id:04d}",
                entry.timestamp.strftime("%H:%M:%S"),
                entry.zone.value,
                entry.message,
            )
        console.print(log_table)

        alert_table = Table(title="Triggered Security & Drone Safety Alerts")
        alert_table.add_column("Severity", style="bold")
        alert_table.add_column("Rule")
        alert_table.add_column("Zone")
        alert_table.add_column("Title")
        alert_table.add_column("Recommended Action", style="yellow")
        for a in summary.alerts:
            sev_color = {"CRITICAL": "red", "HIGH": "orange1", "MEDIUM": "yellow", "LOW": "blue"}.get(
                a.severity.value, "white"
            )
            alert_table.add_row(
                f"[{sev_color}]{a.severity.value}[/{sev_color}]",
                a.rule_id,
                a.zone.value,
                a.title,
                a.recommended_action.value,
            )
        console.print(alert_table)

        if summary.recommendations:
            console.print("\n[bold]Agent Recommendations:[/bold]")
            for r in summary.recommendations:
                console.print(f"  • {r}")

        if question:
            console.print(f"\n[bold cyan]Follow-up Q:[/bold cyan] {question}")
            ans = agent.answer_followup_question(question)
            console.print(Panel(ans, title="FlytGuard Agent Answer"))
    finally:
        orch.close()


@app.command()
def analyze_video(
    video_path: Path = typer.Argument(..., help="Path to an MP4/AVI video file"),
    sample_every: int = typer.Option(15, help="Sample 1 frame every N video frames"),
    max_frames: int = typer.Option(40, help="Maximum frames to extract"),
    vlm: str = typer.Option("auto", help="VLM provider override"),
    llm: str = typer.Option("auto", help="LLM provider override"),
) -> None:
    """Analyze an external MP4/AVI video paired with simulated docked-drone telemetry."""
    settings = get_settings()
    spec = load_external_video_as_frames(
        video_path=video_path,
        output_dir=settings.generated_dir,
        sample_every_n_frames=sample_every,
        max_frames=max_frames,
    )
    orch = DroneSecurityOrchestrator(settings=settings, vlm_override=vlm, llm_override=llm)
    try:
        summary, _ = orch.process_patrol(
            frames=spec.frames,
            patrol_id=spec.patrol_id,
            scenario_name=spec.scenario_name,
        )
        console.print(f"[bold green]Summary:[/bold green] {summary.one_sentence_summary}")
        for r in summary.recommendations:
            console.print(f"  • {r}")
    finally:
        orch.close()


@app.command()
def query(
    text: str = typer.Argument(..., help="Search query e.g. 'truck' or 'Ford F150'"),
    zone: Optional[str] = typer.Option(None, help="Optional zone filter"),
    patrol_id: Optional[str] = typer.Option(None, help="Optional patrol ID filter"),
) -> None:
    """Query the SQLite + FTS5 frame-by-frame index."""
    settings = get_settings()
    orch = DroneSecurityOrchestrator(settings=settings, vlm_override="simulated", llm_override="simulated")
    try:
        rows = orch.index_store.query_frames(query=text, zone=zone, patrol_id=patrol_id, limit=20)
        table = Table(title=f"Indexed Frame Matches for '{text}'")
        table.add_column("Patrol")
        table.add_column("Frame")
        table.add_column("Timestamp")
        table.add_column("Zone")
        table.add_column("Caption")
        for r in rows:
            table.add_row(
                r["patrol_id"],
                f"F{r['frame_id']:04d}",
                r["timestamp"],
                r["zone"],
                r["caption"],
            )
        console.print(table)
    finally:
        orch.close()


@app.command()
def ask(
    question: str = typer.Argument(..., help="Natural-language follow-up question"),
    patrol_id: Optional[str] = typer.Option(None, help="Patrol ID to inspect"),
    llm: str = typer.Option("auto", help="LLM provider override"),
) -> None:
    """Ask the LangChain Drone Security Analyst Agent a follow-up question over indexed patrols."""
    from src.agent.analyst_agent import DroneSecurityAnalystAgent

    settings = get_settings()
    orch = DroneSecurityOrchestrator(settings=settings, vlm_override="simulated", llm_override=llm)
    try:
        agent = DroneSecurityAnalystAgent(
            settings=settings,
            index_store=orch.index_store,
            context_manager=orch.context_manager,
            patrol_id=patrol_id,
            llm_override=llm,
        )
        ans = agent.answer_followup_question(question)
        console.print(Panel(ans, title=f"FlytGuard Agent ({agent.provider_name})"))
    finally:
        orch.close()


@app.command()
def benchmark(
    num_frames: int = typer.Option(2000, help="Number of synthetic frames to benchmark"),
) -> None:
    """Run a high-volume scalability benchmark (motion gate + SQLite FTS5 indexing + query latency)."""
    settings = get_settings()
    bench_db = Path("data/db/benchmark_temp.db")
    if bench_db.exists():
        bench_db.unlink()

    t0 = datetime(2026, 12, 2, 0, 0, 0)
    frames: list[FrameInput] = []
    zones = list(ZoneType)
    for i in range(num_frames):
        zone = zones[(i // 50) % len(zones)]
        has_truck = (i % 200) in {10, 11, 12}
        has_person = (i % 500) in {30, 31, 32, 33, 34}
        objs = []
        hint = f"Routine empty view of {zone.value}."
        if has_truck:
            objs = [DetectedObject(object_type="vehicle", label="blue Ford F150", activity="entering")]
            hint = "Blue Ford F150 spotted moving along driveway."
        elif has_person:
            objs = [DetectedObject(object_type="person", label="person in dark coat", activity="loitering")]
            hint = "Person loitering near main gate at night."

        frames.append(
            FrameInput(
                telemetry=TelemetryPacket(
                    patrol_id="bench_patrol",
                    frame_id=i,
                    timestamp=t0 + timedelta(seconds=i * 5),
                    lat=18.559,
                    lon=73.786,
                    alt_m=25.0,
                    speed_mps=4.0,
                    heading_deg=90.0,
                    battery_pct=max(15.0, 99.0 - (i / num_frames) * 85.0),
                    zone=zone,
                    dock_state=DockState.PATROLLING,
                ),
                simulated_scene_hint=hint,
                simulated_objects=objs,
            )
        )

    orch = DroneSecurityOrchestrator(
        settings=settings,
        db_path=bench_db,
        vlm_override="simulated",
        llm_override="simulated",
    )
    try:
        summary, _ = orch.process_patrol(frames=frames, patrol_id="bench_patrol", scenario_name="scalability")
        q_start = time.perf_counter()
        matches = orch.index_store.query_frames(query="Ford F150", patrol_id="bench_patrol", limit=20)
        q_ms = (time.perf_counter() - q_start) * 1000.0
        fps = num_frames / (summary.total_processing_ms / 1000.0)
        console.print(
            Panel.fit(
                f"Total Frames: {num_frames}\n"
                f"Analyzed Keyframes: {summary.analyzed_frames} ({summary.gate_reduction_pct}% skipped)\n"
                f"Total Pipeline Time: {summary.total_processing_ms:.2f} ms ({fps:.0f} frames/sec)\n"
                f"Alerts Triggered: {len(summary.alerts)}\n"
                f"FTS5 Query ('Ford F150') Latency: {q_ms:.2f} ms ({len(matches)} hits)",
                title="FlytGuard Scalability Benchmark",
            )
        )
    finally:
        orch.close()
        if bench_db.exists():
            bench_db.unlink()


if __name__ == "__main__":
    app()
