"""Streamlit Command Center for FlytGuard — Drone Security Analyst Agent."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/dashboard.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_settings
from src.orchestrator import DroneSecurityOrchestrator
from src.schemas import DetectedObject, DockState, FrameInput, TelemetryPacket, ZoneType
from src.simulation.patrol_generator import (
    generate_patrol_dataset,
    load_external_video_as_frames,
)


st.set_page_config(
    page_title="FlytGuard | Drone Security Analyst Agent",
    page_icon="🛸",
    layout="wide",
)

st.title("🛸 FlytGuard — Drone Security Analyst Agent")
st.caption(
    "Docked Autonomous Property Surveillance • Adaptive Motion Gate • Multi-Provider VLM • "
    "SQLite FTS5 Frame Index • LangChain Analyst Agent"
)

# Sidebar controls
with st.sidebar:
    st.header("Patrol & Model Controls")
    input_mode = st.radio("Input Source", ["Simulated Patrol Scenario", "Upload Custom Video (MP4/AVI)"])

    scenario = "daily_patrol"
    uploaded_video = None
    if input_mode == "Simulated Patrol Scenario":
        scenario = st.selectbox(
            "Scenario Preset",
            ["daily_patrol", "midnight_emergency", "quiet_baseline"],
            format_func=lambda s: {
                "daily_patrol": "24h Daily Patrol (F150 2x + Midnight Loiter + Low Battery)",
                "midnight_emergency": "Midnight Intrusion Emergency (Gate Loiter + Sedan)",
                "quiet_baseline": "Quiet Baseline Patrol (Zero Anomalies)",
            }[s],
        )
    else:
        uploaded_video = st.file_uploader("Upload aerial/security video", type=["mp4", "avi", "mov"])
        sample_every = st.slider("Sample every N frames", min_value=5, max_value=60, value=15, step=5)

    st.divider()
    vlm_choice = st.selectbox(
        "VLM Provider",
        ["auto", "opencv-yolox", "simulated", "gemini", "anthropic", "ollama", "huggingface"],
        index=0,
    )
    llm_choice = st.selectbox(
        "LangChain Agent LLM",
        ["auto", "simulated", "gemini", "anthropic", "ollama"],
        index=0,
    )

    needs_key = vlm_choice in {"gemini", "anthropic"} or llm_choice in {"gemini", "anthropic"}
    with st.expander("Optional API Keys (Session Only)", expanded=needs_key):
        g_key = st.text_input("GOOGLE_API_KEY", type="password", value=os.getenv("GOOGLE_API_KEY", ""))
        a_key = st.text_input("ANTHROPIC_API_KEY", type="password", value=os.getenv("ANTHROPIC_API_KEY", ""))
        if g_key:
            os.environ["GOOGLE_API_KEY"] = g_key
        if a_key:
            os.environ["ANTHROPIC_API_KEY"] = a_key

    disable_gate = st.checkbox("Disable Adaptive Motion Gate (analyze every frame)", value=False)
    run_btn = st.button("▶ Run Patrol Analysis", type="primary", width="stretch")

if "patrol_state" not in st.session_state:
    st.session_state["patrol_state"] = None

if run_btn:
    settings = get_settings()
    with st.spinner("Generating frames & running FlytGuard pipeline..."):
        if input_mode == "Simulated Patrol Scenario":
            spec = generate_patrol_dataset(scenario=scenario, output_dir=settings.generated_dir)  # type: ignore[arg-type]
        else:
            if uploaded_video is None:
                st.error("Please upload an MP4/AVI video file first.")
                st.stop()
            with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_video.name).suffix) as tmp:
                tmp.write(uploaded_video.read())
                tmp_path = tmp.name
            spec = load_external_video_as_frames(
                video_path=tmp_path,
                output_dir=settings.generated_dir,
                sample_every_n_frames=sample_every,
            )

        try:
            orch = DroneSecurityOrchestrator(
                settings=settings,
                vlm_override=vlm_choice,
                llm_override=llm_choice,
            )
            summary, agent = orch.process_patrol(
                frames=spec.frames,
                patrol_id=spec.patrol_id,
                scenario_name=spec.scenario_name,
                disable_motion_gate=disable_gate,
            )
        except ValueError as exc:
            st.error(
                f"{exc} Paste your API key in **Optional API Keys (Session Only)** in the sidebar, "
                "or switch VLM / LLM Provider to `auto`, `ollama`, or `simulated`."
            )
            st.stop()
        indexed_frames = orch.index_store.get_patrol_frames(spec.patrol_id)
        entity_summary = orch.context_manager.get_entity_summary()
        st.session_state["patrol_state"] = {
            "spec": spec,
            "summary": summary,
            "orch": orch,
            "agent": agent,
            "indexed_frames": indexed_frames,
            "entity_summary": entity_summary,
            "chat_history": [],
        }

state = st.session_state.get("patrol_state")

if state is None:
    st.info("Select a scenario or upload a video in the sidebar, then click **▶ Run Patrol Analysis**.")
else:
    summary = state["summary"]
    spec = state["spec"]
    orch: DroneSecurityOrchestrator = state["orch"]
    agent = state["agent"]
    indexed_frames = state["indexed_frames"]
    entity_summary = state["entity_summary"]

    # Bonus #1: 1-Sentence Video Summary Banner
    st.success(f"**Executive 1-Sentence Summary:** {summary.one_sentence_summary}")
    if summary.vlm_provider == "simulated" and spec.scenario_name.startswith("external:"):
        st.info(
            "Running in **Offline OpenCV Heuristic** mode because no Gemini/Anthropic key or local Ollama server "
            "was detected. For full semantic descriptions of arbitrary uploaded videos, select `gemini` or "
            "`anthropic` with an API key in the sidebar, or start Ollama (`llava`)."
        )

    # Metrics Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Frames", summary.total_frames)
    c2.metric("Keyframes Analyzed", summary.analyzed_frames, f"-{summary.gate_reduction_pct}% gated")
    c3.metric("Security Alerts", len(summary.alerts))
    c4.metric("Pipeline Time", f"{summary.total_processing_ms:.1f} ms")
    c5.metric("Providers (VLM / LLM)", f"{summary.vlm_provider} / {summary.llm_provider}")

    tab_overview, tab_alerts, tab_index, tab_qa, tab_bench = st.tabs(
        [
            "📹 Patrol Feed & Frame Scrubber",
            "🚨 Logs, Alerts & Recommendations",
            "🔍 Frame-by-Frame Index Search",
            "💬 Agent Follow-Up Q&A",
            "⚡ Scalability Test",
        ]
    )

    with tab_overview:
        col_vid, col_frame = st.columns(2)
        with col_vid:
            st.subheader("Synthesized Drone Patrol Video")
            if spec.video_path and Path(spec.video_path).exists():
                st.video(str(spec.video_path))
            else:
                st.info("No MP4 video rendered for this run.")

        with col_frame:
            st.subheader("Interactive Frame & Telemetry Inspector")
            if spec.frames:
                idx = st.slider("Frame Index", 0, len(spec.frames) - 1, 0)
                fr = spec.frames[idx]
                t = fr.telemetry
                if fr.image_path and Path(fr.image_path).exists():
                    st.image(fr.image_path, width="stretch")
                st.json(
                    {
                        "frame_id": t.frame_id,
                        "timestamp": t.timestamp.isoformat(),
                        "zone": t.zone.value,
                        "alt_m": t.alt_m,
                        "battery_pct": t.battery_pct,
                        "dock_state": t.dock_state.value,
                        "lat": t.lat,
                        "lon": t.lon,
                    }
                )

    with tab_alerts:
        col_log, col_al = st.columns(2)
        with col_log:
            st.subheader("Property Activity Logs")
            if summary.logs:
                for lg in summary.logs:
                    st.markdown(f"- **`F{lg.frame_id:04d}`** `{lg.timestamp.strftime('%H:%M:%S')}` — {lg.message}")
            else:
                st.info("No vehicles or people detected during this patrol.")

            st.subheader("Cross-Frame Entity Recurrence")
            if entity_summary:
                rows_md = [
                    "| Entity | Type | Visits Today | Zones | Max Dwell (s) | Frames |",
                    "|---|---|---:|---|---:|---|",
                ]
                for item in entity_summary.values():
                    zones_str = ", ".join(item.get("zones", []))
                    frames_str = ", ".join(f"F{fid:04d}" for fid in item.get("frame_ids", [])[:6])
                    rows_md.append(
                        f"| {item['label']} | `{item['object_type']}` | **{item['visits']}** | "
                        f"`{zones_str}` | {item['max_dwell_sec']} | `{frames_str}` |"
                    )
                st.markdown("\n".join(rows_md))
            else:
                st.info("No recurring entities recorded.")

        with col_al:
            st.subheader("Real-Time Security & Drone Safety Alerts")
            if summary.alerts:
                for al in summary.alerts:
                    badge = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🔵"}.get(
                        al.severity.value, "⚪"
                    )
                    with st.expander(f"{badge} [{al.severity.value}] {al.title}", expanded=True):
                        st.write(al.description)
                        st.markdown(
                            f"**Rule:** `{al.rule_id}` | **Zone:** `{al.zone.value}` | "
                            f"**Recommended Action:** `{al.recommended_action.value}` | "
                            f"**Evidence Frames:** `{al.evidence_frame_ids}`"
                        )
            else:
                st.success("All zones clear — zero security or operational alerts triggered.")

            st.subheader("Agent Operational Recommendations")
            for rec in summary.recommendations:
                st.markdown(f"- {rec}")

    with tab_index:
        st.subheader("Cross-Domain Frame-by-Frame Index (SQLite + FTS5)")
        q_col1, q_col2, q_col3 = st.columns([2, 1, 1])
        with q_col1:
            search_q = st.text_input("Search query", placeholder="e.g., Ford F150, truck, loitering, van")
        with q_col2:
            zone_filter = st.selectbox("Zone", ["ALL"] + [z.value for z in ZoneType])
        with q_col3:
            type_filter = st.selectbox("Object Type", ["ALL", "vehicle", "person"])

        hits = orch.index_store.query_frames(
            query=search_q or None,
            patrol_id=spec.patrol_id,
            zone=None if zone_filter == "ALL" else zone_filter,
            object_type=None if type_filter == "ALL" else type_filter,
            limit=50,
        )
        st.write(f"Showing **{len(hits)}** matching indexed frame(s):")
        for h in hits:
            with st.container(border=True):
                c_img, c_txt = st.columns([1, 3])
                with c_img:
                    if h.get("image_path") and Path(h["image_path"]).exists():
                        st.image(h["image_path"], width="stretch")
                with c_txt:
                    st.markdown(
                        f"**Frame `F{h['frame_id']:04d}`** • `{h['timestamp']}` • "
                        f"Zone: `{h['zone']}` • Gate: `{h['gate_reason']}`"
                    )
                    st.write(h["caption"])
                    if h["objects"]:
                        st.caption(f"Objects: {[o['label'] for o in h['objects']]}")

    with tab_qa:
        st.subheader("Interactive Security Analyst Q&A (Bonus Feature)")
        st.caption("Try asking: *What objects were in the video?* | *Show all truck events* | *What alerts triggered at midnight?*")

        preset_col1, preset_col2, preset_col3 = st.columns(3)
        quick_q = None
        if preset_col1.button("What objects were in the video?"):
            quick_q = "What objects were in the video?"
        if preset_col2.button("Show all truck events"):
            quick_q = "Show all truck events"
        if preset_col3.button("Explain midnight alerts & actions"):
            quick_q = "Explain the midnight alerts and recommended drone actions"

        user_q = st.chat_input("Ask FlytGuard about this patrol...")
        active_q = quick_q or user_q
        if active_q:
            ans = agent.answer_followup_question(active_q)
            state["chat_history"].append(("user", active_q))
            state["chat_history"].append(("assistant", ans))

        for role, msg in state["chat_history"]:
            with st.chat_message(role):
                st.markdown(msg)

    with tab_bench:
        st.subheader("Scalability Stress Test")
        n_frames = st.select_slider("Synthetic Frames to Process", options=[500, 1000, 2000, 5000], value=2000)
        if st.button("⚡ Run Scalability Benchmark"):
            t0 = datetime(2026, 12, 2, 0, 0, 0)
            zones = list(ZoneType)
            bench_frames = []
            for i in range(n_frames):
                z = zones[(i // 50) % len(zones)]
                has_t = (i % 200) in {10, 11, 12}
                objs = [DetectedObject(object_type="vehicle", label="blue Ford F150", activity="entering")] if has_t else []
                hint = "Blue Ford F150 spotted." if has_t else f"Empty {z.value}."
                bench_frames.append(
                    FrameInput(
                        telemetry=TelemetryPacket(
                            patrol_id="ui_bench",
                            frame_id=i,
                            timestamp=t0 + timedelta(seconds=i * 5),
                            lat=18.559,
                            lon=73.786,
                            alt_m=25.0,
                            speed_mps=4.0,
                            heading_deg=90.0,
                            battery_pct=85.0,
                            zone=z,
                            dock_state=DockState.PATROLLING,
                        ),
                        simulated_scene_hint=hint,
                        simulated_objects=objs,
                    )
                )
            b_db = Path("data/db/ui_bench.db")
            b_orch = DroneSecurityOrchestrator(db_path=b_db, vlm_override="simulated", llm_override="simulated")
            b_sum, _ = b_orch.process_patrol(bench_frames, patrol_id="ui_bench", scenario_name="ui_bench")
            q0 = time.perf_counter()
            b_hits = b_orch.index_store.query_frames(query="Ford F150", patrol_id="ui_bench", limit=20)
            q_ms = (time.perf_counter() - q0) * 1000.0
            b_orch.close()
            if b_db.exists():
                b_db.unlink()

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Frames Processed", n_frames)
            b2.metric("Motion Gate Reduction", f"{b_sum.gate_reduction_pct}%")
            b3.metric("Throughput", f"{n_frames / (b_sum.total_processing_ms / 1000.0):.0f} fps")
            b4.metric("FTS5 Query Latency", f"{q_ms:.2f} ms ({len(b_hits)} hits)")
