"""Generate the comprehensive FlytGuard Assignment Report PDF using ReportLab."""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


OUT_PDF = Path("docs/FlytGuard_Assignment_Report.pdf")


def build_pdf() -> Path:
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="FlytGuard — Drone Security Analyst Agent Report",
        author="Narsimsetty",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "H1Custom",
        parent=styles["Heading1"],
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=8,
    )
    h2 = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=9.6,
        leading=13.8,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "CellCustom",
        parent=styles["BodyText"],
        fontSize=8.4,
        leading=11.5,
        textColor=colors.HexColor("#1E293B"),
    )
    cell_header = ParagraphStyle(
        "CellHeaderCustom",
        parent=styles["BodyText"],
        fontSize=8.6,
        leading=11.5,
        textColor=colors.white,
        fontName="Helvetica-Bold",
    )
    mono = ParagraphStyle(
        "MonoCustom",
        parent=styles["Code"],
        fontSize=8.2,
        leading=11.5,
        backColor=colors.HexColor("#F1F5F9"),
        borderPadding=6,
        spaceAfter=8,
    )

    story = []

    # Title Header
    story.append(Paragraph("FlytGuard: Drone Security Analyst Agent", h1))
    story.append(
        Paragraph(
            "<b>FlytBase AI Engineer Assignment Report</b> &#8226; Candidate: Narsimsetty &#8226; December 2026",
            body,
        )
    )
    story.append(Spacer(1, 6))

    # 1. Executive Summary & Feature Spec
    story.append(Paragraph("1. Problem Framing, Feature Spec &amp; Questioned Assumptions", h2))
    story.append(
        Paragraph(
            "<b>Value to Property Owners:</b> Docked autonomous drones generate continuous video and telemetry across "
            "warehouses, logistics yards, and estates. FlytGuard converts raw patrol feeds into proactive security alerts, "
            "cross-patrol entity memory (e.g., recognizing a returning Blue Ford F150), and a searchable frame-by-frame "
            "archive with natural-language Q&amp;A.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Key Assumptions Questioned Before Coding:</b><br/>"
            "&#8226; <i>Assumption 1 &#8212; Every frame should be sent to a VLM:</i> False. At 30 FPS, 24h coverage produces 2.5M+ "
            "frames. We introduced an Adaptive Motion &amp; Telemetry Gate that crops out ticking HUD timestamps and skips "
            "~70&#8211;75% of static frames while preserving zone transitions, low-battery telemetry, and periodic heartbeats.<br/>"
            "&#8226; <i>Assumption 2 &#8212; Frame captions alone detect security events:</i> False. Detecting 'loitering' or 'entered twice "
            "today' requires stateful temporal grouping. Naive frame counters report 6 consecutive frames of a parked truck as "
            "6 separate entries. Our <font face='Courier'>ContextManager</font> groups contiguous sightings into "
            "<font face='Courier'>VisitEpisode</font>s and tracks dwell duration + daily visit counts.<br/>"
            "&#8226; <i>Assumption 3 &#8212; One VLM fits every deployment:</i> False. Cloud multimodal models, local HuggingFace/Ollama "
            "models, and deterministic OpenCV heuristics serve different latency, cost, and privacy needs. FlytGuard "
            "abstracts the VLM interface.",
            body,
        )
    )

    # 2. Architecture & Flowchart
    story.append(Paragraph("2. System Architecture &amp; Frame Pipeline", h2))
    arch_img = Path("docs/diagrams/system_architecture.png")
    if arch_img.exists():
        story.append(Image(str(arch_img), width=6.8 * inch, height=3.72 * inch))
        story.append(Spacer(1, 6))

    flow_img = Path("docs/diagrams/pipeline_flowchart.png")
    if flow_img.exists():
        story.append(Image(str(flow_img), width=6.8 * inch, height=3.79 * inch))

    story.append(PageBreak())

    # 3. Tool & Model Justifications
    story.append(Paragraph("3. Tool &amp; Model Justifications", h2))
    raw_rows = [
        ("Component", "Selected Stack", "Justification &amp; Trade-offs (e.g., CLIP vs. BLIP)"),
        (
            "VLM Layer",
            "Pluggable: Gemini 2.5 Flash, Claude Vision, Ollama, HF BLIP+CLIP, Simulated CV",
            "CLIP excels at zero-shot security classification ('person loitering' vs. 'empty yard') "
            "but lacks descriptive captions; BLIP generates captions but misses fine vehicle makes. "
            "Combining BLIP+CLIP locally&#8212;or using Gemini 2.5 Flash in the cloud&#8212;captures both "
            "make/model ('blue Ford F150') and risk context, while Simulated+OpenCV enables deterministic CI.",
        ),
        (
            "Agent Framework",
            "LangChain 1.5 (create_agent + @tool)",
            "Provides a clean tool-calling loop over 4 grounded domain tools (frame search, "
            "entity recurrence, alerts, telemetry overview) plus a deterministic offline tool router "
            "when running without paid API keys.",
        ),
        (
            "Frame Indexing",
            "SQLite + FTS5 (BM25) + TF-IDF Fallback",
            "Zero-ops embedded persistence supporting exact SQL filters (zone, timestamp, object type) "
            "and sub-millisecond full-text search (&lt;1 ms at 5,000 frames) without external DB infrastructure.",
        ),
        (
            "Alert Engine",
            "Deterministic Rules + Episode Deduplication",
            "Safety-critical rules (curfew loitering &gt;=30s, perimeter breach, battery &lt;20% RTH) "
            "must remain auditable and predictable rather than relying solely on stochastic LLM prompts.",
        ),
    ]
    tool_table_data = []
    for idx, (c1, c2, c3) in enumerate(raw_rows):
        st_use = cell_header if idx == 0 else cell_style
        tool_table_data.append(
            [Paragraph(c1, st_use), Paragraph(c2, st_use), Paragraph(c3, st_use)]
        )

    t = Table(tool_table_data, colWidths=[1.1 * inch, 1.75 * inch, 3.95 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 8))

    # 4. Experimental Results & Sample Outputs
    story.append(Paragraph("4. Observed Results, Bonus Features &amp; Scalability", h2))
    story.append(
        Paragraph(
            "Running <i>daily_patrol</i> (42 frames across a 24h compressed timeline with rendered MP4 + JSONL telemetry) "
            "analyzed 13 keyframes (<b>69.0% skipped</b> by the motion gate) in <b>232.17 ms</b>:",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>1-Sentence Summary (Bonus #1):</b> Over 42 patrol frames (13 keyframes analyzed), the drone observed "
            "blue Ford F150 (2x), white delivery van, person in dark jacket, person near fence, triggering alerts "
            "including Person loitering at main gate, 00:01.<br/>"
            "<b>Property Logs:</b> F0010 Blue Ford F150 spotted at garage, 12:00. | F0016 White delivery van "
            "spotted at loading bay, 14:05. | F0022 Blue Ford F150 spotted at main gate, 16:15. (visit #2 today) "
            "| F0028 Person in dark jacket spotted at main gate, 00:01.<br/>"
            "<b>Key Alerts &amp; Recommendations:</b><br/>"
            "&#8226; [CRITICAL] Person loitering at main gate, 00:01 -&gt; ACTIVATE_SPOTLIGHT (frames F0028, F0032)<br/>"
            "&#8226; [HIGH] Perimeter intrusion detected at perimeter north, 02:30 -&gt; DISPATCH_SECURITY<br/>"
            "&#8226; [HIGH] Drone low battery (17.5%) &#8212; RTH required -&gt; RETURN_TO_DOCK<br/>"
            "&#8226; [MEDIUM] Repeat vehicle entry: blue Ford F150 (2x today) -&gt; HOVER_AND_ZOOM<br/>"
            "<b>Follow-Up Q&amp;A (Bonus #2):</b> Query <i>'Show all truck events'</i> retrieved frames F0010 (GARAGE, "
            "12:00), F0022 (MAIN_GATE, 16:15), and F0026 (MAIN_GATE, 16:15:16).",
            mono,
        )
    )

    bench_path = Path("data/db/benchmark_results.json")
    if bench_path.exists():
        bdata = json.loads(bench_path.read_text(encoding="utf-8"))
        b_rows = [["Total Frames", "Analyzed", "Gate Reduction", "Pipeline Time (ms)", "FTS5 Query (ms)"]]
        for row in bdata:
            b_rows.append(
                [
                    str(row["total_frames"]),
                    str(row["analyzed_frames"]),
                    f"{row['gate_reduction_pct']}%",
                    f"{row['total_ms']:.2f}",
                    f"{row['fts_query_ms']:.3f}",
                ]
            )
        bt = Table(b_rows, colWidths=[1.25 * inch, 1.15 * inch, 1.35 * inch, 1.6 * inch, 1.45 * inch])
        bt.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(bt)
        story.append(Spacer(1, 6))

    bench_img = Path("docs/diagrams/scalability_benchmark.png")
    if bench_img.exists():
        story.append(Image(str(bench_img), width=6.8 * inch, height=2.62 * inch))

    story.append(PageBreak())

    # 5. AI-Assisted Engineering Log & Future Improvements
    story.append(Paragraph("5. AI-Assisted Development Log &amp; Human Oversight", h2))
    story.append(
        Paragraph(
            "AI tools (Antigravity coding agent) accelerated system scaffolding, OpenCV video synthesis, LangChain 1.5 "
            "tool integration, pytest authoring, and ReportLab PDF generation. Critical engineering refinements driven "
            "by testing and domain reasoning included:<br/>"
            "&#8226; <b>HUD-Crop Motion Gate:</b> AI's initial pixel-diff check would be fooled by the top telemetry clock ticking "
            "each frame; cropping the top 32px strip eliminated false motion triggers.<br/>"
            "&#8226; <b>Heartbeat Off-by-One Fix:</b> Automated pytest caught that heartbeat firing occurred on frame N+1 instead of N; "
            "corrected <font face='Courier'>_frames_since_analyzed + 1 &gt;= heartbeat_interval</font> and verified all 10 tests pass.<br/>"
            "&#8226; <b>Alert Deduplication &amp; Zone Separation:</b> Scoped <font face='Courier'>NIGHT_LOITERING</font> away from "
            "<font face='Courier'>PERIMETER_NORTH</font> so fence intrusions emit one crisp <font face='Courier'>PERIMETER_INTRUSION</font> "
            "alert instead of overlapping alarms.",
            body,
        )
    )

    story.append(Paragraph("6. Future Improvements (Given Additional Time)", h2))
    story.append(
        Paragraph(
            "&#8226; <b>Multi-Object Tracking &amp; Re-ID:</b> Integrate ByteTrack/BoT-SORT + license-plate OCR or vehicle embeddings "
            "so two different blue trucks are never conflated.<br/>"
            "&#8226; <b>Live RTSP / MAVLink Telemetry Ingestion:</b> Replace file/batch ingestion with an async WebRTC/RTSP worker "
            "subscribed to FlytBase Cloud / MAVLink telemetry topics.<br/>"
            "&#8226; <b>Dense Multimodal Embeddings:</b> Pair SQLite FTS5 with CLIP/SigLIP image embeddings in Qdrant/pgvector for "
            "visual similarity queries (e.g., uploading a photo of a suspect vehicle to find matching patrol frames).<br/>"
            "&#8226; <b>Multi-Drone Dock Handoff:</b> Coordinate automated relief launches when the primary drone triggers "
            "<font face='Courier'>RETURN_TO_DOCK</font>.",
            body,
        )
    )

    story.append(Paragraph("7. Demo Video Reference", h2))
    story.append(
        Paragraph(
            "See <b>docs/DEMO_SCRIPT.md</b> for the narrated walkthrough covering: (1) Video + Telemetry processing, "
            "(2) Visit episode logs &amp; context summaries, (3) Alert recommendations, (4) FTS5 frame search &amp; Follow-up Q&amp;A, "
            "and (5) 2,000-frame scalability benchmark + pytest verification.",
            body,
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    p = build_pdf()
    print(f"PDF report generated at: {p}")
