"""Generate crisp PNG architecture, flowchart, and scalability benchmark diagrams using Pillow."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT_DIR = Path("docs/diagrams")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_box(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    fill: str,
    outline: str,
    title_font: ImageFont.ImageFont,
    sub_font: ImageFont.ImageFont,
) -> None:
    draw.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=fill, outline=outline, width=3)
    tb = draw.textbbox((0, 0), title, font=title_font)
    tw = tb[2] - tb[0]
    draw.text((x + (w - tw) // 2, y + 18), title, fill="#0F172A", font=title_font)

    lines = subtitle.split("\n")
    cur_y = y + 50
    for line in lines:
        lb = draw.textbbox((0, 0), line, font=sub_font)
        lw = lb[2] - lb[0]
        draw.text((x + (w - lw) // 2, cur_y), line, fill="#334155", font=sub_font)
        cur_y += 22


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str = "",
    font: ImageFont.ImageFont | None = None,
) -> None:
    draw.line([(x1, y1), (x2, y2)], fill="#475569", width=3)
    # Arrowhead
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    tip = (x2, y2)
    left = (x2 - 12 * ux + 6 * px, y2 - 12 * uy + 6 * py)
    right = (x2 - 12 * ux - 6 * px, y2 - 12 * uy - 6 * py)
    draw.polygon([tip, left, right], fill="#475569")

    if label and font is not None:
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2 - 20
        lb = draw.textbbox((0, 0), label, font=font)
        lw = lb[2] - lb[0]
        draw.text((mx - lw // 2, my), label, fill="#334155", font=font)


def generate_system_architecture() -> Path:
    w, h = 1500, 820
    img = Image.new("RGB", (w, h), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    h1 = _load_font(28, bold=True)
    t_font = _load_font(20, bold=True)
    s_font = _load_font(15, bold=False)
    l_font = _load_font(14, bold=True)

    title = "FlytGuard — Docked Drone Security Analyst System Architecture"
    tb = draw.textbbox((0, 0), title, font=h1)
    draw.text(((w - (tb[2] - tb[0])) // 2, 24), title, fill="#0F172A", font=h1)

    # Row 1
    _draw_box(draw, 40, 110, 310, 145, "Docked Drone Feed", "MP4 / Frames + JSONL Telemetry\n(GPS, Alt, Zone, Battery)", "#F0FDF4", "#16A34A", t_font, s_font)
    _draw_box(draw, 410, 110, 310, 145, "Adaptive Motion Gate", "HUD Crop + Pixel Diff +\nZone/Battery + Heartbeat", "#FEFCE8", "#CA8A04", t_font, s_font)
    _draw_box(draw, 780, 110, 320, 145, "Pluggable VLM Engine", "Gemini / Claude / Ollama /\nHF BLIP+CLIP / Simulated CV", "#EFF6FF", "#2563EB", t_font, s_font)
    _draw_box(draw, 1160, 110, 300, 145, "Context Manager", "Sliding Window + Dwell\nEpisodes + Daily Recurrence", "#F5F3FF", "#7C3AED", t_font, s_font)

    _draw_arrow(draw, 350, 182, 410, 182, "Frames", l_font)
    _draw_arrow(draw, 720, 182, 780, 182, "Keyframes", l_font)
    _draw_arrow(draw, 1100, 182, 1160, 182, "Objects", l_font)

    # Row 2
    _draw_box(draw, 360, 360, 370, 150, "SQLite + FTS5 Frame Index", "Frame-by-Frame Metadata,\nFull-Text BM25 + TF-IDF Search", "#ECFEFF", "#0891B2", t_font, s_font)
    _draw_box(draw, 840, 360, 390, 150, "Deterministic Alert Engine", "Curfew Loiter, Perimeter Breach,\nRepeat Vehicle, Low Battery RTH", "#FEF2F2", "#DC2626", t_font, s_font)

    _draw_arrow(draw, 940, 255, 580, 360, "Captions", l_font)
    _draw_arrow(draw, 1310, 255, 1080, 360, "Episodes", l_font)
    _draw_arrow(draw, 840, 435, 730, 435, "Save Alerts", l_font)

    # Row 3
    _draw_box(draw, 250, 610, 430, 155, "LangChain Analyst Agent", "create_agent + 4 Grounded Tools\n1-Sentence Summary & Follow-Up Q&A", "#EFF6FF", "#1D4ED8", t_font, s_font)
    _draw_box(draw, 790, 610, 470, 155, "Operator Interfaces & QA", "Streamlit Command Center +\nTyper/Rich CLI + Pytest Suite", "#F8FAFC", "#334155", t_font, s_font)

    _draw_arrow(draw, 520, 510, 465, 610, "Tool Queries", l_font)
    _draw_arrow(draw, 980, 510, 680, 650, "Alert Context", l_font)
    _draw_arrow(draw, 680, 688, 790, 688, "Actions & Answers", l_font)

    out_path = OUT_DIR / "system_architecture.png"
    img.save(out_path)
    return out_path


def generate_pipeline_flowchart() -> Path:
    w, h = 1400, 780
    img = Image.new("RGB", (w, h), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    h1 = _load_font(28, bold=True)
    t_font = _load_font(19, bold=True)
    s_font = _load_font(14, bold=False)
    l_font = _load_font(14, bold=True)

    title = "Frame-by-Frame Decision & Security Alert Flowchart"
    tb = draw.textbbox((0, 0), title, font=h1)
    draw.text(((w - (tb[2] - tb[0])) // 2, 22), title, fill="#0F172A", font=h1)

    _draw_box(draw, 40, 110, 290, 125, "1. Receive Frame + Telemetry", "Image + Zone, Alt, Battery, Time", "#F0FDF4", "#16A34A", t_font, s_font)
    _draw_box(draw, 400, 110, 320, 125, "2. Motion Gate Check", "Motion>=1.5% OR Zone Shift\nOR Heartbeat OR Bat<20%?", "#FEFCE8", "#CA8A04", t_font, s_font)
    _draw_box(draw, 400, 320, 320, 115, "Skip Redundant Frame", "Log Savings (~75% Reduction)", "#F1F5F9", "#64748B", t_font, s_font)
    _draw_box(draw, 800, 110, 290, 125, "3. VLM Inference", "Extract Caption + Typed Objects\n& Canonical Signatures", "#EFF6FF", "#2563EB", t_font, s_font)
    _draw_box(draw, 800, 315, 290, 125, "4. Context Update", "Merge Visit Episode (gap<=180s)\nCompute Dwell & Daily Visits", "#F5F3FF", "#7C3AED", t_font, s_font)
    _draw_box(draw, 1140, 315, 220, 125, "5. SQLite + FTS5", "Index Frame, Objects\n& Timestamps", "#ECFEFF", "#0891B2", t_font, s_font)

    _draw_box(draw, 220, 540, 420, 155, "6A. Security Rules", "Curfew + Dwell>=30s -> CRITICAL\nPerimeter Breach -> HIGH\nVehicle Visits>=2 -> MEDIUM", "#FEF2F2", "#DC2626", t_font, s_font)
    _draw_box(draw, 740, 540, 430, 155, "6B. Drone Safety & Agent", "Battery<20% -> RETURN_TO_DOCK\nAlt>50m -> DESCEND_TO_INSPECT\nUpdate Summary & Q&A Tools", "#FFF7ED", "#EA580C", t_font, s_font)

    _draw_arrow(draw, 330, 172, 400, 172)
    _draw_arrow(draw, 560, 235, 560, 320, "No", l_font)
    _draw_arrow(draw, 720, 172, 800, 172, "Yes", l_font)
    _draw_arrow(draw, 945, 235, 945, 315)
    _draw_arrow(draw, 1090, 377, 1140, 377)
    _draw_arrow(draw, 890, 440, 480, 540)
    _draw_arrow(draw, 960, 440, 955, 540)

    out_path = OUT_DIR / "pipeline_flowchart.png"
    img.save(out_path)
    return out_path


def generate_scalability_chart() -> Path:
    bench_path = Path("data/db/benchmark_results.json")
    if not bench_path.exists():
        raise FileNotFoundError("Run tests/benchmark_scalability.py before generating scalability chart.")
    data = json.loads(bench_path.read_text(encoding="utf-8"))

    w, h = 1400, 540
    img = Image.new("RGB", (w, h), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    h1 = _load_font(22, bold=True)
    h2 = _load_font(18, bold=True)
    s_font = _load_font(14, bold=False)

    draw.text((380, 18), "FlytGuard Scalability Benchmark (500 to 5,000 Frames)", fill="#0F172A", font=h1)

    # Left panel: Bar chart Total vs Analyzed
    lx, ly, lw, lh = 80, 90, 560, 360
    draw.rectangle([lx, ly, lx + lw, ly + lh], outline="#CBD5E1", width=2)
    draw.text((lx + 90, ly - 32), "Motion Gate Frame Reduction (~75%)", fill="#1E293B", font=h2)
    max_f = max(d["total_frames"] for d in data)
    group_w = lw // len(data)
    for i, d in enumerate(data):
        gx = lx + i * group_w + 30
        h_tot = int((d["total_frames"] / max_f) * (lh - 50))
        h_ana = int((d["analyzed_frames"] / max_f) * (lh - 50))
        draw.rectangle([gx, ly + lh - h_tot, gx + 38, ly + lh], fill="#94A3B8")
        draw.rectangle([gx + 44, ly + lh - h_ana, gx + 82, ly + lh], fill="#2563EB")
        draw.text((gx + 10, ly + lh + 10), f"{d['total_frames']}", fill="#334155", font=s_font)
        draw.text((gx - 2, ly + lh - h_tot - 20), f"{d['total_frames']}", fill="#475569", font=s_font)
        draw.text((gx + 44, ly + lh - h_ana - 20), f"{d['analyzed_frames']}", fill="#1D4ED8", font=s_font)

    # Legend left
    draw.rectangle([lx + 20, ly + 15, lx + 38, ly + 31], fill="#94A3B8")
    draw.text((lx + 45, ly + 13), "Total Frames", fill="#334155", font=s_font)
    draw.rectangle([lx + 165, ly + 15, lx + 183, ly + 31], fill="#2563EB")
    draw.text((lx + 190, ly + 13), "VLM Keyframes Analyzed", fill="#334155", font=s_font)

    # Right panel: Pipeline Time (ms) & FTS5 Latency
    rx, ry, rw, rh = 740, 90, 580, 360
    draw.rectangle([rx, ry, rx + rw, ry + rh], outline="#CBD5E1", width=2)
    draw.text((rx + 85, ry - 32), "Pipeline Time (ms) & Sub-ms FTS5 Query", fill="#1E293B", font=h2)
    max_ms = max(d["total_ms"] for d in data) * 1.15
    pts_pipe = []
    for i, d in enumerate(data):
        px = rx + 65 + i * ((rw - 130) // max(1, len(data) - 1))
        py = ry + rh - int((d["total_ms"] / max_ms) * (rh - 50))
        pts_pipe.append((px, py))
        draw.text((px - 16, ry + rh + 10), f"{d['total_frames']}", fill="#334155", font=s_font)

    for i in range(len(pts_pipe) - 1):
        draw.line([pts_pipe[i], pts_pipe[i + 1]], fill="#16A34A", width=4)
    for i, (px, py) in enumerate(pts_pipe):
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill="#16A34A")
        d = data[i]
        draw.text((px - 28, py - 24), f"{d['total_ms']}ms", fill="#15803D", font=s_font)
        draw.text((px - 34, ry + rh - 28), f"Q:{d['fts_query_ms']}ms", fill="#DC2626", font=s_font)

    draw.rectangle([rx + 20, ry + 15, rx + 38, ry + 31], fill="#16A34A")
    draw.text((rx + 45, ry + 13), "Total Pipeline Time (ms)", fill="#334155", font=s_font)
    draw.text((rx + 250, ry + 13), "Q = FTS5 Search Latency (<1 ms)", fill="#DC2626", font=s_font)

    out_path = OUT_DIR / "scalability_benchmark.png"
    img.save(out_path)

    return out_path


if __name__ == "__main__":
    p1 = generate_system_architecture()
    p2 = generate_pipeline_flowchart()
    p3 = generate_scalability_chart()
    print(f"Generated: {p1}, {p2}, {p3}")
