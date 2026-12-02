# FlytGuard — Drone Security Analyst Agent

> **FlytBase AI Engineer Assignment** | Autonomous Docked-Drone Surveillance, Frame-by-Frame Indexing, and LangChain Security Analysis

FlytGuard is a functional end-to-end prototype of a **Drone Security Analyst Agent** designed for docked autonomous drones monitoring fixed properties 24/7. It fuses live aerial video frames and drone telemetry, filters redundant static frames via an adaptive motion/telemetry gate, analyzes keyframes with pluggable VLMs, tracks temporal visit episodes and dwell times, triggers deterministic security and drone-safety alerts, indexes every frame in SQLite + FTS5, and provides a **LangChain tool-calling agent** for 1-sentence summaries and interactive follow-up Q&A.

---

## Key Capabilities & Innovations
1. **Adaptive Motion & Telemetry Keyframe Gate (`src/pipeline/motion_gate.py`)**
   - Crops out ticking HUD overlays so timestamp changes never cause false triggers.
   - Filters ~70–75% of static frames while immediately passing visual motion (`>= 1.5%`), geofence zone transitions, low-battery telemetry (`< 20%`), and periodic heartbeats.
2. **Pluggable Multi-Provider VLM Engine (`src/pipeline/vlm_engine.py`)**
   - Supports **Gemini 2.5 Flash**, **Anthropic Claude Vision**, **Local Ollama (`llava` / `qwen2.5vl`)**, **HuggingFace BLIP + CLIP fusion**, **OpenCV DNN YOLOX (`opencv-yolox`, zero PyTorch)**, and an **Offline Simulated + OpenCV HSV Heuristic** mode for deterministic QA and high-scale benchmarking.
3. **Stateful Temporal Context Management (`src/pipeline/context_manager.py`)**
   - Groups contiguous frames into **Visit Episodes** (measuring accurate dwell seconds for loitering detection) while counting distinct visits across the day (e.g., *Blue Ford F150 seen at 12:00 and 16:15 = 2 visits*, not 12!).
4. **Deterministic Security & Drone-Safety Alert Engine (`src/pipeline/alert_engine.py`)**
   - Curfew loitering (`CRITICAL` -> `ACTIVATE_SPOTLIGHT`), perimeter intrusion (`HIGH` -> `DISPATCH_SECURITY`), repeat vehicle entry (`MEDIUM` -> `HOVER_AND_ZOOM`), after-hours vehicle (`HIGH`), and low-battery RTH (`HIGH` -> `RETURN_TO_DOCK`).
5. **Cross-Domain Frame-by-Frame Index (`src/indexing/frame_store.py`)**
   - Persists every analyzed frame in **SQLite + FTS5** (BM25 ranking + SQL zone/time/type filters + TF-IDF cosine fallback), achieving `< 1 ms` query latency at 5,000 frames.
6. **LangChain Analyst Agent + Bonus Features (`src/agent/analyst_agent.py`)**
   - Built with LangChain `create_agent` + 4 grounded `@tool` functions.
   - **Bonus #1:** 1-sentence executive patrol video summary.
   - **Bonus #2:** Natural-language follow-up Q&A (*"What objects were in the video?"*, *"Show all truck events"*).

---

## Setup & Installation

### Prerequisites
- Python 3.11+ (managed cleanly via [`uv`](https://docs.astral.sh/uv/))

### 1. Install Dependencies
```powershell
uv sync --extra dev
```
*(Optional)* To enable local HuggingFace BLIP + CLIP models:
```powershell
uv sync --extra dev --extra local-hf
```

### 2. Configure Providers (Optional)
Copy `.env.example` to `.env` and set any API keys you wish to use (`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`, or a running local Ollama server).

To enable local zero-API-key neural object detection (`opencv-yolox`) on real uploaded videos, download the official OpenCV Zoo YOLOX ONNX model (~35 MB) once:
```powershell
New-Item -ItemType Directory -Force data\models | Out-Null
Invoke-WebRequest -Uri "https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx" -OutFile "data\models\object_detection_yolox_2022nov.onnx"
```
When no external keys, Ollama server, or YOLOX model are configured, `auto` mode gracefully runs with the offline `SimulatedVLMProvider`.

---

## Running the Prototype

### Interactive Web Dashboard (Streamlit)
```powershell
.venv\Scripts\python.exe -m streamlit run app\dashboard.py
```
Features:
- Run scripted scenarios (`daily_patrol`, `midnight_emergency`, `quiet_baseline`) or **upload any `.mp4`/`.avi` video**
- Watch synthesized aerial video + scrub frame-by-frame telemetry
- Inspect property logs, alerts, and entity recurrence
- Search the SQLite + FTS5 frame index
- Chat with the LangChain Security Analyst Agent (Bonus Q&A)
- Run live 500–5,000 frame scalability benchmarks

### Command Line Interface (Typer + Rich)
```powershell
# Run the full 24h daily patrol demo + follow-up Q&A
.venv\Scripts\python.exe -m src.cli demo --question "Show all truck events"

# Analyze an external MP4 video paired with synthetic drone telemetry
.venv\Scripts\python.exe -m src.cli analyze-video path\to\video.mp4

# Query the frame-by-frame index directly
.venv\Scripts\python.exe -m src.cli query "Ford F150"

# Ask the agent a follow-up question
.venv\Scripts\python.exe -m src.cli ask "What objects were in the video?"

# Run 2,000-frame scalability benchmark
.venv\Scripts\python.exe -m src.cli benchmark --num-frames 2000
```

### Automated QA & Scalability Tests
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
.venv\Scripts\python.exe tests\benchmark_scalability.py
```

---

## Project Structure
```text
flytbase/
├── app/dashboard.py              # Streamlit Command Center UI
├── docs/
│   ├── FEATURE_SPEC.md           # Value prop & 3 key requirements
│   ├── ARCHITECTURE.md           # Design decisions, CLIP vs BLIP, diagrams
│   ├── TESTING.md                # Test matrix & scalability benchmark results
│   ├── DEMO_SCRIPT.md            # Video walkthrough & voiceover script
│   ├── FlytGuard_Assignment_Report.pdf
│   └── diagrams/                 # Generated architecture & benchmark PNGs
├── scripts/
│   ├── generate_diagrams.py
│   └── generate_report_pdf.py
├── src/
│   ├── config.py                 # Pydantic settings
│   ├── schemas.py                # Telemetry, VLM, Alert & Summary schemas
│   ├── orchestrator.py           # End-to-end streaming/batch pipeline
│   ├── cli.py                    # Typer + Rich CLI
│   ├── simulation/patrol_generator.py
│   ├── pipeline/{motion_gate,vlm_engine,context_manager,alert_engine}.py
│   ├── indexing/frame_store.py
│   └── agent/{tools,analyst_agent}.py
└── tests/                        # 10 pytest cases + scalability benchmark
```

---

## AI-Assisted Development Workflow
AI coding assistance (Antigravity) was integrated across the lifecycle with human architectural oversight:
- **Architecture & Questioning Assumptions:** Used AI to pressure-test naive 1-frame-per-call designs, leading to the HUD-cropped `MotionKeyframeGate` and `VisitEpisode` separation.
- **Component Generation:** AI accelerated boilerplate for OpenCV synthetic video rendering, LangChain 1.5 `create_agent` tool wiring, ReportLab PDF generation, and `pytest` cases.
- **Human Verification & Fixes:** Caught and resolved an off-by-one heartbeat interval bug exposed by `pytest`, refined `NIGHT_LOITERING` vs `PERIMETER_INTRUSION` rule boundaries to eliminate duplicate alerts, and tuned HUD cropping so clock ticks don't trigger false motion.
