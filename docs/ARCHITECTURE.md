# System Architecture — FlytGuard

## 1. High-Level Architecture
![System Architecture](diagrams/system_architecture.png)

```mermaid
flowchart LR
    A["Docked Drone Feed\n(Video Frames + JSONL Telemetry)"] --> B["Adaptive Motion Gate\n(HUD Crop + Pixel Diff + Zone/Battery + Heartbeat)"]
    B -->|Skipped ~75%| S["Cost & Latency Savings"]
    B -->|Keyframes| C["Pluggable VLM Engine\n(Gemini / Claude / Ollama / HF BLIP+CLIP / Simulated)"]
    C --> D["Temporal Context Manager\n(Sliding Window + Visit Episodes + Daily Recurrence)"]
    C --> E["SQLite + FTS5 Frame Index\n(BM25 + SQL Filters + TF-IDF Fallback)"]
    D --> F["Deterministic Alert Engine\n(Curfew Loiter, Perimeter, Repeat Vehicle, RTH)"]
    F --> E
    E --> G["LangChain Analyst Agent\n(create_agent + 4 Grounded Tools)"]
    D --> G
    G --> H["Streamlit Command Center & Typer CLI\n(1-Sentence Summary, Alerts, Search, Q&A)"]
```

---

## 2. Frame-by-Frame Decision Flowchart
![Pipeline Flowchart](diagrams/pipeline_flowchart.png)

---

## 3. Core Design Decisions & Trade-offs

### A. Why Adaptive Motion + Telemetry Keyframe Gating?
- **Problem:** A naive HUD-inclusive frame diff fails on drone feeds because ticking timestamps in the top overlay trigger false motion on every frame.
- **Solution:** `MotionKeyframeGate` (`src/pipeline/motion_gate.py`) crops the top 32px HUD strip, downscales and Gaussian-blurs the frame, and triggers VLM inference only when:
  1. Visual pixel delta exceeds threshold (`1.5%`), OR
  2. Drone telemetry transitions across geofenced zones (`COURTYARD -> MAIN_GATE`), OR
  3. Drone battery drops below `20%` (`low_battery_telemetry`), OR
  4. A periodic heartbeat or high-priority zone cadence (`MAIN_GATE`, `PERIMETER_NORTH`) expires (ensures stationary parked vehicles or abandoned packages are never missed).

### B. VLM Selection & Comparison (CLIP vs. BLIP vs. Multimodal LLMs)
| Provider / Model | Role in FlytGuard | Strengths | Limitations | When Selected |
|---|---|---|---|---|
| **Gemini 2.5 Flash** (`GeminiVLMProvider`) | Multimodal VLM + JSON extraction | Fast inference, strong spatial/make-model recognition (`Ford F150`), native telemetry grounding | Requires API key & internet | Default cloud mode when `GOOGLE_API_KEY` is set |
| **Claude 3.5 Sonnet** (`AnthropicVLMProvider`) | Multimodal VLM + JSON extraction | High precision on nuanced activity/scene reasoning | Higher per-frame API cost | When `ANTHROPIC_API_KEY` is set |
| **CLIP vs. BLIP** (`HuggingFaceBLIPCLIPProvider`) | Complementary local fusion | **CLIP** excels at zero-shot security classification (*"person loitering"* vs *"empty yard"*); **BLIP** generates open-ended natural captions | Separate models; BLIP can miss fine-grained vehicle make/model; requires PyTorch | Local privacy-first GPU/CPU with `--extra local-hf` |
| **Ollama Vision** (`OllamaVLMProvider`) | Local multimodal LLM (`llava`, `qwen2.5vl`) | Single-model caption + JSON locally with zero cloud egress | Slower on CPU-only laptops | Auto-detected when Ollama runs on `:11434` |
| **Simulated + OpenCV** (`SimulatedVLMProvider`) | Deterministic & pixel-heuristic VLM | 0ms network latency, deterministic CI tests, scales to 5,000+ frames | Heuristic CV only (color/motion) when scene hints are absent | Default offline fallback & benchmark mode |

### C. Temporal Context Management (Solving the "Frame-Count Inflation" Bug)
A common mistake in prototype security agents is counting every frame containing a truck as a separate entry (*"Ford F150 entered 6 times"* when it simply parked for 20 seconds).
- `ContextManager` (`src/pipeline/context_manager.py`) groups consecutive detections of the same `canonical_signature` in the same `zone` within `episode_gap_seconds = 180s` into a single **`VisitEpisode`**.
- **Within an episode:** Tracks `dwell_seconds = last_seen - first_seen` to detect loitering (`>= 30s` during curfew `22:00–05:00`).
- **Across episodes on the same date:** Increments `visit_counts_today` so returning at `12:00` and `16:15` accurately registers as **2 visits today**.

### D. Cross-Domain Indexing (SQLite + FTS5 + Hybrid Fallback)
- `FrameIndexStore` (`src/indexing/frame_store.py`) stores structured telemetry columns (`timestamp`, `zone`, `alt_m`, `battery_pct`) alongside an **FTS5 virtual table** synchronized by SQLite `INSERT`/`DELETE` triggers (`bm25` relevance ranking).
- If an operator searches a partial/synonym term (`"truck"` when captions say `"Ford F150"`), the agent's synonym expansion + TF-IDF cosine fallback ensures high recall without requiring an external vector database server.
