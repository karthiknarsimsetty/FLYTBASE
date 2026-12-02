# Demo Video Recording Guide & Voiceover Script (4–5 Minutes)

> **FlytBase Requirement:** Screen recording(s) must include **your voiceover** explaining your solution and covering: **video processing**, **context summaries**, **agent recommendations**, **scalability test**, and **innovative / bonus features**.

You can record this either as **one continuous 4.5-minute walkthrough** or split into **5 short clips** (one per Shot below).

---

## Pre-Recording Checklist
1. Dashboard is already live at **`http://localhost:8501`** (if restarted later, launch with):
   ```powershell
   $env:PYTHONPATH=".;.venv\Lib\site-packages"
   C:\Users\nkart\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe -m streamlit run app\dashboard.py --server.port 8501
   ```
2. Keep a PowerShell terminal open beside the browser for the CLI & `pytest` demo.
3. Have `C:\Users\nkart\Downloads\17731511_1280_720_30fps.mp4` ready if demonstrating real video upload.
4. Confirm microphone audio is recording clearly.

---

## Shot 1 — Problem Framing & Architecture (0:00 – 0:45)
**On Screen:** Show `docs/diagrams/system_architecture.png` (or `README.md`), then switch to `http://localhost:8501`.

**Speak:**
> "Hi FlytBase team, I'm Narsimsetty. In this demo, I'll walk through **FlytGuard**, my prototype for the Drone Security Analyst Agent.
>
> When a docked drone monitors a property 24/7, two naive assumptions break in production: first, sending every frame at 30 FPS to a Vision-Language Model is too slow and expensive; second, single-frame captions alone can't detect temporal events like midnight loitering or a vehicle returning twice in one day.
>
> FlytGuard solves this with five layers: an **Adaptive Motion and Telemetry Gate**, a **pluggable VLM engine** supporting Gemini, Claude, Ollama, HuggingFace BLIP+CLIP, and local OpenCV YOLOX, a **stateful Context Manager**, a **deterministic Alert Engine**, and a **SQLite FTS5 frame-by-frame index** queried by a **LangChain agent**."

---

## Shot 2 — Video Processing, Motion Gate & 1-Sentence Summary (0:45 – 1:40)
**On Screen:**
1. In the sidebar, choose **`Simulated Patrol Scenario` → `24h Daily Patrol (F150 2x + Midnight Loiter + Low Battery)`**, keep **VLM Provider** on `auto`, keep **Disable Adaptive Motion Gate** unchecked, and click **`▶ Run Patrol Analysis`**.
2. Point to the green **Executive 1-Sentence Summary** banner at the top and the KPI row (`42 Total Frames`, `~14 Keyframes Analyzed`, `~66.7% gated`).
3. Play the synthesized MP4 video and scrub the **Interactive Frame & Telemetry Inspector** slider to Frame 10 (`GARAGE`, `12:00`) and Frame 28 (`MAIN_GATE`, `00:01`).

**Speak:**
> "Let's start with a compressed 24-hour property patrol. Notice FlytGuard renders a real MP4 aerial video paired with synchronized JSONL telemetry—GPS, altitude, zone, dock state, and battery.
>
> Instead of analyzing all 42 frames, our Adaptive Motion Gate crops out the top telemetry HUD bar—so ticking clock digits never cause false motion triggers—and filters out roughly two-thirds of static frames while still passing visual motion, zone transitions, low-battery telemetry, and periodic heartbeats.
>
> At the top, our first bonus feature generates a **1-sentence executive summary** of the entire patrol. Scrubbing the frame inspector shows each frame grounded with its exact drone altitude, zone, and battery level."

---

## Shot 3 — Context Summaries, Alerts & Agent Recommendations (1:40 – 2:35)
**On Screen:** Click **`🚨 Logs, Alerts & Recommendations`**.
- Highlight **Property Activity Logs** (`Blue Ford F150 spotted at garage, 12:00.` and `visit #2 today` at `16:15`).
- Highlight **Cross-Frame Entity Recurrence** table (`blue Ford F150 -> Visits Today: 2`).
- Expand the **Alerts** and read **Agent Operational Recommendations**.

**Speak:**
> "In the Logs & Alerts tab, notice a key design detail in our **Context Manager**. Naive frame counters treat 6 consecutive frames of a parked truck as 6 separate visits. Instead, FlytGuard groups contiguous detections into a single **Visit Episode** and measures dwell duration. So the Blue Ford F150 at 12:00 counts as Visit 1, and when it re-enters at 16:15, it accurately triggers Visit 2 and a Medium repeat-entry alert.
>
> At 00:01, a person pacing at the main gate crosses our overnight dwell threshold, raising a **Critical** loitering alert recommending `ACTIVATE_SPOTLIGHT`. At 02:30, a fence intruder triggers `DISPATCH_SECURITY`, and battery dropping to 17.5% triggers a `RETURN_TO_DOCK` safety recommendation."

---

## Shot 4 — Real Uploaded Video Detection (YOLOX) + Frame Indexing & Follow-Up Q&A (2:35 – 3:45)
**On Screen:**
1. Click **`🔍 Frame-by-Frame Index Search`**: type `truck` or `Ford F150`, show matching frames with thumbnails and timestamps.
2. Click **`💬 Agent Follow-Up Q&A`**: click **`What objects were in the video?`**, **`Show all truck events`**, and **`Explain midnight alerts & actions`**.
3. *(Optional / Innovative Feature Highlight)* Switch sidebar **Input Source** to **`Upload Custom Video (MP4/AVI)`**, upload `17731511_1280_720_30fps.mp4`, keep **VLM Provider = `auto` (OpenCV YOLOX ONNX)**, click **`▶ Run Patrol Analysis`**, and show it detecting real parked and moving cars/trucks locally with zero API keys!

**Speak:**
> "Next, for our cross-domain indexing requirement, every analyzed frame is persisted in **SQLite with FTS5 full-text search**. Searching 'truck' returns the exact Garage and Main Gate frames with sub-millisecond latency.
>
> For our second bonus feature, the **LangChain Analyst Agent** exposes four grounded tools over this index so operators can ask follow-up questions like *'What objects were in the video?'* or *'Show all truck events'* and get exact frame citations.
>
> And beyond scripted simulations, FlytGuard also runs on real-world aerial footage: uploading this real parking-lot MP4 uses our local OpenCV DNN YOLOX detector in `auto` mode—or Gemini/Claude Vision when an API key is provided—to detect white, black, red, and silver vehicles with zero repeat-visit false alarms."

---

## Shot 5 — Scalability Test & Automated QA (3:45 – 4:30)
**On Screen:**
1. Click **`⚡ Scalability Test`**, set slider to **`2000`** frames (or **`5000`**), and click **`⚡ Run Scalability Benchmark`**.
2. Switch to PowerShell terminal and run:
   ```powershell
   $env:PYTHONPATH=".;.venv\Lib\site-packages"
   C:\Users\nkart\AppData\Roaming\uv\python\cpython-3.12.13-windows-x86_64-none\python.exe -m pytest tests/ -v
   ```

**Speak:**
> "Finally, here is our scalability stress test across 2,000 frames—the motion gate filters roughly 75% of redundant frames, batch indexing completes in tens of milliseconds, and FTS5 queries stay under one millisecond.
>
> And in the terminal, all 10 automated pytest cases pass, validating video generation, motion-gate heartbeats, FTS5 queries, midnight loitering alerts, quiet-patrol false-positive suppression, and end-to-end Q&A. Thank you for reviewing FlytGuard!"
