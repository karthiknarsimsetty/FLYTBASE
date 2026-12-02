# Feature Specification — FlytGuard Drone Security Analyst Agent

## 1. Value Proposition to Property Owners
Commercial warehouses, logistics yards, and residential estates using **docked autonomous drones** generate hours of aerial video and telemetry every day. Reviewing raw footage manually is slow, reactive, and error-prone.

**FlytGuard** transforms raw drone video and telemetry into **proactive, searchable property intelligence**:
- **Automated 24/7 Threat Detection:** Immediately flags high-risk behavior (e.g., midnight loitering at the main gate, perimeter fence intrusions) with recommended drone/security actions.
- **Cross-Patrol Pattern Memory:** Remembers recurring entities across flights (e.g., *"Blue Ford F150 entered twice today — 12:00 at Garage, 16:15 at Main Gate"*).
- **Instant Auditability & Natural-Language Q&A:** Indexes every analyzed frame by timestamp, zone, and object so property owners can search *"show all truck events"* or ask *"What objects were in the video?"* in seconds.

---

## 2. Target User Personas
1. **Property Owner / Facility Manager:** Needs concise daily summaries, verifiable logs, and instant search without watching hours of footage.
2. **Remote Security Operator (SOC):** Needs real-time prioritized alerts (`CRITICAL` -> `LOW`) paired with actionable drone commands (`ACTIVATE_SPOTLIGHT`, `HOVER_AND_ZOOM`, `RETURN_TO_DOCK`).

---

## 3. Key Requirements
1. **Synchronized Telemetry + Video Ingestion & Adaptive Filtering**
   - Ingest paired aerial video frames (MP4/PNG) and telemetry (`timestamp`, `lat/lon`, `alt_m`, `zone`, `battery_pct`, `dock_state`).
   - Filter static/redundant frames via an Adaptive Motion & Telemetry Gate while preserving periodic heartbeats and zone-transition coverage (~70–75% compute/API cost reduction).
2. **Temporal Context & Real-Time Rule-Based Alerting**
   - Group contiguous frames into **Visit Episodes** to measure accurate dwell duration and distinguish *one 30-second visit* from *multiple separate entries* in a day.
   - Trigger deterministic, deduplicated alerts for overnight loitering, perimeter breaches, repeat vehicle entries, after-hours vehicles, and drone safety (`battery_pct < 20%`).
3. **Cross-Domain Frame Indexing & Agentic Q&A (with Bonus Capabilities)**
   - Persist every analyzed frame into SQLite + FTS5 full-text search, queryable by time window, zone, object type, or keyword.
   - Provide a LangChain Security Analyst Agent capable of **1-sentence patrol summarization** and **interactive follow-up Q&A** grounded in indexed evidence.

---

## 4. Assumptions & Questioned Premises
- **Premise questioned:** *Should every frame hit a VLM?* **No.** At 30 FPS, 24h patrols produce >2.5M frames. Motion + zone + heartbeat gating cuts VLM calls by ~75% without missing anomalies.
- **Premise questioned:** *Does per-frame captioning equal security reasoning?* **No.** "Loitering" and "entered twice today" are temporal properties requiring stateful episode tracking across frames.
- **Premise questioned:** *Can a single VLM fit all deployments?* **No.** Cloud VLMs (Gemini/Claude) offer rich reasoning, local Ollama/BLIP+CLIP offer data privacy, and deterministic OpenCV/Simulated mode guarantees reproducible testing and zero-cost scalability benchmarks.
