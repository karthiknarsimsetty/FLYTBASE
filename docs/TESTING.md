# Testing & QA Documentation — FlytGuard

## 1. Test Strategy
Our QA suite (`tests/`) validates correctness across four layers:
1. **Unit Tests:** Motion gate filtering, off-by-one heartbeat cadence, SQLite + FTS5 indexing, episode merging vs. multi-visit counting, and deterministic curfew/safety rules.
2. **Dynamic Input & External Video Tests:** Verifies both scripted scenario generation (`daily_patrol`, `midnight_emergency`, `quiet_baseline`) and arbitrary external MP4 round-trip frame extraction + telemetry pairing (`test_load_external_video_roundtrip`).
3. **False-Positive Suppression (Baseline Test):** Ensures a routine empty daytime patrol triggers **zero** alerts and skips >=75% of static frames (`test_quiet_baseline_has_zero_false_positives`).
4. **End-to-End Agent & Scalability Benchmark:** Verifies 1-sentence summarization, follow-up Q&A accuracy, OpenCV pixel-hue fallback without scene hints, and throughput scaling from 500 to 5,000 frames.

---

## 2. Automated Test Cases (`pytest tests/ -v`)
| Test File | Test Case | What It Verifies |
|---|---|---|
| `tests/test_simulation.py` | `test_generate_daily_patrol_creates_video_frames_and_telemetry` | Renders 42 frames, valid `.mp4` video, and 42 JSONL telemetry packets |
| `tests/test_simulation.py` | `test_load_external_video_roundtrip` | Reads external MP4 via OpenCV and pairs sampled frames with patrol telemetry |
| `tests/test_motion_gate.py` | `test_motion_gate_skips_static_frames_and_triggers_heartbeat` | Skips static frames and fires `periodic_heartbeat` on exact interval |
| `tests/test_motion_gate.py` | `test_motion_gate_triggers_on_visual_motion_zone_change_and_low_battery` | Passes visual motion (`>=1.5%`), zone transitions, and `battery < 20%` |
| `tests/test_indexing.py` | `test_index_and_query_by_object_zone_and_time` | FTS5 search (`query="truck"`), zone/type filtering, and ISO timestamp range filtering |
| `tests/test_alert_and_context.py` | `test_truck_logged_and_repeat_entry_detected` | Logs `"Blue Ford F150 spotted at garage, 12:00."` and triggers `REPEAT_VEHICLE_ENTRY` on 2nd visit at `16:15` |
| `tests/test_alert_and_context.py` | `test_midnight_loitering_and_low_battery_alerts` | Triggers `CRITICAL` `NIGHT_LOITERING` at `00:01` (`ACTIVATE_SPOTLIGHT`) & `DRONE_LOW_BATTERY` (`RETURN_TO_DOCK`) |
| `tests/test_agent_and_e2e.py` | `test_end_to_end_daily_patrol_and_bonus_features` | Full pipeline + 1-sentence summary + Q&A (`"What objects..."`, `"Show all truck events"`, `"midnight alerts"`) |
| `tests/test_agent_and_e2e.py` | `test_quiet_baseline_has_zero_false_positives` | Confirms 0 alerts, 0 logs, >=75% frame skip rate on empty patrol |
| `tests/test_agent_and_e2e.py` | `test_simulated_vlm_opencv_pixel_fallback_without_hints` | Strips simulated hints and verifies OpenCV HSV detector spots the blue truck pixels |

**Latest Verification Run:** `10 passed in 4.27s`

---

## 3. Scalability Benchmark Results (`tests/benchmark_scalability.py`)
Measured in offline simulated VLM mode (isolating Motion Gate + Context Manager + Alert Engine + SQLite FTS5 batch indexing overhead):

| Total Frames | Keyframes Analyzed | Motion Gate Reduction | Total Time (ms) | Throughput (fps) | FTS5 Query Latency (ms) |
|---:|---:|---:|---:|---:|---:|
| 500 | 125 | 75.0% | 11.55 | 43,290 | 0.391 |
| 1,000 | 242 | 75.8% | 20.17 | 49,579 | 0.340 |
| 2,000 | 487 | 75.6% | 24.12 | 82,919 | 0.638 |
| 5,000 | 1,223 | 75.5% | 57.73 | 86,610 | 0.559 |

![Scalability Benchmark](diagrams/scalability_benchmark.png)
