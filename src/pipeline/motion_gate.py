"""Adaptive motion and telemetry keyframe gating for drone video streams."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.schemas import FrameInput, MotionGateDecision, ZoneType


class MotionKeyframeGate:
    """Filters redundant static frames before expensive VLM inference.

    Always passes:
    - The first frame of a patrol
    - Frames where the drone transitions to a new property zone
    - Frames exceeding visual motion delta (pixel-diff after blur to ignore sensor noise)
    - Periodic heartbeat frames (to catch stationary anomalies like parked vehicles or packages)
    - Frames with critical telemetry changes (e.g., low battery or high-priority hover)
    """

    def __init__(
        self,
        diff_threshold: float = 0.015,
        heartbeat_interval: int = 10,
        high_priority_zones: set[ZoneType] | None = None,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.heartbeat_interval = max(1, heartbeat_interval)
        self.high_priority_zones = high_priority_zones or {
            ZoneType.MAIN_GATE,
            ZoneType.PERIMETER_NORTH,
        }
        self._prev_gray: np.ndarray | None = None
        self._prev_zone: ZoneType | None = None
        self._frames_since_analyzed: int = 0
        self._prev_scene_hint: str | None = None

    def reset(self) -> None:
        """Reset stateful frame buffers between independent patrols."""
        self._prev_gray = None
        self._prev_zone = None
        self._frames_since_analyzed = 0
        self._prev_scene_hint = None

    def _compute_image_diff(self, image_path: str | None) -> float | None:
        if not image_path or not Path(image_path).exists():
            return None
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        # Crop top 32px HUD strip so timestamp text ticks don't trigger false motion!
        if img.shape[0] > 40:
            img = img[32:, :]
        small = cv2.resize(img, (160, 120))
        blurred = cv2.GaussianBlur(small, (5, 5), 0)

        if self._prev_gray is None:
            self._prev_gray = blurred
            return 1.0

        delta = cv2.absdiff(self._prev_gray, blurred)
        _, thresh = cv2.threshold(delta, 22, 255, cv2.THRESH_BINARY)
        diff_ratio = float(np.count_nonzero(thresh)) / float(thresh.size)
        self._prev_gray = blurred
        return diff_ratio

    def evaluate(self, frame: FrameInput) -> MotionGateDecision:
        """Decide whether a frame warrants VLM inference."""
        telem = frame.telemetry
        fid = telem.frame_id
        diff_score = self._compute_image_diff(frame.image_path)

        reason: str | None = None

        if self._prev_zone is None:
            reason = "initial_frame"
        elif telem.zone != self._prev_zone:
            reason = f"zone_transition:{self._prev_zone.value}->{telem.zone.value}"
        elif telem.battery_pct < 20.0:
            reason = "low_battery_telemetry"
        elif diff_score is not None and diff_score >= self.diff_threshold:
            reason = f"visual_motion:{diff_score:.4f}"
        elif (
            diff_score is None
            and frame.simulated_scene_hint != self._prev_scene_hint
        ):
            reason = "scene_change_simulated"
        elif (self._frames_since_analyzed + 1) >= self.heartbeat_interval:
            reason = "periodic_heartbeat"
        elif (
            telem.zone in self.high_priority_zones
            and (self._frames_since_analyzed + 1) >= max(2, self.heartbeat_interval // 3)
        ):
            reason = f"priority_zone_cadence:{telem.zone.value}"

        self._prev_zone = telem.zone
        self._prev_scene_hint = frame.simulated_scene_hint

        if reason is not None:
            self._frames_since_analyzed = 0
            return MotionGateDecision(
                frame_id=fid,
                should_analyze=True,
                reason=reason,
                diff_score=round(diff_score or 0.0, 5),
            )

        self._frames_since_analyzed += 1
        return MotionGateDecision(
            frame_id=fid,
            should_analyze=False,
            reason="static_scene_skipped",
            diff_score=round(diff_score or 0.0, 5),
        )
