"""Pluggable Vision-Language Model (VLM) engine with structured security extraction."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from src.config import Settings
from src.schemas import DetectedObject, FrameInput, VLMFrameAnalysis


VLM_SYSTEM_PROMPT = """You are an onboard Vision-Language Analyst for a docked autonomous security drone.
Analyze the aerial/surveillance image alongside the provided drone telemetry.
Return ONLY valid JSON matching this exact schema:
{
  "caption": "concise 1-sentence description of what is visible and where",
  "scene_risk_hint": "normal | attention | high_risk",
  "objects": [
    {
      "object_type": "vehicle | person | package | animal | other",
      "label": "descriptive label e.g. 'blue Ford F150' or 'person in dark jacket'",
      "color": "color or null",
      "make_model": "make/model if vehicle else null",
      "activity": "entering | parked | idling | walking | loitering | prowling | unloading | present",
      "confidence": 0.0 to 1.0
    }
  ]
}
Be factual. If the scene is empty, return an empty objects array and say it is clear/empty."""


def _encode_image_b64(image_path: str) -> tuple[str, str]:
    path = Path(image_path)
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in {"jpg", "jpeg"} else "image/png"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return data, mime


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def _telemetry_context_str(frame: FrameInput) -> str:
    t = frame.telemetry
    return (
        f"Telemetry -> Time: {t.timestamp.strftime('%Y-%m-%d %H:%M:%S')}, "
        f"Zone: {t.zone.value}, Altitude: {t.alt_m:.1f}m, "
        f"DockState: {t.dock_state.value}, Battery: {t.battery_pct:.1f}%"
    )


class BaseVLMProvider(ABC):
    """Abstract interface for drone frame vision-language analyzers."""

    name: str = "base"

    @abstractmethod
    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        """Analyze one frame + telemetry and return structured VLMFrameAnalysis."""


class SimulatedVLMProvider(BaseVLMProvider):
    """Deterministic vision analyzer using simulated scene metadata + OpenCV visual heuristics.

    Works completely offline with zero GPU/API cost — ideal for unit tests, CI, and
    high-throughput scalability benchmarks, while still inspecting real pixel hues
    when an image exists without simulated_objects.
    """

    name = "simulated"

    def __init__(self) -> None:
        hog_cls = getattr(cv2, "HOGDescriptor", None)
        self._hog = None
        if hog_cls is not None:
            hog = hog_cls()
            detector_fn = getattr(cv2, "HOGDescriptor_getDefaultPeopleDetector", None)
            if detector_fn is not None:
                hog.setSVMDetector(detector_fn())
                self._hog = hog

    def _heuristic_cv_detect(self, image_path: str) -> tuple[str, list[DetectedObject]]:
        img = cv2.imread(image_path)
        if img is None:
            return "Unable to decode frame; scene nominal.", []

        h, w = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mean_v = float(hsv[:, :, 2].mean())
        lighting = "nighttime" if mean_v < 75 else "daylight"

        objects: list[DetectedObject] = []

        # 1. Strict high-saturation rectangular check (matches synthetic test trucks without false-triggering real video shadows/sky)
        roi_hsv = hsv[int(h * 0.25) :, :]
        blue_mask = cv2.inRange(roi_hsv, (98, 140, 100), (125, 255, 255))
        contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(h * w)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / frame_area
            if 0.004 <= ratio <= 0.08:
                _, _, bw, bh = cv2.boundingRect(cnt)
                aspect = bw / max(1, bh)
                solidity = area / max(1.0, float(bw * bh))
                if 1.2 <= aspect <= 3.0 and solidity >= 0.75:
                    objects.append(
                        DetectedObject(
                            object_type="vehicle",
                            label="blue pickup truck",
                            color="blue",
                            activity="present",
                            confidence=0.82,
                            canonical_signature="vehicle:blue_pickup_truck",
                        )
                    )
                    break

        # 2. Built-in OpenCV HOG pedestrian detector if available in cv2 build
        if self._hog is not None:
            resized = cv2.resize(img, (640, max(240, int(640 * h / max(1, w)))))
            rects, weights = self._hog.detectMultiScale(
                resized, winStride=(8, 8), padding=(8, 8), scale=1.08
            )
            if len(rects) > 0 and any(float(wt) > 0.6 for wt in weights):
                objects.append(
                    DetectedObject(
                        object_type="person",
                        label="person",
                        activity="walking",
                        confidence=0.78,
                        canonical_signature="person:detected_pedestrian",
                    )
                )

        desc = (
            f"{lighting.capitalize()} aerial view showing {', '.join(o.label for o in objects)}."
            if objects
            else f"{lighting.capitalize()} aerial view of clear property zone with no anomalies."
        )
        return desc, objects

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        t0 = time.perf_counter()
        telem = frame.telemetry

        if frame.simulated_scene_hint is not None:
            objs = [o.model_copy(deep=True) for o in frame.simulated_objects]
            caption = frame.simulated_scene_hint
        elif frame.image_path and Path(frame.image_path).exists():
            caption, objs = self._heuristic_cv_detect(frame.image_path)
        else:
            caption = f"Routine view of {telem.zone.value} at {telem.timestamp.strftime('%H:%M:%S')}."
            objs = []

        risk = "normal"
        if any(o.activity in {"loitering", "prowling", "climbing"} for o in objs):
            risk = "high_risk"
        elif objs and (telem.timestamp.hour >= 22 or telem.timestamp.hour < 5):
            risk = "attention"

        elapsed = (time.perf_counter() - t0) * 1000.0
        return VLMFrameAnalysis(
            frame_id=telem.frame_id,
            provider=self.name,
            caption=caption,
            objects=objs,
            scene_risk_hint=risk,
            latency_ms=round(elapsed, 3),
        )


class GeminiVLMProvider(BaseVLMProvider):
    """Multimodal Gemini Vision provider via google-genai / LangChain."""

    name = "gemini"

    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI

        self._HumanMessage = HumanMessage
        self._SystemMessage = SystemMessage
        self._llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.1,
        )
        self._fallback = SimulatedVLMProvider()

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            return self._fallback.analyze_frame(frame)

        t0 = time.perf_counter()
        b64, mime = _encode_image_b64(frame.image_path)
        msg = self._HumanMessage(
            content=[
                {"type": "text", "text": _telemetry_context_str(frame)},
                {"type": "image_url", "image_url": f"data:{mime};base64,{b64}"},
            ]
        )
        try:
            resp = self._llm.invoke([self._SystemMessage(content=VLM_SYSTEM_PROMPT), msg])
            parsed = _extract_json_block(str(resp.content))
            objs = [DetectedObject(**o) for o in parsed.get("objects", [])]
            elapsed = (time.perf_counter() - t0) * 1000.0
            return VLMFrameAnalysis(
                frame_id=frame.telemetry.frame_id,
                provider=self.name,
                caption=parsed.get("caption", "Scene analyzed."),
                objects=objs,
                scene_risk_hint=parsed.get("scene_risk_hint", "normal"),
                latency_ms=round(elapsed, 2),
            )
        except Exception as exc:
            fb = self._fallback.analyze_frame(frame)
            fb.raw_metadata["fallback_from"] = f"gemini:{exc}"
            return fb


class AnthropicVLMProvider(BaseVLMProvider):
    """Claude Vision provider via langchain-anthropic."""

    name = "anthropic"

    def __init__(self, api_key: str, model_name: str = "claude-3-5-sonnet-latest") -> None:
        from langchain_anthropic import ChatAnthropic
        from langchain_core.messages import HumanMessage, SystemMessage

        self._HumanMessage = HumanMessage
        self._SystemMessage = SystemMessage
        self._llm = ChatAnthropic(
            model=model_name,
            anthropic_api_key=api_key,
            temperature=0.1,
            max_tokens=512,
        )
        self._fallback = SimulatedVLMProvider()

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            return self._fallback.analyze_frame(frame)

        t0 = time.perf_counter()
        b64, mime = _encode_image_b64(frame.image_path)
        msg = self._HumanMessage(
            content=[
                {"type": "text", "text": _telemetry_context_str(frame)},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": b64},
                },
            ]
        )
        try:
            resp = self._llm.invoke([self._SystemMessage(content=VLM_SYSTEM_PROMPT), msg])
            parsed = _extract_json_block(str(resp.content))
            objs = [DetectedObject(**o) for o in parsed.get("objects", [])]
            elapsed = (time.perf_counter() - t0) * 1000.0
            return VLMFrameAnalysis(
                frame_id=frame.telemetry.frame_id,
                provider=self.name,
                caption=parsed.get("caption", "Scene analyzed."),
                objects=objs,
                scene_risk_hint=parsed.get("scene_risk_hint", "normal"),
                latency_ms=round(elapsed, 2),
            )
        except Exception as exc:
            fb = self._fallback.analyze_frame(frame)
            fb.raw_metadata["fallback_from"] = f"anthropic:{exc}"
            return fb


class OllamaVLMProvider(BaseVLMProvider):
    """Local multimodal VLM via Ollama (e.g., llava, qwen2.5vl, llama3.2-vision)."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model_name: str = "llava",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self._fallback = SimulatedVLMProvider()

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            return self._fallback.analyze_frame(frame)

        t0 = time.perf_counter()
        b64, _ = _encode_image_b64(frame.image_path)
        payload = {
            "model": self.model_name,
            "stream": False,
            "prompt": f"{VLM_SYSTEM_PROMPT}\n\n{_telemetry_context_str(frame)}",
            "images": [b64],
        }
        try:
            with httpx.Client(timeout=45.0) as client:
                r = client.post(f"{self.base_url}/api/generate", json=payload)
                r.raise_for_status()
                raw_text = r.json().get("response", "")
            parsed = _extract_json_block(raw_text)
            objs = [DetectedObject(**o) for o in parsed.get("objects", [])]
            elapsed = (time.perf_counter() - t0) * 1000.0
            return VLMFrameAnalysis(
                frame_id=frame.telemetry.frame_id,
                provider=self.name,
                caption=parsed.get("caption", raw_text[:180]),
                objects=objs,
                scene_risk_hint=parsed.get("scene_risk_hint", "normal"),
                latency_ms=round(elapsed, 2),
            )
        except Exception as exc:
            fb = self._fallback.analyze_frame(frame)
            fb.raw_metadata["fallback_from"] = f"ollama:{exc}"
            return fb


class HuggingFaceBLIPCLIPProvider(BaseVLMProvider):
    """Local HuggingFace BLIP (captioning) + CLIP (zero-shot security tagger).

    Requires optional dependencies (`uv sync --extra local-hf`).
    Demonstrates complementary fusion: BLIP generates natural captions while CLIP
    scores zero-shot security prompts ('person loitering', 'pickup truck', 'empty yard').
    """

    name = "huggingface"

    SECURITY_LABELS = [
        "an empty property courtyard or driveway",
        "a pickup truck or SUV",
        "a white delivery van",
        "a person walking or loitering near a gate",
        "a person near a perimeter fence at night",
    ]

    def __init__(
        self,
        caption_model: str = "Salesforce/blip-image-captioning-base",
        clip_model: str = "openai/clip-vit-base-patch32",
    ) -> None:
        from PIL import Image
        from transformers import (
            BlipForConditionalGeneration,
            BlipProcessor,
            CLIPModel,
            CLIPProcessor,
        )

        self._Image = Image
        self._blip_proc = BlipProcessor.from_pretrained(caption_model)
        self._blip_model = BlipForConditionalGeneration.from_pretrained(caption_model)
        self._clip_proc = CLIPProcessor.from_pretrained(clip_model)
        self._clip_model = CLIPModel.from_pretrained(clip_model)
        self._fallback = SimulatedVLMProvider()

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        if not frame.image_path or not Path(frame.image_path).exists():
            return self._fallback.analyze_frame(frame)

        t0 = time.perf_counter()
        image = self._Image.open(frame.image_path).convert("RGB")
        inputs = self._blip_proc(images=image, return_tensors="pt")
        out = self._blip_model.generate(**inputs, max_new_tokens=40)
        caption = self._blip_proc.decode(out[0], skip_special_tokens=True).strip()

        clip_inputs = self._clip_proc(
            text=self.SECURITY_LABELS, images=image, return_tensors="pt", padding=True
        )
        probs = self._clip_model(**clip_inputs).logits_per_image.softmax(dim=1)[0].tolist()
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        best_label = self.SECURITY_LABELS[best_idx]
        best_score = float(probs[best_idx])

        objects: list[DetectedObject] = []
        if "truck" in best_label or "truck" in caption.lower():
            objects.append(
                DetectedObject(
                    object_type="vehicle",
                    label="pickup truck",
                    activity="present",
                    confidence=round(best_score, 3),
                )
            )
        elif "van" in best_label or "van" in caption.lower():
            objects.append(
                DetectedObject(
                    object_type="vehicle",
                    label="delivery van",
                    activity="present",
                    confidence=round(best_score, 3),
                )
            )
        elif "person" in best_label or "person" in caption.lower():
            objects.append(
                DetectedObject(
                    object_type="person",
                    label="person",
                    activity="loitering" if "gate" in best_label else "prowling",
                    confidence=round(best_score, 3),
                )
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return VLMFrameAnalysis(
            frame_id=frame.telemetry.frame_id,
            provider=self.name,
            caption=f"{caption} (CLIP tag: {best_label}, {best_score:.2f})",
            objects=objects,
            scene_risk_hint="attention" if objects else "normal",
            latency_ms=round(elapsed, 2),
        )


class OpenCVYoloXProvider(BaseVLMProvider):
    """Local neural object detector using OpenCV DNN + YOLOX ONNX (80 COCO classes, zero PyTorch).

    Respects `simulated_scene_hint` when present on scripted scenarios, and runs real YOLOX
    inference + HSV paint-color tagging on arbitrary uploaded MP4/image frames.
    """

    name = "opencv-yolox"

    DEFAULT_MODEL_PATH = Path("data/models/object_detection_yolox_2022nov.onnx")
    COCO_SECURITY_CLASSES: dict[int, tuple[str, str]] = {
        0: ("person", "person"),
        1: ("vehicle", "bicycle"),
        2: ("vehicle", "car"),
        3: ("vehicle", "motorcycle"),
        5: ("vehicle", "bus"),
        7: ("vehicle", "truck"),
        16: ("animal", "dog"),
    }

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        conf_threshold: float = 0.40,
        nms_threshold: float = 0.48,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLOX ONNX model not found at {self.model_path}")
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold
        self._net = cv2.dnn.readNet(str(self.model_path))
        self._input_size = (640, 640)
        self._grids, self._strides_exp = self._build_anchors()
        self._fallback = SimulatedVLMProvider()

    @staticmethod
    def _build_anchors() -> tuple[np.ndarray, np.ndarray]:
        grids, strides_exp = [], []
        for s in (8, 16, 32):
            xv, yv = np.meshgrid(np.arange(640 // s), np.arange(640 // s))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides_exp.append(np.full((*g.shape[:2], 1), s))
        return np.concatenate(grids, 1), np.concatenate(strides_exp, 1)

    @staticmethod
    def _estimate_color(crop_bgr: np.ndarray) -> str | None:
        if crop_bgr.size == 0:
            return None
        h, w = crop_bgr.shape[:2]
        center = crop_bgr[int(h * 0.25) : max(1, int(h * 0.80)), int(w * 0.20) : max(1, int(w * 0.80))]
        if center.size == 0:
            center = crop_bgr
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        med_h, med_s, med_v = np.median(hsv.reshape(-1, 3), axis=0)
        if med_s < 42:
            if med_v >= 165:
                return "white"
            if med_v <= 68:
                return "black"
            return "silver"
        if med_h < 12 or med_h >= 165:
            return "red"
        if 95 <= med_h <= 132:
            return "blue"
        if 38 <= med_h <= 85:
            return "green"
        return None

    def analyze_frame(self, frame: FrameInput) -> VLMFrameAnalysis:
        if frame.simulated_scene_hint is not None:
            return self._fallback.analyze_frame(frame)
        if not frame.image_path or not Path(frame.image_path).exists():
            return self._fallback.analyze_frame(frame)

        t0 = time.perf_counter()
        img = cv2.imread(frame.image_path)
        if img is None:
            return self._fallback.analyze_frame(frame)

        ih, iw = img.shape[:2]
        padded = np.ones((640, 640, 3), dtype=np.float32) * 114.0
        ratio = min(640.0 / ih, 640.0 / iw)
        nw, nh = int(iw * ratio), int(ih * ratio)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        padded[:nh, :nw] = resized

        blob = np.transpose(padded, (2, 0, 1))[np.newaxis, :, :, :]
        self._net.setInput(blob)
        outs = self._net.forward(self._net.getUnconnectedOutLayersNames())
        dets = outs[0][0]
        dets[:, :2] = (dets[:, :2] + self._grids) * self._strides_exp
        dets[:, 2:4] = np.exp(dets[:, 2:4]) * self._strides_exp

        boxes = dets[:, :4].copy()
        boxes[:, 0] -= boxes[:, 2] / 2.0
        boxes[:, 1] -= boxes[:, 3] / 2.0
        scores = dets[:, 4:5] * dets[:, 5:]
        max_scores = np.amax(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        keep = cv2.dnn.NMSBoxesBatched(
            boxes.tolist(), max_scores.tolist(), class_ids.tolist(), self.conf_threshold, self.nms_threshold
        )

        # Group by (object_type, label) per frame while preserving counts for rich captions
        counts_by_label: dict[str, int] = {}
        best_obj_by_label: dict[str, DetectedObject] = {}
        for k in keep:
            idx = int(k)
            cls_id = int(class_ids[idx])
            if cls_id not in self.COCO_SECURITY_CLASSES:
                continue
            obj_type, cls_name = self.COCO_SECURITY_CLASSES[cls_id]
            conf = round(float(max_scores[idx]), 3)
            bx, by, bw, bh = boxes[idx] / ratio
            x1, y1 = max(0, int(bx)), max(0, int(by))
            x2, y2 = min(iw, int(bx + bw)), min(ih, int(by + bh))

            color = self._estimate_color(img[y1:y2, x1:x2]) if obj_type == "vehicle" else None
            label = f"{color} {cls_name}" if color else cls_name
            sig = f"{obj_type}:{label.replace(' ', '_')}"

            counts_by_label[label] = counts_by_label.get(label, 0) + 1
            prev = best_obj_by_label.get(label)
            if prev is None or conf > prev.confidence:
                best_obj_by_label[label] = DetectedObject(
                    object_type=obj_type,
                    label=label,
                    color=color,
                    activity="present",
                    confidence=conf,
                    canonical_signature=sig,
                )

        objects = list(best_obj_by_label.values())
        lighting = "Nighttime" if float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) < 75 else "Daylight"
        if counts_by_label:
            summary_parts = [
                f"{cnt} {lbl}{'s' if cnt > 1 and not lbl.endswith('s') else ''}"
                for lbl, cnt in counts_by_label.items()
            ]
            caption = (
                f"{lighting} aerial view at {frame.telemetry.zone.value.lower().replace('_', ' ')}: "
                f"detected {', '.join(summary_parts)}."
            )
        else:
            caption = f"{lighting} aerial view of {frame.telemetry.zone.value.lower().replace('_', ' ')} with no vehicles or people detected."

        risk = "normal"
        if any(o.object_type == "person" for o in objects) and (
            frame.telemetry.timestamp.hour >= 22 or frame.telemetry.timestamp.hour < 5
        ):
            risk = "attention"

        elapsed = (time.perf_counter() - t0) * 1000.0
        return VLMFrameAnalysis(
            frame_id=frame.telemetry.frame_id,
            provider=self.name,
            caption=caption,
            objects=objects,
            scene_risk_hint=risk,
            latency_ms=round(elapsed, 2),
        )


def _ollama_is_reachable(base_url: str) -> bool:
    try:
        with httpx.Client(timeout=1.2) as client:
            r = client.get(f"{base_url.rstrip('/')}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


def create_vlm_provider(settings: Settings, override: str | None = None) -> BaseVLMProvider:
    """Factory that resolves the requested or auto-detected VLM provider cleanly."""
    mode = (override or settings.vlm_provider).lower()
    google_key = settings.google_api_key or os.getenv("GOOGLE_API_KEY")
    anthropic_key = settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")

    if mode == "simulated":
        return SimulatedVLMProvider()
    if mode == "opencv-yolox":
        return OpenCVYoloXProvider()
    if mode == "gemini":
        if not google_key:
            raise ValueError("GOOGLE_API_KEY is required when vlm_provider='gemini'.")
        return GeminiVLMProvider(api_key=google_key, model_name=settings.gemini_model)
    if mode == "anthropic":
        if not anthropic_key:
            raise ValueError("ANTHROPIC_API_KEY is required when vlm_provider='anthropic'.")
        return AnthropicVLMProvider(api_key=anthropic_key, model_name=settings.anthropic_model)
    if mode == "ollama":
        return OllamaVLMProvider(
            base_url=settings.ollama_base_url, model_name=settings.ollama_vlm_model
        )
    if mode == "huggingface":
        return HuggingFaceBLIPCLIPProvider(
            caption_model=settings.hf_caption_model,
            clip_model=settings.hf_clip_model,
        )

    # Auto-resolution priority: Gemini -> Anthropic -> Local Ollama -> OpenCV YOLOX ONNX -> Simulated fallback
    if google_key:
        return GeminiVLMProvider(api_key=google_key, model_name=settings.gemini_model)
    if anthropic_key:
        return AnthropicVLMProvider(api_key=anthropic_key, model_name=settings.anthropic_model)
    if _ollama_is_reachable(settings.ollama_base_url):
        return OllamaVLMProvider(
            base_url=settings.ollama_base_url, model_name=settings.ollama_vlm_model
        )
    if OpenCVYoloXProvider.DEFAULT_MODEL_PATH.exists():
        return OpenCVYoloXProvider()
    return SimulatedVLMProvider()
