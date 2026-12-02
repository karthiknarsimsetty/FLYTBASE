"""LangChain Security Analyst Agent with tool-grounded reasoning, summarization, and Q&A."""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from src.agent.tools import build_security_tools
from src.config import Settings
from src.indexing.frame_store import FrameIndexStore
from src.pipeline.context_manager import ContextManager
from src.schemas import SecurityAlert


ANALYST_SYSTEM_PROMPT = """You are FlytGuard, an autonomous Drone Security Analyst Agent monitoring a fixed property from a docked drone.
You have access to tools querying the frame-by-frame video index, entity recurrence memory, telemetry overview, and triggered security alerts.

Guidelines:
1. Always ground your answers in tool outputs (cite exact timestamps, zones, and frame IDs like F0028).
2. Distinguish between distinct visits (e.g., 'blue Ford F150 entered twice at 12:00 and 16:15') and continuous frame sequences.
3. Highlight critical nighttime threats (loitering, perimeter intrusion) and drone operational safety (low battery RTH) with concrete next actions.
4. Keep responses concise, factual, and immediately actionable for a property owner or security operator."""


def _ollama_reachable(base_url: str) -> bool:
    try:
        with httpx.Client(timeout=1.2) as client:
            r = client.get(f"{base_url.rstrip('/')}/api/tags")
            return r.status_code == 200
    except Exception:
        return False


def _resolve_chat_model(settings: Settings, override: str | None = None) -> tuple[str, Any | None]:
    """Return (provider_name, LangChain BaseChatModel | None)."""
    mode = (override or settings.llm_provider).lower()
    google_key = settings.google_api_key or os.getenv("GOOGLE_API_KEY")
    anthropic_key = settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")

    if mode == "simulated":
        return "simulated", None

    if mode == "gemini" or (mode == "auto" and google_key):
        if not google_key:
            raise ValueError("GOOGLE_API_KEY is required when llm_provider='gemini'.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return "gemini", ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=google_key,
            temperature=0.1,
        )

    if mode == "anthropic" or (mode == "auto" and anthropic_key):
        if not anthropic_key:
            raise ValueError("ANTHROPIC_API_KEY is required when llm_provider='anthropic'.")
        from langchain_anthropic import ChatAnthropic

        return "anthropic", ChatAnthropic(
            model=settings.anthropic_model,
            anthropic_api_key=anthropic_key,
            temperature=0.1,
        )

    if mode == "ollama" or (mode == "auto" and _ollama_reachable(settings.ollama_base_url)):
        from langchain_ollama import ChatOllama

        return "ollama", ChatOllama(
            model=settings.ollama_llm_model,
            base_url=settings.ollama_base_url,
            temperature=0.1,
        )

    return "simulated", None


class DroneSecurityAnalystAgent:
    """Orchestrates LangChain tool-calling agent + deterministic grounded fallback for Q&A and summaries."""

    def __init__(
        self,
        settings: Settings,
        index_store: FrameIndexStore,
        context_manager: ContextManager,
        patrol_id: str | None = None,
        llm_override: str | None = None,
    ) -> None:
        self.settings = settings
        self.index_store = index_store
        self.context_manager = context_manager
        self.patrol_id = patrol_id
        self.tools = build_security_tools(
            index_store=index_store,
            context_manager=context_manager,
            patrol_id=patrol_id,
        )
        self.provider_name, self._chat_model = _resolve_chat_model(settings, llm_override)
        self._graph = None
        if self._chat_model is not None:
            from langchain.agents import create_agent

            self._graph = create_agent(
                model=self._chat_model,
                tools=self.tools,
                system_prompt=ANALYST_SYSTEM_PROMPT,
            )

    def _run_llm_agent(self, prompt: str) -> str | None:
        if self._graph is None:
            return None
        try:
            result = self._graph.invoke({"messages": [{"role": "user", "content": prompt}]})
            messages = result.get("messages", [])
            if messages:
                content = messages[-1].content
                if isinstance(content, list):
                    return "\n".join(
                        part.get("text", str(part)) if isinstance(part, dict) else str(part)
                        for part in content
                    ).strip()
                return str(content).strip()
        except Exception:
            return None
        return None

    def generate_one_sentence_summary(
        self,
        total_frames: int,
        analyzed_frames: int,
        alerts: list[SecurityAlert],
    ) -> str:
        """Bonus Feature 1: Generate a crisp 1-sentence executive summary of the patrol video."""
        entities = self.context_manager.get_entity_summary()
        entity_phrases = []
        for info in entities.values():
            v = info["visits"]
            times_note = f" ({v}x)" if v > 1 else ""
            entity_phrases.append(f"{info['label']}{times_note}")

        if self._graph is not None:
            prompt = (
                f"Generate EXACTLY ONE concise sentence summarizing this drone security patrol "
                f"({analyzed_frames} keyframes analyzed out of {total_frames} total frames). "
                f"Entities observed: {', '.join(entity_phrases) or 'none'}. "
                f"Alerts triggered: {[a.title for a in alerts]}."
            )
            llm_out = self._run_llm_agent(prompt)
            if llm_out:
                return llm_out.split("\n")[0].strip()

        # Deterministic grounded 1-sentence summary
        if not entities and not alerts:
            return (
                f"Routine drone patrol across {total_frames} frames ({analyzed_frames} keyframes) "
                "completed with zero security anomalies or unauthorized objects detected."
            )
        obs_str = ", ".join(entity_phrases) if entity_phrases else "no recurring objects"
        crit_alerts = [a for a in alerts if a.severity.value in {"CRITICAL", "HIGH"}]
        alert_str = (
            f"triggering {len(alerts)} alerts including {crit_alerts[0].title.rstrip('.')}"
            if crit_alerts
            else f"with {len(alerts)} advisory alert(s)"
        )
        return (
            f"Over {total_frames} patrol frames ({analyzed_frames} keyframes analyzed), "
            f"the drone observed {obs_str}, {alert_str}."
        )

    def generate_recommendations(self, alerts: list[SecurityAlert]) -> list[str]:
        """Produce prioritized operational recommendations grounded in alerts & context."""
        if not alerts:
            return [
                "No anomalies detected; keep automated dock patrol schedule on standard cadence."
            ]

        recs: list[str] = []
        for a in sorted(
            alerts,
            key=lambda x: {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3, "INFO": 4}[
                x.severity.value
            ],
        ):
            frames_str = ", ".join(f"F{fid:04d}" for fid in a.evidence_frame_ids[:4])
            recs.append(
                f"[{a.severity.value}] {a.title} -> Execute {a.recommended_action.value} "
                f"at {a.zone.value} (evidence: {frames_str})."
            )
        return recs

    def answer_followup_question(self, question: str) -> str:
        """Bonus Feature 2: Answer operator follow-up questions grounded in indexed frames & context."""
        if self._graph is not None:
            llm_answer = self._run_llm_agent(question)
            if llm_answer:
                return llm_answer

        # Deterministic tool-grounded fallback (invokes the exact same LangChain tools!)
        q_lower = question.lower().strip()
        tool_map = {t.name: t for t in self.tools}

        entities_raw = tool_map["get_entity_recurrence_summary"].invoke({})
        alerts_raw = tool_map["get_security_alerts"].invoke({})
        overview_raw = tool_map["get_patrol_telemetry_overview"].invoke({})

        # 1. Alert / loitering / intrusion / safety questions
        if any(k in q_lower for k in ["alert", "loiter", "intrusion", "emergency", "battery", "recommend", "danger"]):
            alerts = json.loads(alerts_raw) if alerts_raw.startswith("[") else []
            if not alerts:
                return "No security or operational alerts were triggered during this patrol."
            lines = [f"Found {len(alerts)} alert(s):"]
            for a in alerts:
                lines.append(
                    f"- [{a['severity']}] {a['title']} (Rule: {a['rule_id']}, "
                    f"Action: {a['recommended_action']}, Frames: {a['evidence_frame_ids']})"
                )
            return "\n".join(lines)

        # 2. Object inventory questions ("What objects were in the video?")
        if any(k in q_lower for k in ["what object", "objects were", "what was seen", "summary", "everything"]):
            entities = json.loads(entities_raw) if entities_raw.startswith("[") else []
            if not entities:
                return "No objects (vehicles or people) were detected in the indexed frames."
            lines = ["Detected objects across the patrol:"]
            for e in entities:
                visits = e.get("visits", len(e.get("timestamps", [])))
                zones = ", ".join(e.get("zones", []))
                ts_list = ", ".join(e.get("timestamps", [])[:4])
                lines.append(
                    f"- {e['label']} ({e['object_type']}): seen {visits} time(s) at [{zones}] "
                    f"at [{ts_list}] (frames: {e.get('frame_ids', [])[:6]})"
                )
            return "\n".join(lines)

        # 3. Specific keyword / time / zone search ("show all truck events", "blue ford f150", "main gate")
        zone_match = None
        for z in ["MAIN_GATE", "GARAGE", "LOADING_BAY", "PERIMETER_NORTH", "COURTYARD", "DOCK"]:
            if z.lower().replace("_", " ") in q_lower or z.lower() in q_lower:
                zone_match = z
                break

        # Extract meaningful search keywords
        stop_words = {
            "show", "all", "the", "were", "what", "when", "where", "which", "was", "did",
            "any", "events", "event", "frames", "frame", "in", "at", "on", "of", "to", "a", "an",
            "video", "patrol", "find", "list", "get", "me", "for", "how", "many", "times",
        }
        tokens = [t for t in re.findall(r"[a-z0-9]+", q_lower) if t not in stop_words]
        # Map common synonyms like 'truck' -> 'truck OR f150'
        search_terms = list(tokens)
        if "truck" in search_terms and "f150" not in search_terms:
            search_terms.append("f150")
        if "car" in search_terms:
            search_terms.extend(["vehicle", "sedan"])
        query_str = " ".join(search_terms)

        frames_raw = tool_map["query_indexed_frames"].invoke(
            {"query": query_str, "zone": zone_match or "", "limit": 15}
        )
        if frames_raw.startswith("["):
            frames = json.loads(frames_raw)
            lines = [f"Found {len(frames)} matching indexed frame(s):"]
            for f in frames:
                lines.append(
                    f"- Frame {f['frame_id']:04d} ({f['timestamp']}) [{f['zone']}, alt={f['alt_m']}m]: "
                    f"{f['caption']}"
                )
            return "\n".join(lines)

        return (
            f"No exact frame matches for '{question}'. Patrol overview:\n{overview_raw}\n"
            f"Entities observed:\n{entities_raw}"
        )
