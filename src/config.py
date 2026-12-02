"""Configuration management for FlytGuard Drone Security Analyst Agent."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


ProviderMode = Literal["auto", "gemini", "anthropic", "ollama", "huggingface", "opencv-yolox", "simulated"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provider selection
    vlm_provider: ProviderMode = Field(default="auto", alias="FLYTGUARD_VLM_PROVIDER")
    llm_provider: ProviderMode = Field(default="auto", alias="FLYTGUARD_LLM_PROVIDER")

    # Cloud API keys & models
    google_api_key: str | None = Field(default=None, alias="GOOGLE_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="FLYTGUARD_GEMINI_MODEL")

    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(
        default="claude-3-5-sonnet-latest", alias="FLYTGUARD_ANTHROPIC_MODEL"
    )

    # Local Ollama
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_vlm_model: str = Field(default="llava", alias="FLYTGUARD_OLLAMA_VLM_MODEL")
    ollama_llm_model: str = Field(default="llama3.2", alias="FLYTGUARD_OLLAMA_LLM_MODEL")

    # Local HuggingFace (optional extra)
    hf_caption_model: str = Field(
        default="Salesforce/blip-image-captioning-base",
        alias="FLYTGUARD_HF_CAPTION_MODEL",
    )
    hf_clip_model: str = Field(
        default="openai/clip-vit-base-patch32",
        alias="FLYTGUARD_HF_CLIP_MODEL",
    )

    # Storage & directories
    db_path: Path = Field(default=Path("data/db/flytguard.db"), alias="FLYTGUARD_DB_PATH")
    generated_dir: Path = Field(default=Path("data/generated"))

    # Security & pipeline thresholds
    curfew_start_hour: int = Field(default=22, alias="FLYTGUARD_CURFEW_START_HOUR")
    curfew_end_hour: int = Field(default=5, alias="FLYTGUARD_CURFEW_END_HOUR")
    loitering_threshold_sec: float = Field(
        default=30.0, alias="FLYTGUARD_LOITERING_THRESHOLD_SEC"
    )
    motion_diff_threshold: float = Field(
        default=0.015, alias="FLYTGUARD_MOTION_DIFF_THRESHOLD"
    )
    heartbeat_interval_frames: int = Field(
        default=10, alias="FLYTGUARD_HEARTBEAT_INTERVAL_FRAMES"
    )
    low_battery_threshold_pct: float = Field(default=20.0)
    high_altitude_threshold_m: float = Field(default=50.0)


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
