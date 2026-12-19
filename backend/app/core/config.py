"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is 3 levels above backend/app/core/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Runtime settings for the TranslitAI FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TranslitAI"
    app_env: str = "development"
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    log_level: str = "INFO"

    models_dir: str = Field(
        default="models",
        validation_alias=AliasChoices("MODEL_DIR", "MODELS_DIR"),
    )
    datasets_dir: str = "datasets"

    model_device: str = "auto"  # "auto", "cpu", "cuda"
    max_input_length: int = 512
    max_batch_size: int = 32
    default_decoding_method: str = "beam"
    default_beam_size: int = 4

    aksharantar_tam_url: str = (
        "https://huggingface.co/datasets/ai4bharat/Aksharantar/resolve/main/tam.zip"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["http://localhost:5173"]

    @property
    def resolved_models_dir(self) -> Path:
        p = Path(self.models_dir)
        if p.is_absolute():
            return p
        root_candidate = PROJECT_ROOT / p
        if (root_candidate / "multilingual_transformer.pt").is_file() or (
            root_candidate / "tamil_transformer.pt"
        ).is_file():
            return root_candidate
        backend_candidate = Path(__file__).resolve().parents[2] / p
        if backend_candidate.is_dir():
            return backend_candidate
        return root_candidate

    @property
    def resolved_datasets_dir(self) -> Path:
        p = Path(self.datasets_dir)
        return p if p.is_absolute() else PROJECT_ROOT / p


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
