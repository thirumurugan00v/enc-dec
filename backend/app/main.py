"""FastAPI application entrypoint for TranslitAI."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.core.logging_config import setup_logging
from app.services.model_registry import ModelRegistry
from app.services.transliteration_service import TransliterationService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the TranslitAI FastAPI application."""
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        logger.info("Starting %s backend (env=%s)", cfg.app_name, cfg.app_env)
        registry = ModelRegistry(
            models_dir=cfg.resolved_models_dir,
            preferred_device=cfg.model_device,
        )
        registry.load_all()
        app.state.settings = cfg
        app.state.model_registry = registry
        app.state.transliteration_service = TransliterationService(
            registry=registry,
            max_input_length=cfg.max_input_length,
            max_batch_size=cfg.max_batch_size,
            default_beam_size=cfg.default_beam_size,
        )
        yield
        logger.info("Shutting down %s backend", cfg.app_name)

    app = FastAPI(
        title="TranslitAI API",
        description=(
            "Neural transliteration API powered by a custom PyTorch "
            "character-level Encoder–Decoder Transformer trained on AI4Bharat Aksharantar."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    @app.get("/", tags=["Root"])
    def root() -> dict[str, str]:
        return {
            "service": cfg.app_name,
            "docs": "/docs",
            "health": "/api/health",
        }

    return app


app = create_app()
