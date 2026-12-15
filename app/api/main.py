"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, collections, documents, evaluation, health
from app.api.routes import settings as settings_route
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.init_db import init_database

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    cfg = get_settings()
    configure_logging(cfg.log_level)
    logger.info("Starting %s v%s...", cfg.app_name, cfg.app_version)
    init_database()
    yield
    logger.info("Shutting down %s.", cfg.app_name)


def create_app() -> FastAPI:
    cfg = get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-oriented Retrieval-Augmented Generation platform with pgvector, "
            "hybrid search, RRF, cross-encoder reranking, grounded citations, and RAGAS evaluation."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(collections.router)
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.include_router(evaluation.router)
    app.include_router(settings_route.router)

    return app


app = create_app()
