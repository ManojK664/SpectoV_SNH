"""FastAPI application factory, CORS configuration, and health endpoints."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from causaltwin.api.routes import (
    benchmark_router,
    causal_router,
    datasets_router,
    recommend_router,
    simulate_router,
    stream_router,
)
from causaltwin.api.state import state_store
from causaltwin.config import settings
from causaltwin.data import list_scenarios


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Warm up default manufacturing preset on startup without blocking."""
    state_store.ensure_preset_loaded("smart_manufacturing", n_steps=settings.default_sample_count)
    yield


def create_app() -> FastAPI:
    """Create and configure the CausalTwin FastAPI application."""
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Causal Digital Twin AI engine for root-cause discovery, do()-calculus simulation, "
            "and minimum-cost failure intervention."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "*",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(datasets_router, prefix=settings.api_prefix)
    application.include_router(causal_router, prefix=settings.api_prefix)
    application.include_router(simulate_router, prefix=settings.api_prefix)
    application.include_router(recommend_router, prefix=settings.api_prefix)
    application.include_router(stream_router, prefix=settings.api_prefix)
    application.include_router(benchmark_router, prefix=settings.api_prefix)

    @application.get("/health", tags=["system"])
    def health_check() -> dict[str, str | int]:
        return {
            "status": "ok",
            "app": settings.app_name,
            "version": settings.app_version,
            "presets_available": len(list_scenarios()),
        }

    @application.get("/", tags=["system"])
    def root_info() -> dict[str, str]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs_url": "/docs",
            "api_prefix": settings.api_prefix,
        }

    return application


app = create_app()
