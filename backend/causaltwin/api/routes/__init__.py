"""FastAPI route modules for CausalTwin."""

from causaltwin.api.routes.benchmark import router as benchmark_router
from causaltwin.api.routes.causal import router as causal_router
from causaltwin.api.routes.datasets import router as datasets_router
from causaltwin.api.routes.recommend import router as recommend_router
from causaltwin.api.routes.simulate import router as simulate_router
from causaltwin.api.routes.stream import router as stream_router

__all__ = [
    "benchmark_router",
    "causal_router",
    "datasets_router",
    "recommend_router",
    "simulate_router",
    "stream_router",
]
