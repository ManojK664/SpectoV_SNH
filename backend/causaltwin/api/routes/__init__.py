"""FastAPI route modules for CausalTwin."""

from causaltwin.api.routes.causal import router as causal_router
from causaltwin.api.routes.datasets import router as datasets_router
from causaltwin.api.routes.simulate import router as simulate_router

__all__ = ["causal_router", "datasets_router", "simulate_router"]
