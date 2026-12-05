"""In-memory workspace registry caching datasets, causal graphs, and fitted SCMs."""

from dataclasses import dataclass, field

from causaltwin.causal import (
    InterventionOptimizer,
    StructuralCausalModel,
    discover_causal_graph,
    discover_dynamic_causal_timeline,
)
from causaltwin.data import list_scenarios, simulate_scenario
from causaltwin.schemas.causal import CausalGraphResponse, RecommendationResponse
from causaltwin.schemas.telemetry import SystemDataset


@dataclass
class CachedTwinEntry:
    """Cached artifacts for a loaded or simulated system dataset."""

    dataset: SystemDataset
    graph: CausalGraphResponse | None = None
    scm: StructuralCausalModel | None = None
    recommendations: RecommendationResponse | None = None
    timeline_cache: dict[tuple[int, int, int], list[CausalGraphResponse]] = field(
        default_factory=dict
    )


@dataclass
class TwinStateStore:
    """Thread-safe-friendly workspace cache for active digital twin sessions."""

    entries: dict[str, CachedTwinEntry] = field(default_factory=dict)

    def ensure_preset_loaded(
        self,
        dataset_id: str,
        n_steps: int = 400,
        seed: int = 42,
    ) -> CachedTwinEntry:
        """Return existing entry or simulate a registered preset on first access."""
        if dataset_id in self.entries:
            return self.entries[dataset_id]
        available = {s.dataset_id for s in list_scenarios()}
        if dataset_id not in available:
            raise KeyError(f"Dataset '{dataset_id}' not found")
        ds = simulate_scenario(dataset_id, n_steps=n_steps, seed=seed)
        entry = CachedTwinEntry(dataset=ds)
        self.entries[dataset_id] = entry
        return entry

    def store_dataset(self, dataset: SystemDataset) -> CachedTwinEntry:
        """Insert or replace a dataset and invalidate downstream cached models."""
        entry = CachedTwinEntry(dataset=dataset)
        self.entries[dataset.dataset_id] = entry
        return entry

    def get_or_discover_graph(
        self,
        dataset_id: str,
        window_start: int | None = None,
        window_end: int | None = None,
        max_lag: int = 2,
        compare_baseline: bool = True,
        force_refresh: bool = False,
    ) -> CausalGraphResponse:
        """Return cached full-window graph or compute windowed discovery."""
        entry = self.ensure_preset_loaded(dataset_id)
        is_default_window = window_start is None and window_end is None and max_lag == 2
        if is_default_window and entry.graph is not None and not force_refresh:
            return entry.graph

        graph = discover_causal_graph(
            entry.dataset,
            window_start=window_start,
            window_end=window_end,
            max_lag=max_lag,
            compare_baseline=compare_baseline,
        )
        if is_default_window:
            entry.graph = graph
            entry.scm = None
            entry.recommendations = None
        return graph

    def get_or_fit_scm(self, dataset_id: str) -> StructuralCausalModel:
        """Return cached fitted SCM or fit one over the discovered DAG."""
        entry = self.ensure_preset_loaded(dataset_id)
        if entry.scm is not None and entry.scm.is_fitted:
            return entry.scm
        graph = self.get_or_discover_graph(dataset_id)
        scm = StructuralCausalModel().fit(entry.dataset, graph=graph)
        entry.scm = scm
        return scm

    def get_or_recommend(
        self,
        dataset_id: str,
        target_threshold: float = 0.15,
        horizon_steps: int = 25,
        top_k: int = 4,
    ) -> RecommendationResponse:
        """Return cached recommendations or run Pareto intervention search."""
        entry = self.ensure_preset_loaded(dataset_id)
        if (
            entry.recommendations is not None
            and abs(entry.recommendations.target_threshold - target_threshold) < 1e-6
        ):
            return entry.recommendations

        graph = self.get_or_discover_graph(dataset_id)
        scm = self.get_or_fit_scm(dataset_id)
        rec = InterventionOptimizer(
            dataset=entry.dataset,
            scm=scm,
            graph=graph,
            target_threshold=target_threshold,
        ).recommend(horizon_steps=horizon_steps, top_k=top_k)
        entry.recommendations = rec
        return rec

    def get_or_timeline(
        self,
        dataset_id: str,
        window_size: int = 160,
        step_size: int = 80,
        max_lag: int = 2,
    ) -> list[CausalGraphResponse]:
        """Return cached sliding-window causal graphs or compute and cache them."""
        entry = self.ensure_preset_loaded(dataset_id)
        key = (window_size, step_size, max_lag)
        if key in entry.timeline_cache:
            return entry.timeline_cache[key]
        tl = discover_dynamic_causal_timeline(
            entry.dataset,
            window_size=window_size,
            step_size=step_size,
            max_lag=max_lag,
        )
        entry.timeline_cache[key] = tl
        return tl


state_store = TwinStateStore()
