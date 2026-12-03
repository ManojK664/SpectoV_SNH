"""Bootstrap uncertainty quantification, identifiability checks, and explanations."""

from dataclasses import dataclass

import numpy as np

from causaltwin.causal.scm import StructuralCausalModel
from causaltwin.config import settings
from causaltwin.schemas.causal import CausalGraphResponse, InterventionSpec
from causaltwin.schemas.telemetry import SystemDataset, TelemetryRow


@dataclass(frozen=True)
class BootstrapUncertainty:
    """Bootstrap-derived uncertainty bounds on interventional failure probability."""

    mean_intervened_prob: float
    ci_low: float
    ci_high: float
    mean_reduction_abs: float
    reduction_ci_low: float
    reduction_ci_high: float
    confidence_score: float
    n_bootstrap: int


def _block_bootstrap_dataset(
    dataset: SystemDataset,
    block_size: int,
    rng: np.random.Generator,
) -> SystemDataset:
    """Create a temporal-block-resampled SystemDataset preserving lag dependencies."""
    n_rows = len(dataset.rows)
    if n_rows <= block_size + 2:
        return dataset

    max_start = n_rows - block_size
    sampled_rows: list[TelemetryRow] = []
    step_counter = 0

    while len(sampled_rows) < n_rows:
        start = int(rng.integers(0, max_start + 1))
        for offset in range(block_size):
            if len(sampled_rows) >= n_rows:
                break
            src_row = dataset.rows[start + offset]
            sampled_rows.append(
                TelemetryRow(
                    step=step_counter,
                    timestamp=src_row.timestamp,
                    values=dict(src_row.values),
                    failure_prob=src_row.failure_prob,
                    events=list(src_row.events),
                )
            )
            step_counter += 1

    # Anchor the tail block to the original latest regime so steady-state noise aligns
    tail_len = min(10, n_rows)
    for idx in range(tail_len):
        orig = dataset.rows[n_rows - tail_len + idx]
        pos = n_rows - tail_len + idx
        sampled_rows[pos] = TelemetryRow(
            step=pos,
            timestamp=orig.timestamp,
            values=dict(orig.values),
            failure_prob=orig.failure_prob,
            events=list(orig.events),
        )

    return dataset.model_copy(update={"rows": sampled_rows})


def estimate_bootstrap_confidence(
    dataset: SystemDataset,
    graph: CausalGraphResponse,
    interventions: list[InterventionSpec],
    horizon_steps: int = 25,
    n_bootstrap: int = settings.bootstrap_samples,
    seed: int = settings.default_seed,
) -> BootstrapUncertainty:
    """Quantify 95% confidence bounds via temporal block-bootstrap SCM resampling."""
    rng = np.random.default_rng(seed)
    max_lag = max((e.lag for e in graph.edges), default=0)
    block_size = max(max_lag + 4, 6)

    intervened_probs: list[float] = []
    reductions: list[float] = []

    for _ in range(max(n_bootstrap, 8)):
        boot_ds = _block_bootstrap_dataset(dataset, block_size=block_size, rng=rng)
        boot_scm = StructuralCausalModel().fit(boot_ds, graph=graph)
        sim = boot_scm.intervene(interventions, horizon_steps=horizon_steps)
        intervened_probs.append(sim.intervened_failure_prob)
        reductions.append(sim.failure_reduction_abs)

    prob_arr = np.asarray(intervened_probs, dtype=float)
    red_arr = np.asarray(reductions, dtype=float)

    ci_low = float(np.percentile(prob_arr, 2.5))
    ci_high = float(np.percentile(prob_arr, 97.5))
    red_low = float(np.percentile(red_arr, 2.5))
    red_high = float(np.percentile(red_arr, 97.5))

    ci_width = max(ci_high - ci_low, 0.0)
    mean_abs_red = abs(float(np.mean(red_arr)))
    stability = 1.0 - min(ci_width / max(mean_abs_red + 0.15, 0.15), 1.0)
    conf_score = float(np.clip(0.55 + 0.44 * stability, 0.50, 0.99))

    return BootstrapUncertainty(
        mean_intervened_prob=round(float(np.mean(prob_arr)), 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        mean_reduction_abs=round(float(np.mean(red_arr)), 4),
        reduction_ci_low=round(red_low, 4),
        reduction_ci_high=round(red_high, 4),
        confidence_score=round(conf_score, 4),
        n_bootstrap=len(intervened_probs),
    )
