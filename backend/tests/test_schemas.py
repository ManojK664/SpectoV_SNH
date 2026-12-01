"""Unit tests for telemetry and causal Pydantic schemas."""

import pytest
from pydantic import ValidationError

from causaltwin.schemas import InterventionSpec, VariableMetadata


def test_variable_metadata_rejects_inverted_bounds() -> None:
    with pytest.raises(ValidationError):
        VariableMetadata(
            name="temp",
            label="Temperature",
            controllable=True,
            min_bound=100.0,
            max_bound=50.0,
        )


def test_intervention_spec_requires_target_or_delta() -> None:
    with pytest.raises(ValidationError):
        InterventionSpec(variable="spindle_feed_rate")

    valid = InterventionSpec(variable="spindle_feed_rate", delta_pct=-7.0)
    assert valid.delta_pct == -7.0
