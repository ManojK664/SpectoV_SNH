"""What-if do()-intervention and counterfactual replay API routes."""

from fastapi import APIRouter, HTTPException

from causaltwin.api.state import state_store
from causaltwin.causal import build_causal_narrative, check_backdoor_identifiability
from causaltwin.schemas import SimulationRequest, SimulationResponse

router = APIRouter(prefix="/simulate", tags=["simulation"])


@router.post("/intervene", response_model=SimulationResponse)
def simulate_intervention(payload: SimulationRequest) -> SimulationResponse:
    """Apply do(X = x) graph surgery and simulate downstream steady-state effects."""
    try:
        graph = state_store.get_or_discover_graph(payload.dataset_id)
        scm = state_store.get_or_fit_scm(payload.dataset_id)
        sim = scm.intervene(
            interventions=payload.interventions,
            horizon_steps=payload.horizon_steps,
            reference_step=payload.reference_step,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    identifiable = all(
        check_backdoor_identifiability(graph, spec.variable).identifiable
        for spec in payload.interventions
    )
    narrative = build_causal_narrative(graph=graph, sim=sim)
    return sim.model_copy(update={"identifiable": identifiable, "explanation": narrative})


@router.post("/counterfactual", response_model=SimulationResponse)
def simulate_counterfactual(payload: SimulationRequest) -> SimulationResponse:
    """Run Pearl's 3-step Abduction -> Action -> Prediction counterfactual replay."""
    try:
        graph = state_store.get_or_discover_graph(payload.dataset_id)
        scm = state_store.get_or_fit_scm(payload.dataset_id)
        sim = scm.counterfactual(
            interventions=payload.interventions,
            horizon_steps=payload.horizon_steps,
            reference_step=payload.reference_step,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    identifiable = all(
        check_backdoor_identifiability(graph, spec.variable).identifiable
        for spec in payload.interventions
    )
    narrative = build_causal_narrative(graph=graph, sim=sim)
    return sim.model_copy(update={"identifiable": identifiable, "explanation": narrative})
