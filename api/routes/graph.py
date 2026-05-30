from fastapi import APIRouter, HTTPException

from api.schemas import ComponentRiskResponse, EngineGraphResponse

router = APIRouter(prefix="/graph", tags=["graph"])


# ---------------------------------------------------------------------------
# GET /graph/engine/{engine_id}
# ---------------------------------------------------------------------------

@router.get("/engine/{engine_id}", response_model=EngineGraphResponse)
async def engine_neighbors(engine_id: int):
    """Return the Neo4j topology for one engine: sensors, components, and alerts."""
    try:
        from graph.queries import get_engine_neighbors
        result = get_engine_neighbors(engine_id)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Knowledge graph unavailable: {exc}")

    if "not found" in result.lower():
        raise HTTPException(status_code=404, detail=result)

    return EngineGraphResponse(engine_id=engine_id, result=result)


# ---------------------------------------------------------------------------
# GET /graph/components/risk
# ---------------------------------------------------------------------------

@router.get("/components/risk", response_model=ComponentRiskResponse)
async def component_risk_map():
    """Return components ranked by fleet-wide alert count from Neo4j."""
    try:
        from graph.queries import get_component_risk_map
        result = get_component_risk_map()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Knowledge graph unavailable: {exc}")

    return ComponentRiskResponse(result=result)
