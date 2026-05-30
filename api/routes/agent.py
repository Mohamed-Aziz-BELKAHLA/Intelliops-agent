from fastapi import APIRouter, HTTPException

from api.schemas import ChatRequest, ChatResponse

router = APIRouter(prefix="/agent", tags=["agent"])

# Single shared agent — carries rolling conversation memory across requests.
_agent = None


def _get_agent():
    global _agent
    if _agent is None:
        from agents import OrchestratorAgent
        _agent = OrchestratorAgent()
    return _agent


def run_agent(query: str) -> str:
    return _get_agent().run(query)


# ---------------------------------------------------------------------------
# POST /agent/chat
# ---------------------------------------------------------------------------

@router.post("/chat", response_model=ChatResponse)
async def agent_chat(body: ChatRequest):
    """Send a natural-language query to the IntelliOps ReAct agent.

    The agent maintains a rolling conversation window (last 10 messages),
    so follow-up questions are supported within a session.
    """
    if not body.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    try:
        response = run_agent(body.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}")

    return ChatResponse(response=response)
