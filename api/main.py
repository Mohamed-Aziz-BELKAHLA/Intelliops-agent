from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import engines, fleet, agent, graph

app = FastAPI(
    title="IntelliOps API",
    description="Predictive-maintenance REST API for turbofan engine monitoring",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(engines.router)
app.include_router(fleet.router)
app.include_router(agent.router)
app.include_router(graph.router)


@app.get("/", tags=["health"])
async def root():
    return {"status": "ok", "service": "IntelliOps API"}
