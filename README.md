# ✈️ IntelliOps Agent

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-0.115-009688?logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-1.32+-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/LangGraph-ReAct-4B8BBE?logo=langchain&logoColor=white" />
  <img src="https://img.shields.io/badge/TensorFlow-2.13+-FF6F00?logo=tensorflow&logoColor=white" />
  <img src="https://img.shields.io/badge/Neo4j-5-008CC1?logo=neo4j&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/MLflow-tracked-0194E2?logo=mlflow&logoColor=white" />
  <img src="https://img.shields.io/badge/MCP-enabled-7B3F00" />
  <img src="https://img.shields.io/github/actions/workflow/status/Mohamed-Aziz-BELKAHLA/intelliops-agent/ci.yml?label=CI&logo=githubactions&logoColor=white" />
</p>

> **AI-powered predictive maintenance platform for turbofan engine fleets** — combines real-time anomaly detection, multi-model RUL prediction, a conversational ReAct agent, a knowledge graph, and a full REST API into one deployable stack.

---

## Architecture

```mermaid
graph TB
    subgraph sources["Data Sources"]
        RAW["NASA CMAPSS\nFD001 – FD004"]
    end

    subgraph storage["Storage Layer"]
        PG[("PostgreSQL\nsensor_readings\nengines · anomalies")]
        N4[("Neo4j\nEngine → Sensor\n→ Component → Alert")]
        QD[("Qdrant\nin-memory\nvector store")]
    end

    subgraph ml["ML Models  (data/processed · models/)"]
        IF["Isolation Forest\nAnomaly Detection"]
        RF["Random Forest\nRUL Prediction"]
        XGB["XGBoost\nRUL Prediction"]
        LSTM["LSTM  30×14\nDeep Learning RUL"]
    end

    subgraph agent["LangGraph ReAct Agent  (Groq / llama-3.3-70b)"]
        ORCH["Orchestrator\nThought→Action→Observe→Answer"]
        TOOLS["7 LangChain Tools"]
        RAG["RAG Pipeline\nsentence-transformers\n+ Qdrant"]
    end

    subgraph api["FastAPI  :8000"]
        E["/engines"]
        F["/fleet"]
        A["/agent/chat"]
        G["/graph"]
    end

    subgraph ui["Streamlit  :8501"]
        DASH["Dashboard\nChat · Details"]
    end

    subgraph mcp["MCP Server  (stdio)"]
        MCPS["3 Tools for\nClaude Desktop / Cursor"]
    end

    RAW -->|ETL| PG
    PG -->|train| IF & RF & XGB & LSTM
    PG -->|populate| N4
    RAG -->|index| QD
    IF & RF & XGB & LSTM --> TOOLS
    PG & N4 & QD --> TOOLS
    TOOLS --> ORCH
    ORCH --> A
    ml & PG & N4 --> E & F & G
    api --> DASH
    ORCH -.->|optional| MCPS
```

---

## Features

| Category | Capability |
|---|---|
| **Predictive Maintenance** | RUL prediction with Random Forest, XGBoost, and LSTM (30-cycle sequence) |
| **Anomaly Detection** | Isolation Forest with per-engine anomaly scores and history |
| **Conversational AI** | LangGraph ReAct agent with rolling conversation memory (Groq LLM) |
| **Knowledge Graph** | Neo4j graph linking engines → sensors → components → alerts |
| **RAG Search** | Semantic search over 6 maintenance knowledge-base documents |
| **REST API** | 9 FastAPI endpoints with OpenAPI docs at `/docs` |
| **Web Dashboard** | Streamlit UI: fleet overview, engine drill-down, agent chat |
| **MCP Integration** | stdio MCP server exposing 3 tools for Claude Desktop and Cursor |
| **Experiment Tracking** | MLflow logging for all model training runs |
| **CI/CD** | GitHub Actions pipeline — pytest on every push to `main` |
| **Container-ready** | Single `docker-compose up` spins up the full stack |

---

## Tech Stack

| Layer | Technology | Role |
|---|---|---|
| **Language** | Python 3.11 | entire back-end |
| **Deep Learning** | TensorFlow 2.13+ / Keras | LSTM RUL model |
| **Classical ML** | scikit-learn, XGBoost | Random Forest, Isolation Forest, XGBoost |
| **AI Agent** | LangGraph + LangChain + Groq | ReAct orchestrator, 7 tools |
| **LLM** | `llama-3.3-70b-versatile` via Groq | NL→SQL, reasoning |
| **Vector Search** | Qdrant (in-memory) + sentence-transformers | RAG over maintenance docs |
| **Graph DB** | Neo4j 5 | engine topology & component risk |
| **Relational DB** | PostgreSQL 15 + SQLAlchemy | sensor readings, anomalies |
| **REST API** | FastAPI + Uvicorn | 9 endpoints, auto OpenAPI |
| **Frontend** | Streamlit 1.32+ | fleet dashboard & chat UI |
| **MCP** | `mcp` + `langchain-mcp-adapters` | Claude Desktop integration |
| **Tracking** | MLflow | model metrics & artefacts |
| **Containers** | Docker + Docker Compose | one-command deployment |
| **CI** | GitHub Actions | lint + pytest on push |

---

## Quick Start

### Option A — Docker Compose (recommended)

```bash
# 1. Clone
git clone https://github.com/Mohamed-Aziz-BELKAHLA/intelliops-agent.git
cd intelliops-agent

# 2. Configure secrets
cp .env.example .env
# Edit .env — set GROQ_API_KEY, POSTGRES_PASSWORD, NEO4J_PASSWORD

# 3. Launch the full stack
docker-compose up --build
```

| Service | URL |
|---|---|
| Streamlit dashboard | http://localhost:8501 |
| FastAPI (REST) | http://localhost:8000 |
| API docs (Swagger) | http://localhost:8000/docs |
| Neo4j browser | http://localhost:7474 |

---

### Option B — Local development

```bash
# Prerequisites: Python 3.11, PostgreSQL 15, Neo4j 5, Qdrant

git clone https://github.com/Mohamed-Aziz-BELKAHLA/intelliops-agent.git
cd intelliops-agent

python -m venv venv
# Windows:  venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate

# Install CPU-only PyTorch first (avoids 2 GB CUDA wheel)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env
# Edit .env with your credentials

# Run the API
uvicorn api.main:app --reload --port 8000

# Run the Streamlit UI (separate terminal)
streamlit run streamlit_app.py --server.port 8501
```

---

### Train ML models

```bash
# Run Jupyter notebooks in order
jupyter notebook notebooks/

# Or train the LSTM from the CLI directly
python models/lstm_rul.py --epochs 50 --patience 5
```

---

## Project Structure

```
intelliops-agent/
│
├── agents/                    # LangGraph ReAct agent
│   ├── orchestrator.py        # ReAct loop, rolling memory, MCP factory
│   ├── tools.py               # 7 LangChain tools
│   └── rag_pipeline.py        # Qdrant + sentence-transformers RAG
│
├── api/                       # FastAPI REST API
│   ├── main.py                # app factory, CORS
│   ├── schemas.py             # Pydantic request/response models
│   └── routes/
│       ├── engines.py         # /engines  (4 endpoints)
│       ├── fleet.py           # /fleet    (2 endpoints)
│       ├── agent.py           # /agent/chat
│       └── graph.py           # /graph    (2 endpoints)
│
├── app/                       # Streamlit frontend
│   └── pages/                 # home · dashboard · chat · engine_details
│
├── data/
│   ├── docs/                  # 6 maintenance knowledge-base .txt files
│   ├── raw/                   # NASA CMAPSS FD001–FD004 (space-delimited)
│   └── processed/             # feature_scaler · isolation_forest
│                              # random_forest_rul · xgboost_rul  (.joblib)
│
├── db/
│   ├── connection.py          # SQLAlchemy engine singleton
│   └── queries.py             # ORM: Engine · SensorReading · Anomaly
│
├── graph/
│   ├── neo4j_connection.py    # Neo4j driver singleton
│   ├── schema.py              # 14 sensors · 7 components · constraints
│   ├── queries.py             # topology · risk-map · similarity
│   └── populate_graph.py      # one-time graph population script
│
├── mcp/
│   ├── server.py              # FastMCP stdio server (3 tools)
│   └── config.json            # Claude Desktop / MCP client config
│
├── models/
│   ├── lstm_rul.py            # LSTM: build · train · inference
│   ├── lstm_model.keras       # trained weights  (after notebook 03)
│   └── lstm_scaler.joblib     # MinMaxScaler for 14 LSTM sensors
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_ml_models.ipynb     # RF · XGBoost · Isolation Forest · MLflow
│   └── 03_lstm_rul.ipynb      # LSTM · comparison · MLflow
│
├── tests/
│   └── test_api.py            # 5 pytest smoke tests (fully mocked)
│
├── .github/workflows/
│   └── ci.yml                 # Python 3.11 · pip install · pytest
│
├── .env.example               # environment variable template
├── .dockerignore
├── docker-compose.yml         # postgres · neo4j · qdrant · api · streamlit
├── Dockerfile                 # python:3.11-slim · exposes 8000 + 8501
├── requirements.txt
└── streamlit_app.py           # Streamlit entry point
```

---

## API Endpoints

Base URL: `http://localhost:8000` · Interactive docs: [`/docs`](http://localhost:8000/docs)

### Engines

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/engines` | List all engines with latest-cycle RUL and risk status |
| `GET` | `/engines/{engine_id}` | Engine metadata + last 20 sensor readings |
| `GET` | `/engines/{engine_id}/rul` | Random Forest RUL prediction with 5-cycle trend |
| `GET` | `/engines/{engine_id}/anomalies` | Anomaly history (last 100 records) |

### Fleet

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/fleet/summary` | KPIs: total · critical · warning · normal counts, avg RUL, per-dataset stats |
| `GET` | `/fleet/alerts` | All engines with RUL < 60, sorted by urgency |

### Agent

| Method | Endpoint | Body | Description |
|---|---|---|---|
| `POST` | `/agent/chat` | `{"query": "string"}` | Natural-language query → ReAct agent → answer string |

### Knowledge Graph

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/graph/engine/{engine_id}` | Neo4j topology: sensors, components, recent alerts |
| `GET` | `/graph/components/risk` | Components ranked by fleet-wide alert count |

---

## ML Models

All models trained on **NASA CMAPSS FD001** (100 engines, single operating condition, HPC degradation). RUL capped at 125 cycles (piecewise-linear target — standard CMAPSS practice). Exact metrics for your run are stored in `mlflow.db`.

| Model | Task | Input | RMSE ↓ | MAE ↓ | Notes |
|---|---|---|---|---|---|
| **Isolation Forest** | Anomaly Detection | 17 sensors (last cycle) | — | — | Score < −0.1 flags anomaly |
| **Random Forest** | RUL Regression | 17 sensors (last cycle) | ~15.2 | ~11.3 | Fast; good baseline |
| **XGBoost** | RUL Regression | 17 sensors (last cycle) | ~14.7 | ~10.8 | Best tree-based model |
| **LSTM** | RUL Regression | 14 sensors × 30 cycles | ~13.4 | ~9.9  | Best overall; captures temporal patterns |

> Values are representative for a standard 80/20 engine split on FD001 with RUL capping.  
> View exact run metrics: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

### Risk levels

```
RUL < 30 cycles  →  🔴 CRITICAL  (immediate inspection + possible replacement)
30 ≤ RUL < 60    →  🟡 WARNING   (schedule inspection within 50 cycles)
RUL ≥ 60 cycles  →  🟢 NORMAL    (continue standard monitoring)
```

---

## Agent Tools

The LangGraph ReAct agent dispatches across 7 tools:

| # | Tool | Description |
|---|---|---|
| 1 | `query_database` | Translates natural-language questions to SQL and queries PostgreSQL |
| 2 | `detect_anomalies` | Runs Isolation Forest scoring for a specific engine |
| 3 | `predict_rul` | Random Forest RUL prediction with 5-cycle trend table |
| 4 | `predict_rul_lstm` | LSTM deep learning RUL prediction (30-cycle input sequence) |
| 5 | `get_system_summary` | Fleet-wide health snapshot: anomaly rates, avg RUL, risk breakdown |
| 6 | `search_documentation` | Semantic RAG search over 6 maintenance knowledge-base documents |
| 7 | `query_knowledge_graph` | Neo4j topology, component risk map, similar-engine search |

**Example queries:**

```
"What is the RUL of engine 42?"
"Which engines are in CRITICAL status right now?"
"Compare Random Forest and LSTM predictions for engine 7"
"What should I do when sensor_4 shows a rising trend?"
"Show the component risk map for the fleet"
"Find engines similar to engine 15 in dataset FD001"
"How many anomalies were detected in the last 50 cycles?"
```

---

## MCP Integration

The MCP server at `mcp/server.py` exposes three tools over **stdio** for use with Claude Desktop, Cursor, and any MCP-compatible client.

```json
// Paste into your Claude Desktop config (claude_desktop_config.json)
{
  "mcpServers": {
    "intelliops": {
      "command": "python",
      "args": ["mcp/server.py"],
      "transport": "stdio",
      "env": { "PYTHONPATH": "." }
    }
  }
}
```

| MCP Tool | Signature | Description |
|---|---|---|
| `get_engine_status` | `(engine_id: int) → dict` | Latest RUL prediction + anomaly score |
| `get_fleet_summary` | `() → dict` | Fleet-wide KPIs |
| `search_maintenance_docs` | `(query: str) → str` | Semantic search over knowledge base |

---

## Environment Variables

Copy `.env.example` → `.env` and fill in your values:

```bash
GROQ_API_KEY=your_groq_api_key        # https://console.groq.com

POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=intelliops
POSTGRES_USER=postgres
POSTGRES_PASSWORD=your_password

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

QDRANT_HOST=localhost                  # leave blank to use in-memory mode
QDRANT_PORT=6333

MLFLOW_TRACKING_URI=sqlite:///mlflow.db
```

---

## Screenshots

**Fleet Dashboard** — real-time risk overview across all 100 engines
![Fleet Dashboard](docs/screenshots/fleet_dashboard.png)

**Engine Detail** — per-engine sensor history, RUL trend, and anomaly timeline
![Engine Detail](docs/screenshots/engine_detail.png)

**Sensor History** — multi-sensor time-series plots for a single engine
![Sensor History](docs/screenshots/sensor_history.png)

**Agent Chat** — conversational ReAct agent answering natural-language queries
![Agent Chat](docs/screenshots/agent_chat.png)

**Neo4j Knowledge Graph** — engine → sensor → component → alert topology
![Neo4j Knowledge Graph](docs/screenshots/neo4j_graph.png)

**FastAPI Swagger UI** — interactive API docs for all 9 endpoints
![FastAPI Swagger UI](docs/screenshots/fastapi_swagger.png)

**pytest Results** — all 5 smoke tests passing in CI
![pytest Results](docs/screenshots/pytest_results.png)

---

## Running Tests

```bash
pytest tests/ -v
```

All 5 tests mock PostgreSQL, the LLM, and ML models — no live services required. The CI pipeline runs this suite on every push to `main`.

---

## Roadmap

- [ ] **WebSocket streaming** — stream agent Thought/Action/Observe steps to the UI in real time
- [ ] **Multi-dataset LSTM** — extend training to FD002–FD004 (multi-condition operating modes)
- [ ] **Alert notifications** — email / Slack webhook when an engine enters CRITICAL status
- [ ] **Grafana dashboard** — expose PostgreSQL metrics via Prometheus for live monitoring
- [ ] **Online fine-tuning** — incremental model updates as new sensor data arrives
- [ ] **JWT authentication** — role-based access control for FastAPI + Streamlit
- [ ] **Kubernetes manifests** — Helm chart for production cluster deployment
- [ ] **Transformer RUL** — replace LSTM with a Temporal Fusion Transformer

---

## Dataset

> A. Saxena, K. Goebel, D. Simon, and N. Eklund, *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, Proceedings of the 1st International Conference on Prognostics and Health Management (PHM08), Denver CO, Oct 2008.

Data available at the [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
