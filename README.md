# ThreatLens AI

ThreatLens AI is an AI-powered cybersecurity threat detection and incident analysis platform combining unsupervised anomaly detection (Scikit-learn Isolation Forest) with LLM-assisted incident triage (Groq) behind a FastAPI backend and an interactive Streamlit + Plotly dashboard.

> **Project Status:** Initialized project scaffold. Core application modules, ML pipelines, datasets, and evaluation benchmarks have not been implemented yet.

## Technology Stack

- **Language:** Python
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **Dashboard & Visualization:** Streamlit, Plotly
- **Machine Learning & Data Processing:** Scikit-learn (Isolation Forest), Pandas, NumPy, Joblib
- **LLM Integration:** Groq Python SDK
- **Persistence:** SQLite (via Python's built-in `sqlite3`)
- **Testing:** Pytest

## Planned Architecture

```
Security Logs / Telemetry
        │
        ▼
  Ingestion & Feature Engineering (src/ingestion/ — Pandas, NumPy)
        │
        ▼
  Anomaly Detection (src/ml/ — Scikit-learn Isolation Forest)
        │
        ▼
  Incident Triage & Explanation (src/llm/ — Groq LLM)
        │
        ▼
  Persistence & API (src/db/, src/services/, src/api/ — SQLite, FastAPI)
        │
        ▼
  Analyst Dashboard (dashboard/ — Streamlit, Plotly)
```

## Project Structure

```text
ThreatLens_AI/
├── .env.example              # Environment variable placeholders
├── .gitignore                # Git ignore rules for secrets, artifacts, and caches
├── README.md                 # Project documentation
├── pytest.ini                # Pytest configuration
├── requirements.txt          # Python dependencies
├── src/
│   ├── __init__.py
│   ├── api/                  # FastAPI app, middleware, and route handlers
│   │   ├── __init__.py
│   │   └── routes/
│   │       └── __init__.py
│   ├── core/                 # Settings, logging, and shared exceptions
│   │   └── __init__.py
│   ├── db/                   # SQLite connection and repository layer
│   │   └── __init__.py
│   ├── ingestion/            # Log parsing and feature extraction
│   │   └── __init__.py
│   ├── ml/                   # Isolation Forest training and inference
│   │   └── __init__.py
│   ├── llm/                  # Groq LLM client and incident analysis prompts
│   │   └── __init__.py
│   └── services/             # End-to-end orchestration services
│       └── __init__.py
├── dashboard/                # Streamlit UI
│   ├── __init__.py
│   ├── components/           # Reusable Plotly charts and UI widgets
│   │   └── __init__.py
│   └── pages/                # Multi-page analyst views
│       └── __init__.py
├── tests/                    # Automated test suite
│   ├── __init__.py
│   ├── unit/
│   │   └── __init__.py
│   └── integration/
│       └── __init__.py
├── data/
│   ├── raw/                  # Raw input datasets (gitignored)
│   └── processed/            # Processed feature datasets (gitignored)
├── models/                   # Saved ML model artifacts (gitignored)
└── logs/                     # Application runtime logs (gitignored)
```

## Getting Started

1. **Create and activate a virtual environment**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   ```powershell
   Copy-Item .env.example .env
   ```

   Update `.env` with your `GROQ_API_KEY`, `GROQ_MODEL`, and local runtime settings. Never commit `.env` to version control.

## Security Notes

- API keys and credentials must only be stored in `.env` (or environment variables), which is excluded in `.gitignore`.
- Local SQLite databases (`*.db`), raw/processed datasets, logs, and serialized models are excluded from version control by default.
