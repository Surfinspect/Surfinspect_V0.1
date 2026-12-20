<<<<<<< HEAD
# Surfinspect_V0.1
Automated steel-surface defect inspection platform with a modular FastAPI backend, React + Vite UI, dual supervised/anomaly pipelines, analytics, and PDF/CSV/JSON   │ reporting.
=======
# SurfInspect V0.1 — Web Interface & FastAPI Backend

Modular, future-proof web platform for automated steel-surface defect inspection.

## Architecture

- **`backend/`** — FastAPI + Uvicorn + Pydantic v2 + SQLAlchemy 2.0 + ReportLab.
  - Config-driven model catalog (`backend/models_registry.yaml`) with graceful `unavailable` states when PyTorch, checkpoints, or sibling repos are missing.
  - Deterministic `demo_supervised_v1` and `demo_anomaly_v1` adapters (Pillow-only) so the pipeline works out of the box without GPU weights.
  - Read-only bridge adapters (`model_a1_resnet_fpn`, `model_b1_autoencoder`) for the legacy `../SurfInspect/inference` module.
  - SQLite by default (`backend/data/surfinspect.db`); swap `DATABASE_URL` in `backend/.env` to PostgreSQL for multi-user deployment.
  - Optional Admin + Operator JWT authentication and RBAC (`AUTH_ENABLED=true`).
  - Automated **PDF (ReportLab), CSV, and JSON** report generation and download.
- **`frontend/`** — React 19 + Vite 6 single-page app proxying `/api/v1` to FastAPI.
  - Views: Overview, New inspection (single/batch/folder + live SSE progress), Inspection results (optical lightbox, multi-layer overlays, side-by-side model compare, human verification sign-off, exports), Inspection history, Analytics, Reports, Models, and Admin Users (when auth is enabled).

## Quick Start

### 1. Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env             # edit secrets if enabling auth
uvicorn app.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 2. Frontend

```bash
cd frontend
cp .env.example .env             # optional
npm install
npm run dev
```

Open `http://localhost:5173`.

### 3. Enable Admin / Operator Login

Update `backend/.env` with a strong secret (at least 32 characters for HS256):

```env
AUTH_ENABLED=true
JWT_SECRET_KEY=replace-with-a-long-random-secret-key-at-least-32-chars
DEFAULT_ADMIN_USERNAME=admin
DEFAULT_ADMIN_PASSWORD=your-strong-admin-password
```

Restart FastAPI — it seeds the initial admin account on first startup, and the frontend gates all routes behind Sign in.

### 4. Run Tests & Build

```bash
# Backend
cd backend && pytest -v

# Frontend
cd frontend && npm run build
```

## Plugging In Future Models

1. Subclass `BaseModelAdapter` in `backend/app/ml/adapters/`.
2. Declare `capabilities()` (`bounding_boxes`, `segmentation_mask`, `anomaly_score`, `anomaly_heatmap`, `gradcam`, `uncertainty`) and `params_schema()`.
3. Register the adapter in `backend/models_registry.yaml` and click **Reload adapter** in the Models view (or restart FastAPI).

## Repository Layout

```text
.
├── .github/workflows/ci.yml      # Pytest + Vite build CI
├── .gitattributes                # Consistent LF line endings across OSes
├── .gitignore                    # Excludes .env, .venv, node_modules, data/, weights
├── backend/                      # FastAPI service, DB models, ML adapters, tests
└── frontend/                     # React 19 + Vite web UI
```
>>>>>>> 0cad9a1 (Initial commit: SurfInspect V0.1 FastAPI backend and React UI)
