# Night Watch API

A FastAPI real-time bank fraud decision engine for **Night Watch**.

## Tech Stack

- **Python 3.12+**
- **FastAPI** — Web framework
- **Uvicorn** — ASGI server
- **Pydantic** — Data modeling & FastAPI integration
- **Pytest & HTTPX** — Automated API testing

## Setup

1. Create and activate a virtual environment (optional if using global Python 3.12+):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   # .\.venv\Scripts\Activate.ps1  # Windows PowerShell
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run Instructions

Start the API server with Uvicorn:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

For local development with auto-reload:

```bash
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Endpoints

- `GET /health` — Health check endpoint returning HTTP `200` with `{"status": "ok"}`.
- `POST /decide` — Synchronous fraud decision endpoint accepting a Night Watch event JSON payload and returning the decision response (or `400` / `409` / `422` structured error JSON).

## Testing

Run the full test suite with `pytest`:

```bash
pytest -v
```

## AI Tools Disclosure

This project was developed with the assistance of **Antigravity IDE** and **Gemini**.
