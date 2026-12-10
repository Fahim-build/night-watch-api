# Night Watch API

A FastAPI backend service for the Night Watch system.

## Tech Stack

- **Python 3.12+**
- **FastAPI** — Web framework and OpenAPI schema generation
- **Uvicorn** — ASGI server
- **Pydantic** — Data validation and serialization
- **Pytest & HTTPX** — Automated API testing

## Setup

1. Create and activate a virtual environment (optional if using a global Python 3.12+ environment):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

## Run Instructions

Start the development server with Uvicorn:

```powershell
uvicorn main:app --reload
```

The API will be available at `http://127.0.0.1:8000`.

### Endpoints

- `GET /health` — Health check endpoint returning HTTP `200` with `{"status": "ok"}`.

## Testing

Run tests with `pytest` once test files are added:

```powershell
pytest
```

## AI Tools Disclosure

This project was developed with the assistance of **Antigravity IDE** and **Gemini**.
