from fastapi import FastAPI

app = FastAPI(title="Night Watch API")


@app.get("/health", status_code=200)
def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}
