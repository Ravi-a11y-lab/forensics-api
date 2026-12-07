from fastapi import FastAPI

from app.api.analyses import router as analyses_router

app = FastAPI(title="Deepfake Forensics API", version="0.1.0")
app.include_router(analyses_router)


@app.get("/health")
def health():
    return {"status": "ok"}