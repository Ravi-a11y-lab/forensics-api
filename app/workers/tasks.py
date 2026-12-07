import time

from app.workers.celery_app import celery_app
from app.workers.names import ANALYZE_TASK


@celery_app.task(name=ANALYZE_TASK)
def analyze(job_id: str, path: str, sha256: str, media_type: str) -> dict:
    # Placeholder: real preprocessing and model inference come in later steps.
    time.sleep(2)
    return {"risk_tier": "review", "reason_codes": ["model_not_implemented"]}