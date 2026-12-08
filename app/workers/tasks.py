from pathlib import Path

from app.ml.registry import get_image_detector
from app.services.pipeline import analyze_file
from app.workers.celery_app import celery_app
from app.workers.names import ANALYZE_TASK


@celery_app.task(name=ANALYZE_TASK)
def analyze(job_id: str, path: str, sha256: str, media_type: str) -> dict:
    file_path = Path(path)
    outcome = analyze_file(
        file_path, sha256, media_type, image_detector=get_image_detector()
    )
    # Biometric data: delete the raw upload as soon as analysis is finished.
    # Not reached if analyze_file raises, so a failed job keeps its file for retry.
    file_path.unlink(missing_ok=True)
    return {"risk_tier": outcome.risk_tier, "reason_codes": outcome.reason_codes}