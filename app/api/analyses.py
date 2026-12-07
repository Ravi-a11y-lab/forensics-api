from celery.result import AsyncResult
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from kombu.exceptions import OperationalError
from app.api.deps import enforce_rate_limit
from app.core.config import settings
from app.schemas.analysis import (
    AnalysisCreated,
    AnalysisResult,
    AnalysisStatus,
    JobStatus,
)
from app.services.storage import (
    FileTooLargeError,
    UnsupportedMediaError,
    save_upload,
)
from app.workers.celery_app import celery_app
from app.workers.names import ANALYZE_TASK

router = APIRouter(
    prefix="/v1/analyses", 
    tags=["analyses"],
    dependencies=[Depends(enforce_rate_limit)],
    )


@router.post("", response_model=AnalysisCreated, status_code=202)
async def create_analysis(file: UploadFile = File(...)):
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        saved = await save_upload(file, settings.upload_dir, max_bytes)
    except UnsupportedMediaError:
        raise HTTPException(status_code=415, detail="Unsupported file type")
    except FileTooLargeError:
        raise HTTPException(status_code=413, detail="File too large")

    try:
        celery_app.send_task(
            ANALYZE_TASK,
            args=[saved.job_id, str(saved.path), saved.sha256, saved.media_type],
            task_id=saved.job_id,
        )
    except OperationalError:
        saved.path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail="Queue unavailable, retry later")

    return AnalysisCreated(
        job_id=saved.job_id, sha256=saved.sha256, status=JobStatus.queued
    )


@router.get("/{job_id}", response_model=AnalysisStatus)
def get_analysis(job_id: str):
    res = AsyncResult(job_id, app=celery_app)
    if res.state == "SUCCESS":
        return AnalysisStatus(
            job_id=job_id,
            status=JobStatus.done,
            result=AnalysisResult(**res.result),
        )
    if res.state == "FAILURE":
        return AnalysisStatus(job_id=job_id, status=JobStatus.failed)
    if res.state == "STARTED":
        return AnalysisStatus(job_id=job_id, status=JobStatus.processing)
    return AnalysisStatus(job_id=job_id, status=JobStatus.queued)