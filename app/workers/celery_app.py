from celery import Celery
from app.core.config import settings

celery_app = Celery(
    "forensics",
    broker=settings.redis_url,
    backend=settings.redis_url,
    include=["app.workers.tasks"],
)

celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    result_expires=3600,
    task_track_started=True,
    broker_connection_retry_on_startup=True,
)