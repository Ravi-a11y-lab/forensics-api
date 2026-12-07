from fastapi.testclient import TestClient
from kombu.exceptions import OperationalError

from app.core.config import settings
from app.main import app
from app.workers.celery_app import celery_app
from app.workers.names import ANALYZE_TASK

client = TestClient(app, headers={"X-API-Key": "test-key"})
JPEG = b"\xff\xd8\xff\xe0" + b"x" * 100


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_non_media_rejected_415(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    r = client.post("/v1/analyses", files={"file": ("x.jpg", b"not an image")})
    assert r.status_code == 415
    assert list(tmp_path.iterdir()) == []


def test_upload_accepted_and_queued(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    monkeypatch.setattr(
        celery_app,
        "send_task",
        lambda name, args=None, task_id=None, **kw: calls.append((name, args, task_id)),
    )
    r = client.post("/v1/analyses", files={"file": ("a.jpg", JPEG)})
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "queued"
    assert len(body["sha256"]) == 64
    assert calls[0][0] == ANALYZE_TASK
    assert calls[0][2] == body["job_id"]
    assert (tmp_path / body["job_id"]).exists()


def test_too_large_rejected_413(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = client.post("/v1/analyses", files={"file": ("a.jpg", JPEG)})
    assert r.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_queue_down_returns_503_and_cleans_up(tmp_path, monkeypatch):
    def boom(*a, **kw):
        raise OperationalError("redis down")

    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    monkeypatch.setattr(celery_app, "send_task", boom)
    r = client.post("/v1/analyses", files={"file": ("a.jpg", JPEG)})
    assert r.status_code == 503
    assert list(tmp_path.iterdir()) == []