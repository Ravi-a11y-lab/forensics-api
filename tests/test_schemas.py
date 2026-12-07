import pytest
from pydantic import ValidationError

from app.schemas.analysis import (
    AnalysisCreated,
    AnalysisResult,
    AnalysisStatus,
    JobStatus,
)


def test_created_ok():
    m = AnalysisCreated(job_id="abc", sha256="a" * 64, status="queued")
    assert m.status is JobStatus.queued


def test_bad_sha_rejected():
    with pytest.raises(ValidationError):
        AnalysisCreated(job_id="abc", sha256="short", status="queued")


def test_unknown_status_rejected():
    with pytest.raises(ValidationError):
        AnalysisStatus(job_id="abc", status="exploded")


def test_result_defaults_to_none():
    m = AnalysisStatus(job_id="abc", status="queued")
    assert m.result is None


def test_no_raw_score_field():
    assert "score" not in AnalysisResult.model_fields