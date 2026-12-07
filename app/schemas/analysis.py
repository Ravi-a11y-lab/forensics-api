from enum import Enum

from pydantic import BaseModel, Field


class JobStatus(str, Enum):
    queued = "queued"
    processing = "processing"
    done = "done"
    failed = "failed"


class RiskTier(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    review = "review"


class AnalysisCreated(BaseModel):
    job_id: str
    sha256: str = Field(min_length=64, max_length=64)
    status: JobStatus


class AnalysisResult(BaseModel):
    risk_tier: RiskTier
    reason_codes: list[str] = Field(default_factory=list)


class AnalysisStatus(BaseModel):
    job_id: str
    status: JobStatus
    result: AnalysisResult | None = None