from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    redis_url: str = "redis://localhost:6379/0"
    upload_dir: Path = Path("./data/uploads")
    max_upload_mb: int = 20
    api_key_hashes: str = "" # comma-separated SHA-256 hex digests
    rate_limit_per_minute: int = 30

    @property
    def api_key_hash_set(self) -> set[str]:
        return {h.strip().lower() for h in self.api_key_hashes.split(",") if h.strip()}


settings = Settings()