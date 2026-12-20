"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SurfInspect API"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
    ]

    database_url: str = f"sqlite:///{(BACKEND_ROOT / 'data' / 'surfinspect.db').as_posix()}"
    storage_dir: str = str(BACKEND_ROOT / "data" / "storage")
    max_upload_mb: int = 20
    allowed_extensions: list[str] = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

    models_registry_path: str = str(BACKEND_ROOT / "models_registry.yaml")
    surfinspect_legacy_root: str = str((BACKEND_ROOT.parent.parent / "SurfInspect").resolve())
    surfinspect_model_repo: str | None = None
    surfinspect_autoencoder_repo: str | None = None
    default_device: str = "auto"

    default_review_conf_thresh: float = 0.50
    max_batch_size: int = 100

    auth_enabled: bool = False
    jwt_secret_key: str = "change-this-secret-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    default_admin_username: str = "admin"
    default_admin_password: str = "admin123"

    @property
    def storage_path(self) -> Path:
        return Path(self.storage_dir).resolve()

    @property
    def registry_path(self) -> Path:
        path = Path(self.models_registry_path)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        return path.resolve()

    @property
    def legacy_root_path(self) -> Path:
        path = Path(self.surfinspect_legacy_root)
        if not path.is_absolute():
            path = BACKEND_ROOT / path
        return path.resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
