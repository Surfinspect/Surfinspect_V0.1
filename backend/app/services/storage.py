"""Local artifact storage backend (swappable to S3/MinIO later)."""

from __future__ import annotations

import uuid
from pathlib import Path


class StorageError(ValueError):
    """Raised on invalid or unsafe storage keys."""


class LocalStorageBackend:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("uploads", "outputs", "reports"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    def resolve_key(self, key: str) -> Path:
        candidate = (self.root / key).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise StorageError("Invalid storage key.") from exc
        return candidate

    def save_bytes(self, category: str, extension: str, data: bytes) -> str:
        safe_ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        safe_category = category.strip("/").split("/")[0]
        if safe_category not in ("uploads", "outputs", "reports"):
            raise StorageError(f"Unsupported storage category: {category}")
        key = f"{safe_category}/{uuid.uuid4().hex}{safe_ext}"
        dest = self.resolve_key(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return key

    def exists(self, key: str) -> bool:
        try:
            return self.resolve_key(key).is_file()
        except StorageError:
            return False

    def delete(self, key: str | None) -> None:
        if not key:
            return
        try:
            path = self.resolve_key(key)
            if path.is_file():
                path.unlink()
        except (StorageError, OSError):
            pass
