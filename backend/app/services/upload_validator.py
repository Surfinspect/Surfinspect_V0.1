"""Strict image upload validation (extension, size, and Pillow decode check)."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile
from PIL import Image

from app.core.config import Settings

MIME_BY_EXT = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails validation rules."""


@dataclass
class ValidatedImageUpload:
    safe_filename: str
    extension: str
    mime_type: str
    width: int
    height: int
    data: bytes


def _sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "image.png").name
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "_", base).strip("._")
    return cleaned or "image.png"


async def validate_image_upload(
    upload: UploadFile,
    settings: Settings,
) -> ValidatedImageUpload:
    safe_name = _sanitize_filename(upload.filename)
    ext = Path(safe_name).suffix.lower()
    allowed = {e.lower() for e in settings.allowed_extensions}
    if ext not in allowed:
        raise UploadValidationError(
            f"Unsupported file type '{ext or 'unknown'}' for '{safe_name}'. "
            f"Supported formats: {', '.join(sorted(allowed))}."
        )

    max_bytes = settings.max_upload_mb * 1024 * 1024
    data = await upload.read()
    if not data:
        raise UploadValidationError(f"Uploaded file '{safe_name}' is empty.")
    if len(data) > max_bytes:
        raise UploadValidationError(
            f"Uploaded file '{safe_name}' exceeds the {settings.max_upload_mb} MB limit."
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")
    except Exception as exc:
        raise UploadValidationError(
            f"File '{safe_name}' is corrupted or not a valid image."
        ) from exc

    return ValidatedImageUpload(
        safe_filename=safe_name,
        extension=ext,
        mime_type=MIME_BY_EXT.get(ext, "application/octet-stream"),
        width=width,
        height=height,
        data=data,
    )
