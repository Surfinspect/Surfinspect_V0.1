"""Safe serving of stored image uploads, heatmaps, and segmentation masks."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from app.services.storage import StorageError

router = APIRouter(prefix="/files", tags=["files"])


@router.get("/{category}/{filename}")
def serve_artifact(category: str, filename: str, request: Request):
    if category not in ("uploads", "outputs"):
        raise HTTPException(status_code=404, detail="File not found.")
    storage = request.app.state.storage
    try:
        path = storage.resolve_key(f"{category}/{filename}")
    except StorageError as exc:
        raise HTTPException(status_code=400, detail="Invalid file path.") from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(path=str(path))
