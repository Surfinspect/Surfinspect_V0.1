"""End-to-end API tests using mock adapters (no GPU or checkpoints required)."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.core.config import Settings
from app.main import create_app


def _make_steel_image_bytes(width: int = 220, height: int = 180) -> bytes:
    img = Image.new("RGB", (width, height), color=(148, 152, 156))
    draw = ImageDraw.Draw(img)
    draw.line([(20, 40), (190, 110)], fill=(45, 45, 48), width=4)
    draw.ellipse([(100, 60), (145, 105)], fill=(70, 72, 75))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path: Path, test_registry_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        models_registry_path=str(test_registry_path),
        auth_enabled=False,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as c:
        yield c


def test_health_and_models(client: TestClient):
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["models_ready"] >= 2

    models = client.get("/api/v1/models").json()
    ids = {m["model_id"] for m in models}
    assert "test_supervised" in ids
    assert "test_anomaly" in ids


def test_production_registry_excludes_demo_models():
    import yaml

    reg_path = Path(__file__).resolve().parents[1] / "models_registry.yaml"
    data = yaml.safe_load(reg_path.read_text(encoding="utf-8"))
    ids = {m["model_id"] for m in data["models"]}
    assert "demo_supervised_v1" not in ids
    assert "demo_anomaly_v1" not in ids
    assert "p4_d2_rot50" in ids
    assert "p4_e2_prob50_ema" in ids
    assert "model_b1_autoencoder" in ids


def test_rejects_invalid_upload(client: TestClient):
    res = client.post(
        "/api/v1/inspect/single",
        files={"file": ("malware.exe", b"not-an-image", "application/octet-stream")},
        data={"model_ids": "test_supervised"},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]

    res2 = client.post(
        "/api/v1/inspect/single",
        files={"file": ("broken.png", b"corrupt-bytes", "image/png")},
        data={"model_ids": "test_supervised"},
    )
    assert res2.status_code == 400
    assert "corrupted" in res2.json()["detail"]


def test_single_parallel_inspection_review_reports_and_analytics(client: TestClient):
    img_bytes = _make_steel_image_bytes()
    res = client.post(
        "/api/v1/inspect/single",
        files={"file": ("plate_001.png", img_bytes, "image/png")},
        data={
            "model_ids": json.dumps(["test_supervised", "test_anomaly"]),
            "params": json.dumps({"obj_thresh": 0.35, "anomaly_threshold": 0.35, "review_conf_thresh": 0.5}),
            "label": "Test plate 001",
        },
    )
    assert res.status_code == 200
    run = res.json()
    assert run["status"] == "completed"
    assert len(run["images"]) == 1
    img = run["images"][0]
    assert "test_supervised" in img["model_results"]
    assert "test_anomaly" in img["model_results"]
    assert img["model_results"]["test_anomaly"]["anomaly"]["heatmap_url"] is not None

    # Fetch stored original image safely
    file_res = client.get(img["original_image_url"])
    assert file_res.status_code == 200

    # Block path traversal attempt
    bad_file = client.get("/api/v1/files/uploads/../test.db")
    assert bad_file.status_code in (400, 404)

    # Human review update
    review_res = client.patch(
        f"/api/v1/inspections/{run['id']}/images/{img['id']}/review",
        json={"review_status": "approved", "review_note": "Confirmed minor surface scratch"},
    )
    assert review_res.status_code == 200
    assert review_res.json()["review"]["review_status"] == "approved"

    # Analytics summary & model comparison
    summary = client.get("/api/v1/analytics/summary").json()
    assert summary["total_runs"] == 1
    assert summary["total_images"] == 1
    comparison = client.get("/api/v1/analytics/models").json()
    assert len(comparison) == 2

    # Generate and download PDF, CSV, JSON reports
    for fmt in ("pdf", "csv", "json"):
        rep = client.post(f"/api/v1/inspections/{run['id']}/reports?format={fmt}")
        assert rep.status_code == 200
        dl = client.get(rep.json()["download_url"])
        assert dl.status_code == 200
        assert len(dl.content) > 20
        if fmt == "pdf":
            assert dl.content.startswith(b"%PDF")

    # Delete run cleanly
    del_res = client.delete(f"/api/v1/inspections/{run['id']}")
    assert del_res.status_code == 204
    assert client.get(f"/api/v1/inspections/{run['id']}").status_code == 404


def test_batch_inspection_and_stream(client: TestClient):
    img_a = _make_steel_image_bytes(200, 200)
    img_b = _make_steel_image_bytes(240, 180)
    res = client.post(
        "/api/v1/inspect/batch",
        files=[
            ("files", ("a.png", img_a, "image/png")),
            ("files", ("b.png", img_b, "image/png")),
        ],
        data={"model_ids": "test_supervised,test_anomaly", "label": "Shift batch"},
    )
    assert res.status_code == 202
    run_id = res.json()["id"]

    with client.stream("GET", f"/api/v1/inspect/batch/{run_id}/stream") as stream:
        events = []
        for line in stream.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
                if events[-1].get("event") == "done":
                    break
    assert any(e["event"] == "done" for e in events)
    detail = client.get(f"/api/v1/inspections/{run_id}").json()
    assert detail["status"] == "completed"
    assert detail["total_images"] == 2
