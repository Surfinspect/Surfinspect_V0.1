"""Authentication, RBAC, and account-management tests."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import Settings
from app.main import create_app


def _sample_png() -> bytes:
    img = Image.new("RGB", (120, 120), color=(140, 145, 150))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def auth_client(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'auth_test.db').as_posix()}",
        storage_dir=str(tmp_path / "storage"),
        models_registry_path=str(Path(__file__).resolve().parents[1] / "models_registry.yaml"),
        auth_enabled=True,
        jwt_secret_key="test-secret-key-for-pytest-only",
        default_admin_username="admin",
        default_admin_password="StrongPassword123",
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as c:
        yield c


def test_unauthenticated_blocked_and_admin_login(auth_client: TestClient):
    health = auth_client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["auth_enabled"] is True

    assert auth_client.get("/api/v1/auth/me").status_code == 401
    assert auth_client.get("/api/v1/inspections").status_code == 401
    assert auth_client.get("/api/v1/users").status_code == 401

    bad = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "wrong"},
    )
    assert bad.status_code == 401

    ok = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "StrongPassword123"},
    )
    assert ok.status_code == 200
    token = ok.json()["access_token"]
    assert ok.json()["user"]["role"] == "admin"

    me = auth_client.get("/api/v1/auth/me", headers=_auth_header(token))
    assert me.status_code == 200
    assert me.json()["username"] == "admin"


def test_operator_rbac_and_account_lifecycle(auth_client: TestClient):
    admin_token = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "StrongPassword123"},
    ).json()["access_token"]
    admin_id = auth_client.get("/api/v1/auth/me", headers=_auth_header(admin_token)).json()["id"]

    # Prevent admin self-lockout
    assert (
        auth_client.patch(
            f"/api/v1/users/{admin_id}",
            headers=_auth_header(admin_token),
            json={"is_active": False},
        ).status_code
        == 400
    )
    assert (
        auth_client.patch(
            f"/api/v1/users/{admin_id}",
            headers=_auth_header(admin_token),
            json={"role": "operator"},
        ).status_code
        == 400
    )

    # Admin creates an operator account
    created = auth_client.post(
        "/api/v1/users",
        headers=_auth_header(admin_token),
        json={
            "username": "operator1",
            "full_name": "Shift Operator",
            "password": "OperatorPassword1",
            "role": "operator",
        },
    )
    assert created.status_code == 201
    op_id = created.json()["id"]

    # Operator logs in
    op_token = auth_client.post(
        "/api/v1/auth/login",
        json={"username": "operator1", "password": "OperatorPassword1"},
    ).json()["access_token"]

    # Operator can inspect
    insp = auth_client.post(
        "/api/v1/inspect/single",
        headers=_auth_header(op_token),
        files={"file": ("plate.png", _sample_png(), "image/png")},
        data={"model_ids": "demo_supervised_v1"},
    )
    assert insp.status_code == 200
    run_id = insp.json()["id"]

    # Operator cannot access admin endpoints or delete runs
    assert auth_client.get("/api/v1/users", headers=_auth_header(op_token)).status_code == 403
    assert (
        auth_client.delete(f"/api/v1/inspections/{run_id}", headers=_auth_header(op_token)).status_code
        == 403
    )

    # Operator changes own password
    pw = auth_client.post(
        "/api/v1/auth/change-password",
        headers=_auth_header(op_token),
        json={
            "current_password": "OperatorPassword1",
            "new_password": "OperatorPassword2",
        },
    )
    assert pw.status_code == 200

    # Admin deactivates operator -> login is blocked with 403
    deact = auth_client.patch(
        f"/api/v1/users/{op_id}",
        headers=_auth_header(admin_token),
        json={"is_active": False},
    )
    assert deact.status_code == 200
    assert (
        auth_client.post(
            "/api/v1/auth/login",
            json={"username": "operator1", "password": "OperatorPassword2"},
        ).status_code
        == 403
    )

    # Admin can delete run
    assert (
        auth_client.delete(f"/api/v1/inspections/{run_id}", headers=_auth_header(admin_token)).status_code
        == 204
    )
