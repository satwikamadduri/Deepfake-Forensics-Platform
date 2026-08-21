import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check_endpoint():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "inference_engine" in data

def test_root_dashboard_endpoint():
    response = client.get("/")
    assert response.status_code == 200
