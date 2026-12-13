import pytest
from fastapi.testclient import TestClient

from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("text,label", [
    ("Pelayanannya cepat banget, mantap!", "positif"),
    ("Udah nunggu 2 jam, makanannya dingin.", "negatif"),
    ("Tokonya buka jam 9 pagi.", "netral"),
])
def test_contoh(client, text, label):
    r = client.post("/predict", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"label", "confidence"}
    assert body["label"] == label
    assert 1 / 3 <= body["confidence"] <= 1


def test_teks_kosong_ditolak(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_teks_panjang_dipotong(client):
    assert client.post("/predict", json={"text": "enak sekali " * 400}).status_code == 200
