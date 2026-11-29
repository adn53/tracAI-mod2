from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app import app


client = TestClient(app)


def test_predict_endpoint():
    image_bytes = BytesIO()
    Image.new("L", (28, 28), color=0).save(image_bytes, format="PNG")

    response = client.post(
        "/predict/",
        files={"file": ("digit.png", image_bytes.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    assert 0 <= response.json()["prediction"] <= 9
    assert 0 <= response.json()["confidence"] <= 1


def test_rejects_invalid_image():
    response = client.post(
        "/predict/",
        files={"file": ("invalid.txt", b"not an image", "text/plain")},
    )

    assert response.status_code == 400


def test_rejects_image_larger_than_upload_limit():
    response = client.post(
        "/predict/",
        files={"file": ("large.png", b"x" * (5 * 1024 * 1024 + 1), "image/png")},
    )

    assert response.status_code == 413


def test_rejects_image_with_excessive_dimensions():
    image_bytes = BytesIO()
    Image.new("L", (4097, 1), color=0).save(image_bytes, format="PNG")

    response = client.post(
        "/predict/",
        files={"file": ("large-dimensions.png", image_bytes.getvalue(), "image/png")},
    )

    assert response.status_code == 400
