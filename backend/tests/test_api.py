import io, os, tempfile
os.environ["DATA_DIR"] = tempfile.mkdtemp()
os.environ["CHECKPOINT_DIR"] = tempfile.mkdtemp()
import numpy as np
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from main import app
import cv2
from segmentation import classic

client = TestClient(app)

def sample():  # citra sintetis: kotak merah 100x100 di atas "air" biru
    a = np.full((300, 400, 3), (30, 90, 160), np.uint8)
    a[100:200, 150:250] = (220, 40, 30)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()

def post(data, method):
    return client.post("/api/segment", files={"file": ("a.png", data)},
                       data={"environment": "river", "method": method})

@pytest.mark.parametrize("method", ["otsu", "kmeans"])
def test_segment_history_delete(method):
    r = post(sample(), method)
    assert r.status_code == 200, r.text
    body = r.json()
    assert abs(body["waste_pixels"] - 10000) < 1000 and body["region_count"] == 1, body
    assert client.get(body["images"]["mask"]).status_code == 200
    assert client.get("/api/statistics").json()["total_images"] == 1
    url = f"/api/history/{body['id']}"
    assert client.get(url).status_code == 200
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404

def test_errors():
    assert post(b"bukan gambar", "otsu").status_code == 415
    assert post(sample(), "unet").status_code == 503
    assert client.get("/outputs/aquavision.db").status_code == 404

def test_evaluate():
    body = post(sample(), "otsu").json()
    gt = np.zeros((300, 400), np.uint8)
    gt[100:200, 150:250] = 255
    b = io.BytesIO()
    Image.fromarray(gt).save(b, "PNG")
    r = client.post(f"/api/evaluate/{body['id']}", files={"ground_truth": ("g.png", b.getvalue())})
    assert r.status_code == 200 and r.json()["iou"] > 0.9, r.text

def test_otsu_and_kmeans_synthetic_precision():
    """Objek merah kecil harus terpisah dari latar biru dengan presisi tinggi."""
    image = np.full((300, 400, 3), (30, 90, 160), np.uint8)
    image[100:200, 150:250] = (220, 40, 30)

    from preprocessing.pipeline import preprocess
    _, enhanced, features = preprocess(image)
    otsu_mask, _ = classic.clean(classic.otsu(enhanced, "hsv"))
    kmeans_mask, _ = classic.clean(classic.kmeans(features))

    truth = np.zeros((300, 400), np.uint8)
    truth[100:200, 150:250] = 255
    for mask in (otsu_mask, kmeans_mask):
        pred = mask > 127
        gt = truth > 127
        intersection = np.count_nonzero(pred & gt)
        union = np.count_nonzero(pred | gt)
        iou = intersection / union
        assert iou > 0.75, iou
