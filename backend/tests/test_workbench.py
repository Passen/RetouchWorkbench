"""Standalone RetouchWorkbench local integration tests (uses only synthetic files in tmp_path)."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import piexif
import pytest
from fastapi.testclient import TestClient
from PIL import Image, JpegImagePlugin

from app.config import AppSettings, config_manager
from app.main import app
from app.models import ExportRequest
from app.runtime import runtime
from app.services import library
from app.services.exporter import export_photos
from app.services.jobs import job_manager


@pytest.fixture
def client(tmp_path):
    old_path, old_settings, old_db = config_manager.path, config_manager._settings, runtime._db
    config_manager.path = tmp_path / "config.json"
    config_manager._settings = AppSettings(library_dir=str(tmp_path / "lib"), models_dir=old_settings.models_dir)
    config_manager.save()
    runtime._db = None
    library.preview_cache.clear()
    job_manager.clear_finished()
    with TestClient(app, base_url="http://127.0.0.1") as c:
        yield c
    if runtime._db is not None:
        runtime._db.close()
    runtime._db = old_db
    config_manager.path, config_manager._settings = old_path, old_settings
    library.preview_cache.clear()
    job_manager.clear_finished()


def image_file(path: Path, seed: int = 11) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    img = rng.integers(30, 225, (240, 360, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    path.write_bytes(buf.tobytes())
    return path


def job_result(client: TestClient, resp) -> dict:
    job = resp.raise_for_status().json()
    for _ in range(200):
        cur = client.get(f"/api/system/jobs/{job['id']}").raise_for_status().json()
        if cur["status"] in ("done", "failed", "cancelled"):
            assert cur["status"] == "done", cur
            return cur["result"]
        time.sleep(0.02)
    raise AssertionError("background job timed out")


def scan(client: TestClient, folder: Path, **extra) -> dict:
    payload = {"folder_path": str(folder), "run_face_scan": False, **extra}
    return job_result(client, client.post("/api/photos/import", json=payload))


def test_live_preview_during_save_and_cached_resize(client, tmp_path, monkeypatch):
    from app.routers import photos
    path = image_file(tmp_path / "event" / "a.jpg")
    scan(client, path.parent)
    url = "/api/photos/" + runtime.db.fetchone("SELECT id FROM photos")["id"]
    client.get(url + "/preview?max_side=1400").raise_for_status()
    ready, release = threading.Event(), threading.Event()
    real = photos._refresh_edited_thumb

    def slow(*args, **kwargs):
        ready.set()
        release.wait(6)
        return real(*args, **kwargs)

    monkeypatch.setattr(photos, "_refresh_edited_thumb", slow)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(client.patch, url, json={"recipe": {"exposure": 0.2}})
        try:
            assert ready.wait(3)
            monkeypatch.setattr(library, "decode_image_bgr", lambda *a, **k: pytest.fail("extra decode"))
            result = pool.submit(client.post, url + "/preview?max_side=768&quality=76", json={})
            assert result.result(3).status_code == 200 and not save.done()
        finally:
            release.set()
        save.result().raise_for_status()
    assert client.post(url + "/preview?quality=97", json={}).status_code == 422
    cache = library.PreviewImageCache()
    cache._cache["test", 1400] = np.full((700, 1400, 3), 90, np.uint8)
    frame = cache.get_or_load("test", path, 768)
    assert frame.shape[:2] == (384, 768)
    frame[:] = 0
    assert cache.get_or_load("test", path, 768).min() == 90


def test_remove_local_activity_preserves_originals_and_learning(client, tmp_path, monkeypatch):
    original = image_file(tmp_path / "活动" / "a.jpg")
    before = original.read_bytes()
    scan(client, original.parent)
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos")
    pid = row["id"]
    db.insert_faces(pid, [dict(id="abc", x=0.2, y=0.3, w=0.15, h=0.2, crop_rel_path="cache/faces/abc.webp")])
    face = db.library_dir / "cache/faces/abc.webp"
    face.write_bytes(b"RIFF\x10\x00\x00\x00WEBPVP8 ")
    assert client.get("/api/faces/abc/crop").status_code == 200
    assert client.get("/api/photos/faces/abc/crop").status_code == 200
    client.patch("/api/photos/" + pid, json={"pick": "P", "reviewed": True, "recipe": {"exposure": 0.6}}).raise_for_status()

    def assets():
        return [db.fetchall("SELECT * FROM " + t) for t in ("edit_feedback", "cull_feedback", "taste_models")]

    prior = assets()
    assert all(prior)
    batch = row["batch_name"]
    old = image_file(db.library_dir / "originals" / "managed.jpg")
    db.upsert_photo(
        dict(
            id="old",
            batch_name=batch,
            file_name="managed.jpg",
            jpg_rel_path="originals/managed.jpg",
            thumb_rel_path="cache/thumbs/../../originals/keep.webp",
            created_at="2026",
        )
    )
    keep = db.library_dir / "originals/keep.webp"
    keep.write_bytes(b"unchanged")
    db.upsert_photo(dict(id="other", file_name="b.jpg", batch_name="other", created_at="2026"))
    db.cluster_labels[("test",)] = np.array([0])
    url = "/api/photos/batches/remove"
    with monkeypatch.context() as m:
        m.setattr(job_manager, "busy", lambda: True)
        assert client.post(url, json={"batch_name": batch}).status_code == 409
    result = client.post(url, json={"batch_name": batch}).raise_for_status().json()
    assert result == {"removed_photos": 2, "batch_name": batch}
    assert assets() == prior and db.fetchall("SELECT id FROM photos") == [{"id": "other"}]
    assert original.read_bytes() == before and old.exists() and keep.read_bytes() == b"unchanged"
    assert not face.exists() and not list((db.library_dir / "cache/thumbs").glob(pid[:16] + "*.webp"))
    assert not db.cluster_labels and not library.preview_cache._cache and not db.fetchall("SELECT * FROM faces")


def test_local_export_default_max_jpeg_quality(client, tmp_path):
    src = image_file(tmp_path / "event" / "maxq.jpg")
    scan(client, src.parent)
    out_dir = tmp_path / "exports"
    out_dir.mkdir()
    res = export_photos(
        runtime.db,
        runtime.library_dir,
        ExportRequest(output_dir=str(out_dir), only_picked=False, write_keywords=True),
    )
    assert res["exported"] == 1 and res["failed"] == 0
    exported = list(out_dir.rglob("*.jpg"))
    assert len(exported) == 1
    assert exported[0].parent.name == "高清原寸"
    with Image.open(src) as orig_im, Image.open(exported[0]) as out_im:
        assert out_im.size == orig_im.size
        assert JpegImagePlugin.get_sampling(out_im) == 0  # 4:4:4 full chroma
        assert all(max(table) == 1 for table in out_im.quantization.values())  # Q100
    exif = piexif.load(str(exported[0]))
    assert b"RetouchWorkbench" in exif["0th"][piexif.ImageIFD.Software]


def test_local_reveal_and_reference_guards(client, tmp_path, monkeypatch):
    from app.routers import photos
    src = image_file(tmp_path / "event" / "pic.jpg")
    scan(client, src.parent)
    pid = runtime.db.fetchone("SELECT id FROM photos")["id"]
    called = []
    monkeypatch.setattr(photos, "reveal_in_explorer", called.append)
    res = client.post(f"/api/photos/{pid}/reveal").raise_for_status().json()
    assert Path(res["revealed"]) == src and called == [src]
    assert client.post("/api/photos/import", json={"folder_path": r"\\server\share\photos"}).status_code == 400
    assert client.post("/api/photos/import", json={"folder_path": str(src.parent), "import_mode": "move"}).status_code == 400
