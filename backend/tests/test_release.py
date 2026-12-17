from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import config_manager
from app.runtime import runtime
from test_workbench import client, image_file, scan


def test_missing_models_resume_without_overwriting_edits(client, tmp_path, monkeypatch):
    photo = image_file(tmp_path / "album/a.jpg")
    before = photo.read_bytes()
    engine = SimpleNamespace(backend_name="uninitialized")
    monkeypatch.setattr(runtime, "_face_engine", engine)
    assert scan(client, photo.parent, run_face_scan=True)["imported"] == 1
    row = runtime.db.fetchone("SELECT * FROM visible_photos")
    assert not row["scanned"]
    url = "/api/photos/" + row["id"]
    client.patch(url, json={"recipe": {"exposure": 0.45}, "pick": "P"}).raise_for_status()
    engine.backend_name = "stub"
    engine.detect_and_analyze = lambda *args: []
    scan(client, photo.parent, run_face_scan=True)
    result = client.get(url).raise_for_status().json()
    assert result["scanned"] and result["recipe"]["exposure"] == 0.45 and result["pick"] == "P"
    assert photo.read_bytes() == before and len(runtime.db.fetchall("SELECT id FROM photos")) == 1


def test_private_settings_and_cross_origin_writes(client):
    url = "/api/system/settings"
    sample = "test-credential"
    assert client.patch(url, json={}, headers={"Origin": "https://example.org"}).status_code == 403
    masked = client.patch(url, json={"vlm_api_key": sample}).raise_for_status().json()["vlm_api_key"]
    assert masked and masked != sample
    assert sample not in client.get("/api/system/info?load_engines=false").text
    client.patch(url, json={"vlm_api_key": masked}).raise_for_status()
    assert config_manager.settings.vlm_api_key == sample
    client.patch(url, json={"vlm_base_url": "http://localhost:19191", "vlm_api_key": masked}).raise_for_status()
    assert not config_manager.settings.vlm_api_key
    assert client.patch(url, json={"library_dir": "../data"}).status_code == 400


def test_host_header_must_be_local(client):
    assert client.get("/api/system/info", headers={"host": "example.org"}).status_code == 400


def test_offline_model_archive_incomplete_is_rejected(tmp_path):
    import runpy
    import zipfile
    tools = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/download_models.py"))
    root = tmp_path / "weights"
    archive = tmp_path / "local.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../other.txt", "unexpected")
        z.writestr("det_10g.onnx", b"\x08" + bytes(1024 * 1024))
    with pytest.raises(ValueError, match="缺少"):
        tools["extract"](root, archive, tools["check_models"](root)[0])
    assert not root.exists() and not (tmp_path / "other.txt").exists()
