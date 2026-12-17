import threading
import time

from app.runtime import runtime
from app.routers import photos
from app.models import Recipe
from test_workbench import client, image_file, job_result, scan


def setup_scene(client, tmp_path):
    for i in range(5):
        image_file(tmp_path / "files" / f"{i}.jpg", i)
    scan(client, tmp_path / "files")
    rows = runtime.db.fetchall("SELECT * FROM photos ORDER BY file_name")
    return rows, dict(source_photo_id=rows[0]["id"], same_scene_auto=True)


def test_same_scene_no_change_never_opens_original(client, tmp_path, monkeypatch):
    rows, body = setup_scene(client, tmp_path)
    def bad(*args):
        raise AssertionError("no-op sync touched original")
    monkeypatch.setattr(photos, "resolve_source_path", bad)
    result = job_result(client, client.post("/api/photos/batch-sync-job", json=body))
    assert result["synced"] == 0 and result["unchanged"] == 4
    assert not runtime.db.fetchone("SELECT id FROM photos WHERE manual")
    assert client.post("/api/photos/batch-sync-job", json={"source_photo_id": "gone"}).status_code == 404


def test_cancel_partway_and_keep_manual_edit(client, tmp_path, monkeypatch):
    rows, body = setup_scene(client, tmp_path)
    first = Recipe.model_validate_json(rows[0]["recipe_json"])
    first.texture = 50
    client.patch("/api/photos/"+rows[0]["id"], json={"recipe": first.model_dump()}).raise_for_status()
    ready, release = threading.Event(), threading.Event()
    visited = []
    real = photos.resolve_source_path
    def slow(lib, row):
        if threading.current_thread().name != "AnyIO worker thread" and row["id"] != rows[0]["id"]:
            visited.append(row["id"])
            if len(visited) == 2:
                ready.set()
                assert release.wait(8)
        return real(lib, row)
    monkeypatch.setattr(photos, "resolve_source_path", slow)
    job = client.post("/api/photos/batch-sync-job", json=body).raise_for_status().json()
    url = "/api/system/jobs/" + job["id"]
    try:
        assert ready.wait(4)
        assert client.post("/api/photos/batch-sync-job", json=body).status_code == 409
        assert client.post("/api/photos/batch-sync", json=body).status_code == 409
        state = client.get(url).json()
        assert state["total"] == 4 and state["current"] == 1 and 0 < state["progress"] < 1
        assert client.post(url + "/cancel").json()["cancelled"]
    finally:
        release.set()
    for _ in range(150):
        end = client.get(url).json()
        if end["status"] != "running":
            break
        time.sleep(.02)
    assert end["status"] == "cancelled" and end["result"]["synced"] == 1
    assert [r["id"] for r in runtime.db.fetchall("SELECT id FROM photos WHERE manual AND id!=?", (rows[0]["id"],))] == visited[:1]


def test_sync_offline_and_concurrent_manual_edit(client, tmp_path, monkeypatch):
    rows, body = setup_scene(client, tmp_path)
    (tmp_path / "files" / rows[1]["file_name"]).unlink()
    client.patch("/api/photos/"+rows[0]["id"], json={"recipe":{"texture":47}}).raise_for_status()
    ready, release = threading.Event(), threading.Event()
    real = photos.resolve_source_path
    def slow(lib, row):
        if row["id"] == rows[2]["id"] and not ready.is_set():
            ready.set()
            assert release.wait(8)
        return real(lib, row)
    monkeypatch.setattr(photos, "resolve_source_path", slow)
    start = client.post("/api/photos/batch-sync-job", json=body)
    try:
        assert ready.wait(4)
        client.patch("/api/photos/"+rows[2]["id"], json={"recipe":{"texture":-25}}).raise_for_status()
    finally:
        release.set()
    result = job_result(client, start)
    assert result["synced"] == 2 and result["unavailable"] == result["conflicts"] == 1
    assert client.get("/api/photos/"+rows[2]["id"]).json()["recipe"]["texture"] == -25
