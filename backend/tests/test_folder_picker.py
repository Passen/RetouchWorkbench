"""Exercise the API without opening a dialog or touching the real library."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from app.main import app, _write_lock
from app.services import folder_picker


@pytest.mark.parametrize("selected", ["", r"D:\Photos\Event '26", r"D:\拍摄素材\活动相簿"])
def test_browse_returns_exact_path_without_holding_catalog_lock(monkeypatch, selected):
    def show(title):
        assert not _write_lock.locked()
        assert title == "选择照片文件夹"
        return selected

    monkeypatch.setattr(folder_picker, "_show_dialog", show)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        result = client.post("/api/system/pick-folder", params={"title": "选择照片文件夹"})
        assert result.status_code == 200
        assert result.json() == {"path": selected}


def test_browse_rejects_duplicate_and_recovers_after_failure(monkeypatch):
    opened, close = Event(), Event()

    def show(title):
        opened.set()
        close.wait(4)
        raise OSError("shell unavailable")

    monkeypatch.setattr(folder_picker, "_show_dialog", show)
    with TestClient(app, base_url="http://127.0.0.1") as client, ThreadPoolExecutor(1) as worker:
        url = "/api/system/pick-folder"
        first = worker.submit(client.post, url)
        try:
            assert opened.wait(2)
            assert client.post(url).status_code == 409
        finally:
            close.set()
        assert first.result().status_code == 500
        monkeypatch.setattr(folder_picker, "_show_dialog", lambda title: "")
        assert client.post(url).json() == {"path": ""}
