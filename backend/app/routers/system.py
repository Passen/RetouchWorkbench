from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import config_manager
from ..runtime import runtime
from ..services import folder_picker
from ..services.color_pipeline import LOOKS, SCENES
from ..services.culling import FILTER_CATEGORIES
from ..services.jobs import job_manager
from ..services.vlm_advisor import VLM_PRESETS, test_vlm_connection

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/info")
def get_system_info(load_engines: bool = True) -> dict[str, Any]:
    db = runtime.db
    photo_count = int((db.fetchone("SELECT COUNT(*) AS c FROM visible_photos") or {"c": 0})["c"])
    person_count = int((db.fetchone("SELECT COUNT(*) AS c FROM persons") or {"c": 0})["c"])
    if load_engines or runtime._face_engine is not None:
        face = runtime.face_engine.status()
    else:
        face = {
            "ready": False,
            "deferred": True,
            "backend": "",
            "provider": "",
            "embedding_dim": 0,
            "has_landmarks_106": False,
        }
    if load_engines or runtime._matte_engine is not None:
        engine = runtime.matte_engine
        matte = {"ready": engine.ready, "provider": engine.provider_name}
    else:
        matte = {"ready": False, "deferred": True, "provider": ""}
    return {
        "settings": config_manager.settings.client_settings(),
        "face_engine": face,
        "matte_engine": matte,
        "library_stats": {
            "library_dir": str(runtime.library_dir),
            "photo_count": photo_count,
            "person_count": person_count,
        },
        "scenes": SCENES,
        "looks": LOOKS,
        "filter_categories": FILTER_CATEGORIES,
        "vlm_presets": VLM_PRESETS,
    }


def _private_settings(body: dict[str, Any]):
    # Never send a previously saved credential to a newly chosen service.
    current = config_manager.settings
    patch = dict(body)
    secret = patch.get("vlm_api_key")
    if secret is None or secret == "••••••••":
        patch.pop("vlm_api_key", None)
        if patch.get("vlm_base_url", current.vlm_base_url) != current.vlm_base_url:
            patch["vlm_api_key"] = ""
    return patch


@router.post("/test-vlm")
def api_test_vlm(body: dict[str, Any] | None = None) -> dict[str, Any]:
    s = config_manager.settings.model_copy(deep=True)
    if body:
        body = _private_settings(body)
        for k in ("vlm_preset", "vlm_base_url", "vlm_api_key", "vlm_model"):
            if k in body and body[k] is not None:
                setattr(s, k, body[k])
    try:
        return test_vlm_connection(s)
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@router.patch("/settings")
def update_settings(patch: dict[str, Any]) -> dict[str, Any]:
    from ..config import AppSettings
    patch = _private_settings(patch)

    try:
        candidate = AppSettings.model_validate({**config_manager.settings.model_dump(), **patch})
        workdir = Path(candidate.library_dir)
        if not workdir.is_absolute():
            raise ValueError("请指定本机绝对路径")
        if workdir.drive.startswith("\\\\") or workdir.resolve().drive.startswith("\\\\"):
            raise ValueError("工作目录必须在本机硬盘，不能放在网络共享路径上")
        if candidate.active_dir != runtime.library_dir:
            candidate.active_dir.mkdir(parents=True, exist_ok=True)
        previous = config_manager.settings
        updated = config_manager.update(patch)
        db = runtime.db
        if previous.active_dir != updated.active_dir:
            job_manager.clear_finished()
        if previous.auto_learn_cull != updated.auto_learn_cull:
            from ..services.culling import recompute_burst_groups
            recompute_burst_groups(db, settings=updated)
    except (OSError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if previous.models_dir != updated.models_dir:
        runtime._face_engine = None
        runtime._matte_engine = None
    return updated.client_settings()


@router.post("/pick-folder")
def pick_folder(title: str = "选择文件夹") -> dict[str, Any]:
    try:
        return {"path": folder_picker.choose_folder(title)}
    except folder_picker.PickerBusy:
        raise HTTPException(409, "文件夹选择窗口已打开，请先完成选择或取消。")
    except OSError as exc:
        raise HTTPException(500, f"无法打开选择窗口，请直接粘贴文件夹路径。{exc}") from exc


class OpenFolderRequest(BaseModel):
    path: str


@router.post("/open-folder")
def open_folder(req: OpenFolderRequest) -> dict[str, Any]:
    import os
    p = Path(req.path)
    if not p.is_dir():
        raise HTTPException(404, "路径不存在")
    if os.name == "nt":
        os.startfile(str(p))  # type: ignore[attr-defined]
    return {"opened": str(p)}


@router.get("/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return [j.model_dump() for j in job_manager.list_recent(20)]


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    j = job_manager.get(job_id)
    if not j:
        raise HTTPException(404, "任务不存在")
    return j.model_dump()


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    return {"cancelled": job_manager.cancel(job_id)}
