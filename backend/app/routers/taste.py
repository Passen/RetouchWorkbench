"""Local self-learning taste management API (develop & selection preferences + Lightroom XMP cold-start)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import config_manager
from ..runtime import runtime
from ..services.culling import recompute_burst_groups
from ..services.taste_learning import (
    get_taste_summary,
    import_lightroom_xmp_folder,
    reset_taste_model,
    retrain_all_taste_models,
    rollback_taste_model,
)

router = APIRouter(prefix="/api/taste", tags=["taste"])


@router.get("/summary")
def taste_summary() -> dict[str, Any]:
    s = config_manager.settings
    return get_taste_summary(
        runtime.db,
        auto_learn_develop=s.auto_learn_develop,
        auto_learn_cull=s.auto_learn_cull,
    )


class ImportXmpRequest(BaseModel):
    finished_dir: str
    originals_dir: str = ""
    scene: str = "auto"
    recursive: bool = False


@router.post("/import-xmp")
def api_import_xmp(req: ImportXmpRequest) -> dict[str, Any]:
    if not req.finished_dir.strip():
        raise HTTPException(400, "请选择 Lightroom 历史成片目录")
    fin = Path(req.finished_dir.strip())
    if not fin.is_absolute() or ".." in fin.parts or fin.drive.startswith("\\\\") or fin.resolve().drive.startswith("\\\\"):
        raise HTTPException(400, "请选择本机硬盘上的成片目录")
    orig = Path(req.originals_dir.strip()) if req.originals_dir.strip() else None
    if orig is not None and (not orig.is_absolute() or ".." in orig.parts or orig.drive.startswith("\\\\") or orig.resolve().drive.startswith("\\\\")):
        raise HTTPException(400, "原片对照目录也需位于本机硬盘")
    try:
        res = import_lightroom_xmp_folder(
            runtime.db,
            fin,
            originals_dir=orig,
            forced_scene=req.scene,
            recursive=req.recursive,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    s = config_manager.settings
    return {
        **res,
        "summary": get_taste_summary(
            runtime.db,
            auto_learn_develop=s.auto_learn_develop,
            auto_learn_cull=s.auto_learn_cull,
        ),
    }


class RollbackRequest(BaseModel):
    kind: Literal["develop", "cull"]
    scene: str = "all"
    version: int | None = None


@router.post("/rollback")
def api_rollback(req: RollbackRequest) -> dict[str, Any]:
    try:
        res = rollback_taste_model(runtime.db, req.kind, req.scene, req.version)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if req.kind == "cull":
        recompute_burst_groups(runtime.db, settings=config_manager.settings)
    s = config_manager.settings
    return {
        **res,
        "summary": get_taste_summary(
            runtime.db,
            auto_learn_develop=s.auto_learn_develop,
            auto_learn_cull=s.auto_learn_cull,
        ),
    }


class ResetRequest(BaseModel):
    kind: Literal["develop", "cull", "all"] = "all"
    scene: str = "all"


@router.post("/reset")
def api_reset(req: ResetRequest) -> dict[str, Any]:
    try:
        res = reset_taste_model(runtime.db, req.kind, req.scene)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if req.kind in ("cull", "all"):
        recompute_burst_groups(runtime.db, settings=config_manager.settings)
    s = config_manager.settings
    return {
        **res,
        "summary": get_taste_summary(
            runtime.db,
            auto_learn_develop=s.auto_learn_develop,
            auto_learn_cull=s.auto_learn_cull,
        ),
    }


@router.post("/retrain")
def api_retrain() -> dict[str, Any]:
    res = retrain_all_taste_models(runtime.db)
    recompute_burst_groups(runtime.db, settings=config_manager.settings)
    s = config_manager.settings
    return {
        **res,
        "summary": get_taste_summary(
            runtime.db,
            auto_learn_develop=s.auto_learn_develop,
            auto_learn_cull=s.auto_learn_cull,
        ),
    }
