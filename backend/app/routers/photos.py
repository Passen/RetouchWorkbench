from __future__ import annotations

import base64
import hashlib
import os
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

from ..config import config_manager
from ..database import now_iso, add_search_filter
from ..models import (
    BatchSyncRequest,
    CullFacts,
    ExportRequest,
    FaceBox,
    ImportRequest,
    LightStats,
    PhotoSummary,
    Recipe,
)
from ..runtime import runtime
from ..services.color_pipeline import LOOKS, calibrate_style_from_samples, measure_light, suggest_recipe
from ..services.culling import FILTER_CATEGORIES, evaluate_cull_facts, recompute_burst_groups, recull_library
from ..services.exporter import export_photos, resolve_source_path
from ..services.face_learning import ActiveFaceLearner
from ..services.geometry_portrait import render_photo_recipe, rotate_quarter, transform_faces_for_turn
from ..services.upright import Upright, estimate_upright, suggest_smart_crop
from ..services.jobs import job_manager
from ..services.folder_picker import reveal_in_explorer
from ..services.selection import (SCENE_LABELS, attach_scores, batch_groups, panorama_review,
                                  reasons, selection_face_counts, shortlist, vlm_candidates)
from ..services.taste_learning import (
    get_active_cull_weights,
    get_learned_develop_offset,
    record_cull_decision,
    record_develop_feedback,
    set_photo_learning_excluded,
)
from ..services.vlm_advisor import (
    EVENT_SEGMENTS,
    analyze_photo_with_vlm,
    infer_offline_editorial_metadata,
)
from ..services.library import (
    compute_dhash,
    decode_image_bgr,
    extract_capture_time,
    local_reference_source,
    parse_event_folder,
    preview_cache,
    resize_limit,
    save_webp,
    scan_folder_pairs,
    sha256_file,
    signature,
)

router = APIRouter(prefix="/api/photos", tags=["photos"])


def _row_to_facebox(r: dict[str, Any]) -> FaceBox:
    return FaceBox(
        id=r["id"],
        photo_id=r["photo_id"],
        x=r["x"],
        y=r["y"],
        w=r["w"],
        h=r["h"],
        det_score=r.get("det_score", 0.0),
        sharpness=r.get("sharpness", 0.0),
        salience_score=r.get("salience_score", 0.0),
        ear=r.get("ear"),
        mar=r.get("mar"),
        mouth_pucker=r.get("mouth_pucker"),
        mouth_width_ratio=r.get("mouth_width_ratio"),
        mouth_skew=r.get("mouth_skew"),
        yaw=r.get("yaw"),
        pitch=r.get("pitch"),
        is_background=bool(r.get("is_background")),
        crop_url=f"/api/faces/{r['id']}/crop" if r.get("crop_rel_path") else "",
        person_id=r.get("person_id"),
        person_name=r.get("person_name"),
        suggested_person_id=r.get("suggested_person_id"),
        suggested_person_name=r.get("suggested_person_name"),
        cluster_id=r.get("cluster_id"),
        assignment_source=r.get("assignment_source", "unassigned"),
        confidence=r.get("confidence", 0.0),
    )


def _row_to_photo_summary(row: dict[str, Any], faces: list[dict[str, Any]] | None = None) -> PhotoSummary:
    f_list = faces or []
    person_names = sorted({f["person_name"] for f in f_list if f.get("person_name") and not f.get("is_background")})
    try:
        facts = CullFacts.model_validate(row["_facts"]) if "_facts" in row else CullFacts.model_validate_json(row.get("facts_json") or "{}")
    except Exception:
        facts = CullFacts()
    light = None
    if row.get("light_json"):
        try:
            light = LightStats.model_validate_json(row["light_json"])
        except Exception:
            light = None
    try:
        recipe = Recipe.model_validate_json(row.get("recipe_json") or "{}")
    except Exception:
        recipe = Recipe()
    try:
        cull_flags = json.loads(row.get("cull_flags_json") or "[]")
    except Exception:
        cull_flags = []
    try:
        filter_categories = json.loads(row.get("filter_categories_json") or "[]")
    except Exception:
        filter_categories = []

    thumb_tag = hashlib.blake2b(
        f"{row.get('recipe_json') or ''}|{int(bool(row.get('use_raw')))}".encode("utf-8"),
        digest_size=6,
    ).hexdigest()
    thumb_url = f"/api/photos/{row['id']}/thumb?v={thumb_tag}"
    return PhotoSummary(
        id=row["id"],
        file_name=row["file_name"],
        has_raw=bool(row.get("raw_rel_path")),
        use_raw=bool(row.get("use_raw")),
        batch_name=row.get("batch_name", ""),
        stage=row.get("stage", ""),
        tags=row.get("tags", ""),
        captured_at=row.get("captured_at", ""),
        width=int(row.get("width", 0)),
        height=int(row.get("height", 0)),
        burst_group_id=int(row.get("burst_group_id", 0)),
        is_burst_best=bool(row.get("is_burst_best", 1)),
        cull_score=int(row.get("cull_score", 80)),
        cull_flags=cull_flags,
        ai_filtered=bool(row.get("ai_filtered", 0)),
        filter_categories=filter_categories,
        event_segment=row.get("event_segment") or "活动现场",
        aesthetic_score=int(row.get("aesthetic_score", row.get("cull_score", 80))),
        publish_tier=row.get("publish_tier") or ("filtered" if row.get("ai_filtered") else "backup"),
        ai_comment=("本组最佳，请复核" if "组内保底，请复核" in cull_flags and not row.get("vlm_analyzed")
                    else row.get("ai_comment") or ""),
        vlm_analyzed=bool(row.get("vlm_analyzed", 0)),
        facts=facts,
        light=light,
        pick=row.get("pick", ""),
        stars=int(row.get("stars", 0)),
        reviewed=bool(row.get("reviewed", 0)),
        manual=bool(row.get("manual", 0)),
        exclude_from_learning=bool(row.get("exclude_from_learning", 0)),
        scanned=bool(row.get("scanned", 0)),
        recipe=recipe,
        thumb_url=thumb_url,
        edited_thumb_url=thumb_url,
        person_names=person_names,
        face_count=sum(1 for f in f_list if not f.get("is_background")),
        faces=[_row_to_facebox(f) for f in f_list],
    )


ALIGNMENT = ("straighten", "perspective_x", "perspective_y")
FRAMING = ("turn", "crop_x", "crop_y", "crop_w", "crop_h")
TONE_FIELDS = ("process", "look", "exposure", "contrast", "highlights", "shadows", "whites",
               "blacks", "midtones", "warmth", "tint", "vibrance", "saturation", "reds",
               "texture", "clarity", "sharpness", "sharpen_mask", "denoise")


def _suggest_crop(recipe: Recipe, image, faces: list[dict]) -> None:
    oriented = rotate_quarter(image, recipe.turn)
    boxes = transform_faces_for_turn(faces, recipe.turn)
    alignment = Upright(recipe.straighten, recipe.perspective_x, recipe.perspective_y)
    recipe.crop_x, recipe.crop_y, recipe.crop_w, recipe.crop_h = suggest_smart_crop(oriented, boxes, alignment)


def _copy_fields(dst: Recipe, source: Recipe | Upright, names: tuple[str, ...]) -> None:
    for name in names:
        setattr(dst, name, getattr(source, name))


def _describe_alignment(recipe: Recipe) -> None:
    recipe.diagnosis = recipe.diagnosis.split("\n构图 · ")[0]
    parts = []
    if recipe.straighten:
        parts.append(f"旋转 {recipe.straighten:+.1f}°")
    if recipe.perspective_y:
        parts.append(f"垂直透视 {recipe.perspective_y:+.1f}")
    if recipe.perspective_x:
        parts.append(f"水平透视 {recipe.perspective_x:+.1f}")
    if parts:
        recipe.diagnosis += "\n构图 · " + " · ".join(parts)


def _refresh_edited_thumb(photo_id: str, small_bgr: Any, recipe: Recipe, faces: list[dict[str, Any]],
                          *, suffix: str = "_ed") -> str:
    """Render and persist an AI-retouched WebP thumbnail so Gallery & Report immediately show finished look."""
    lib_dir = runtime.library_dir
    rendered = render_photo_recipe(
        small_bgr,
        recipe,
        faces,
        matte_engine=runtime.matte_engine,
        matte_cache_key=f"thumb:{photo_id}",
    )
    thumb_ed = resize_limit(rendered, 480)
    ed_rel = f"cache/thumbs/{photo_id[:16]}{suffix}.webp"
    save_webp(thumb_ed, lib_dir / ed_rel, quality=86)
    return ed_rel


def _ingest_single_pair(
    jpg_path: Path | None,
    raw_path: Path | None,
    batch_name: str,
    scene: str,
    look: str,
    strength: int,
    run_face_scan: bool,
    changed: set[str] | None = None,
) -> tuple[str, bool]:
    """Index local originals by reference only."""
    primary = jpg_path if jpg_path is not None else raw_path
    assert primary is not None
    db = runtime.db
    settings = config_manager.settings
    lib_dir = runtime.library_dir
    jpg_rel = jpg_path.as_posix() if jpg_path else ""
    raw_rel = raw_path.as_posix() if raw_path else ""
    stamp = signature(jpg_path, raw_path)
    known = db.fetchone(
        "SELECT id,scanned FROM visible_photos WHERE jpg_rel_path=? AND raw_rel_path=? AND source_signature=?",
        (jpg_rel, raw_rel, stamp),
    )
    available = run_face_scan and runtime.face_engine.backend_name != "uninitialized"
    if known and (known["scanned"] or not available):
        return known["id"], False

    # Byte-identical files in distinct folders can have separate adjustments.
    identity = f"local:{os.path.normcase(str(primary.absolute()))}:{sha256_file(primary)}"
    photo_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def archive_replaced_reference() -> None:
        db.execute(
            """UPDATE photos SET archived=1 WHERE archived=0 AND id!=? AND source_signature!=''
               AND ((jpg_rel_path=? AND jpg_rel_path!='') OR (raw_rel_path=? AND raw_rel_path!=''))""",
            (photo_id, jpg_rel, raw_rel),
        )

    if changed is not None:
        changed.add(photo_id)
    previous = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if previous and (previous["scanned"] or not available):
        # Refresh the reference without losing manual labels, picks or edits.
        changes = {"jpg_rel_path": jpg_rel, "raw_rel_path": raw_rel, "source_signature": stamp, "archived": 0,
                   "file_name": primary.name, "batch_name": batch_name}
        db.update_photo_fields(photo_id, changes)
        archive_replaced_reference()
        return photo_id, False

    cap_dt = extract_capture_time(primary)
    use_raw = not jpg_rel or bool(settings.use_raw_when_available and raw_rel)
    if previous and raw_rel and jpg_rel:
        use_raw = bool(previous["use_raw"])
    decode_path = raw_path if use_raw else jpg_path
    assert decode_path is not None
    img_bgr = decode_image_bgr(decode_path, use_raw_half=True)
    h, w = img_bgr.shape[:2]

    # Small analysis copy (max side 800) & WebP thumbnail (max side 420)
    small = resize_limit(img_bgr, 800)
    gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    dhash = compute_dhash(gray_small)

    thumb = resize_limit(small, 420)
    thumb_rel = f"cache/thumbs/{photo_id[:16]}.webp"
    save_webp(thumb, lib_dir / thumb_rel, quality=84)

    # Face detection & analysis (run on <=1600px image for speed & accuracy)
    faces: list[dict[str, Any]] = []
    scanned = False
    if available:
        det_img = resize_limit(img_bgr, 1600)
        faces = runtime.face_engine.detect_and_analyze(det_img, photo_id, lib_dir, settings)
        scanned = True

    # Estimate geometry only after locating faces near the image edges.
    upright = estimate_upright(small, faces) if settings.auto_straighten else Upright()
    light = measure_light(small, faces)
    facts = evaluate_cull_facts(small, faces, horizon_angle=upright.straighten, settings=settings, face_median=light.face_median)

    profile = next((p for p in settings.custom_profiles if p.name == look), None)
    eff_look = "natural" if profile is not None else look
    learned = (
        get_learned_develop_offset(db, light, scene=scene, batch_name=batch_name)
        if profile is None and settings.auto_learn_develop
        else None
    )
    recipe = suggest_recipe(
        light,
        strength=strength,
        scene=scene,
        look=eff_look,
        profile=profile,
        learned_offset=learned,
        auto_face_lift=settings.auto_face_lift,
        auto_portrait_glow=settings.auto_portrait_glow,
        auto_de_shine=settings.auto_de_shine,
        auto_eye_bright=settings.auto_eye_bright,
        auto_subject_pop=settings.auto_subject_pop,
    )
    _copy_fields(recipe, upright, ALIGNMENT)
    if settings.auto_smart_crop:
        _suggest_crop(recipe, small, faces)
    _describe_alignment(recipe)
    auto_recipe = recipe.model_dump_json()
    if previous and (previous["manual"] or previous["reviewed"]):
        recipe = Recipe.model_validate_json(previous["recipe_json"])
    edited_thumb_rel = _refresh_edited_thumb(photo_id, small, recipe, faces)
    editorial = infer_offline_editorial_metadata(facts, light, faces, is_burst_best=True)

    record = {
        "id": photo_id,
        "file_name": primary.name,
        "jpg_rel_path": jpg_rel,
        "raw_rel_path": raw_rel,
        "source_signature": stamp,
        "thumb_rel_path": thumb_rel,
        "edited_thumb_rel_path": edited_thumb_rel,
        "batch_name": batch_name,
        "event_segment": editorial["event_segment"],
        "stage": "",
        "tags": "",
        "captured_at": cap_dt.isoformat(timespec="seconds"),
        "width": w,
        "height": h,
        "dhash": dhash,
        "burst_group_id": 0,
        "is_burst_best": 1,
        "cull_score": facts.score,
        "aesthetic_score": editorial["aesthetic_score"],
        "publish_tier": editorial["publish_tier"],
        "ai_comment": editorial["ai_comment"],
        "vlm_analyzed": 0,
        "cull_flags_json": json.dumps(facts.flags, ensure_ascii=False),
        "ai_filtered": 1 if facts.filter_categories else 0,
        "filter_categories_json": json.dumps(facts.filter_categories, ensure_ascii=False),
        "facts_json": facts.model_dump_json(),
        "light_json": light.model_dump_json(),
        "pick": "",
        "stars": 0,
        "reviewed": 0,
        "manual": 0,
        "scanned": 1 if scanned else 0,
        "use_raw": 1 if use_raw else 0,
        "recipe_json": recipe.model_dump_json(),
        "auto_recipe_json": auto_recipe,
        "created_at": now_iso(),
    }
    if stamp != signature(jpg_path, raw_path):
        raise ValueError("原片在扫描期间发生变化，请重新扫描")
    if previous:
        for key in ("pick","stars","tags","stage","reviewed","manual","created_at","vlm_analyzed"):
            record[key] = previous[key]
        if previous["vlm_analyzed"]:
            for key in ("event_segment","publish_tier","aesthetic_score","ai_comment"):
                record[key] = previous[key]
        db.update_photo_fields(photo_id, {"archived": 0})
    db.upsert_photo(record)
    archive_replaced_reference()
    if faces:
        db.insert_faces(photo_id, faces)
    return photo_id, previous is None


faces_router = APIRouter(prefix="/api/faces")


@faces_router.get("/{face_id}/crop")
@router.get("/faces/{face_id}/crop", include_in_schema=False)
def get_face_crop(face_id: str) -> Response:
    row = runtime.db.fetchone("SELECT crop_rel_path FROM visible_faces WHERE id=?", (face_id,))
    if not row or not row.get("crop_rel_path"):
        raise HTTPException(404, "人脸缩略图不存在")
    path = runtime.library_dir / row["crop_rel_path"]
    if not path.exists():
        raise HTTPException(404, "人脸缩略图文件缺失")
    return FileResponse(str(path), media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})


@router.get("/batches")
def list_batches() -> list[dict[str, Any]]:
    return runtime.db.list_batches()


class RemoveBatchRequest(BaseModel):
    batch_name: str


@router.post("/batches/remove")
def remove_batch(req: RemoveBatchRequest) -> dict[str, Any]:
    if job_manager.busy():
        raise HTTPException(409, "请等当前任务结束再操作")
    db = runtime.db
    name = req.batch_name
    with db._lock, db._conn as conn:
        photos = conn.execute("SELECT id,thumb_rel_path,edited_thumb_rel_path FROM photos WHERE batch_name=?", (name,)).fetchall()
        if not photos:
            raise HTTPException(404, "该活动已移除或不存在")
        crops = conn.execute("""SELECT crop_rel_path FROM faces JOIN photos ON faces.photo_id=photos.id
                                WHERE photos.batch_name=?""", (name,)).fetchall()
        conn.execute("DELETE FROM photos WHERE batch_name=?", (name,))
        # Historical and shared cache paths must not remove another activity's thumbnails.
        keep = {Path(r[0]) for r in conn.execute("""
            SELECT thumb_rel_path FROM photos UNION SELECT edited_thumb_rel_path FROM photos
            UNION SELECT crop_rel_path FROM faces""") if r[0]}
        db.cluster_labels.clear()
    preview_cache.clear()
    if runtime._matte_engine is not None:
        runtime._matte_engine.clear_cache()

    root = db.library_dir.resolve()
    def discard(rel: str, kind: str):
        if not rel:
            return
        relative = Path(rel)
        if (relative in keep or relative.parent != Path("cache") / kind
                or relative.suffix.lower() != ".webp" or ":" in rel):
            return
        path = root / relative
        try:
            if path.resolve() == path and not path.is_symlink():
                path.unlink(missing_ok=True)
        except OSError:
            # Windows can briefly hold a thumbnail open while a response finishes.
            return
    for pid, thumb, edited in photos:
        discard(thumb, "thumbs")
        discard(edited, "thumbs")
        for suffix in ("_ed", "_sync", "_sync2"):
            discard(f"cache/thumbs/{pid[:16]}{suffix}.webp", "thumbs")
    for (rel,) in crops:
        discard(rel, "faces")
    return {"removed_photos": len(photos), "batch_name": name}


@router.get("/report")
def get_editorial_report(batch: str = "") -> dict[str, Any]:
    """
    '活动智能出片报告' API:
    Groups AI-recommended publishable photos by activity segment (领导致辞/颁奖授牌/合影留念...),
    surfaces key people detected in this event, and summarizes the categorized AI-filtered waste pool.
    """
    db = runtime.db
    where = "batch_name=?" if batch else "1=1"
    params: tuple[Any, ...] = (batch,) if batch else ()
    rows = db.fetchall(
        f"SELECT * FROM visible_photos WHERE {where} ORDER BY aesthetic_score DESC, cull_score DESC, captured_at ASC",
        params,
    )
    if not rows:
        return {
            "batch": batch,
            "summary": {
                "total": 0, "hero_count": 0, "pick_count": 0,
                "recommended_count": 0, "backup_count": 0,
                "filtered_count": 0, "vlm_analyzed_count": 0,
            },
            "person_picks": [],
            "segments": [],
            "all_recommended": [],
            "key_people": [],
            "filter_counts": {k: 0 for k in FILTER_CATEGORIES},
        }

    settings = config_manager.settings
    fmap = db.get_faces_for_photos([r["id"] for r in rows], analysis=True, landmarks=False)
    cull_weights = get_active_cull_weights(db) if settings.auto_learn_cull else None
    counts = selection_face_counts(db, rows, fmap)
    groups = batch_groups(rows, fmap, settings.face_cluster_eps, db=db, face_counts=counts)
    for row in rows:
        attach_scores(row, cull_weights)

    # Only materialize recipes, light stats and face models for photos actually returned.
    by_id: dict[str, PhotoSummary] = {}

    def summary(row):
        pid = row["id"]
        if pid not in by_id:
            by_id[pid] = _row_to_photo_summary(row, fmap.get(pid, []))
        return by_id[pid]

    person_picks = []
    for group in groups:
        choices = shortlist(group)
        if not choices:
            continue
        first = choices[0]
        primary = summary(first)
        # Group membership can change through face naming between two re-culls.
        # Reflect the guarantee in this read-only report without writing from GET.
        if primary.ai_filtered and primary.pick != "P":
            primary.ai_filtered = False
            primary.filter_categories = []
            primary.cull_flags.append("组内保底，请复核")
            primary.ai_comment = "本组最佳，请复核"
        if primary.publish_tier != "hero":
            primary.publish_tier = "pick"
        face = group.faces.get(primary.id)
        cover = (f"/api/faces/{face['id']}/crop"
                 if face and face.get("crop_rel_path") else primary.thumb_url)
        person_picks.append({
            "group_id": group.group_id, "label": group.label, "kind": group.kind,
            "batch_name": group.batch, "total_photos": len(group.rows), "cover_url": cover,
            "primary": primary.model_dump(), "reasons": reasons(first, group),
            "alternatives": [summary(row).model_dump() for row in choices[1:]],
        })

    filter_counts: dict[str, int] = {k: 0 for k in FILTER_CATEGORIES}
    hero_cnt = pick_cnt = backup_cnt = filtered_cnt = vlm_cnt = 0
    by_seg: dict[str, list[PhotoSummary]] = {}
    seg_totals: dict[str, int] = {}

    backups = []
    for row in rows:
        vlm_cnt += bool(row["vlm_analyzed"])
        seg = row["event_segment"] or "活动现场"
        seg_totals[seg] = seg_totals.get(seg, 0) + 1
        # Primary picks above can be promoted in memory without changing the database.
        shown = by_id.get(row["id"])
        filtered = shown.ai_filtered if shown else row["ai_filtered"]
        tier = shown.publish_tier if shown else row["publish_tier"]
        if filtered and row["pick"] != "P":
            filtered_cnt += 1
            try:
                categories = json.loads(row["filter_categories_json"] or "[]")
            except ValueError:
                categories = []
            for c in categories:
                if c in filter_counts:
                    filter_counts[c] += 1
        elif row["pick"] != "X":
            if row["pick"] == "P" or tier in ("hero", "pick"):
                if tier == "hero":
                    hero_cnt += 1
                else:
                    pick_cnt += 1
                by_seg.setdefault(seg, []).append(summary(row))
            else:
                backups.append(row)

    backup_cnt = len(backups)
    if hero_cnt + pick_cnt == 0:
        for row in backups[:12]:
            by_seg.setdefault(row["event_segment"] or "活动现场", []).append(summary(row))
            pick_cnt += 1
            backup_cnt -= 1

    seg_order = {name: i for i, name in enumerate(EVENT_SEGMENTS)}
    segments_out: list[dict[str, Any]] = []
    all_recommended: list[dict[str, Any]] = []

    for seg in sorted(by_seg.keys(), key=lambda k: (seg_order.get(k, 99), -len(by_seg[k]))):
        items = sorted(
            by_seg[seg],
            key=lambda x: (
                0 if x.pick == "P" else 1,
                0 if x.publish_tier == "hero" else 1,
                -x.aesthetic_score,
                -x.cull_score,
            ),
        )
        dumped = [it.model_dump() for it in items]
        segments_out.append({
            "segment": seg,
            "total_in_segment": seg_totals.get(seg, len(items)),
            "recommended_count": len(items),
            "photos": dumped,
        })
        all_recommended.extend(dumped)

    # Key people appearing in this scope
    person_scope = "ph.batch_name=?" if batch else "1=1"
    key_people = db.fetchall(
        f"""
        SELECT p.id, p.name, p.role_tag, p.cover_face_id,
               COUNT(DISTINCT f.photo_id) AS photo_count
        FROM faces f
        JOIN persons p ON f.person_id = p.id
        JOIN visible_photos ph ON ph.id=f.photo_id
        WHERE {person_scope} AND f.is_background=0
        GROUP BY p.id
        ORDER BY photo_count DESC
        LIMIT 12
        """,
        params,
    )
    for kp in key_people:
        kp["cover_url"] = f"/api/faces/{kp['cover_face_id']}/crop" if kp.get("cover_face_id") else ""

    return {
        "batch": batch,
        "summary": {
            "total": len(rows),
            "hero_count": hero_cnt,
            "pick_count": pick_cnt,
            "recommended_count": len(all_recommended),
            "backup_count": backup_cnt,
            "filtered_count": filtered_cnt,
            "vlm_analyzed_count": vlm_cnt,
        },
        "person_picks": person_picks,
        "segments": segments_out,
        "all_recommended": all_recommended,
        "key_people": key_people,
        "filter_counts": filter_counts,
    }


def _run_vlm_for_batch(batch: str, only_unanalyzed: bool, job: Any, cancel_ev: threading.Event) -> dict[str, Any]:
    settings = config_manager.settings
    if not settings.vlm_enabled:
        return {"analyzed": 0, "failed": 0, "message": "未开启视觉大模型候选终评"}
    db = runtime.db
    scope = "WHERE batch_name=?" if batch else ""
    pool = db.fetchall(f"SELECT * FROM visible_photos {scope} ORDER BY captured_at, file_name",
                       (batch,) if batch else ())
    fmap = db.get_faces_for_photos([p["id"] for p in pool], analysis=True)
    cull_weights = get_active_cull_weights(db) if settings.auto_learn_cull else None
    counts = selection_face_counts(db, pool, fmap)
    groups = batch_groups(pool, fmap, settings.face_cluster_eps, db=db, face_counts=counts)
    for row in pool:
        attach_scores(row, cull_weights)
    rows = vlm_candidates(groups, only_unanalyzed)
    total = len(rows)
    if total == 0:
        return {"analyzed": 0, "failed": 0, "message": "没有需要视觉大模型分析的照片"}

    done = 0
    failed = 0
    errors: list[str] = []

    for idx, row in enumerate(rows, start=1):
        if cancel_ev.is_set():
            break
        job_manager.update(job, idx - 1, total, f"视觉大模型深度审美分析 ({idx}/{total}) · {row['file_name']}")
        try:
            src = resolve_source_path(runtime.library_dir, row)
            img = decode_image_bgr(src, use_raw_half=True)
            small = resize_limit(img, 768)
            faces = fmap.get(row["id"], [])
            kind = row["_selection_kind"]
            ctx = f"画面类型为{SCENE_LABELS.get(kind, '单人特写')}，本地选片评分{row['cull_score']}"
            vlm = panorama_review(analyze_photo_with_vlm(small, settings, local_context=ctx), kind)

            # Merge VLM semantic issues into filter_categories & cull_flags
            current = db.fetchone("SELECT * FROM photos WHERE id=?", (row["id"],))
            if not current:
                continue
            facts = json.loads(current["facts_json"] or "{}")
            cats = list(facts.get("filter_categories", []))
            flags = list(facts.get("flags", []))
            issue_flag_map = {
                "mic_block": "话筒/手势挡脸",
                "mouth_bad": "AI判定口型/表情不佳",
                "head_down": "AI判定低头看稿",
                "eyes_closed": "AI判定闭眼",
                "bad_crop": "构图残缺/穿帮",
                "blurry": "AI判定主体模糊",
                "exposure_bad": "AI判定曝光异常",
            }
            for iss in vlm["issues"]:
                if iss not in cats:
                    cats.append(iss)
                lbl = issue_flag_map.get(iss)
                if lbl and lbl not in flags:
                    flags.append(lbl)

            ai_filtered = 1 if (vlm["publish_tier"] == "filtered" or len(cats) > 0) else 0
            # Optionally apply subtle VLM retouch hints if not manually edited
            recipe = Recipe.model_validate(json.loads(current.get("recipe_json") or "{}"))
            if not current["manual"] and not current["reviewed"] and current["use_raw"] == row["use_raw"]:
                hint = vlm.get("retouch_hint") or {}
                changed = False
                light = LightStats.model_validate_json(current.get("light_json") or "{}")
                low = light.face_low if light.face_low >= 0 else light.face_median
                if hint.get("backlit_face") and settings.auto_face_lift and 0 <= low < 136:
                    extra = min(34, (142 - low) * .65)
                    if recipe.face_lift < extra:
                        recipe.face_lift = round(extra)
                        changed = True
                if hint.get("need_de_shine") and settings.auto_de_shine > 0 and light.face_median >= 0:
                    recipe.de_shine = max(recipe.de_shine, min(58, settings.auto_de_shine * 1.2))
                    changed = True
                if hint.get("bg_distracting") and settings.auto_subject_pop and recipe.bg_dim < 18:
                    recipe.bg_dim = 18.0
                    changed = True
                if changed:
                    with db._lock:
                        fresh = db.fetchone("SELECT * FROM photos WHERE id=?", (row["id"],))
                        if fresh and not fresh["manual"] and not fresh["reviewed"] and (
                            fresh["recipe_json"], fresh["use_raw"]) == (current["recipe_json"], current["use_raw"]):
                            ed_rel = _refresh_edited_thumb(row["id"], small, recipe, faces)
                            db.update_photo_fields(row["id"], {
                                "recipe_json": recipe.model_dump_json(), "auto_recipe_json": recipe.model_dump_json(),
                                "edited_thumb_rel_path": ed_rel,
                            })

            db.update_photo_fields(
                row["id"],
                {
                    "event_segment": vlm["event_segment"],
                    "aesthetic_score": vlm["aesthetic_score"],
                    "publish_tier": "filtered" if ai_filtered else vlm["publish_tier"],
                    "ai_comment": vlm["ai_comment"],
                    "vlm_analyzed": 1,
                    "ai_filtered": ai_filtered,
                    "filter_categories_json": json.dumps(cats, ensure_ascii=False),
                    "cull_flags_json": json.dumps(flags, ensure_ascii=False),
                    "vlm_json": json.dumps(vlm, ensure_ascii=False),
                },
            )
            done += 1
        except Exception as exc:
            failed += 1
            errors.append(f"{row['file_name']}: {exc}")

    if done:
        recompute_burst_groups(db, batch or None, settings=settings)
    job_manager.update(job, total, total, f"视觉大模型分析完成：{done} 张成功，{failed} 张失败")
    return {"analyzed": done, "failed": failed, "errors": errors[:5]}


class VlmAnalyzeRequest(BaseModel):
    batch_name: str = ""
    only_unanalyzed: bool = True


@router.post("/vlm-analyze")
def start_vlm_analyze(req: VlmAnalyzeRequest) -> dict[str, Any]:
    s = config_manager.settings
    if not s.vlm_enabled:
        raise HTTPException(400, "当前为离线模式，请先在设置中允许视觉大模型分析")
    if not s.vlm_base_url or not s.vlm_model or (s.vlm_preset != "ollama" and not s.vlm_api_key.strip()):
        raise HTTPException(400, "请先在「设置 → 视觉大模型」中配置 API Key 与模型，或选择本机 Ollama")
    job = job_manager.start(
        "vlm_analyze",
        lambda j, ev: _run_vlm_for_batch(req.batch_name, req.only_unanalyzed, j, ev),
        "准备启动视觉大模型深度审美分析...",
    )
    return job.model_dump()


@router.get("")
def list_photos(
    batch: str = "",
    bucket: str = "all",
    filter_category: str = "",
    include_rescued: bool = False,
    person_ids: str = "",
    q: str = "",
    date_from: str = "",
    date_to: str = "",
    limit: int = Query(500, ge=1, le=5000),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    db = runtime.db
    conds = ["1=1"]
    params: list[Any] = []

    if batch:
        conds.append("p.batch_name=?")
        params.append(batch)
    if date_from:
        conds.append("p.captured_at >= ?")
        params.append(date_from)
    if date_to:
        conds.append("p.captured_at <= ?")
        params.append(date_to + "T23:59:59")

    pids = list(dict.fromkeys(s.strip() for s in person_ids.split(",") if s.strip()))
    for pid in pids:
        conds.append("p.id IN (SELECT f.photo_id FROM faces f WHERE f.person_id=? AND f.is_background=0)")
        params.append(pid)

    add_search_filter(q, conds, params)

    base_where = " AND ".join(conds)

    # Bucket & AI-filtered category counts over current scope (local retouch workbench)
    scope_rows = db.fetchall(
        f"""
        SELECT p.id, p.pick, p.reviewed, p.is_burst_best, p.burst_group_id,
               p.cull_flags_json, p.ai_filtered, p.filter_categories_json
        FROM visible_photos p WHERE {base_where}
        """,
        tuple(params),
    )
    burst_counts: dict[int, int] = {}
    for r in scope_rows:
        gid = int(r["burst_group_id"] or 0)
        burst_counts[gid] = burst_counts.get(gid, 0) + 1

    filter_counts = {k: 0 for k in FILTER_CATEGORIES}
    ai_filtered_total = 0
    for r in scope_rows:
        if r.get("ai_filtered") and (include_rescued or r.get("pick") != "P"):
            ai_filtered_total += 1
            try:
                cats = json.loads(r.get("filter_categories_json") or "[]")
            except Exception:
                cats = []
            for c in cats:
                if c in filter_counts:
                    filter_counts[c] += 1

    counts = {
        "all": len(scope_rows),
        "best": sum(1 for r in scope_rows if not r.get("ai_filtered") and r["is_burst_best"] and r["pick"] != "X"),
        "burst": sum(1 for r in scope_rows if burst_counts.get(int(r["burst_group_id"] or 0), 0) > 1),
        "picked": sum(1 for r in scope_rows if r["pick"] == "P"),
        "ai_filtered": ai_filtered_total,
        "rejected": sum(1 for r in scope_rows if r["pick"] == "X"),
        "unreviewed": sum(1 for r in scope_rows if not r["reviewed"]),
        "flagged": sum(1 for r in scope_rows if r["cull_flags_json"] not in ("[]", "") and not r["reviewed"]),
    }

    bucket_conds = list(conds)
    bucket_params = list(params)
    order_by = "p.captured_at ASC, p.file_name ASC"
    if bucket == "best":
        bucket_conds.append("p.ai_filtered=0 AND p.is_burst_best=1 AND COALESCE(p.pick,'')!='X'")
        order_by = "p.cull_score DESC, p.captured_at ASC"
    elif bucket == "ai_filtered":
        bucket_conds.append("p.ai_filtered=1")
        if not include_rescued:
            bucket_conds.append("COALESCE(p.pick,'')!='P'")
        if filter_category and filter_category in FILTER_CATEGORIES:
            bucket_conds.append("p.filter_categories_json LIKE ?")
            bucket_params.append(f'%"{filter_category}"%')
        order_by = "p.cull_score ASC, p.captured_at ASC"
    elif bucket == "burst":
        multi_gids = [gid for gid, c in burst_counts.items() if c > 1]
        if not multi_gids:
            return {"total": 0, "counts": counts, "filter_counts": filter_counts, "items": []}
        ph = ",".join("?" for _ in multi_gids)
        bucket_conds.append(f"p.burst_group_id IN ({ph})")
        bucket_params.extend(multi_gids)
        order_by = "p.burst_group_id ASC, p.cull_score DESC"
    elif bucket == "picked":
        bucket_conds.append("p.pick='P'")
    elif bucket == "rejected":
        bucket_conds.append("p.pick='X'")
    elif bucket == "unreviewed":
        bucket_conds.append("p.reviewed=0")
    elif bucket == "flagged":
        bucket_conds.append("p.cull_flags_json != '[]' AND p.reviewed=0")

    where_sql = " AND ".join(bucket_conds)
    total_row = db.fetchone(f"SELECT COUNT(*) AS c FROM visible_photos p WHERE {where_sql}", tuple(bucket_params))
    total = int(total_row["c"]) if total_row else 0

    rows = db.fetchall(
        f"SELECT p.* FROM visible_photos p WHERE {where_sql} ORDER BY {order_by}, p.id LIMIT ? OFFSET ?",
        tuple(bucket_params + [limit, offset]),
    )
    fmap = db.get_faces_for_photos([r["id"] for r in rows], include_bg=False, landmarks=False)
    items = [_row_to_photo_summary(r, fmap.get(r["id"], [])) for r in rows]
    return {"total": total, "counts": counts, "filter_counts": filter_counts, "items": [i.model_dump() for i in items]}


@router.post("/re-cull")
def recull_all_photos() -> dict[str, Any]:
    """Re-apply latest mouth-pucker, head-down & burst rules across the existing local library."""
    return recull_library(runtime.db, config_manager.settings)


@router.get("/{photo_id}")
def get_photo(photo_id: str, include_bg: bool = False) -> dict[str, Any]:
    db = runtime.db
    row = db.fetchone("SELECT * FROM visible_photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    fmap = db.get_faces_for_photos([photo_id], include_bg=include_bg, landmarks=False)
    return _row_to_photo_summary(row, fmap.get(photo_id, [])).model_dump()


@router.post("/{photo_id}/reveal")
def reveal_photo_in_folder(photo_id: str) -> dict[str, Any]:
    """Open Windows Explorer directly to the photo's folder with the file selected."""
    settings = config_manager.settings
    db = runtime.db
    row = db.fetchone("SELECT * FROM visible_photos WHERE id=?", (photo_id,))
    if not row or db.library_dir != settings.active_dir:
        raise HTTPException(404, "照片不存在")
    try:
        if row.get("source_signature"):
            src = local_reference_source(row)
        else:
            src = resolve_source_path(db.library_dir, row)
            if not src.resolve().is_relative_to(db.library_dir.resolve()):
                raise ValueError("无效的本地图库路径")
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise HTTPException(403, "原片路径或签名无效") from exc
    except OSError as exc:
        raise HTTPException(404, f"原片暂时不可用，请检查磁盘或原片位置：{exc}") from exc
    if settings is not config_manager.settings or not src.is_file():
        raise HTTPException(404, "找不到原片文件，请检查原片是否已移动")
    try:
        reveal_in_explorer(src)
    except OSError as exc:
        raise HTTPException(500, f"无法打开文件资源管理器：{exc}") from exc
    return {"revealed": str(src), "folder": str(src.parent), "file_name": src.name}


@router.get("/{photo_id}/thumb")
def get_thumb(photo_id: str, original: bool = False) -> Response:
    row = runtime.db.fetchone("SELECT thumb_rel_path, edited_thumb_rel_path FROM visible_photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "缩略图不存在")
    rel = row.get("thumb_rel_path") if original else (row.get("edited_thumb_rel_path") or row.get("thumb_rel_path"))
    if not rel:
        raise HTTPException(404, "缩略图不存在")
    path = runtime.library_dir / rel
    if not path.exists():
        path = runtime.library_dir / (row.get("thumb_rel_path") or "")
    if not path.exists():
        raise HTTPException(404, "缩略图文件缺失")
    return FileResponse(str(path), media_type="image/webp", headers={"Cache-Control": "public, max-age=3600"})


@router.get("/{photo_id}/preview")
def get_preview(
    photo_id: str,
    original: bool = False,
    max_side: int = Query(1600, ge=320, le=3200),
) -> Response:
    db = runtime.db
    row = db.fetchone("SELECT * FROM visible_photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    src = resolve_source_path(runtime.library_dir, row)
    cache_key = f"{photo_id}:{'raw' if row.get('use_raw') else 'jpg'}"
    img = preview_cache.get_or_load(cache_key, src, max_side=max_side)
    if not original:
        recipe = Recipe.model_validate(json.loads(row.get("recipe_json") or "{}"))
        faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
        img = render_photo_recipe(
            img, recipe, faces, matte_engine=runtime.matte_engine, matte_cache_key=cache_key
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(500, "预览渲染失败")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.post("/{photo_id}/preview")
def post_live_preview(
    photo_id: str,
    recipe: Recipe,
    max_side: int = Query(1400, ge=320, le=2400),
    quality: int = Query(84, ge=50, le=96),
) -> Response:
    """Instant in-memory preview for live slider dragging without DB write."""
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    src = resolve_source_path(runtime.library_dir, row)
    cache_key = f"{photo_id}:{'raw' if row.get('use_raw') else 'jpg'}"
    img = preview_cache.get_or_load(cache_key, src, max_side=max_side)
    faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
    rendered = render_photo_recipe(
        img, recipe, faces, matte_engine=runtime.matte_engine, matte_cache_key=cache_key
    )
    ok, buf = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise HTTPException(500, "预览渲染失败")
    return Response(content=buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


class PhotoPatch(BaseModel):
    pick: Literal["", "P", "X"] | None = None
    stars: int | None = None
    reviewed: bool | None = None
    batch_name: str | None = None
    stage: str | None = None
    tags: str | None = None
    use_raw: bool | None = None
    recipe: Recipe | None = None
    manual: bool | None = None
    exclude_from_learning: bool | None = None


def _same_group_peers(db: Any, row: dict[str, Any]) -> list[dict[str, Any]]:
    """Find same-batch peers (same burst or same foreground person/cluster) for pairwise swap signals."""
    # Collect all foreground identities at once and avoid loading large recipes/landmarks.
    return db.fetchall("""
        WITH peers AS (
          SELECT id FROM photos WHERE burst_group_id=? AND burst_group_id>0
          UNION
          SELECT f.photo_id FROM faces me CROSS JOIN faces f ON f.person_id=me.person_id
            WHERE me.photo_id=? AND me.is_background=0 AND f.is_background=0
          UNION
          SELECT f.photo_id FROM faces me CROSS JOIN faces f ON f.cluster_id=me.cluster_id
            WHERE me.photo_id=? AND me.is_background=0 AND f.is_background=0
              AND me.person_id IS NULL AND f.person_id IS NULL AND me.cluster_id>0
        )
        SELECT p.id,p.pick,p.facts_json,p.cull_score,p.aesthetic_score,p.vlm_analyzed
        FROM peers JOIN visible_photos p ON p.id=peers.id
        WHERE p.batch_name=? AND p.id!=? AND p.exclude_from_learning=0 AND p.pick!='P'
        ORDER BY p.id
    """, (row.get("burst_group_id"), row["id"], row["id"], row["batch_name"], row["id"]))


@router.patch("/{photo_id}")
def patch_photo(photo_id: str, body: PhotoPatch) -> dict[str, Any]:
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    fields: dict[str, Any] = {}
    if body.pick is not None:
        fields["pick"] = body.pick
    if body.stars is not None:
        fields["stars"] = max(0, min(5, body.stars))
    if body.reviewed is not None:
        fields["reviewed"] = 1 if body.reviewed else 0
    if body.exclude_from_learning is not None:
        fields["exclude_from_learning"] = 1 if body.exclude_from_learning else 0
    if body.batch_name is not None:
        fields["batch_name"] = body.batch_name.strip() or row["batch_name"]
    if body.stage is not None:
        fields["stage"] = body.stage.strip()
    if body.tags is not None:
        fields["tags"] = body.tags.strip()
    if body.use_raw is not None:
        if not row["raw_rel_path" if body.use_raw else "jpg_rel_path"]:
            raise HTTPException(400, "没有对应的 RAW 或 JPG 原片")
        fields["use_raw"] = int(body.use_raw)
    if body.recipe is not None:
        fields["recipe_json"] = body.recipe.model_dump_json()
        fields["manual"] = 1 if body.manual is None else int(body.manual)
    elif body.manual is not None:
        fields["manual"] = int(body.manual)

    if body.recipe is not None or body.use_raw is not None:
        selected = {**row, **fields}
        src = resolve_source_path(runtime.library_dir, selected)
        small = preview_cache.get_or_load(f"{photo_id}:{'raw' if selected['use_raw'] else 'jpg'}", src, max_side=720)
        p_faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
        if body.use_raw is not None:
            fields["light_json"] = measure_light(small, p_faces).model_dump_json()
            fields["thumb_rel_path"] = f"cache/thumbs/{photo_id[:16]}.webp"
            save_webp(resize_limit(small, 420), runtime.library_dir / fields["thumb_rel_path"], quality=84)
            if runtime._matte_engine is not None:
                runtime._matte_engine.clear_cache()
        recipe = body.recipe or Recipe.model_validate_json(row["recipe_json"])
        fields["edited_thumb_rel_path"] = _refresh_edited_thumb(photo_id, small, recipe, p_faces)

    db.update_photo_fields(photo_id, fields)
    settings = config_manager.settings
    fresh = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if fresh is not None:
        if body.exclude_from_learning is not None:
            set_photo_learning_excluded(db, photo_id, body.exclude_from_learning)
        excluded = bool(fresh.get("exclude_from_learning"))
        if not excluded:
            if settings.auto_learn_cull and (body.pick is not None or body.stars is not None):
                peers = _same_group_peers(db, fresh) if body.pick == "P" else None
                record_cull_decision(db, fresh, pick=body.pick, stars=body.stars, peer_rows=peers)
            elif not settings.auto_learn_cull and (body.pick is not None or body.stars is not None):
                # Opting out stops sampling, but retracting a previous signal must still work.
                if db.fetchone("SELECT 1 FROM cull_feedback WHERE active AND (photo_id=? OR loser_photo_id=?)",
                               (photo_id, photo_id)):
                    record_cull_decision(db, fresh, pick="" if body.pick is not None else None,
                                         stars=0 if body.stars is not None else None)
            if settings.auto_learn_develop and body.reviewed is True:
                record_develop_feedback(db, fresh, source="reviewed")
    if body.pick is not None or body.stars is not None or body.exclude_from_learning is True:
        recompute_burst_groups(db, row["batch_name"])
    return get_photo(photo_id)


@router.post("/{photo_id}/finalize-learning")
def finalize_photo_learning(photo_id: str) -> dict[str, Any]:
    """Capture finalized edit habit when leaving a picked photo in ReviewStudio."""
    settings = config_manager.settings
    if not settings.auto_learn_develop:
        return {"learned": False}
    row = runtime.db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row or int(row.get("exclude_from_learning") or 0):
        return {"learned": False}
    if row.get("pick") != "P" or not row.get("manual"):
        return {"learned": False}
    res = record_develop_feedback(runtime.db, row, source="picked_leave")
    return {"learned": res is not None}


class AutoRetouchRequest(BaseModel):
    scene: str = "auto"
    look: str = "natural"
    strength: int = 1
    mode: Literal["all", "geometry", "tone", "crop"] = "all"
    upright_mode: Literal["auto", "level", "vertical"] = "auto"
    apply_crop: bool = False


@router.post("/{photo_id}/auto-retouch")
def auto_retouch_photo(photo_id: str, req: AutoRetouchRequest) -> dict[str, Any]:
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    current = Recipe.model_validate_json(row.get("recipe_json") or "{}")
    baseline = Recipe.model_validate_json(row.get("auto_recipe_json") or "{}")
    src = resolve_source_path(runtime.library_dir, row)
    small = preview_cache.get_or_load(f"{photo_id}:{'raw' if row['use_raw'] else 'jpg'}", src, max_side=800)
    faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
    settings = config_manager.settings
    # Always remeasure the unedited source, including older imports and RAW/JPG switches.
    light = measure_light(small, faces)
    result = current.model_copy()
    if req.mode == "crop":
        # Suggestions are transient until the user confirms the frame.
        _suggest_crop(result, small, faces)
        return _row_to_photo_summary({**row, "recipe_json": result.model_dump_json()}, faces).model_dump()
    if req.mode in ("all", "tone"):
        profile = next((p for p in settings.custom_profiles if p.name == req.look), None)
        learned = (
            get_learned_develop_offset(
                db, light, scene=req.scene,
                batch_name=str(row.get("batch_name") or ""),
                stage=str(row.get("stage") or ""),
                event_segment=str(row.get("event_segment") or ""),
            )
            if profile is None and settings.auto_learn_develop
            else None
        )
        proposed = suggest_recipe(
            light, strength=req.strength, scene=req.scene, look="natural" if profile else req.look,
            profile=profile, learned_offset=learned, auto_face_lift=settings.auto_face_lift,
            auto_portrait_glow=settings.auto_portrait_glow, auto_de_shine=settings.auto_de_shine,
            auto_eye_bright=settings.auto_eye_bright, auto_subject_pop=settings.auto_subject_pop,
        )
        if req.mode == "all":
            _copy_fields(proposed, current, FRAMING)
            result = proposed
        else:
            _copy_fields(result, proposed, TONE_FIELDS)
            _copy_fields(baseline, proposed, TONE_FIELDS)
            result.diagnosis = proposed.diagnosis.split(" · 人像通透精修")[0] + " · 保留当前人像参数"
            baseline.diagnosis = result.diagnosis

    if req.mode == "geometry" or (req.mode == "all" and settings.auto_straighten):
        oriented = rotate_quarter(small, result.turn)
        oriented_faces = transform_faces_for_turn(faces, result.turn)
        upright = estimate_upright(oriented, oriented_faces, mode=req.upright_mode)
        _copy_fields(result, upright, ALIGNMENT)
        _copy_fields(baseline, upright, ALIGNMENT)
    if req.apply_crop and req.mode != "tone":
        _suggest_crop(result, small, faces)
        _copy_fields(baseline, result, FRAMING)
    _describe_alignment(result)
    if req.mode == "all":
        baseline = result
    else:
        _describe_alignment(baseline)
    db.update_photo_fields(photo_id, {
        "recipe_json": result.model_dump_json(), "auto_recipe_json": baseline.model_dump_json(),
        "manual": int(req.mode != "all" and row["manual"]), "reviewed": 0,
        "light_json": light.model_dump_json(),
        "edited_thumb_rel_path": _refresh_edited_thumb(photo_id, small, result, faces),
    })
    return get_photo(photo_id)


@router.post("/{photo_id}/reset")
def reset_photo(photo_id: str, to_neutral: bool = False) -> dict[str, Any]:
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    if to_neutral:
        r = Recipe(look="原片")
    else:
        r = Recipe.model_validate(json.loads(row.get("auto_recipe_json") or "{}"))
    upd: dict[str, Any] = {"recipe_json": r.model_dump_json(), "manual": 0, "reviewed": 0}
    src = resolve_source_path(runtime.library_dir, row)
    small = preview_cache.get_or_load(f"{photo_id}:{'raw' if row['use_raw'] else 'jpg'}", src, max_side=720)
    p_faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
    upd["edited_thumb_rel_path"] = _refresh_edited_thumb(photo_id, small, r, p_faces)
    db.update_photo_fields(photo_id, upd)
    return get_photo(photo_id)


@router.post("/{photo_id}/compare-looks")
def compare_looks(photo_id: str, scene: str = "auto", strength: int = 1) -> list[dict[str, Any]]:
    db = runtime.db
    row = db.fetchone("SELECT * FROM photos WHERE id=?", (photo_id,))
    if not row:
        raise HTTPException(404, "照片不存在")
    src = resolve_source_path(runtime.library_dir, row)
    base = preview_cache.get_or_load(f"{photo_id}:{'raw' if row.get('use_raw') else 'jpg'}", src, max_side=720)
    faces = db.get_faces_for_photos([photo_id], include_bg=False).get(photo_id, [])
    light = measure_light(base, faces)
    cur_recipe = Recipe.model_validate(json.loads(row.get("recipe_json") or "{}"))
    settings = config_manager.settings

    def enc(img: Any) -> str:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    orig_recipe = Recipe(look="原片")
    _copy_fields(orig_recipe, cur_recipe, ALIGNMENT + FRAMING)
    _describe_alignment(orig_recipe)
    items: list[dict[str, Any]] = [
        {"key": "__original__", "title": "原片", "recipe": orig_recipe.model_dump(), "image": enc(render_photo_recipe(base, orig_recipe, faces))}
    ]
    for key, title in LOOKS.items():
        r = suggest_recipe(
            light, strength=strength, scene=scene, look=key,
            auto_face_lift=settings.auto_face_lift,
            auto_portrait_glow=settings.auto_portrait_glow, auto_de_shine=settings.auto_de_shine,
            auto_eye_bright=settings.auto_eye_bright, auto_subject_pop=settings.auto_subject_pop,
        )
        _copy_fields(r, cur_recipe, ALIGNMENT + FRAMING)
        _describe_alignment(r)
        items.append({"key": key, "title": title, "recipe": r.model_dump(), "image": enc(render_photo_recipe(base, r, faces, matte_engine=runtime.matte_engine, matte_cache_key=f"cmp:{photo_id}"))})

    for prof in settings.custom_profiles:
        r = suggest_recipe(
            light, strength=strength, scene=prof.scene if scene == "auto" else scene, look="natural",
            profile=prof, auto_face_lift=settings.auto_face_lift,
            auto_portrait_glow=settings.auto_portrait_glow, auto_de_shine=settings.auto_de_shine,
            auto_eye_bright=settings.auto_eye_bright, auto_subject_pop=settings.auto_subject_pop,
        )
        _copy_fields(r, cur_recipe, ALIGNMENT + FRAMING)
        _describe_alignment(r)
        items.append({"key": prof.name, "title": f"个人 · {prof.name}", "recipe": r.model_dump(), "image": enc(render_photo_recipe(base, r, faces, matte_engine=runtime.matte_engine, matte_cache_key=f"cmp:{photo_id}"))})
    return items


_PORTRAIT = ("face_lift", "subject_pop", "bg_dim", "portrait_glow", "de_shine", "eye_bright", "skin_smooth")
_SYNC_FIELDS = TONE_FIELDS[2:] + _PORTRAIT


def _sync_source(req: BatchSyncRequest):
    row = runtime.db.fetchone("SELECT * FROM visible_photos WHERE id=?", (req.source_photo_id,))
    if not row:
        raise HTTPException(404, "源照片不存在")
    return row


def _sync_targets(db, req, src):
    if req.target_photo_ids:
        ids = sorted(set(req.target_photo_ids) - {src["id"]})
        for start in range(0, len(ids), 800):
            chunk = ids[start:start + 800]
            ph = ",".join("?" for _ in chunk)
            yield from db.fetchall(f"SELECT * FROM visible_photos WHERE id IN ({ph})", tuple(chunk))
    elif req.same_scene_auto:
        def seconds(row):
            try:
                return datetime.fromisoformat(row["captured_at"]).timestamp()
            except (ValueError, TypeError, OSError, OverflowError):
                return None
        origin = seconds(src)
        for row in db.fetchall("""
            SELECT * FROM visible_photos WHERE batch_name=? AND id!=? AND pick!='X' AND reviewed=0 AND manual=0
            AND COALESCE(NULLIF(stage,''),event_segment)=? ORDER BY captured_at,file_name,id
        """, (src["batch_name"], src["id"], src["stage"] or src["event_segment"])):
            time = seconds(row)
            if origin is None or (time is not None and abs(time - origin) <= req.time_window_minutes * 60):
                yield row


def _merge_sync(src, baseline, target, req):
    current = Recipe.model_validate_json(target["recipe_json"] or "{}")
    relative = req.same_scene_auto and not req.target_photo_ids
    merged = current.model_copy() if relative else src.model_copy()
    if relative:
        # Only transfer actual adjustments. Different faces retain their own automatic metering.
        for key in _SYNC_FIELDS:
            delta = getattr(src, key) - getattr(baseline, key)
            if abs(delta) < 1e-6:
                continue
            value = getattr(current, key) + delta
            low = 0 if key in _PORTRAIT + ("sharpness", "sharpen_mask", "denoise") else -100
            lo, hi = (-3, 3) if key == "exposure" else (low, 100)
            setattr(merged, key, round(max(lo, min(hi, value)), 3))
        for key in ("look", "process"):
            if getattr(src, key) != getattr(baseline, key):
                setattr(merged, key, getattr(src, key))
        light = LightStats.model_validate_json(target["light_json"] or "{}")
        if light.face_peak >= 240 or light.face_median >= 180:
            merged.exposure = min(merged.exposure, max(current.exposure, .02))
            for key in ("highlights", "whites", "subject_pop", "face_lift"):
                setattr(merged, key, min(getattr(merged, key), getattr(current, key)))
    _copy_fields(merged, src if req.sync_geometry else current, ALIGNMENT + FRAMING)
    if all(getattr(merged, k) == getattr(current, k) for k in type(current).model_fields if k != "diagnosis"):
        return None
    return merged


def _run_sync(req, src, job=None, cancel=None):
    db = runtime.db
    source_recipe = Recipe.model_validate_json(src["recipe_json"] or "{}")
    baseline = Recipe.model_validate_json(src["auto_recipe_json"] or "{}")
    targets = list(_sync_targets(db, req, src))
    total = len(targets)
    unavailable = unchanged = conflicts = processed = 0
    synced = []
    for start in range(0, total, 64):
        if cancel and cancel.is_set():
            break
        block = targets[start:start+64]
        faces = None
        for row in block:
            if cancel and cancel.is_set():
                break
            if job:
                job_manager.update(job, processed, total, f"同步同场景 {processed}/{total} · {row['file_name']}")
            merged = _merge_sync(source_recipe, baseline, row, req)
            if merged is None:
                unchanged += 1
                processed += 1
                continue
            merged.diagnosis = f"已从 {src['file_name']} 同步同场景参数"
            pid = row["id"]
            try:
                path = resolve_source_path(db.library_dir, row)
                small = preview_cache.get_or_load(f"{pid}:{'raw' if row['use_raw'] else 'jpg'}", path, max_side=720)
            except (OSError, ValueError, RuntimeError, cv2.error):
                unavailable += 1
                processed += 1
                continue
            if cancel and cancel.is_set():
                break
            if faces is None:
                faces = db.get_faces_for_photos([t["id"] for t in block])
            # Render off the DB lock into a different slot from interactive edits and the last good thumb.
            suffix = "_sync2" if (row.get("edited_thumb_rel_path") or "").endswith("_sync.webp") else "_sync"
            edited = _refresh_edited_thumb(pid, small, merged, faces.get(pid, []), suffix=suffix)
            with db._lock, db._conn as conn:
                if cancel and cancel.is_set():
                    (db.library_dir / edited).unlink(missing_ok=True)
                    break
                changed = conn.execute("""
                    UPDATE photos SET recipe_json=?, manual=1, edited_thumb_rel_path=?
                    WHERE id=? AND archived=0 AND recipe_json=? AND use_raw=? AND manual=?
                    AND reviewed=? AND pick=? AND batch_name=? AND stage=? AND event_segment=?
                """, (merged.model_dump_json(), edited, pid, row["recipe_json"], row["use_raw"],
                      row["manual"], row["reviewed"], row["pick"], row["batch_name"], row["stage"],
                      row["event_segment"])).rowcount
            if changed:
                synced.append(pid)
            else:
                conflicts += 1
                (db.library_dir / edited).unlink(missing_ok=True)
            processed += 1
    if job:
        job_manager.update(job, processed, total, f"已同步 {len(synced)} 张 · 无变化 {unchanged} · 原片不可用 {unavailable} · 编辑已变化 {conflicts}")
    return {"synced": len(synced), "unavailable": unavailable, "conflicts": conflicts, "unchanged": unchanged,
            "updated_ids": synced}


@router.post("/batch-sync")
def batch_sync(req: BatchSyncRequest) -> dict[str, Any]:
    result = _run_sync(req, _sync_source(req))
    return {k: result[k] for k in ("synced", "unavailable")}


@router.post("/batch-sync-job")
def batch_sync_job(req: BatchSyncRequest) -> dict[str, Any]:
    src = _sync_source(req)
    job = job_manager.start("batch-sync", lambda job, cancel: _run_sync(req, src, job, cancel), "正在匹配同场景照片…")
    return job_manager.get(job.id).model_dump()


@router.post("/import")
def start_import_folder(req: ImportRequest) -> dict[str, Any]:
    folder = Path(req.folder_path)
    if not folder.is_absolute() or ".." in folder.parts:
        raise HTTPException(400, "请选择本机绝对路径")
    if req.import_mode == "move":
        raise HTTPException(400, "本地打开文件夹不会移动原片")
    if folder.drive.startswith("\\\\"):
        raise HTTPException(400, "请选择本机硬盘上的文件夹")
    folder = folder.resolve()
    if folder.drive.startswith("\\\\"):
        raise HTTPException(400, "请选择本机硬盘上的文件夹")
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(400, f"目录不存在: {req.folder_path}")

    parsed_name, _ = parse_event_folder(str(folder))
    batch_name = req.batch_name.strip() or parsed_name

    def work(job: Any, cancel_ev: threading.Event) -> dict[str, Any]:
        job_manager.update(job, 0, 0, f"正在扫描目录 {folder.name}...")
        pairs = scan_folder_pairs(folder, recursive=req.recursive, cancel=cancel_ev)
        total = len(pairs)
        if total == 0:
            job_manager.update(job, 0, 0, "未找到 JPG 或 RAW 照片")
            return {"imported": 0, "skipped": 0, "failed": 0, "batch_name": batch_name}

        imported = 0
        skipped = 0
        errors: list[str] = []
        touched: set[str] = set()
        changed: set[str] = set()
        for idx, (jpg_p, raw_p) in enumerate(pairs, start=1):
            if cancel_ev.is_set():
                break
            fname = (jpg_p or raw_p).name  # type: ignore
            job_manager.update(job, idx - 1, total, f"导入与分析 ({idx}/{total}) · {fname}")
            try:
                _, is_new = _ingest_single_pair(
                    jpg_p, raw_p, batch_name, req.scene, req.look, req.strength, req.run_face_scan, changed
                )
                touched.add(batch_name)
                if is_new:
                    imported += 1
                else:
                    skipped += 1
            except Exception as exc:
                errors.append(f"{fname}: {exc}")

        learning_stats: dict[str, Any] = {}
        if req.run_face_scan and changed:
            job_manager.update(job, total, total, "正在运行人脸自学习分类与聚类...")
            learner = ActiveFaceLearner(runtime.db, config_manager.settings)
            learning_stats = learner.retrain_and_reclassify()

        if changed:
            job_manager.update(job, total, total, "正在计算人物分组与连拍最佳帧…")
            recompute_burst_groups(runtime.db, batch_name, remeasure=True)
        vlm_stats: dict[str, Any] = {}
        cur_s = config_manager.settings
        if (
            cur_s.vlm_enabled
            and imported > 0
            and not cancel_ev.is_set()
            and cur_s.vlm_base_url
            and cur_s.vlm_model
            and (cur_s.vlm_preset == "ollama" or cur_s.vlm_api_key.strip())
        ):
            vlm_stats = _run_vlm_for_batch(batch_name, True, job, cancel_ev)

        job_manager.update(
            job,
            total,
            total,
            f"完成：新增 {imported} 张，去重 {skipped} 张，失败 {len(errors)} 张",
        )
        return {
            "imported": imported,
            "skipped": skipped,
            "failed": len(errors),
            "errors": errors[:10],
            "batch_name": next(iter(touched)) if len(touched) == 1 else "",
            "learning": learning_stats,
            "vlm": vlm_stats,
        }

    job = job_manager.start("import", work, f"开始导入 {batch_name}")
    return job.model_dump()


@router.post("/export")
def start_export(req: ExportRequest) -> dict[str, Any]:
    if not req.output_dir.strip():
        raise HTTPException(400, "请指定导出目录")

    def work(job: Any, cancel_ev: threading.Event) -> dict[str, Any]:
        return export_photos(
            runtime.db,
            runtime.library_dir,
            req,
            cancel=cancel_ev,
            progress_cb=lambda c, t, m: job_manager.update(job, c, t, m),
            matte_engine=runtime.matte_engine,
        )

    job = job_manager.start("export", work, "准备导出成片...")
    return job.model_dump()


@router.post("/learn-style")
async def learn_style_profile(
    name: str = Form(...),
    scene: str = Form("auto"),
    finished_files: list[UploadFile] = File(...),
    original_files: list[UploadFile] | None = File(None),
) -> dict[str, Any]:
    settings = config_manager.settings
    clean_name = name.strip()
    if not clean_name or any(p.name == clean_name for p in settings.custom_profiles):
        raise HTTPException(400, "风格名称为空或已存在")

    orig_map: dict[str, bytes] = {}
    if original_files:
        for uf in original_files:
            stem = Path(uf.filename or "").stem.lower()
            orig_map[stem] = await uf.read()

    fin_imgs = []
    orig_imgs = []
    import numpy as np

    for uf in finished_files:
        raw_bytes = await uf.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            continue
        fin_imgs.append(im)
        stem = Path(uf.filename or "").stem.lower()
        if stem in orig_map:
            o_arr = np.frombuffer(orig_map[stem], dtype=np.uint8)
            orig_imgs.append(cv2.imdecode(o_arr, cv2.IMREAD_COLOR))
        else:
            orig_imgs.append(None)

    try:
        profile = calibrate_style_from_samples(clean_name, scene, fin_imgs, orig_imgs)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    settings.custom_profiles.append(profile)
    config_manager.save()
    return profile.model_dump()


@router.delete("/{photo_id}")
def delete_photo(photo_id: str) -> dict[str, Any]:
    runtime.db.delete_photo(photo_id)
    return {"deleted": photo_id}
