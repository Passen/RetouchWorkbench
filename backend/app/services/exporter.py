from __future__ import annotations

import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import piexif

from ..config import config_manager
from ..database import Database, add_search_filter
from ..models import ExportRequest, Recipe
from .geometry_portrait import render_photo_recipe
from .library import decode_image_bgr, local_reference_source, resize_limit, safe_filename


def _build_exif_bytes(src_path: Path, keywords: list[str], batch_name: str, fallback_jpg: Path | None = None) -> bytes | None:
    exif_source = src_path if src_path.suffix.lower() in (".jpg", ".jpeg") else fallback_jpg
    try:
        exif_dict = (
            piexif.load(str(exif_source))
            if (exif_source and exif_source.exists() and exif_source.suffix.lower() in (".jpg", ".jpeg"))
            else {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
        )
    except Exception:
        exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}, "thumbnail": None}
    # Clear orientation since pixels are already rotated/normalized by OpenCV
    exif_dict.setdefault("0th", {})[piexif.ImageIFD.Orientation] = 1
    if keywords:
        kw_str = ";".join(keywords)
        # Windows File Explorer XPKeywords (UTF-16LE null-terminated)
        exif_dict["0th"][piexif.ImageIFD.XPKeywords] = (kw_str + "\x00").encode("utf-16le")
        exif_dict["0th"][piexif.ImageIFD.ImageDescription] = kw_str.encode("utf-8")
    if batch_name:
        exif_dict["0th"][piexif.ImageIFD.XPSubject] = (batch_name + "\x00").encode("utf-16le")
    exif_dict["0th"][piexif.ImageIFD.Software] = b"RetouchWorkbench v3"
    exif_dict["thumbnail"] = None
    exif_dict["1st"] = {}
    try:
        return piexif.dump(exif_dict)
    except Exception:
        return None


def resolve_source_path(library_dir: Path, photo: dict[str, Any]) -> Path:
    if photo.get("source_signature"):
        return local_reference_source(photo)
    # Read-only compatibility with the previous managed originals directory.
    fields = ["jpg_rel_path", "raw_rel_path"]
    if photo.get("use_raw"):
        fields.reverse()
    for field in fields:
        if not photo.get(field):
            continue
        rel = Path(photo[field])
        if rel.anchor or ".." in rel.parts or not rel.is_relative_to("originals"):
            raise ValueError("旧图库原片路径无效")
        src = library_dir / rel
        if src.is_file() and src.resolve() == library_dir.resolve() / rel:
            return src
    raise FileNotFoundError(f"找不到原片文件: {photo.get('file_name')}")


def export_photos(
    db: Database,
    library_dir: Path,
    req: ExportRequest,
    progress_cb: Any = None,
    matte_engine: Any = None,
    cancel: Any = None,
) -> dict[str, Any]:
    conds = ["1=1"]
    params: list[Any] = []
    add_search_filter(req.q, conds, params)
    if req.photo_ids:
        ph = ",".join("?" for _ in req.photo_ids)
        conds.append(f"id IN ({ph})")
        params.extend(req.photo_ids)
    if req.only_picked:
        conds.append("pick='P'")
    if req.only_reviewed:
        conds.append("reviewed=1")
    if req.batch_name:
        conds.append("batch_name=?")
        params.append(req.batch_name)
    if req.person_ids:
        for pid in req.person_ids:
            conds.append("EXISTS (SELECT 1 FROM faces f WHERE f.photo_id=p.id AND f.person_id=? AND f.is_background=0)")
            params.append(pid)

    photos = db.fetchall(
        f"SELECT p.* FROM visible_photos p WHERE {' AND '.join(conds)} ORDER BY captured_at ASC, file_name ASC, id",
        tuple(params),
    )
    if not photos:
        return {"exported": 0, "failed": 0, "output_dir": "", "errors": ["没有符合导出条件的照片"]}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest_root = Path(req.output_dir) / f"RetouchWorkbench_导出_{ts}"
    dest_root.mkdir(parents=True, exist_ok=False)

    faces_map = db.get_faces_for_photos([p["id"] for p in photos], include_bg=False)
    specs = req.specs or [{"name": "高清原寸", "max_side": 0, "quality": 100}]
    exported = 0
    errors: list[str] = []

    touched_scenes: set[str] = set()
    learning_errors: list[str] = []
    for idx, photo in enumerate(photos, start=1):
        if cancel is not None and cancel.is_set():
            break
        if progress_cb:
            progress_cb(idx, len(photos), f"正在导出 {idx}/{len(photos)} · {photo['file_name']}")
        try:
            p_faces = faces_map.get(photo["id"], [])
            person_names = sorted({f["person_name"] for f in p_faces if f.get("person_name")})

            src_path = resolve_source_path(library_dir, photo)
            img = decode_image_bgr(src_path, use_raw_half=False)
            recipe = Recipe.model_validate(json.loads(photo["recipe_json"] or "{}"))
            rendered_full = render_photo_recipe(
                img, recipe, p_faces, matte_engine=matte_engine, matte_cache_key=None
            )

            tags = [t.strip() for t in (photo.get("tags") or "").split() if t.strip()]
            keywords = person_names + tags
            fallback_jpg: Path | None = None
            if src_path.suffix.lower() not in (".jpg", ".jpeg") and photo.get("jpg_rel_path"):
                try:
                    if photo.get("source_signature"):
                        fallback_jpg = local_reference_source(photo, component=0)
                    else:
                        fallback_jpg = resolve_source_path(library_dir, {**photo, "use_raw": False, "raw_rel_path": ""})
                except (OSError, ValueError):
                    fallback_jpg = None
            exif_bytes = (
                _build_exif_bytes(src_path, keywords, photo.get("batch_name", ""), fallback_jpg=fallback_jpg)
                if req.write_keywords
                else None
            )

            date_prefix = (photo.get("captured_at") or "")[:10].replace("-", "") or "00000000"
            batch_part = safe_filename(photo.get("batch_name") or "活动", "活动")
            stem_base = f"{date_prefix}_{batch_part}_{idx:04d}_{photo['id'][:6]}"

            for spec in specs:
                spec_name = safe_filename(str(spec.get("name", "高清原寸")), "高清原寸")
                max_side = int(spec.get("max_side", 0))
                quality = max(40, min(100, int(spec.get("quality", 100))))
                out_img = resize_limit(rendered_full, max_side) if max_side > 0 else rendered_full

                encode_params = [
                    int(cv2.IMWRITE_JPEG_QUALITY),
                    quality,
                    int(cv2.IMWRITE_JPEG_OPTIMIZE),
                    1,
                ]
                if (
                    quality >= 95
                    and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR")
                    and hasattr(cv2, "IMWRITE_JPEG_SAMPLING_FACTOR_444")
                ):
                    encode_params.extend([
                        int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR),
                        int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444),
                    ])
                ok, buf = cv2.imencode(".jpg", out_img, encode_params)
                if not ok:
                    raise RuntimeError("JPEG 编码失败")
                jpg_bytes = buf.tobytes()
                if exif_bytes:
                    try:
                        out_io = io.BytesIO()
                        piexif.insert(exif_bytes, jpg_bytes, out_io)
                        jpg_bytes = out_io.getvalue()
                    except Exception:
                        pass

                folders = [dest_root / spec_name]
                if req.group_by_person and person_names:
                    folders = [dest_root / spec_name / safe_filename(pn, "人物") for pn in person_names]

                for folder in folders:
                    folder.mkdir(parents=True, exist_ok=True)
                    out_path = folder / f"{stem_base}.jpg"
                    n = 1
                    while out_path.exists():
                        out_path = folder / f"{stem_base}_{n}.jpg"
                        n += 1
                    tmp = out_path.with_suffix(".tmp")
                    tmp.write_bytes(jpg_bytes)
                    os.replace(tmp, out_path)
                    exported += 1
            if (
                config_manager.settings.auto_learn_develop
                and not int(photo.get("exclude_from_learning") or 0)
            ):
                try:
                    from .taste_learning import record_develop_feedback
                    record_develop_feedback(db, photo, source="exported", defer_scenes=touched_scenes)
                except Exception as exc:
                    learning_errors.append(str(exc))
        except Exception as exc:
            errors.append(f"{photo['file_name']}: {exc}")

    for scene in sorted(touched_scenes):
        try:
            from .taste_learning import train_develop_scene
            train_develop_scene(db, scene, note="exported")
        except Exception as exc:
            learning_errors.append(str(exc))
    return {
        "learning_errors": learning_errors[:5],
        "exported": exported,
        "failed": len(errors),
        "output_dir": str(dest_root),
        "errors": errors[:10],
    }
