from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Sequence

import cv2
import numpy as np

from ..config import AppSettings, config_manager
from ..database import Database
from ..models import CullFacts, LightStats
from .library import dhash_distance
from .color_pipeline import measure_light
from .face_engine import _estimate_pose_from_106, _analyze_expression_from_106, gesture_score as detect_gesture
from .selection import (attach_scores, batch_groups, classify_photo, rank_key, selection_face_counts,
                        shortlist, same_moment)
from .vlm_advisor import infer_offline_editorial_metadata, offline_tier

# Canonical AI-filtered rejection categories displayed in the "AI 已筛除" review view
FILTER_CATEGORIES: dict[str, str] = {
    "mic_block": "话筒 / 手势挡脸",
    "mouth_bad": "口型不佳（撅嘴/歪嘴）",
    "head_down": "讲话低头",
    "eyes_closed": "闭眼 / 眯眼",
    "bad_crop": "构图残缺 / 穿帮",
    "blurry": "主体脱焦 / 模糊",
    "side_face": "大幅侧脸",
    "exposure_bad": "曝光异常",
    "burst_dup": "连拍非最佳",
}


def evaluate_cull_facts_from_metrics(
    luma: float,
    dark_ratio: float,
    white_ratio: float,
    global_sharpness: float,
    faces: Sequence[dict[str, Any]],
    horizon_angle: float = 0.0,
    settings: AppSettings | None = None,
    face_median: int = -1,
    gesture_score: float = 0.,
    lip_gap: float | None = None,
    total_faces: int = 0,
) -> CullFacts:
    """
    Campus-specific culling evaluator tailored for speeches & leadership events:
      - Natural open speaking mouth is ALLOWED (wide mouth_width_ratio).
      - Puckered / 'O'/'U' mouth (撅嘴) and twisted mouth (歪嘴) are filtered under `mouth_bad`.
      - Looking down / reading script (低头) via calibrated 3D pitch is filtered under `head_down`.
      - Blinking / closed eyes via EAR -> `eyes_closed`.
      - Foreground face ROI sharpness -> `blurry` (never punishes bokeh!).
      - Extreme head turn -> `side_face`.
      - Severe highlight clipping / underexposure -> `exposure_bad`.
    """
    max_pitch_down = float(settings.cull_max_pitch_down) if settings else 21.0
    pucker_thresh = float(settings.cull_mouth_pucker_threshold) if settings else 0.48

    kind, reliable = classify_photo(faces, total_faces)
    if not reliable:
        gesture_score, lip_gap = 0., None
    if kind == "crowd":
        face_median = -1
    face_sharpness: float | None = None
    min_ear: float | None = None
    max_mar: float | None = None
    max_mouth_pucker: float | None = None
    min_mouth_width_ratio: float | None = None
    max_mouth_skew: float | None = None
    max_yaw: float | None = None
    max_pitch_val: float | None = None

    flags: list[str] = []
    categories: list[str] = []
    penalty = 0.0

    def add_cat(cat: str) -> None:
        if cat not in categories:
            categories.append(cat)

    # Subject exposure takes precedence over the screen, even if it fills the frame.
    # Retain white-screen exposure protection for distant single faces. A crowd
    # is metered on the whole frame, never on a random front-row listener.
    if reliable or (kind == "wide" and any(not f.get("is_background") for f in faces)):
        if 0 <= face_median < 48 or face_median > 235:
            flags.append("主体严重欠曝" if face_median < 48 else "主体严重过曝")
            add_cat("exposure_bad")
            penalty += 25.
    else:
        if luma < 72 or luma > 192:
            flags.append("偏暗" if luma < 72 else "偏亮")
            add_cat("exposure_bad")
            penalty += min(18., max(72-luma, luma-192) * .45)
        # Near-white pixels include the screen/windows. In detailed event panoramas
        # tolerate a limited bright area, but keep the global luma and shadow guards.
        detailed_view = max(len(faces), total_faces) > 0 and global_sharpness >= 100 and 72 <= luma <= 192
        white_limit = .14 if detailed_view else .06
        if white_ratio > white_limit or dark_ratio > .14:
            flags.append("高光溢出" if white_ratio > white_limit else "暗部死黑")
            add_cat("exposure_bad")
            penalty += min(22., max(white_ratio*130, dark_ratio*85))

    # Low-resolution faces in a panorama cannot support expression judgements.
    eye_ratio = reference = None
    mouth_state = ""
    quality = 79.
    if reliable:
        top_fg = sorted(reliable, key=lambda f: f.get("salience_score", 0.), reverse=True)[:3]
        main = top_fg[0]
        face_sharpness = float(np.mean([f.get("sharpness", 0.) for f in top_fg]))
        if face_sharpness < 26:
            flags.append("主体脱焦")
            add_cat("blurry")
            penalty += 25.
        quality += min(7., 3.2 * np.log2(max(face_sharpness, 30.) / 42.))
        eyes = [(float(f["ear"]), f.get("ear_reference")) for f in top_fg if f.get("ear") is not None]
        if eyes:
            min_ear = min(e for e, _ in eyes)
            ear, reference = min(eyes, key=lambda pair: pair[0] / (pair[1] or .26))
            eye_ratio = ear / max(reference or .26, .12)
            quality += float(np.clip((eye_ratio - .86) * 19, -10, 3))
            if any(e < .12 or e < (ref * .63 if ref else .155) for e, ref in eyes):
                flags.append("闭眼")
                add_cat("eyes_closed")
                penalty += 28.
            elif eye_ratio < .78:
                flags.append("眼睛开度偏小")
                # A broad smile naturally raises the cheeks and narrows both eyes.
                if (main.get("mouth_width_ratio") or 0) < .82:
                    quality -= min(5., (.78 - eye_ratio) * 45.)

        mar = main.get("mar")
        # Prefer the measured subject to the photo-level gap of a former top face.
        if main.get("lip_gap") is not None:
            lip_gap = main["lip_gap"]
        elif lip_gap is not None and main is not max(
                (f for f in faces if not f.get("is_background")), key=lambda f: f.get("salience_score", 0.)):
            lip_gap = None
        pucker = float(main.get("mouth_pucker") or 0)
        skew = float(main.get("mouth_skew") or 0)
        if mar is not None:
            if pucker >= pucker_thresh or skew >= 11.5:
                mouth_state = "awkward"
            elif mar < .36 and (lip_gap is None or lip_gap < .022):
                mouth_state = "closed"
                quality -= 5
            elif .42 <= mar <= .68 and pucker < .35 and skew < 10 and (lip_gap is None or lip_gap >= .015):
                mouth_state = "speaking"
                quality += 6 - 14 * abs(mar - .53)
                # A visible opening and broad smile are stronger evidence than MAR alone.
                # Older observations only measured outer lips. Discount closed-lip thickness.
                opening = lip_gap if lip_gap is not None else max(0., mar - .4)
                quality += min(5., opening * 38)
                if (main.get("mouth_width_ratio") or 0) >= .82 and opening >= .11:
                    quality += 2.5
            elif mar >= .36 and (lip_gap or 0.) > .035:
                mouth_state = "open"
                quality += 2
        quality -= min(6., skew * .4 + pucker * 7)
        quality += 9 * min(1., max(0., gesture_score))

        mars = [f["mar"] for f in top_fg if f.get("mar") is not None]
        if mars:
            max_mar = float(max(mars))

        # Mouth quality: natural wide speaking is fine! Filter puckered (撅嘴) & twisted (歪嘴) mouths.
        puckers = [float(f["mouth_pucker"]) for f in top_fg if f.get("mouth_pucker") is not None]
        if puckers:
            max_mouth_pucker = max(puckers)
            if max_mouth_pucker >= pucker_thresh:
                flags.append("口型不佳(撅嘴)")
                add_cat("mouth_bad")
                penalty += min(30.0, 22.0 + (max_mouth_pucker - pucker_thresh) * 28.0)

        mw_ratios = [float(f["mouth_width_ratio"]) for f in top_fg if f.get("mouth_width_ratio") is not None]
        if mw_ratios:
            min_mouth_width_ratio = min(mw_ratios)

        skews = [float(f["mouth_skew"]) for f in top_fg if f.get("mouth_skew") is not None]
        if skews:
            max_mouth_skew = max(skews)
            if max_mouth_skew >= 11.5:
                flags.append("口型偏歪")
                add_cat("mouth_bad")
                penalty += min(22.0, 16.0 + (max_mouth_skew - 11.5) * 1.2)

        yaws = [abs(float(f["yaw"])) for f in top_fg if f.get("yaw") is not None]
        if yaws:
            max_yaw = float(max(yaws))
            quality -= max(0., max_yaw-10) * .18
            if max_yaw > 52.0:
                flags.append(f"大幅侧脸 {int(round(max_yaw))}°")
                add_cat("side_face")
                penalty += 18.0

        # Head-down / looking down at script (讲话低头) — first-class rejection rule
        pitches = [float(f["pitch"]) for f in top_fg if f.get("pitch") is not None]
        if pitches:
            max_pitch_val = float(max(pitches))
            quality -= max(0., abs(max_pitch_val) - 5) * (.45 if max_pitch_val > 0 else .16)
            if max_pitch_val >= max_pitch_down:
                flags.append(f"讲话低头 {int(round(max_pitch_val))}°")
                add_cat("head_down")
                penalty += min(36.0, 26.0 + (max_pitch_val - max_pitch_down) * 0.9)
            elif max_pitch_val >= max_pitch_down - 4.0 and eye_ratio is not None and eye_ratio < .76:
                # Slightly lowered head + downward-looking eyelids reading notes on podium
                flags.append(f"低头看稿 {int(round(max_pitch_val))}°")
                add_cat("head_down")
                penalty += 22.0
    else:
        quality += min(10., 2.1 * np.log2(max(20., global_sharpness)/100))
        if global_sharpness < 45.0:
            flags.append("画面模糊")
            add_cat("blurry")
            penalty += min(28.0, (45.0 - global_sharpness) * 0.7)

    if abs(horizon_angle) >= 1.5:
        flags.append(f"倾斜 {horizon_angle:+.1f}°")

    rank = float(quality - penalty)
    score = int(max(0, min(100, round(rank))))
    return CullFacts(
        rank_score=round(rank, 3), gesture_score=gesture_score, mouth_state=mouth_state, lip_gap=lip_gap,
        ear_reference=reference, eye_openness=round(eye_ratio, 3) if eye_ratio is not None else None,
        face_median=face_median,
        luma=round(luma, 1),
        dark_ratio=round(dark_ratio, 4),
        white_ratio=round(white_ratio, 4),
        global_sharpness=round(global_sharpness, 1),
        face_sharpness=round(face_sharpness, 1) if face_sharpness is not None else None,
        min_ear=round(min_ear, 4) if min_ear is not None else None,
        max_mar=round(max_mar, 4) if max_mar is not None else None,
        max_mouth_pucker=round(max_mouth_pucker, 4) if max_mouth_pucker is not None else None,
        min_mouth_width_ratio=round(min_mouth_width_ratio, 4) if min_mouth_width_ratio is not None else None,
        max_mouth_skew=round(max_mouth_skew, 1) if max_mouth_skew is not None else None,
        max_yaw=round(max_yaw, 1) if max_yaw is not None else None,
        max_pitch_down=round(max_pitch_val, 1) if max_pitch_val is not None else None,
        horizon_angle=round(horizon_angle, 2),
        score=score,
        flags=flags,
        filter_categories=categories,
    )


def evaluate_cull_facts(
    img_small_bgr: np.ndarray,
    faces: Sequence[dict[str, Any]],
    horizon_angle: float = 0.0,
    settings: AppSettings | None = None,
    face_median: int | None = None,
) -> CullFacts:
    gray = cv2.cvtColor(img_small_bgr, cv2.COLOR_BGR2GRAY)
    luma = float(gray.mean())
    dark_ratio = float(np.mean(gray < 9))
    white_ratio = float(np.mean(gray > 247))
    global_sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    _, fg = classify_photo(faces)
    speaker = max(fg, key=lambda f: f.get("salience_score", 0.), default=None)
    gesture = detect_gesture(img_small_bgr, speaker, faces) if speaker and len(fg) <= 3 else 0.
    return evaluate_cull_facts_from_metrics(
        gesture_score=gesture,
        face_median=measure_light(img_small_bgr, faces).face_median if face_median is None else face_median,
        luma=luma,
        dark_ratio=dark_ratio,
        white_ratio=white_ratio,
        global_sharpness=global_sharpness,
        faces=faces,
        horizon_angle=horizon_angle,
        settings=settings,
    )


def _parse_iso(ts: str) -> float:
    try:
        return datetime.fromisoformat(ts).timestamp()
    except Exception:
        return 0.0


def _upgrade_landmarks(db: Database, row: dict, faces: list[dict], old: dict, updates: list):
    """Upgrade pre-selection caches on re-cull without opening original photos."""
    w, h = row["width"], row["height"]
    if not faces or not w or not h:
        return
    scale = min(1., 1600 / max(w, h))
    w, h = round(w*scale), round(h*scale)
    for face in faces:
        points = np.asarray(json.loads(face["landmarks_106_json"] or "[]"), dtype=float)
        five = np.asarray(json.loads(face["landmarks_json"] or "[]"), dtype=float)
        if points.shape != (106, 2) or five.shape != (5, 2):
            continue
        points *= [w, h]
        yaw, pitch = _estimate_pose_from_106(points, five, w, h)
        expr = _analyze_expression_from_106(points, yaw)
        face.update(yaw=yaw, pitch=pitch, **expr)
        updates.append((yaw, pitch, expr["mouth_pucker"], expr["mouth_skew"], face["id"]))
    path = db.library_dir / (row["thumb_rel_path"] or "")
    _, subjects = classify_photo(faces)
    if 0 < len(subjects) <= 3 and path.is_file():
        try:
            thumb = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if thumb is not None:
                main = max(subjects, key=lambda f: f["salience_score"])
                old["gesture_score"] = detect_gesture(thumb, main, faces)
        except (OSError, cv2.error):
            pass


def _rescore(row: dict, faces: list[dict], settings: AppSettings, total_faces: int = 0):
    old = row["_facts"]
    light = json.loads(row["light_json"] or "{}")
    facts = evaluate_cull_facts_from_metrics(
        face_median=light.get("face_median", old.get("face_median", -1)),
        luma=old.get("luma", 128.), dark_ratio=old.get("dark_ratio", 0.),
        white_ratio=old.get("white_ratio", 0.), global_sharpness=old.get("global_sharpness", 100.),
        horizon_angle=old.get("horizon_angle", 0.), settings=settings, faces=faces, total_faces=total_faces,
        gesture_score=old.get("gesture_score", 0.), lip_gap=old.get("lip_gap"),
    )
    row.update(cull_score=facts.score, facts_json=facts.model_dump_json())
    if not row["vlm_analyzed"]:
        editorial = infer_offline_editorial_metadata(facts, LightStats.model_validate(light), faces,
                                                     total_faces=total_faces)
        row.update(editorial)


def _expression_changed(a: dict, b: dict) -> bool:
    first, second = a["_facts"], b["_facts"]
    gaps = first.get("lip_gap"), second.get("lip_gap")
    return ((None not in gaps and abs(gaps[0] - gaps[1]) >= .05)
            or abs(first.get("gesture_score", 0) - second.get("gesture_score", 0)) >= .45)


def recompute_burst_groups(db: Database, batch_name: str | None = None, *,
                           settings: AppSettings | None = None, remeasure: bool = False) -> int:
    """Calibrate by person before ranking. Write only selection fields in a single transaction."""
    settings = settings or config_manager.settings
    scope = "WHERE batch_name=?" if batch_name else ""
    rows = db.fetchall(f"""
        SELECT id,batch_name,captured_at,file_name,dhash,pick,stars,width,height,thumb_rel_path,
               cull_score,facts_json,light_json,vlm_json,vlm_analyzed,filter_categories_json,
               publish_tier,aesthetic_score,ai_comment,cull_flags_json,burst_group_id,is_burst_best,ai_filtered
        FROM visible_photos {scope} ORDER BY batch_name,captured_at,file_name,id
        """, (batch_name,) if batch_name else ())
    if not rows:
        return 0
    fmap = db.get_faces_for_photos([p["id"] for p in rows], analysis=True, landmarks=remeasure)
    cull_weights = None
    if settings.auto_learn_cull:
        from .taste_learning import get_active_cull_weights
        cull_weights = get_active_cull_weights(db)
    updates = []
    if remeasure:
        for p in rows:
            attach_scores(p)
            if "rank_score" not in p["_facts"]:
                _upgrade_landmarks(db, p, fmap[p["id"]], p["_facts"], updates)
    counts = selection_face_counts(db, rows, fmap)
    subjects = batch_groups(rows, fmap, settings.face_cluster_eps, db=db, face_counts=counts)
    for p in rows:
        if remeasure:
            _rescore(p, fmap[p["id"]], settings, counts.get(p["id"], 0))
        attach_scores(p, cull_weights)

    protected = set()
    for group in subjects:
        choices = shortlist(group)
        if choices:
            protected.add(choices[0]["id"])
        for p in group.rows:
            p["_pick_group"] = group.group_id
    bursts = []
    for p in rows:
        first = bursts[-1][0] if bursts else None
        if (not first or first["batch_name"] != p["batch_name"] or not p["captured_at"]
                or first.get("_pick_group") != p.get("_pick_group")
                or abs(_parse_iso(p["captured_at"]) - _parse_iso(first["captured_at"])) > 4
                or dhash_distance(first["dhash"], p["dhash"]) > 14):
            bursts.append([])
        bursts[-1].append(p)

    base = 1
    if batch_name:
        base += db.fetchone("SELECT COALESCE(MAX(burst_group_id),0) AS m FROM photos WHERE batch_name!=?",
                            (batch_name,))["m"]
    changes = []
    original = {p["id"]: (p["burst_group_id"], p["is_burst_best"], p["ai_filtered"],
                           p["filter_categories_json"], p["cull_flags_json"], p["publish_tier"]) for p in rows}
    for gid, burst in enumerate(bursts, base):
        pool = [p for p in burst if p["pick"] != "X"] or burst
        best = max(pool, key=rank_key)
        seen = {}
        for p in sorted(burst, key=rank_key, reverse=True):
            cats = p["_issues"].copy()
            model = p["_model"]
            flags = p["_facts"].get("flags", []) + [FILTER_CATEGORIES.get(c, c) for c in model.get("issues", [])]
            moment = seen.setdefault((p["captured_at"] or "")[:19], [])
            duplicate = any(same_moment(p, prev) and not _expression_changed(p, prev)
                            for prev in moment)
            if p["pick"] != "X":
                moment.append(p)
            if duplicate:
                cats.append("burst_dup")
            filtered = bool(cats) or model.get("publish_tier") == "filtered"
            tier = model.get("publish_tier", p["publish_tier"])
            if not p["vlm_analyzed"]:
                tier = offline_tier(p["cull_score"], bool(p["_issues"]))
            if p["id"] in protected:
                if filtered and p["pick"] != "P":
                    flags.append("组内保底，请复核")
                    filtered, cats = False, []
                if tier != "hero":
                    tier = "pick"
            elif p is not best and not filtered:
                tier = "backup"
            categories = json.dumps(cats)
            labels = json.dumps(list(dict.fromkeys(flags)), ensure_ascii=False)
            if not remeasure and original[p["id"]] == (gid, int(p is best), int(filtered), categories, labels, tier):
                continue
            changes.append((gid, int(p is best), int(filtered), categories,
                            p["cull_score"], p["facts_json"], labels,
                            tier, p["aesthetic_score"], p["ai_comment"], p["id"]))
    with db._lock, db._conn as conn:
        conn.executemany("UPDATE faces SET yaw=?,pitch=?,mouth_pucker=?,mouth_skew=? WHERE id=?", updates)
        conn.executemany("""
            UPDATE photos SET burst_group_id=?,is_burst_best=?,ai_filtered=?,filter_categories_json=?,
                cull_score=?,facts_json=?,cull_flags_json=?,publish_tier=?,aesthetic_score=?,ai_comment=?
            WHERE id=?""", changes)
    return len(bursts)


def recull_library(db: Database, settings: AppSettings) -> dict[str, Any]:
    recompute_burst_groups(db, settings=settings, remeasure=True)
    return db.fetchone("""SELECT COUNT(*) AS updated,
        COUNT(CASE WHEN ai_filtered=1 AND COALESCE(pick,'')!='P' THEN 1 END) AS ai_filtered FROM visible_photos""")
