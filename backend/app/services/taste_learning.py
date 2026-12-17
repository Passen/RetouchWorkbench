"""Local-only dual-engine self-learning: scene-bucketed develop habits, Lightroom XMP cold start,
and bounded prior-anchored pairwise selection ranker."""
from __future__ import annotations

from functools import wraps
import hashlib
import json
import math
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..database import Database, now_iso
from ..models import LightStats, Recipe
from .color_pipeline import SCENES, classify_scene, measure_light, suggest_recipe
from .geometry_portrait import render_photo_recipe
from .library import JPG_EXTS, decode_image_bgr, resize_limit

SCENE_BUCKETS: tuple[str, ...] = (
    "auditorium",
    "classroom",
    "group",
    "daylight",
    "stage",
    "standard",
)

CLASSROOM_HINTS = ("教室", "听课", "教研", "座谈", "课堂", "研讨", "班会", "公开课", "评课")
AUDITORIUM_HINTS = ("报告厅", "礼堂", "大屏", "讲座", "汇报", "大会", "典礼", "总结")
STAGE_HINTS = ("文艺", "晚会", "演出", "舞台", "合唱", "汇演")
DAYLIGHT_HINTS = ("升旗", "运动会", "操场", "室外", "户外", "跑操", "军训")
GROUP_HINTS = ("合影", "合照", "颁奖", "授牌")

# field -> (min_offset, max_offset, huber_scale, min_report_abs, label)
DEVELOP_SPECS: dict[str, tuple[float, float, float, float, str]] = {
    "exposure": (-0.45, 0.45, 0.25, 0.03, "曝光"),
    "contrast": (-12.0, 12.0, 8.0, 1.0, "对比度"),
    "highlights": (-28.0, 28.0, 16.0, 2.0, "高光"),
    "shadows": (-20.0, 20.0, 12.0, 2.0, "阴影"),
    "whites": (-15.0, 15.0, 10.0, 1.5, "白色色阶"),
    "blacks": (-15.0, 15.0, 10.0, 1.5, "黑色色阶"),
    "midtones": (-14.0, 14.0, 10.0, 1.5, "中间调"),
    "warmth": (-12.0, 12.0, 6.0, 1.0, "色温"),
    "tint": (-8.0, 8.0, 4.0, 1.0, "色调"),
    "vibrance": (-14.0, 14.0, 8.0, 1.5, "自然饱和度"),
    "reds": (-10.0, 10.0, 6.0, 1.5, "红色浓度"),
    "texture": (-12.0, 12.0, 6.0, 1.0, "质感"),
    "clarity": (-10.0, 10.0, 6.0, 1.0, "清晰度"),
    "sharpness": (-16.0, 16.0, 10.0, 2.0, "亮度锐化"),
    "sharpen_mask": (-25.0, 25.0, 15.0, 3.0, "锐化蒙版"),
    "denoise": (-12.0, 12.0, 8.0, 1.5, "降噪"),
    "face_lift": (-18.0, 18.0, 12.0, 2.0, "面部补光"),
    "portrait_glow": (-18.0, 18.0, 12.0, 2.0, "肤色通透"),
    "de_shine": (-18.0, 18.0, 12.0, 2.0, "减少油光"),
    "eye_bright": (-15.0, 15.0, 10.0, 2.0, "眼神提亮"),
    "subject_pop": (-15.0, 15.0, 10.0, 2.0, "主体提亮"),
    "bg_dim": (-12.0, 12.0, 8.0, 2.0, "背景压暗"),
}

DEVELOP_SOURCE_WEIGHTS: dict[str, float] = {
    "exported": 1.15,
    "reviewed": 1.0,
    "picked_leave": 0.85,
    "xmp_seed": 0.75,
}

CULL_FEATURES: tuple[tuple[str, str, str, str], ...] = (
    # key, label, pos_desc, neg_desc
    ("sharpness_norm", "人脸/主体清晰度", "偏爱高清晰度", "对轻微模糊更宽容"),
    ("eye_openness_norm", "眼神睁开度", "偏爱眼神大开", "对微眯眼更宽容"),
    ("mouth_speaking", "自然微张讲话", "偏爱自然微张讲话", "偏爱静态表情"),
    ("mouth_closed", "抿嘴/闭嘴", "不排斥闭嘴照", "明显避开抿嘴/闭嘴"),
    ("mouth_awkward", "撅嘴/歪嘴", "对口型瑕疵更宽容", "严格避开撅嘴/歪嘴"),
    ("lip_gap_norm", "唇缝自然开合", "偏爱开口讲话瞬间", "偏爱闭合嘴型"),
    ("gesture", "演讲手势", "偏爱带演讲手势", "偏爱无手势静态照"),
    ("head_up", "抬头平视", "偏爱抬头直视镜头", "对低头看稿更宽容"),
    ("front_facing", "正面朝向", "偏爱正面朝向", "接受侧脸视角"),
    ("face_brightness", "主体面部亮度", "偏爱亮脸通透瞬间", "接受逆光暗脸瞬间"),
    ("is_wide", "会场全景", "偏爱会场大景", "偏爱人物特写"),
    ("vlm_bonus", "视觉模型评分", "高度认可视觉模型推荐", "更信赖本地物理指标"),
)
CULL_FEATURE_KEYS: tuple[str, ...] = tuple(k for k, _, _, _ in CULL_FEATURES)

_MAX_MODEL_VERSIONS = 20
_DEVELOP_PRIOR_K = 4.0
_CULL_LAMBDA = 4.0
_CULL_SCORE_SCALE = 1.8
_CULL_WEIGHT_CAP = 3.5
_CULL_BONUS_CAP = 8.0


def _serialized(fn):
    @wraps(fn)
    def run(db: Database, *args, **kwargs):
        with db.taste_lock:
            return fn(db, *args, **kwargs)
    return run


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v))) if math.isfinite(v) else 0.0


def resolve_scene_bucket(
    light: LightStats,
    *,
    batch_name: str = "",
    stage: str = "",
    event_segment: str = "",
    requested_scene: str = "auto",
) -> str:
    """Resolve one of the 6 campus learning buckets, keeping bright-screen physics authoritative."""
    if requested_scene in SCENE_BUCKETS:
        return requested_scene
    auto_scene = classify_scene(light)
    hints = f"{batch_name} {stage} {event_segment}"
    # Strong bright-screen physics stays auditorium even when batch mentions 教研.
    if auto_scene == "auditorium" and (light.near_white > 0.06 or light.p90 > 235):
        return "auditorium"
    if auto_scene == "stage" or (any(k in hints for k in STAGE_HINTS) and light.p50 < 95 and light.near_white < 0.04):
        return "stage"
    if any(k in hints for k in DAYLIGHT_HINTS) and light.p50 > 90 and light.near_white < 0.15:
        return "daylight"
    if any(k in hints for k in GROUP_HINTS) and light.face_median >= 0 and light.near_white < 0.06:
        return "group"
    if any(k in hints for k in CLASSROOM_HINTS) and not any(k in hints for k in AUDITORIUM_HINTS):
        if light.near_white <= 0.06:
            return "classroom"
    return auto_scene if auto_scene in SCENE_BUCKETS else "standard"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(v[min(idx, len(v) - 1)])


def _huber_location(values: np.ndarray, weights: np.ndarray, delta: float) -> float:
    if len(values) == 0 or float(weights.sum()) <= 1e-9:
        return 0.0
    mu = _weighted_median(values, weights)
    d = max(delta, 1e-4)
    for _ in range(6):
        resid = np.abs(values - mu)
        huber_w = np.where(resid <= d, 1.0, d / np.maximum(resid, 1e-9))
        eff = weights * huber_w
        denom = float(eff.sum())
        if denom <= 1e-9:
            break
        mu = float(np.sum(eff * values) / denom)
    return mu


def _compute_recipe_delta(auto_r: Recipe, final_r: Recipe) -> dict[str, float]:
    delta: dict[str, float] = {}
    for key, (lo, hi, _, _, _) in DEVELOP_SPECS.items():
        diff = float(getattr(final_r, key, 0.0)) - float(getattr(auto_r, key, 0.0))
        # Soft-clip raw single-photo outlier before storage so corrupted edits can't distort scale.
        delta[key] = round(_clamp(diff, lo * 2.0, hi * 2.0), 4)
    return delta


def _crop_used(r: Recipe) -> bool:
    return bool(r.crop_x > 1e-4 or r.crop_y > 1e-4 or r.crop_w < 0.995 or r.crop_h < 0.995)


def _format_develop_highlights(offsets: dict[str, float], crop_rate: float | None, sample_count: int) -> list[str]:
    ranked: list[tuple[float, str]] = []
    for key, (lo, hi, _, min_abs, label) in DEVELOP_SPECS.items():
        val = float(offsets.get(key, 0.0))
        if abs(val) < min_abs:
            continue
        norm = abs(val) / max(abs(lo), abs(hi))
        if key == "exposure":
            text = f"{label} {val:+.2f} EV"
        elif key == "warmth":
            dir_note = "偏清冷" if val < 0 else "偏暖"
            text = f"{label} {val:+.1f}（{dir_note}）"
        else:
            text = f"{label} {val:+.1f}"
        ranked.append((norm, text))
    ranked.sort(key=lambda item: item[0], reverse=True)
    pills = [text for _, text in ranked[:5]]
    if crop_rate is not None and sample_count >= 3 and crop_rate >= 0.45:
        pills.append(f"裁剪倾向 {int(round(crop_rate * 100))}%")
    if not pills and sample_count > 0:
        pills.append("与当前默认标准高度一致")
    return pills


def _fit_develop_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "offsets": {},
            "face_exposure_slope": 0.0,
            "crop_rate": 0.0,
            "fit_improvement_pct": None,
            "highlights": [],
            "effective_samples": 0.0,
        }
    recency = np.array([max(0.45, 0.985 ** (n - 1 - i)) for i in range(n)], dtype=np.float64)
    base_w = np.array([max(0.1, float(r.get("weight", 1.0))) for r in rows], dtype=np.float64) * recency
    n_eff = float(base_w.sum())
    shrink = n_eff / (n_eff + _DEVELOP_PRIOR_K)

    deltas_by_key: dict[str, np.ndarray] = {}
    parsed_deltas = [json.loads(r["delta_json"] or "{}") for r in rows]
    offsets: dict[str, float] = {}
    for key, (lo, hi, scale, min_abs, _) in DEVELOP_SPECS.items():
        vals = np.array([float(d.get(key, 0.0)) for d in parsed_deltas], dtype=np.float64)
        deltas_by_key[key] = vals
        est = _huber_location(vals, base_w, scale) * shrink
        est = _clamp(est, lo, hi)
        if abs(est) >= (0.015 if key == "exposure" else 0.45):
            offsets[key] = round(est, 3 if key == "exposure" else 2)

    # Adaptive face-brightness exposure slope when enough face-metered samples exist.
    face_slope = 0.0
    face_xs: list[float] = []
    face_rs: list[float] = []
    face_ws: list[float] = []
    base_ev = float(offsets.get("exposure", 0.0))
    for i, r in enumerate(rows):
        try:
            light = json.loads(r.get("light_json") or "{}")
        except ValueError:
            light = {}
        fm = float(light.get("face_median", -1))
        if fm >= 0:
            face_xs.append((150.0 - fm) / 50.0)
            face_rs.append(float(parsed_deltas[i].get("exposure", 0.0)) - base_ev)
            face_ws.append(float(base_w[i]))
    if len(face_xs) >= 6:
        fx = np.array(face_xs, dtype=np.float64)
        fr = np.array(face_rs, dtype=np.float64)
        fw = np.array(face_ws, dtype=np.float64)
        fx_mean = float(np.average(fx, weights=fw))
        denom = float(np.sum(fw * (fx - fx_mean) ** 2)) + 6.0
        if denom > 6.15:
            raw_slope = float(np.sum(fw * (fx - fx_mean) * fr) / denom)
            face_slope = round(_clamp(raw_slope, -0.18, 0.18), 4)
            if abs(face_slope) < 0.015:
                face_slope = 0.0

    crop_flags = np.array([1.0 if r.get("crop_used") else 0.0 for r in rows], dtype=np.float64)
    crop_rate = round(float(np.sum(crop_flags * base_w) / max(n_eff, 1e-9)), 3)

    # Leave-one-out holdout fit improvement across key tone/color/detail axes.
    fit_imp: float | None = None
    eval_keys = ("exposure", "contrast", "highlights", "shadows", "warmth", "texture", "sharpness")
    if n >= 4:
        base_errs: list[float] = []
        learned_errs: list[float] = []
        # Full fit always uses all rows. Bound diagnostics on large event libraries.
        indices = np.arange(n)
        for i in np.linspace(0, n - 1, min(64, n), dtype=int):
            mask = indices != i
            w_sub = base_w[mask]
            sh_sub = float(w_sub.sum()) / (float(w_sub.sum()) + _DEVELOP_PRIOR_K)
            e_base = 0.0
            e_learn = 0.0
            for k in eval_keys:
                lo, hi, scale, _, _ = DEVELOP_SPECS[k]
                norm = max(abs(lo), abs(hi))
                actual = float(deltas_by_key[k][i])
                pred = _clamp(_huber_location(deltas_by_key[k][mask], w_sub, scale) * sh_sub, lo, hi)
                e_base += abs(actual) / norm
                e_learn += abs(actual - pred) / norm
            base_errs.append(e_base)
            learned_errs.append(e_learn)
        mean_base = float(np.mean(base_errs))
        mean_learn = float(np.mean(learned_errs))
        if mean_base > 0.02:
            fit_imp = round(_clamp(100.0 * (mean_base - mean_learn) / mean_base, -50.0, 95.0), 1)
        else:
            fit_imp = 0.0

    highlights = _format_develop_highlights(offsets, crop_rate, n)
    return {
        "offsets": offsets,
        "face_exposure_slope": face_slope,
        "crop_rate": crop_rate,
        "fit_improvement_pct": fit_imp,
        "highlights": highlights,
        "effective_samples": round(n_eff, 2),
    }


def _save_taste_model_version(
    db: Database,
    kind: str,
    scene: str,
    sample_count: int,
    payload: dict[str, Any],
    note: str = "",
) -> dict[str, Any]:
    payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    with db._lock, db._conn as conn:
        active = conn.execute(
            "SELECT * FROM taste_models WHERE kind=? AND scene=? AND is_active=1 ORDER BY version DESC LIMIT 1",
            (kind, scene),
        ).fetchone()
        if active and active["sample_count"] == sample_count and active["payload_json"] == payload_json:
            return dict(active)
        row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) AS v FROM taste_models WHERE kind=? AND scene=?",
            (kind, scene),
        ).fetchone()
        next_ver = int(row["v"]) + 1
        conn.execute("UPDATE taste_models SET is_active=0 WHERE kind=? AND scene=?", (kind, scene))
        mid = uuid.uuid4().hex[:16]
        ts = now_iso()
        conn.execute(
            """INSERT INTO taste_models (id, kind, scene, version, is_active, sample_count, payload_json, note, created_at)
               VALUES (?,?,?,?,1,?,?,?,?)""",
            (mid, kind, scene, next_ver, sample_count, payload_json, note, ts),
        )
        # Retain latest _MAX_MODEL_VERSIONS versions per (kind, scene).
        conn.execute(
            """DELETE FROM taste_models WHERE kind=? AND scene=? AND id NOT IN (
                   SELECT id FROM taste_models WHERE kind=? AND scene=? ORDER BY version DESC LIMIT ?
               )""",
            (kind, scene, kind, scene, _MAX_MODEL_VERSIONS),
        )
    return {
        "id": mid,
        "kind": kind,
        "scene": scene,
        "version": next_ver,
        "is_active": 1,
        "sample_count": sample_count,
        "payload": payload,
        "note": note,
        "created_at": ts,
    }


@_serialized
def train_develop_scene(db: Database, scene: str, *, note: str = "auto") -> dict[str, Any] | None:
    if scene not in SCENE_BUCKETS:
        return None
    rows = db.fetchall(
        "SELECT * FROM edit_feedback WHERE scene=? AND active=1 ORDER BY updated_at ASC, created_at ASC, rowid ASC",
        (scene,),
    )
    if not rows:
        db.execute("UPDATE taste_models SET is_active=0 WHERE kind='develop' AND scene=?", (scene,))
        return None
    payload = _fit_develop_from_rows(rows)
    return _save_taste_model_version(db, "develop", scene, len(rows), payload, note=note)


@_serialized
def record_develop_feedback(
    db: Database,
    photo_row: dict[str, Any],
    source: str,
    *,
    requested_scene: str = "auto",
    defer_scenes: set[str] | None = None,
) -> dict[str, Any] | None:
    """Capture a finalized edit sample (reviewed / picked_leave / exported) and update that scene model."""
    if int(photo_row.get("exclude_from_learning") or 0):
        return None
    if source not in DEVELOP_SOURCE_WEIGHTS:
        return None
    try:
        light = LightStats.model_validate(json.loads(photo_row.get("light_json") or "{}"))
        auto_r = Recipe.model_validate(json.loads(photo_row.get("auto_recipe_json") or "{}"))
        final_r = Recipe.model_validate(json.loads(photo_row.get("recipe_json") or "{}"))
    except Exception:
        return None
    # Skip neutral/un-metered legacy records without valid auto_recipe_json.
    if not photo_row.get("light_json") or not photo_row.get("auto_recipe_json"):
        return None
    if final_r.look == "原片" and auto_r.look != "原片":
        return None
    scene = resolve_scene_bucket(
        light,
        batch_name=str(photo_row.get("batch_name") or ""),
        stage=str(photo_row.get("stage") or ""),
        event_segment=str(photo_row.get("event_segment") or ""),
        requested_scene=requested_scene,
    )
    delta = _compute_recipe_delta(auto_r, final_r)
    weight = DEVELOP_SOURCE_WEIGHTS[source]
    crop_flag = 1 if _crop_used(final_r) else 0
    pid = str(photo_row["id"])
    ts = now_iso()
    # One active edit_feedback row per photo_id so re-reviewing/exporting updates rather than double-counts.
    if source == "exported":
        # An opt-out, reset or later edit during encoding must win over the export snapshot.
        current = db.fetchone("SELECT recipe_json,exclude_from_learning FROM photos WHERE id=?", (pid,))
        if not current or current["exclude_from_learning"] or current["recipe_json"] != photo_row["recipe_json"]:
            return None
    existing = db.fetchone("SELECT id, weight, scene, active FROM edit_feedback WHERE photo_id=? AND source!='xmp_seed'", (pid,))
    if existing:
        eff_weight = max(float(existing["weight"]), weight)
        db.execute(
            """UPDATE edit_feedback
               SET source=?, scene=?, batch_name=?, light_json=?, auto_recipe_json=?,
                   final_recipe_json=?, delta_json=?, crop_used=?, weight=?, active=1, updated_at=?
               WHERE id=?""",
            (
                source, scene, str(photo_row.get("batch_name") or ""),
                light.model_dump_json(), auto_r.model_dump_json(), final_r.model_dump_json(),
                json.dumps(delta, ensure_ascii=False), crop_flag, eff_weight, ts, existing["id"],
            ),
        )
    else:
        fid = uuid.uuid4().hex[:16]
        db.execute(
            """INSERT INTO edit_feedback
               (id, photo_id, source, scene, batch_name, light_json, auto_recipe_json,
                final_recipe_json, delta_json, crop_used, weight, active, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)""",
            (
                fid, pid, source, scene, str(photo_row.get("batch_name") or ""),
                light.model_dump_json(), auto_r.model_dump_json(), final_r.model_dump_json(),
                json.dumps(delta, ensure_ascii=False), crop_flag, weight, ts, ts,
            ),
        )
    changed = {scene}
    if existing and existing["active"]:
        changed.add(existing["scene"])
    if defer_scenes is not None:
        defer_scenes.update(changed)
        return None
    for prior in changed - {scene}:
        train_develop_scene(db, prior, note=source)
    return train_develop_scene(db, scene, note=source)


def get_learned_develop_offset(
    db: Database,
    light: LightStats,
    *,
    scene: str = "auto",
    batch_name: str = "",
    stage: str = "",
    event_segment: str = "",
) -> dict[str, float] | None:
    bucket = resolve_scene_bucket(
        light,
        batch_name=batch_name,
        stage=stage,
        event_segment=event_segment,
        requested_scene=scene,
    )
    row = db.fetchone(
        "SELECT payload_json, sample_count FROM taste_models WHERE kind='develop' AND scene=? AND is_active=1 ORDER BY version DESC LIMIT 1",
        (bucket,),
    )
    if not row or int(row.get("sample_count") or 0) <= 0:
        return None
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except ValueError:
        return None
    offsets = {k: float(v) for k, v in (payload.get("offsets") or {}).items() if k in DEVELOP_SPECS}
    slope = float(payload.get("face_exposure_slope") or 0.0)
    if slope and light.face_median >= 0:
        ev = float(offsets.get("exposure", 0.0)) + slope * ((150.0 - float(light.face_median)) / 50.0)
        lo, hi = DEVELOP_SPECS["exposure"][:2]
        offsets["exposure"] = round(_clamp(ev, lo, hi), 3)
    return offsets or None


# ---------------------------------------------------------------------------
# Lightroom Classic / Camera Raw XMP (crs:*) Read-Only Cold-Start Importer
# ---------------------------------------------------------------------------

_XMP_ATTR_RE = re.compile(r"""crs:(\w+)\s*=\s*(['"])([^'"]{0,128})\2""")
_XMP_ELEM_RE = re.compile(r"<crs:(\w+)\s*>([^<]{0,128})</crs:\1\s*>")


def parse_lightroom_xmp(raw_bytes: bytes) -> dict[str, Any] | None:
    """Read numeric CRS attributes/elements without interpreting XML entities or external links."""
    # The metadata precedes the compressed JPEG. Strip NULs only inside the bounded
    # metadata window so ASCII numeric tags work in either endian UTF-16/32 too.
    header = raw_bytes[:2 * 1024 * 1024].replace(b"\0", b"")
    start = header.find(b"<x:xmpmeta")
    if start < 0:
        start = header.find(b"crs:")
    if start < 0:
        return None
    packet = header[start:start + 262144].split(b"</x:xmpmeta>", 1)[0].decode("utf-8", "replace")
    raw_map = {m[1]: m[3].strip() for m in _XMP_ATTR_RE.finditer(packet)}
    raw_map.update({m[1]: m[2].strip() for m in _XMP_ELEM_RE.finditer(packet)})
    develop_keys = {
        "Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012",
        "Whites2012", "Blacks2012", "Texture", "Clarity2012", "Sharpness",
        "SharpenEdgeMasking", "LuminanceSmoothing", "Vibrance", "Saturation",
        "IncrementalTemperature", "IncrementalTint", "Temperature", "Tint",
    }
    def fval(name: str, default: float = 0.0) -> float:
        s = raw_map.get(name, "")
        if not s:
            return default
        try:
            value = float(s)
            return value if math.isfinite(value) else default
        except ValueError:
            return default

    if not any(math.isfinite(fval(k, math.nan)) for k in develop_keys):
        return None
    has_crop = raw_map.get("HasCrop", "").lower() in ("true", "1")
    crop_area = 1.0
    if has_crop:
        cl = fval("CropLeft", 0.0)
        cr = fval("CropRight", 1.0)
        ct = fval("CropTop", 0.0)
        cb = fval("CropBottom", 1.0)
        if 0 <= cl < cr <= 1 and 0 <= ct < cb <= 1:
            crop_area = max(.05, (cr - cl) * (cb - ct))

    return {
        "exposure": fval("Exposure2012"),
        "contrast": fval("Contrast2012"),
        "highlights": fval("Highlights2012"),
        "shadows": fval("Shadows2012"),
        "whites": fval("Whites2012"),
        "blacks": fval("Blacks2012"),
        "texture": fval("Texture"),
        "clarity": fval("Clarity2012"),
        "sharpness": fval("Sharpness"),
        "sharpen_mask": fval("SharpenEdgeMasking"),
        "denoise": fval("LuminanceSmoothing"),
        "vibrance": fval("Vibrance"),
        "saturation": fval("Saturation"),
        "inc_temp": fval("IncrementalTemperature"),
        "inc_tint": fval("IncrementalTint"),
        "has_crop": has_crop and crop_area < 0.99,
        "crop_area": round(crop_area, 4),
    }


def _xmp_to_target_recipe(xmp: dict[str, Any], auto_r: Recipe, ev_residual: float) -> Recipe:
    """Map parsed Lightroom crs:* tags into RetouchWorkbench Recipe scale while keeping untouched (0) LR sliders anchored to auto_r."""
    target = auto_r.model_copy(deep=True)
    target.exposure = round(_clamp(auto_r.exposure + ev_residual, -2.0, 2.0), 3)
    if abs(xmp["contrast"]) > 0.5:
        target.contrast = round(_clamp(xmp["contrast"], -40.0, 40.0), 2)
    if abs(xmp["highlights"]) > 0.5:
        target.highlights = round(_clamp(xmp["highlights"], -70.0, 40.0), 2)
    if abs(xmp["shadows"]) > 0.5:
        target.shadows = round(_clamp(xmp["shadows"] * 0.85, -35.0, 55.0), 2)
    if abs(xmp["whites"]) > 0.5:
        target.whites = round(_clamp(xmp["whites"] * 0.6, -30.0, 30.0), 2)
    if abs(xmp["blacks"]) > 0.5:
        target.blacks = round(_clamp(xmp["blacks"] * 0.6, -30.0, 30.0), 2)
    if abs(xmp["texture"]) > 0.5:
        target.texture = round(_clamp(xmp["texture"], -35.0, 35.0), 2)
    if abs(xmp["clarity"]) > 0.5:
        target.clarity = round(_clamp(xmp["clarity"], -35.0, 35.0), 2)
    if xmp["sharpness"] > 0.5:
        target.sharpness = round(_clamp(xmp["sharpness"] * 0.9, 0.0, 65.0), 2)
    if xmp["sharpen_mask"] > 0.5:
        target.sharpen_mask = round(_clamp(xmp["sharpen_mask"], 0.0, 100.0), 2)
    if xmp["denoise"] > 0.5:
        target.denoise = round(_clamp(xmp["denoise"] * 0.85, 0.0, 45.0), 2)
    if abs(xmp["vibrance"]) > 0.5:
        target.vibrance = round(_clamp(xmp["vibrance"] * 0.5, -25.0, 25.0), 2)
    if abs(xmp["inc_temp"]) > 0.5:
        target.warmth = round(_clamp(xmp["inc_temp"] * 0.5, -14.0, 14.0), 2)
    if abs(xmp["inc_tint"]) > 0.5:
        target.tint = round(_clamp(xmp["inc_tint"] * 0.4, -10.0, 10.0), 2)
    if xmp["has_crop"]:
        side = math.sqrt(max(0.5, float(xmp["crop_area"])))
        target.crop_x = round((1.0 - side) * 0.5, 4)
        target.crop_y = round((1.0 - side) * 0.5, 4)
        target.crop_w = round(side, 4)
        target.crop_h = round(side, 4)
    return target


def import_lightroom_xmp_folder(
    db: Database,
    finished_dir: Path,
    *,
    originals_dir: Path | None = None,
    forced_scene: str = "auto",
    recursive: bool = False,
) -> dict[str, Any]:
    """Read-only scan of Lightroom-exported JPGs to cold-start scene develop habits from embedded XMP."""
    if forced_scene not in ("auto", *SCENE_BUCKETS):
        raise ValueError("未知修图场景")
    def local_path(p: Path) -> Path:
        if p.drive.startswith("\\\\") or p.resolve().drive.startswith("\\\\"):
            raise ValueError("只允许从本机目录读取历史成片和原片")
        return p.resolve()

    finished_dir = local_path(finished_dir)
    if not finished_dir.is_dir():
        raise ValueError(f"成片目录不存在: {finished_dir}")

    # Auto-discover paired originals in explicit originals_dir or parent directory (strictly read-only).
    orig_map: dict[str, Path] = {}
    candidate_orig = local_path(originals_dir) if originals_dir else finished_dir.parent
    if candidate_orig.is_dir() and candidate_orig != finished_dir:
        for p in candidate_orig.iterdir():
            if p.suffix.lower() in JPG_EXTS and not p.is_symlink() and p.is_file():
                orig_map[p.stem.lower()] = p

    iterator = finished_dir.rglob("*") if recursive else finished_dir.iterdir()
    jpgs = sorted(p for p in iterator if p.suffix.lower() in JPG_EXTS and not p.is_symlink() and p.is_file())
    if not jpgs:
        raise ValueError("该目录中未找到 JPG 成片")

    # Never borrow a different event's faces just because the camera reused a filename.
    photo_by_path = {Path(k["jpg_rel_path"]): k["id"] for k in db.fetchall(
        "SELECT id, jpg_rel_path FROM visible_photos WHERE jpg_rel_path != '' AND exclude_from_learning=0"
    )}
    imported = 0
    paired = 0
    skipped = 0
    touched_scenes: set[str] = set()
    errors: list[str] = []

    for jpg in jpgs:
        try:
            with local_path(jpg).open("rb") as stream:
                xmp = parse_lightroom_xmp(stream.read(2 * 1024 * 1024))
            if xmp is None:
                skipped += 1
                continue

            orig_path = orig_map.get(jpg.stem.lower())
            fin_small = resize_limit(decode_image_bgr(jpg), 800)
            faces: list[dict[str, Any]] = []
            if orig_path is not None and orig_path != jpg:
                try:
                    orig_small = resize_limit(decode_image_bgr(local_path(orig_path)), 800)
                except (OSError, ValueError, RuntimeError):
                    orig_path = None
            else:
                orig_path = None
            if orig_path is not None:
                known_pid = photo_by_path.get(orig_path)
                if known_pid:
                    faces = db.get_faces_for_photos([known_pid], include_bg=False).get(known_pid, [])
                light = measure_light(orig_small, faces)
                scene = resolve_scene_bucket(light, batch_name=finished_dir.parent.name, requested_scene=forced_scene)
                auto_r = suggest_recipe(light, scene=scene)
                # Measure visual brightness residual on rendered output rather than double-counting LR EV.
                auto_img = render_photo_recipe(orig_small, auto_r, faces)
                auto_light = measure_light(auto_img, faces)
                fin_light = measure_light(fin_small)
                if auto_light.face_median >= 0 and fin_light.body_median >= 0:
                    # Compare overall midtone/body shift gently when faces aren't re-detected on cropped finished JPG.
                    auto_ref = auto_light.body_median if auto_light.body_median >= 0 else auto_light.p50
                    fin_ref = fin_light.body_median if fin_light.body_median >= 0 else fin_light.p50
                    ev_residual = _clamp((fin_ref - auto_ref) / 95.0, -0.40, 0.40)
                else:
                    ev_residual = _clamp((fin_light.p50 - auto_light.p50) / 95.0, -0.40, 0.40)
            else:
                light = measure_light(fin_small)
                scene = resolve_scene_bucket(light, batch_name=finished_dir.name, requested_scene=forced_scene)
                auto_r = suggest_recipe(light, scene=scene)
                ev_residual = _clamp(xmp["exposure"] * 0.25, -0.30, 0.30)

            final_r = _xmp_to_target_recipe(xmp, auto_r, ev_residual)
            delta = _compute_recipe_delta(auto_r, final_r)
            fid = "xmp:" + hashlib.sha256(str(jpg).lower().encode("utf-8")).hexdigest()[:16]
            ts = now_iso()
            prior = db.fetchone("SELECT scene, active, light_json, auto_recipe_json, final_recipe_json FROM edit_feedback WHERE id=?", (fid,))
            if prior and prior["active"]:
                if (prior["scene"] == scene and prior["light_json"] == light.model_dump_json()
                        and prior["auto_recipe_json"] == auto_r.model_dump_json()
                        and prior["final_recipe_json"] == final_r.model_dump_json()):
                    skipped += 1
                    paired += int(orig_path is not None)
                    continue
                touched_scenes.add(prior["scene"])
            db.execute(
                """INSERT INTO edit_feedback
                   (id, photo_id, source, scene, batch_name, light_json, auto_recipe_json,
                    final_recipe_json, delta_json, crop_used, weight, active, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,1,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                     scene=excluded.scene, light_json=excluded.light_json,
                     auto_recipe_json=excluded.auto_recipe_json, final_recipe_json=excluded.final_recipe_json,
                     delta_json=excluded.delta_json, crop_used=excluded.crop_used,
                     weight=excluded.weight, active=1, updated_at=excluded.updated_at""",
                (
                    fid, "", "xmp_seed", scene, finished_dir.name,
                    light.model_dump_json(), auto_r.model_dump_json(), final_r.model_dump_json(),
                    json.dumps(delta, ensure_ascii=False), 1 if xmp["has_crop"] else 0,
                    DEVELOP_SOURCE_WEIGHTS["xmp_seed"], ts, ts,
                ),
            )
            touched_scenes.add(scene)
            paired += int(orig_path is not None)
            imported += 1
        except Exception as exc:
            errors.append(f"{jpg.name}: {exc}")

    for sc in sorted(touched_scenes):
        train_develop_scene(db, sc, note="xmp_seed")

    return {
        "imported": imported,
        "paired": paired,
        "skipped": skipped,
        "scenes_updated": sorted(touched_scenes),
        "errors": errors[:10],
    }


# ---------------------------------------------------------------------------
# Online Bounded Prior-Anchored Pairwise Selection Taste Learner
# ---------------------------------------------------------------------------

def extract_cull_features(facts: dict[str, Any], row: dict[str, Any] | None = None) -> dict[str, float]:
    """Extract 12 normalized physical features for online pairwise selection preference learning."""
    row = row or {}
    f_sharp = facts.get("face_sharpness")
    g_sharp = float(facts.get("global_sharpness") or 100.0)
    sharp_src = float(f_sharp) if f_sharp is not None else g_sharp
    sharp_norm = _clamp(math.log2(max(sharp_src, 20.0) / 45.0) / 2.5, -1.0, 1.0)

    eye_open = facts.get("eye_openness")
    eye_norm = _clamp((float(eye_open) - 0.85) / 0.25, -1.0, 1.0) if eye_open is not None else 0.0

    m_state = str(facts.get("mouth_state") or "")
    mouth_speaking = 1.0 if m_state == "speaking" else (0.3 if m_state == "open" else 0.0)
    mouth_closed = 1.0 if m_state == "closed" else 0.0

    pucker = float(facts.get("max_mouth_pucker") or 0.0)
    skew = float(facts.get("max_mouth_skew") or 0.0)
    mouth_awkward = _clamp((pucker / 0.5 + skew / 15.0) * 0.5, 0.0, 1.5)

    lip_gap = facts.get("lip_gap")
    lip_gap_norm = _clamp(float(lip_gap) / 0.14, 0.0, 1.0) if lip_gap is not None else 0.0

    gesture = _clamp(float(facts.get("gesture_score") or 0.0), 0.0, 1.0)

    pitch = facts.get("max_pitch_down")
    head_up = _clamp((12.0 - max(0.0, float(pitch))) / 18.0, -1.0, 1.0) if pitch is not None else 0.0

    yaw = facts.get("max_yaw")
    front_facing = _clamp((25.0 - abs(float(yaw))) / 35.0, -1.0, 1.0) if yaw is not None else 0.0

    fm = facts.get("face_median")
    face_bright = _clamp((float(fm) - 135.0) / 60.0, -1.0, 1.0) if fm is not None and float(fm) >= 0 else 0.0

    is_wide = 1.0 if f_sharp is None else 0.0
    vlm_bonus = (
        _clamp((float(row.get("aesthetic_score") or 75.0) - 75.0) / 25.0, -1.0, 1.0)
        if row.get("vlm_analyzed")
        else 0.0
    )

    return {
        "sharpness_norm": round(sharp_norm, 4),
        "eye_openness_norm": round(eye_norm, 4),
        "mouth_speaking": round(mouth_speaking, 4),
        "mouth_closed": round(mouth_closed, 4),
        "mouth_awkward": round(mouth_awkward, 4),
        "lip_gap_norm": round(lip_gap_norm, 4),
        "gesture": round(gesture, 4),
        "head_up": round(head_up, 4),
        "front_facing": round(front_facing, 4),
        "face_brightness": round(face_bright, 4),
        "is_wide": round(is_wide, 4),
        "vlm_bonus": round(vlm_bonus, 4),
    }


def _vec(feat: dict[str, float]) -> np.ndarray:
    return np.array([float(feat.get(k, 0.0)) for k in CULL_FEATURE_KEYS], dtype=np.float64)


def score_cull_adjustment(
    facts: dict[str, Any],
    row: dict[str, Any] | None,
    weights: dict[str, float] | None,
) -> float:
    if not weights:
        return 0.0
    feat = extract_cull_features(facts, row)
    dot = sum(float(weights.get(k, 0.0)) * float(feat[k]) for k in CULL_FEATURE_KEYS)
    return round(_clamp(dot, -_CULL_BONUS_CAP, _CULL_BONUS_CAP), 3)


def get_active_cull_weights(db: Database) -> dict[str, float] | None:
    row = db.fetchone(
        "SELECT payload_json, sample_count FROM taste_models WHERE kind='cull' AND scene='all' AND is_active=1 ORDER BY version DESC LIMIT 1"
    )
    if not row or int(row.get("sample_count") or 0) <= 0:
        return None
    try:
        payload = json.loads(row["payload_json"] or "{}")
    except ValueError:
        return None
    w = {k: float(v) for k, v in (payload.get("weights") or {}).items() if k in CULL_FEATURE_KEYS}
    return w or None


def _fit_pairwise_logistic(
    diffs: np.ndarray,
    weights: np.ndarray,
    lam: float = _CULL_LAMBDA,
) -> np.ndarray:
    """L2-regularized pairwise logistic regression via damped Newton iterations."""
    dim = diffs.shape[1]
    w = np.zeros(dim, dtype=np.float64)
    if len(diffs) == 0:
        return w
    eye = np.eye(dim, dtype=np.float64) * lam
    for _ in range(30):
        z = np.clip(diffs @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Gradient of sum(weight * log(1 + exp(-z))) + 0.5 * lam * ||w||^2
        grad = -(diffs.T @ (weights * (1.0 - p))) + lam * w
        hess_w = weights * p * (1.0 - p)
        hess = (diffs.T * hess_w) @ diffs + eye
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            step = grad / (lam + 1.0)
        w = np.clip(w - step, -_CULL_WEIGHT_CAP, _CULL_WEIGHT_CAP)
        if float(np.max(np.abs(step))) < 1e-5:
            break
    return w


def _format_cull_highlights(weights: dict[str, float]) -> list[str]:
    ranked: list[tuple[float, str]] = []
    for key, _, pos_desc, neg_desc in CULL_FEATURES:
        val = float(weights.get(key, 0.0))
        if abs(val) < 0.25:
            continue
        desc = pos_desc if val > 0 else neg_desc
        ranked.append((abs(val), f"{desc} ({val:+.1f})"))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [text for _, text in ranked[:5]]


@_serialized
def train_cull_model(db: Database, *, note: str = "auto") -> dict[str, Any] | None:
    # SQLite insertion order is stable across runs of the same event sequence. A random
    # UUID tie-break inside a one-second timestamp used to reshuffle the CV folds.
    rows = db.fetchall("SELECT * FROM cull_feedback WHERE active=1 ORDER BY rowid")
    if not rows:
        db.execute("UPDATE taste_models SET is_active=0 WHERE kind='cull' AND scene='all'")
        return None

    # Fetch base rank_score for holdout evaluation comparison.
    photo_ids = sorted({r["photo_id"] for r in rows} | {r["loser_photo_id"] for r in rows if r.get("loser_photo_id")})
    base_scores: dict[str, float] = {}
    for start in range(0, len(photo_ids), 800):
        block = photo_ids[start:start+800]
        ph = ",".join("?" for _ in block)
        for p in db.fetchall(f"SELECT id, cull_score, facts_json FROM photos WHERE id IN ({ph})", tuple(block)):
            try:
                facts = json.loads(p.get("facts_json") or "{}")
            except ValueError:
                facts = {}
            base_scores[p["id"]] = float(facts.get("rank_score", p.get("cull_score") or 75.0))

    pair_diffs: list[np.ndarray] = []
    pair_weights: list[float] = []
    pair_batches: list[str] = []
    pair_base_margins: list[float] = []

    by_batch_pos: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_batch_neg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_pos: list[dict[str, Any]] = []
    all_neg: list[dict[str, Any]] = []

    for r in rows:
        try:
            fx = _vec(json.loads(r["features_json"] or "{}"))
        except (ValueError, TypeError, AttributeError):
            continue
        if not np.isfinite(fx).all():
            continue
        r["_vec"] = fx
        if r.get("loser_features_json"):
            try:
                lx = _vec(json.loads(r["loser_features_json"]))
            except (ValueError, TypeError, AttributeError):
                continue
            if not np.isfinite(lx).all():
                continue
            pair_diffs.append(fx - lx)
            pair_weights.append(float(r.get("weight") or 1.0) * 1.4)
            pair_batches.append(str(r.get("batch_name") or ""))
            pair_base_margins.append(base_scores.get(r["photo_id"], 75.0) - base_scores.get(r["loser_photo_id"], 75.0))
        elif float(r.get("label") or 0.0) > 0:
            by_batch_pos[str(r.get("batch_name") or "")].append(r)
            all_pos.append(r)
        elif float(r.get("label") or 0.0) < 0:
            by_batch_neg[str(r.get("batch_name") or "")].append(r)
            all_neg.append(r)

    def add_pairs(positives, negatives, scale):
        # For large events bound implicit comparisons, never discard deliberate swaps.
        # Cycle evenly through negatives and preserve each positive's total weight.
        count = len(negatives)
        if not count:
            return
        limit = min(count, max(1, 8192 // max(1, len(all_pos))))
        norm = scale * math.sqrt(count) / limit
        for i, positive in enumerate(positives):
            for j in range(limit):
                negative = negatives[(i + j * count // limit) % count] if limit < count else negatives[j]
                if positive["photo_id"] == negative["photo_id"]:
                    continue
                pair_diffs.append(positive["_vec"] - negative["_vec"])
                pair_weights.append(min(float(positive["weight"]), float(negative["weight"])) * norm)
                pair_batches.append(str(positive.get("batch_name") or ""))
                pair_base_margins.append(base_scores.get(positive["photo_id"], 75.0)
                                         - base_scores.get(negative["photo_id"], 75.0))

    for batch, positives in by_batch_pos.items():
        add_pairs(positives, by_batch_neg.get(batch, []), 1.)
    if not pair_diffs:
        add_pairs(all_pos, all_neg, .7)

    # Pointwise gentle signal if we still have zero pairs (e.g., user only pressed P on a few photos so far).
    explicit_pair_count = len(pair_diffs)
    if not pair_diffs:
        for r in rows:
            if "_vec" not in r:
                continue
            sign = 1.0 if float(r["label"]) >= 0 else -1.0
            pair_diffs.append(sign * r["_vec"])
            pair_weights.append(0.35 * float(r.get("weight") or 1.0))
            pair_batches.append(str(r.get("batch_name") or ""))
            pair_base_margins.append(0.0)

    if not pair_diffs:
        db.execute("UPDATE taste_models SET is_active=0 WHERE kind='cull' AND scene='all'")
        return None
    X = np.vstack(pair_diffs)
    W = np.array(pair_weights, dtype=np.float64)
    coef = np.clip(_fit_pairwise_logistic(X, W, lam=_CULL_LAMBDA) * _CULL_SCORE_SCALE, -_CULL_WEIGHT_CAP, _CULL_WEIGHT_CAP)
    weights_dict = {
        k: round(float(v), 3)
        for k, v in zip(CULL_FEATURE_KEYS, coef)
        if abs(float(v)) >= 0.05
    }

    # Grouped holdout across events when possible, otherwise five folds by pair.
    holdout_acc: float | None = None
    baseline_acc: float | None = None
    if explicit_pair_count >= 6:
        margins = np.array(pair_base_margins, dtype=np.float64)
        unique_batches = sorted({b for b in pair_batches if b})
        correct_learned = 0
        correct_base = 0
        total_eval = 0
        if len(unique_batches) >= 2:
            # Keep entire events together, with bounded diagnostics for multi-year libraries.
            n_folds = min(5, len(unique_batches))
            assignment = {b: i % n_folds for i, b in enumerate(unique_batches)}
            fold_ids = np.array([assignment.get(b, 0) for b in pair_batches])
            folds = [fold_ids == i for i in range(n_folds)]
        else:
            idx = np.arange(explicit_pair_count)
            folds = [idx % 5 == f for f in range(5)]
        for test_mask in folds:
            train_mask = ~test_mask
            if not np.any(test_mask) or not np.any(train_mask):
                continue
            w_fold = np.clip(
                _fit_pairwise_logistic(X[train_mask], W[train_mask], lam=_CULL_LAMBDA) * _CULL_SCORE_SCALE,
                -_CULL_WEIGHT_CAP,
                _CULL_WEIGHT_CAP,
            )
            delta_scores = np.clip(X[test_mask] @ w_fold, -2 * _CULL_BONUS_CAP, 2 * _CULL_BONUS_CAP)
            base_m = margins[test_mask]
            correct_base += int(np.sum(base_m > 0))
            correct_learned += int(np.sum((base_m + delta_scores) > 0))
            total_eval += int(np.sum(test_mask))
        if total_eval > 0:
            baseline_acc = round(100.0 * correct_base / total_eval, 1)
            holdout_acc = round(100.0 * correct_learned / total_eval, 1)

    payload = {
        "weights": weights_dict,
        "pair_count": explicit_pair_count,
        "highlights": _format_cull_highlights(weights_dict),
        "baseline_accuracy": baseline_acc,
        "holdout_accuracy": holdout_acc,
    }
    return _save_taste_model_version(db, "cull", "all", len(rows), payload, note=note)


@_serialized
def record_cull_decision(
    db: Database,
    photo_row: dict[str, Any],
    *,
    pick: str | None = None,
    stars: int | None = None,
    peer_rows: Sequence[dict[str, Any]] | None = None,
    group_key: str = "",
) -> dict[str, Any] | None:
    """Record P / X / rescue / star / swap-primary selection signals and retrain bounded ranker."""
    if int(photo_row.get("exclude_from_learning") or 0):
        return None
    pid = str(photo_row["id"])
    batch = str(photo_row.get("batch_name") or "")
    try:
        facts = json.loads(photo_row.get("facts_json") or "{}")
    except ValueError:
        facts = {}
    feats = extract_cull_features(facts, photo_row)
    feats_json = json.dumps(feats, ensure_ascii=False)
    ts = now_iso()
    touched = False

    if pick is not None:
        # Clear previous pick/reject/rescue/swap rows for this photo so toggling P<->X stays consistent.
        db.execute(
            "UPDATE cull_feedback SET active=0 WHERE photo_id=? AND event_type IN ('pick','reject','rescue','swap_primary')",
            (pid,),
        )
        touched = True
        if pick == "P":
            db.execute("UPDATE cull_feedback SET active=0 WHERE loser_photo_id=? AND active=1", (pid,))
            is_rescue = bool(photo_row.get("ai_filtered"))
            ev_type = "rescue" if is_rescue else "pick"
            weight = 1.35 if is_rescue else 1.0
            db.execute(
                """INSERT INTO cull_feedback
                   (id, photo_id, loser_photo_id, event_type, batch_name, group_key,
                    features_json, loser_features_json, label, weight, active, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,1,?)""",
                (uuid.uuid4().hex[:16], pid, "", ev_type, batch, group_key, feats_json, "", 1.0, weight, ts),
            )
            # Detect pairwise swap-primary / alternative-beats-higher-ranked-peer signal!
            my_rank = float(facts.get("rank_score", photo_row.get("cull_score") or 75.0))
            if peer_rows:
                unpicked_higher = []
                for peer in peer_rows:
                    if peer["id"] == pid or peer.get("pick") == "P" or peer.get("exclude_from_learning"):
                        continue
                    try:
                        pf = json.loads(peer.get("facts_json") or "{}")
                    except ValueError:
                        pf = {}
                    prank = float(pf.get("rank_score", peer.get("cull_score") or 75.0))
                    if prank > my_rank - 0.5:
                        unpicked_higher.append((prank, peer, pf))
                unpicked_higher.sort(key=lambda t: t[0], reverse=True)
                for _, loser, loser_facts in unpicked_higher[:2]:
                    l_feats = json.dumps(extract_cull_features(loser_facts, loser), ensure_ascii=False)
                    db.execute(
                        """INSERT INTO cull_feedback
                           (id, photo_id, loser_photo_id, event_type, batch_name, group_key,
                            features_json, loser_features_json, label, weight, active, created_at)
                           VALUES (?,?,?,?,?,?,?,?,?,?,1,?)""",
                        (
                            uuid.uuid4().hex[:16], pid, str(loser["id"]), "swap_primary", batch, group_key,
                            feats_json, l_feats, 1.0, 1.25, ts,
                        ),
                    )
        elif pick == "X":
            db.execute(
                """INSERT INTO cull_feedback
                   (id, photo_id, loser_photo_id, event_type, batch_name, group_key,
                    features_json, loser_features_json, label, weight, active, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,1,?)""",
                (uuid.uuid4().hex[:16], pid, "", "reject", batch, group_key, feats_json, "", -1.0, 1.0, ts),
            )

    if stars is not None:
        db.execute("UPDATE cull_feedback SET active=0 WHERE photo_id=? AND event_type='star'", (pid,))
        touched = True
        if stars >= 4:
            w = 0.8 if stars == 4 else 1.25
            db.execute(
                """INSERT INTO cull_feedback
                   (id, photo_id, loser_photo_id, event_type, batch_name, group_key,
                    features_json, loser_features_json, label, weight, active, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,1,?)""",
                (uuid.uuid4().hex[:16], pid, "", "star", batch, group_key, feats_json, "", 1.0, w, ts),
            )

    if not touched:
        return None
    return train_cull_model(db, note=f"pick={pick}" if pick is not None else f"stars={stars}")


@_serialized
def set_photo_learning_excluded(db: Database, photo_id: str, excluded: bool) -> None:
    """Exclude or re-include a photo from both develop and cull self-learning and retrain cleanly."""
    if excluded:
        touched_scenes = [
            r["scene"] for r in db.fetchall("SELECT DISTINCT scene FROM edit_feedback WHERE photo_id=? AND active=1", (photo_id,))
        ]
        had_cull = bool(
            db.fetchone("SELECT 1 FROM cull_feedback WHERE (photo_id=? OR loser_photo_id=?) AND active=1", (photo_id, photo_id))
        )
        db.execute("UPDATE edit_feedback SET active=0 WHERE photo_id=?", (photo_id,))
        db.execute("UPDATE cull_feedback SET active=0 WHERE photo_id=? OR loser_photo_id=?", (photo_id, photo_id))
        for sc in touched_scenes:
            train_develop_scene(db, sc, note="exclude_photo")
        if had_cull:
            train_cull_model(db, note="exclude_photo")


# ---------------------------------------------------------------------------
# Summary, Rollback, Reset & Retrain Management API Helpers
# ---------------------------------------------------------------------------

@_serialized
def rollback_taste_model(
    db: Database,
    kind: str,
    scene: str = "all",
    version: int | None = None,
) -> dict[str, Any]:
    if kind not in ("develop", "cull"):
        raise ValueError("未知习惯类型")
    target_scene = "all" if kind == "cull" else scene
    versions = db.fetchall(
        "SELECT * FROM taste_models WHERE kind=? AND scene=? ORDER BY version DESC",
        (kind, target_scene),
    )
    if not versions:
        raise ValueError("该习惯暂无历史版本")
    active = next((v for v in versions if v["is_active"]), None)
    if version is not None:
        target = next((v for v in versions if int(v["version"]) == int(version)), None)
        if not target:
            raise ValueError(f"未找到版本 v{version}")
    else:
        older = [v for v in versions if active is None or int(v["version"]) < int(active["version"])]
        if not older:
            raise ValueError("已经是最早版本，如需恢复默认请使用重置")
        target = older[0]
    with db._lock, db._conn as conn:
        conn.execute("UPDATE taste_models SET is_active=0 WHERE kind=? AND scene=?", (kind, target_scene))
        conn.execute("UPDATE taste_models SET is_active=1 WHERE id=?", (target["id"],))
    return {"kind": kind, "scene": target_scene, "active_version": int(target["version"])}


@_serialized
def reset_taste_model(db: Database, kind: str, scene: str = "all") -> dict[str, Any]:
    if kind not in ("develop", "cull", "all"):
        raise ValueError("未知重置范围")
    if scene not in ("all", *SCENE_BUCKETS):
        raise ValueError("未知重置场景")
    with db._lock, db._conn as conn:
        if kind in ("develop", "all"):
            if scene and scene != "all":
                conn.execute("UPDATE edit_feedback SET active=0 WHERE scene=?", (scene,))
                conn.execute("UPDATE taste_models SET is_active=0 WHERE kind='develop' AND scene=?", (scene,))
            else:
                conn.execute("UPDATE edit_feedback SET active=0")
                conn.execute("UPDATE taste_models SET is_active=0 WHERE kind='develop'")
        if kind in ("cull", "all"):
            conn.execute("UPDATE cull_feedback SET active=0")
            conn.execute("UPDATE taste_models SET is_active=0 WHERE kind='cull'")
    return {"reset": kind, "scene": scene}


@_serialized
def retrain_all_taste_models(db: Database) -> dict[str, Any]:
    updated_scenes = []
    for sc in SCENE_BUCKETS:
        if train_develop_scene(db, sc, note="manual_retrain"):
            updated_scenes.append(sc)
    cull_res = train_cull_model(db, note="manual_retrain")
    return {"develop_scenes": updated_scenes, "cull_active": cull_res is not None}


@_serialized
def get_taste_summary(db: Database, *, auto_learn_develop: bool = True, auto_learn_cull: bool = True) -> dict[str, Any]:
    develop_scenes: list[dict[str, Any]] = []
    for sc in SCENE_BUCKETS:
        cnt_row = db.fetchone(
            """SELECT COUNT(*) AS total,
                      SUM(CASE WHEN source='xmp_seed' THEN 1 ELSE 0 END) AS xmp_cnt
               FROM edit_feedback WHERE scene=? AND active=1""",
            (sc,),
        ) or {"total": 0, "xmp_cnt": 0}
        active = db.fetchone(
            "SELECT * FROM taste_models WHERE kind='develop' AND scene=? AND is_active=1 ORDER BY version DESC LIMIT 1",
            (sc,),
        )
        versions = db.fetchone(
            "SELECT COUNT(*) AS c, MIN(version) AS first FROM taste_models WHERE kind='develop' AND scene=?", (sc,)
        )
        payload = json.loads(active["payload_json"]) if active else {}
        develop_scenes.append({
            "scene": sc,
            "label": SCENES.get(sc, sc),
            "sample_count": int(cnt_row["total"] or 0),
            "xmp_seed_count": int(cnt_row["xmp_cnt"] or 0),
            "version": int(active["version"]) if active else 0,
            "history_count": versions["c"],
            "can_rollback": bool(active and versions["first"] < active["version"]),
            "offsets": payload.get("offsets") or {},
            "highlights": payload.get("highlights") or [],
            "crop_rate": payload.get("crop_rate"),
            "fit_improvement_pct": payload.get("fit_improvement_pct"),
            "updated_at": active["created_at"] if active else "",
        })

    cull_cnt = int((db.fetchone("SELECT COUNT(*) AS c FROM cull_feedback WHERE active=1") or {"c": 0})["c"])
    cull_active = db.fetchone(
        "SELECT * FROM taste_models WHERE kind='cull' AND scene='all' AND is_active=1 ORDER BY version DESC LIMIT 1"
    )
    cull_versions = db.fetchone(
        "SELECT COUNT(*) AS c, MIN(version) AS first FROM taste_models WHERE kind='cull' AND scene='all'"
    )
    cull_payload = json.loads(cull_active["payload_json"]) if cull_active else {}
    return {
        "auto_learn_develop": bool(auto_learn_develop),
        "auto_learn_cull": bool(auto_learn_cull),
        "develop_scenes": develop_scenes,
        "cull_model": {
            "sample_count": cull_cnt,
            "pair_count": int(cull_payload.get("pair_count") or 0),
            "version": int(cull_active["version"]) if cull_active else 0,
            "history_count": cull_versions["c"],
            "can_rollback": bool(cull_active and cull_versions["first"] < cull_active["version"]),
            "weights": cull_payload.get("weights") or {},
            "highlights": cull_payload.get("highlights") or [],
            "baseline_accuracy": cull_payload.get("baseline_accuracy"),
            "holdout_accuracy": cull_payload.get("holdout_accuracy"),
            "updated_at": cull_active["created_at"] if cull_active else "",
        },
    }
