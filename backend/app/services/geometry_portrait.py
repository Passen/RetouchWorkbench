from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..models import Recipe
from .color_pipeline import apply_color_pipeline
from .upright import Upright, estimate_upright, warp_upright
from .portrait_studio import (
    SubjectMatteEngine,
    apply_commercial_portrait_retouch,
    apply_subject_background_lighting,
)


def estimate_horizon_angle(img_bgr: np.ndarray, max_deg: float = 4.5) -> float:
    return estimate_upright(img_bgr, max_deg=max_deg).straighten


def rotate_quarter(img_bgr: np.ndarray, turn: int) -> np.ndarray:
    t = int(turn) % 4
    if t == 1:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    if t == 2:
        return cv2.rotate(img_bgr, cv2.ROTATE_180)
    if t == 3:
        return cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img_bgr


def apply_geometry(img_bgr: np.ndarray, recipe: Recipe) -> np.ndarray:
    # Always orient with quarter turns first so straighten, perspective axes, and crop match viewer coordinates.
    out = rotate_quarter(img_bgr, recipe.turn)

    if recipe.perspective_x or recipe.perspective_y or abs(recipe.straighten) >= .05:
        out = warp_upright(out, Upright(recipe.straighten, recipe.perspective_x, recipe.perspective_y))

    cx = max(0.0, min(0.95, float(recipe.crop_x)))
    cy = max(0.0, min(0.95, float(recipe.crop_y)))
    cw = max(0.05, min(1.0 - cx, float(recipe.crop_w)))
    ch = max(0.05, min(1.0 - cy, float(recipe.crop_h)))
    if cx > 1e-4 or cy > 1e-4 or cw < 0.999 or ch < 0.999:
        h, w = out.shape[:2]
        x0 = int(round(cx * w))
        y0 = int(round(cy * h))
        x1 = max(x0 + 16, int(round((cx + cw) * w)))
        y1 = max(y0 + 16, int(round((cy + ch) * h)))
        out = out[y0 : min(h, y1), x0 : min(w, x1)]

    return out


def _transform_face_box(f: dict, turn: int) -> tuple[float, float, float, float]:
    x, y, w, h = float(f["x"]), float(f["y"]), float(f["w"]), float(f["h"])
    for _ in range(turn % 4):
        x, y, w, h = 1.0 - y - h, x, h, w
    return x, y, w, h


def transform_faces_for_turn(faces: Sequence[dict], turn: int) -> list[dict]:
    if int(turn) % 4 == 0 or not faces:
        return list(faces)
    out: list[dict] = []
    for f in faces:
        x, y, w, h = _transform_face_box(f, turn)
        out.append({**f, "x": x, "y": y, "w": w, "h": h})
    return out


def apply_face_lift(img_bgr: np.ndarray, faces: Sequence[dict], strength: float, turn: int = 0) -> np.ndarray:
    """
    Soft radial feathered illumination lift specifically for backlit/dark foreground faces.
    Preserves stage backgrounds and white shirts around the face.
    """
    if strength <= 0.5 or not faces:
        return img_bgr
    fg = [f for f in faces if not f.get("is_background") and float(f.get("w", 0)) < 0.95]
    if not fg:
        return img_bgr

    h, w = img_bgr.shape[:2]
    # Use a feathered ellipse per face. Overlapping masks take the larger lift, never the sum.
    mask = np.zeros((h, w), dtype=np.float32)
    for f in fg:
        fx, fy, fw, fh = _transform_face_box(f, turn)
        cx, cy = (fx + fw * .5) * w, (fy + fh * .52) * h
        rx, ry = fw * w * .62, fh * h * .68
        if min(rx, ry) < 4:
            continue
        x0, x1 = max(0, int(cx - rx)), min(w, int(cx + rx + 1))
        y0, y1 = max(0, int(cy - ry)), min(h, int(cy + ry + 1))
        if x0 >= x1 or y0 >= y1:
            continue
        dx = (np.arange(x0, x1, dtype=np.float32) - cx) / rx
        dy = (np.arange(y0, y1, dtype=np.float32) - cy) / ry
        radius_sq = dx ** 2 + dy[:, None] ** 2
        core = img_bgr[y0:y1, x0:x1][radius_sq < .23]
        if not core.size:
            continue
        median = np.median(cv2.cvtColor(core[:, None], cv2.COLOR_BGR2GRAY))
        weight = float(np.clip((168 - median) / 68, 0, 1))
        if weight <= 0:
            continue
        t = np.clip((1 - radius_sq) / .79, 0, 1)
        patch = mask[y0:y1, x0:x1]
        np.maximum(patch, weight * t * t * (3 - 2 * t), out=patch)

    # Neutral RGB increment preserves channel differences. Process strips to bound full-size memory.
    out = img_bgr.copy()
    gamma = 1.0 / (1.0 + min(100, strength) * .0042)
    rows = max(1, 300_000 // w)
    for y in range(0, h, rows):
        weights = mask[y:y + rows]
        if not np.any(weights):
            continue
        src = img_bgr[y:y + rows]
        luma = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        guard = np.clip((249.0 - src.max(axis=2).astype(np.float32)) / 65, 0, 1)
        delta = np.rint((luma ** gamma - luma) * 255 * weights * guard).astype(np.uint8)
        out[y:y + rows] = cv2.add(src, cv2.merge([delta] * 3))
    return out


def apply_skin_smooth(img_bgr: np.ndarray, faces: Sequence[dict], strength: float, turn: int = 0) -> np.ndarray:
    """
    Natural skin-only smoothing within detected foreground faces.
    Uses YCrCb skin segmentation + bilateral edge-preserving filter + frequency blend
    so eyes, eyebrows, glasses, and hair remain crisp.
    """
    if strength <= 0.5 or not faces:
        return img_bgr
    fg = [f for f in faces if not f.get("is_background") and float(f.get("w", 0)) < 0.95]
    if not fg:
        return img_bgr

    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    alpha_max = min(0.65, (strength / 100.0) * 0.65)

    for f in fg:
        fx, fy, fw, fh = _transform_face_box(f, turn)
        x0 = max(0, int(round((fx - fw * 0.1) * w)))
        y0 = max(0, int(round((fy - fh * 0.1) * h)))
        x1 = min(w, int(round((fx + fw * 1.1) * w)))
        y1 = min(h, int(round((fy + fh * 1.1) * h)))
        rw, rh = x1 - x0, y1 - y0
        if rw < 24 or rh < 24:
            continue

        roi = out[y0:y1, x0:x1]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, (45, 130, 80), (245, 178, 132)).astype(np.float32) / 255.0

        # Restrict to inner face oval
        oval = np.zeros((rh, rw), dtype=np.float32)
        cv2.ellipse(oval, (rw // 2, int(rh * 0.52)), (int(rw * 0.38), int(rh * 0.42)), 0, 0, 360, 1.0, -1)
        # Protect eye band & mouth detail with edge-strength inverse mask
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = cv2.magnitude(gx, gy)
        edge_guard = 1.0 - np.clip((edge_mag - 28.0) / 55.0, 0.0, 1.0)

        mask = skin * oval * edge_guard
        blur_k = max(5, (min(rw, rh) // 12) | 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0) * alpha_max

        d = max(5, min(15, (min(rw, rh) // 16) | 1))
        sigma_c = 25.0 + strength * 0.35
        sigma_s = max(12.0, min(rw, rh) * 0.08)
        smooth = cv2.bilateralFilter(roi, d, sigma_c, sigma_s)

        # Preserve a hint of micro-texture so skin doesn't look plastic
        m3 = mask[:, :, None]
        blended = roi.astype(np.float32) * (1.0 - m3) + smooth.astype(np.float32) * m3
        out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    return out


def render_photo_recipe(
    img_bgr: np.ndarray,
    recipe: Recipe,
    faces: Sequence[dict] | None = None,
    matte_engine: SubjectMatteEngine | None = None,
    matte_cache_key: str | None = None,
) -> np.ndarray:
    """
    Full commercial non-destructive rendering pipeline:
      1. AI Subject/Background separation lighting via MODNet (if subject_pop / bg_dim > 0)
      2. Surgical 106-pt commercial portrait retouch (glow / de-shine / eye catchlight) + face lift
      3. Constrained perspective and roll, quarter turns and manual crop
      4. Linear-light color pipeline + thresholded luminance sharpening
    """
    work = img_bgr
    if (recipe.subject_pop > 0.5 or recipe.bg_dim > 0.5) and matte_engine is not None and matte_engine.ready:
        alpha = matte_engine.predict_alpha(work, cache_key=matte_cache_key)
        work = apply_subject_background_lighting(work, alpha, recipe.subject_pop, recipe.bg_dim)

    if faces:
        if recipe.face_lift > 0.5:
            work = apply_face_lift(work, faces, recipe.face_lift, turn=0)
        if recipe.portrait_glow > 0.5 or recipe.de_shine > 0.5 or recipe.eye_bright > 0.5:
            work = apply_commercial_portrait_retouch(
                work,
                faces,
                portrait_glow=recipe.portrait_glow,
                de_shine=recipe.de_shine,
                eye_bright=recipe.eye_bright,
            )
        if recipe.skin_smooth > 0.5:
            work = apply_skin_smooth(work, faces, recipe.skin_smooth, turn=0)

    work = apply_geometry(work, recipe)
    work = apply_color_pipeline(work, recipe)
    return work
