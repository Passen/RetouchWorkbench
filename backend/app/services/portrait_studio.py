from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime as ort


class SubjectMatteEngine:
    """
    Local portrait alpha matting using MODNet ONNX.
    Separates foreground people cleanly from auditorium screens, walls, and messy backgrounds
    for true subject-vs-background lighting without haloing.
    """

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self._lock = threading.RLock()
        self._sess: ort.InferenceSession | None = None
        self.provider_name = "unavailable"
        self._matte_cache: OrderedDict[tuple[str, int, int], np.ndarray] = OrderedDict()
        try:
            self._init_session()
        except Exception:
            # Optional segmentation should never block ordinary rendering.
            self._sess = None

    def _init_session(self) -> None:
        p = self.models_dir / "segmentation" / "modnet_portrait.onnx"
        if not p.exists():
            return
        import onnxruntime as ort
        avail = ort.get_available_providers()
        preferred = [pr for pr in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if pr in avail]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        try:
            self._sess = ort.InferenceSession(str(p), sess_options=so, providers=preferred)
        except Exception:
            self._sess = ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])
        self.provider_name = self._sess.get_providers()[0]

    @property
    def ready(self) -> bool:
        return self._sess is not None

    def clear_cache(self) -> None:
        with self._lock:
            self._matte_cache.clear()

    def predict_alpha(self, img_bgr: np.ndarray, cache_key: str | None = None) -> np.ndarray | None:
        """Returns float32 alpha matte in [0, 1] matching img_bgr (H, W)."""
        if self._sess is None:
            return None
        h, w = img_bgr.shape[:2]
        ckey = (cache_key, w, h) if cache_key else None
        if ckey is not None:
            with self._lock:
                if ckey in self._matte_cache:
                    self._matte_cache.move_to_end(ckey)
                    return self._matte_cache[ckey]

        # Preserve aspect ratio with sides divisible by 32, max side 512 for ~16ms inference
        ref = 512.0
        scale = ref / float(max(h, w))
        rw = max(64, int(round(w * scale / 32.0)) * 32)
        rh = max(64, int(round(h * scale / 32.0)) * 32)

        rgb = cv2.cvtColor(cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        inp = ((rgb.astype(np.float32) / 127.5) - 1.0).transpose(2, 0, 1)[None, :, :, :]

        with self._lock:
            in_name = self._sess.get_inputs()[0].name
            out = self._sess.run(None, {in_name: inp})[0][0, 0]

        alpha = np.clip(out.astype(np.float32), 0.0, 1.0)
        alpha_full = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        # Soften slightly to avoid harsh cutout edges in lighting adjustments
        k = max(5, (min(w, h) // 80) | 1)
        k = min(k, 31)
        alpha_full = cv2.GaussianBlur(alpha_full, (k, k), 0)

        if ckey is not None:
            with self._lock:
                self._matte_cache[ckey] = alpha_full
                self._matte_cache.move_to_end(ckey)
                while len(self._matte_cache) > 24:
                    self._matte_cache.popitem(last=False)
        return alpha_full


def apply_subject_background_lighting(
    img_bgr: np.ndarray,
    alpha: np.ndarray | None,
    subject_pop: float,
    bg_dim: float,
) -> np.ndarray:
    """
    Commercial subject/background separation lighting:
      - `subject_pop` (0..100): lifts foreground subject midtones/shadows & adds subtle micro-clarity
        without blowing out highlights or white shirts.
      - `bg_dim` (0..100): gently calms bright/distracting backgrounds (LED screens, walls, windows)
        so the speaker/leader naturally commands visual focus.
    """
    if alpha is None or (subject_pop <= 0.5 and bg_dim <= 0.5):
        return img_bgr

    # Ignore matte if almost empty or almost entire frame (e.g. close-up wall/landscape)
    coverage = float(alpha.mean())
    if coverage < 0.03 or coverage > 0.93:
        return img_bgr

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] / 255.0

    new_L = L.copy()
    if subject_pop > 0.5:
        s_amt = (subject_pop / 100.0) * 0.34
        lifted = np.power(np.clip(L, 1e-4, 1.0), 1.0 / (1.0 + s_amt))
        hi_guard = 1.0 - np.clip((L - 0.74) / 0.26, 0.0, 1.0)
        new_L = new_L + (lifted - L) * alpha * hi_guard

    if bg_dim > 0.5:
        b_amt = (bg_dim / 100.0) * 0.24
        dimmed = np.power(np.clip(L, 1e-4, 1.0), 1.0 + b_amt)
        # Protect deep blacks from crushing
        dark_guard = np.clip((L - 0.12) / 0.30, 0.0, 1.0)
        new_L = new_L + (dimmed - L) * (1.0 - alpha) * dark_guard

    lab[:, :, 0] = np.clip(new_L * 255.0, 0.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Subtle micro-clarity on subject only when subject_pop is active
    if subject_pop >= 15.0:
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (0, 0), max(1.5, min(img_bgr.shape[:2]) * 0.008))
        detail = np.clip(gray - blur, -14.0, 14.0) * alpha * (subject_pop / 100.0) * 0.22
        out = np.clip(out.astype(np.float32) + detail[:, :, None], 0, 255).astype(np.uint8)

    return out


def _parse_landmarks_106(face: dict[str, Any], img_w: int, img_h: int) -> np.ndarray | None:
    raw = face.get("landmarks_106")
    if raw is None and face.get("landmarks_106_json"):
        try:
            raw = json.loads(face["landmarks_106_json"])
        except Exception:
            raw = None
    if not raw or len(raw) != 106:
        return None
    pts = np.asarray(raw, dtype=np.float32)
    pts[:, 0] *= float(img_w)
    pts[:, 1] *= float(img_h)
    return pts


def _build_anatomical_face_masks(
    pts_roi: np.ndarray,
    rw: int,
    rh: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 4 exact anatomical masks inside the face ROI using InsightFace 106-pt landmarks:
      1. skin_poly: full face skin contour (jaw + forehead dome) EXCLUDING eyes, brows, mouth, nostrils
      2. eyes_mask: exact left + right eye polygons for eye clarity & catchlight enhancement
      3. undereye_mask: soft crescents beneath lower eyelids to gently reduce harsh overhead dark circles
      4. nasolabial_mask: gentle smile-line shadow softening zones flanking nose-to-mouth
    """
    # 1. Outer face contour: jaw (0..32) + projected forehead arc above eyebrows (43..51, 97..105)
    jaw = pts_roi[0:33]
    brows = np.vstack([pts_roi[43:52], pts_roi[97:106]])
    brow_y = float(brows[:, 1].min())
    chin_y = float(pts_roi[0, 1])
    face_h = max(20.0, chin_y - brow_y)
    # Construct smooth forehead crown points above eyebrow span
    bx_min, bx_max = float(brows[:, 0].min()), float(brows[:, 0].max())
    forehead_pts = np.array(
        [
            [bx_min - (bx_max - bx_min) * 0.08, brow_y - face_h * 0.14],
            [bx_min + (bx_max - bx_min) * 0.18, brow_y - face_h * 0.34],
            [(bx_min + bx_max) * 0.5, brow_y - face_h * 0.40],
            [bx_max - (bx_max - bx_min) * 0.18, brow_y - face_h * 0.34],
            [bx_max + (bx_max - bx_min) * 0.08, brow_y - face_h * 0.14],
        ],
        dtype=np.float32,
    )
    all_outer = np.vstack([jaw, forehead_pts])
    hull = cv2.convexHull(all_outer.astype(np.int32))
    skin_poly = np.zeros((rh, rw), dtype=np.float32)
    cv2.fillConvexPoly(skin_poly, hull, 1.0)

    # Carve out eyes, eyebrows, lips, nostrils so crisp details remain 100% untouched!
    exclude = np.zeros((rh, rw), dtype=np.float32)
    eyes_mask = np.zeros((rh, rw), dtype=np.float32)
    for group_idx, is_eye in (
        (list(range(33, 43)), True),
        (list(range(87, 97)), True),
        (list(range(43, 52)), False),
        (list(range(97, 106)), False),
        (list(range(52, 72)), False),
    ):
        ghull = cv2.convexHull(pts_roi[group_idx].astype(np.int32))
        cv2.fillConvexPoly(exclude, ghull, 1.0)
        if is_eye:
            cv2.fillConvexPoly(eyes_mask, ghull, 1.0)

    # Dilate exclusion slightly around eyes & lips for safety
    ex_k = max(3, int(min(rw, rh) * 0.035) | 1)
    exclude = cv2.dilate(exclude, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ex_k, ex_k)))
    skin_poly = np.clip(skin_poly * (1.0 - exclude), 0.0, 1.0)

    # 3. Under-eye shadow softening zones (below lower lids)
    undereye_mask = np.zeros((rh, rw), dtype=np.float32)
    for eye_idx in (list(range(33, 43)), list(range(87, 97))):
        ep = pts_roi[eye_idx]
        ex_c = int(round(float(ep[:, 0].mean())))
        ey_bot = float(ep[:, 1].max())
        ew = max(6.0, float(ep[:, 0].max() - ep[:, 0].min()))
        cy = int(round(ey_bot + ew * 0.28))
        cv2.ellipse(undereye_mask, (ex_c, cy), (int(ew * 0.55), max(3, int(ew * 0.22))), 0, 0, 360, 1.0, -1)
    undereye_mask *= skin_poly

    # 4. Nasolabial fold gentle shadow equalization bands (nose wing -> mouth corner)
    naso_mask = np.zeros((rh, rw), dtype=np.float32)
    thickness = max(4, int(face_h * 0.065))
    cv2.line(naso_mask, tuple(pts_roi[79].astype(int)), tuple(pts_roi[52].astype(int)), 1.0, thickness)
    cv2.line(naso_mask, tuple(pts_roi[85].astype(int)), tuple(pts_roi[61].astype(int)), 1.0, thickness)
    naso_mask *= skin_poly

    return skin_poly, eyes_mask, undereye_mask, naso_mask


def apply_commercial_portrait_retouch(
    img_bgr: np.ndarray,
    faces: Sequence[dict[str, Any]],
    portrait_glow: float = 0.0,
    de_shine: float = 0.0,
    eye_bright: float = 0.0,
) -> np.ndarray:
    """
    Commercial-grade natural portrait retouching (zero liquify / zero plastic look):
      1. Exact 106-pt skin polygon mask strictly protecting eyes, brows, lashes, lips, glasses & hair
      2. Specular de-shine (祛面部油光) turning sweaty/spotlight hotspots into natural satin skin
      3. CIELAB skin tone unification & auditorium cast neutralization (肤色均匀通透)
      4. True Frequency Separation blemish/blotch softening preserving fine texture
      5. Gentle overhead-light dark-circle & nasolabial shadow softening (淡化黑眼圈/法令纹)
      6. Eye micro-clarity & subtle catchlight lift (提亮眼神光)
    """
    if (portrait_glow <= 0.5 and de_shine <= 0.5 and eye_bright <= 0.5) or not faces:
        return img_bgr
    fg = [f for f in faces if not f.get("is_background") and float(f.get("w", 0)) < 0.95]
    if not fg:
        return img_bgr

    h, w = img_bgr.shape[:2]
    out = img_bgr.copy()
    glow_f = float(np.clip(portrait_glow / 100.0, 0.0, 1.0))
    shine_f = float(np.clip(de_shine / 100.0, 0.0, 1.0))
    eye_f = float(np.clip(eye_bright / 100.0, 0.0, 1.0))

    for f in fg:
        fx, fy, fw, fh = float(f["x"]), float(f["y"]), float(f["w"]), float(f["h"])
        # Generous padding for forehead & chin
        x0 = max(0, int(round((fx - fw * 0.20) * w)))
        y0 = max(0, int(round((fy - fh * 0.35) * h)))
        x1 = min(w, int(round((fx + fw * 1.20) * w)))
        y1 = min(h, int(round((fy + fh * 1.18) * h)))
        rw, rh = x1 - x0, y1 - y0
        if rw < 32 or rh < 32:
            continue

        roi = out[y0:y1, x0:x1].copy()
        pts106 = _parse_landmarks_106(f, w, h)

        # Skin chroma mask in YCrCb (generous bounds covering warm/cool indoor lighting, excludes hair/mic/glasses)
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin_chroma = cv2.inRange(ycrcb, (35, 126, 75), (250, 182, 138)).astype(np.float32) / 255.0
        ck = max(3, (min(rw, rh) // 24) | 1)
        skin_chroma = cv2.GaussianBlur(skin_chroma, (ck, ck), 0)

        if pts106 is not None:
            pts_roi = pts106.copy()
            pts_roi[:, 0] -= float(x0)
            pts_roi[:, 1] -= float(y0)
            skin_poly, eyes_mask, undereye_mask, naso_mask = _build_anatomical_face_masks(pts_roi, rw, rh)
            skin_mask = skin_poly * (0.25 + 0.75 * skin_chroma)
        else:
            oval = np.zeros((rh, rw), dtype=np.float32)
            cv2.ellipse(oval, (rw // 2, int(rh * 0.56)), (int(rw * 0.34), int(rh * 0.38)), 0, 0, 360, 1.0, -1)
            skin_mask = oval * skin_chroma
            eyes_mask = None
            undereye_mask = None
            naso_mask = None

        feather = max(5, (min(rw, rh) // 16) | 1)
        skin_mask = cv2.GaussianBlur(skin_mask, (feather, feather), 0)
        # Reapply exclusions after feathering so skin treatment cannot bleed into lips or eyes.
        skin_mask *= skin_poly if pts106 is not None else oval
        headroom = np.clip((253.0 - roi.max(axis=2).astype(np.float32)) / 38.0, 0, 1)
        skin_mask *= headroom
        valid_skin = skin_mask > 0.35
        if int(np.count_nonzero(valid_skin)) < 80:
            continue

        # --- Pass 1: Frequency Separation natural blemish & texture-preserving retouch ---
        work_bgr = roi.astype(np.float32)
        if glow_f > 0.01:
            d = max(5, min(15, (min(rw, rh) // 14) | 1))
            sigma_c = 22.0 + glow_f * 26.0
            sigma_s = max(10.0, min(rw, rh) * 0.065)
            low_freq = cv2.bilateralFilter(roi, d, sigma_c, sigma_s).astype(np.float32)
            high_freq = work_bgr - low_freq

            # Smooth color blotches in low frequency while preserving fine texture
            blur_k = max(5, (min(rw, rh) // 18) | 1)
            low_even = cv2.GaussianBlur(low_freq, (blur_k, blur_k), 0)
            # Edge guard protects glasses rims / facial contours
            gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            gx = cv2.Sobel(gray_roi, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_roi, cv2.CV_32F, 0, 1, ksize=3)
            edge_guard = 1.0 - np.clip((cv2.magnitude(gx, gy) - 32.0) / 60.0, 0.0, 1.0)

            fs_strength = glow_f * 0.44
            low_clean = low_freq * (1.0 - fs_strength) + low_even * fs_strength
            pore_keep = 1.0 - glow_f * 0.12
            recombined = low_clean + high_freq * pore_keep
            m3 = (skin_mask * edge_guard)[:, :, None]
            work_bgr = work_bgr * (1.0 - m3) + recombined * m3

        # --- Pass 2: CIELAB De-shine (祛油光), Skin Unification (通透去偏色) & Shadow Softening ---
        work_u8 = np.clip(np.rint(work_bgr), 0, 255).astype(np.uint8)
        base_lab = cv2.cvtColor(work_u8, cv2.COLOR_BGR2LAB)
        lab = base_lab.astype(np.float32)
        L = lab[:, :, 0]
        A = lab[:, :, 1]
        B = lab[:, :, 2]

        skin_L = L[valid_skin]
        skin_A = A[valid_skin]
        skin_B = B[valid_skin]
        med_L = float(np.median(skin_L))
        med_A = float(np.median(skin_A))
        med_B = float(np.median(skin_B))

        # 2a. Specular De-shine (祛面部油光)
        if shine_f > 0.01:
            hsv = cv2.cvtColor(work_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
            S = hsv[:, :, 1]
            p80_L = float(np.percentile(skin_L, 80))
            med_S = float(np.median(S[valid_skin]))
            # Specular oily spots are markedly brighter than p80 skin AND desaturated
            bright_excess = np.clip((L - (p80_L + 8.0)) / 36.0, 0.0, 1.0)
            desat_factor = np.clip((med_S * 0.95 - S) / max(18.0, med_S * 0.6), 0.15, 1.0)
            shine_mask = cv2.GaussianBlur(bright_excess * desat_factor * skin_mask, (feather, feather), 0)
            shine_mask *= skin_mask
            L = L - shine_mask * np.maximum(0.0, L - p80_L) * (0.48 * shine_f)
            # Restore healthy mid-skin tint where specular glare washed out color
            A = A + (med_A - A) * shine_mask * (0.35 * shine_f)
            B = B + (med_B - B) * shine_mask * (0.35 * shine_f)

        # 2b. Translucent Skin Tone Unification & Auditorium Cast Neutralization
        if glow_f > 0.01:
            # Keep each person's chroma. Only correct pronounced casts, with a bounded shift.
            correct_a = float(np.clip(np.clip(med_A, 131, 149) - med_A, -5, 5))
            correct_b = float(np.clip(np.clip(med_B, 130, 151) - med_B, -5, 5))
            weight = skin_mask * edge_guard * glow_f
            A += (.35 * correct_a + .16 * np.clip(med_A - A, -12, 12)) * weight
            B += (.35 * correct_b + .16 * np.clip(med_B - B, -12, 12)) * weight
            # Gentle luminous skin brightness boost (通透感) guarded against highlight clip
            hi_guard = np.clip((228.0 - L) / 60.0, 0.0, 1.0)
            luma_boost = float(np.clip((205 - med_L) * .10, 0, 7.5)) * glow_f
            L = L + luma_boost * skin_mask * hi_guard

            # 2c. Gentle under-eye dark circle & nasolabial crease shadow softening
            if undereye_mask is not None:
                ue = cv2.GaussianBlur(undereye_mask, (feather, feather), 0) * skin_mask
                shadow_gap = np.clip((med_L - L) / 30.0, 0.0, 1.0)
                L = L + ue * shadow_gap * (10.5 * glow_f)
                # Reduce bluish/purplish dark circle tint slightly
                B = B + ue * shadow_gap * (2.5 * glow_f)
            if naso_mask is not None:
                ns = cv2.GaussianBlur(naso_mask, (feather, feather), 0) * skin_mask
                crease_gap = np.clip((med_L - L) / 28.0, 0.0, 1.0)
                L = L + ns * crease_gap * (8.5 * glow_f)

        lab[:, :, 0] = np.clip(L, 0.0, 255.0)
        lab[:, :, 1] = np.clip(A, 0.0, 255.0)
        lab[:, :, 2] = np.clip(B, 0.0, 255.0)
        changed_lab = np.rint(lab).astype(np.uint8)
        res_roi = cv2.cvtColor(changed_lab, cv2.COLOR_LAB2BGR)
        # An 8-bit Lab round trip alone shifts colour, even when no adjustment was applied.
        same = np.all(changed_lab == base_lab, axis=2)
        res_roi[same] = work_u8[same]

        # --- Pass 3: Eye Clarity & Catchlight Enhancement (明眸提亮) ---
        if eye_f > 0.01 and eyes_mask is not None and int(np.count_nonzero(eyes_mask > 0.5)) >= 12:
            ek = max(3, (min(rw, rh) // 40) | 1)
            em = cv2.GaussianBlur(eyes_mask, (ek, ek), 0) * eyes_mask * headroom
            e_lab = cv2.cvtColor(res_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
            eL = e_lab[:, :, 0]
            # Unsharp micro-contrast inside eye only
            eL_blur = cv2.GaussianBlur(eL, (3, 3), 0.9)
            eL_sharp = eL + np.clip(eL - eL_blur, -14.0, 14.0) * (0.9 * eye_f)
            # Gentle shadow lift for lively eyes + tiny catchlight pop
            eL_bright = eL_sharp + (9.0 * eye_f) * np.clip((210.0 - eL) / 110.0, 0.0, 1.0)
            e_lab[:, :, 0] = np.clip(eL * (1.0 - em) + eL_bright * em, 0.0, 255.0)
            # Slightly reduce red bloodshot tint in sclera
            e_lab[:, :, 1] = np.clip(e_lab[:, :, 1] - em * (1.8 * eye_f), 0.0, 255.0)
            eyes = cv2.cvtColor(np.rint(e_lab).astype(np.uint8), cv2.COLOR_LAB2BGR)
            res_roi[em > .01] = eyes[em > .01]

        out[y0:y1, x0:x1] = res_roi

    return out
