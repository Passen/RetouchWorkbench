from __future__ import annotations

import math
import threading
import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import onnxruntime as ort

from ..config import AppSettings
from .library import save_webp
from .selection import is_defocused

# Canonical ArcFace 112x112 5-point template
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def foreground_face(size: float, largest: float, sharpness: float, score: float,
                    yaw: float, settings: AppSettings, max_sharpness: float = 0.0) -> bool:
    if is_defocused(size, largest, sharpness, max_sharpness):
        return False
    # A sharp small face alongside similarly sized faces is often a group member.
    group_member = (largest < .10 and size >= max(.015, largest * .30)
                    and sharpness >= max(40, settings.passerby_min_sharpness)
                    and score >= .80 and abs(yaw) < 40)
    if size < settings.passerby_min_rel_size and not group_member:
        return False
    if largest >= .14 and size < min(.045, largest * .24):
        return False
    if size < .06 and sharpness < settings.passerby_min_sharpness:
        return False
    return abs(yaw) <= settings.passerby_max_yaw


def _umeyama_similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Compute 2x3 similarity transform matrix mapping 5 src points -> 5 dst points."""
    m, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    if m is not None:
        return m
    # Fallback least-squares similarity
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    u = src - src_mean
    v = dst - dst_mean
    denom = float(np.sum(u * u)) + 1e-8
    a = float(np.sum(u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1])) / denom
    b = float(np.sum(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])) / denom
    tx = dst_mean[0] - (a * src_mean[0] - b * src_mean[1])
    ty = dst_mean[1] - (b * src_mean[0] + a * src_mean[1])
    return np.array([[a, -b, tx], [b, a, ty]], dtype=np.float32)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return keep


# Anatomically calibrated 6-point 3D canonical face (+X right, +Y down, +Z away from camera)
# Verified against InsightFace 1k3d68 3D mesh on real portraits.
_POSE_MODEL_3D = np.array(
    [
        [0.0, 0.0, 0.0],          # Nose tip (86)
        [0.0, 365.0, 95.0],       # Chin (0)
        [-225.0, -185.0, 130.0],  # Viewer-left outer eye corner (35)
        [225.0, -185.0, 130.0],   # Viewer-right outer eye corner (93)
        [-165.0, 95.0, 115.0],    # Viewer-left mouth corner (52)
        [165.0, 95.0, 115.0],     # Viewer-right mouth corner (61)
    ],
    dtype=np.float64,
)


def _estimate_pose_from_kps5(kps5: np.ndarray) -> tuple[float, float]:
    """Signed yaw (positive toward image right) and pitch, independent of roll."""
    le, re, nose, lm, rm = np.asarray(kps5, dtype=float)
    axis = re - le
    span = max(1., float(np.linalg.norm(axis)))
    axis /= span
    down = np.array([-axis[1], axis[0]])
    origin = (le + re) * .5
    dx = (nose - origin) @ axis / span
    mouth = (lm + rm)*.5 - origin
    # On three-quarter faces the projected nose is laterally displaced.
    # Blend roll-corrected and image-vertical estimates to limit cross-axis leakage.
    ratio = (nose - origin) @ down / max(1., mouth @ down)
    if abs(axis[1]) < .45:
        ratio = .5 * (ratio + (nose[1] - origin[1]) / max(1., mouth[1]))
    pitch = np.clip((ratio - .6) * 132., -55., 60.)
    return round(math.degrees(math.atan(2 * dx)), 1), round(float(pitch), 1)


def _estimate_pose_from_106(
    pts: np.ndarray | None, kps5: np.ndarray, img_w: int, img_h: int,
) -> tuple[float, float]:
    fallback = _estimate_pose_from_kps5(kps5)
    if pts is None or pts.shape != (106, 2):
        return fallback
    image = np.asarray(pts[[86, 0, 35, 93, 52, 61]], dtype=np.float64)
    span = float(np.linalg.norm(image[3] - image[2]))
    if not np.isfinite(image).all() or span < 12:
        return fallback
    f = max(img_w, img_h) * 1.2
    cam = np.array([[f, 0., img_w/2], [0., f, img_h/2], [0., 0., 1.]])
    try:
        ok, rotation, offset = cv2.solvePnP(_POSE_MODEL_3D, image, cam, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or not np.isfinite(rotation).all() or not np.isfinite(offset).all():
            return fallback
        matrix = cv2.Rodrigues(rotation)[0]
        if matrix[2, 2] <= 0 or np.min(_POSE_MODEL_3D @ matrix[2] + offset[2, 0]) <= 0:
            return fallback
        projected = cv2.projectPoints(_POSE_MODEL_3D, rotation, offset, cam, None)[0].reshape(-1, 2)
        error = np.sqrt(np.mean(np.sum((image - projected)**2, axis=1))) / span
        pitch, yaw, _ = cv2.RQDecomp3x3(matrix)[0]
        yaw = -yaw  # Model's positive Z points away from the viewer.
        if (not np.isfinite([error, pitch, yaw]).all() or error > .125 or abs(pitch) > 55
                or abs(yaw) > 76 or abs(pitch-fallback[1]) > 22 or abs(yaw-fallback[0]) > 28):
            return fallback
        weight = min(.68, span / 80.) * max(0., 1 - (error / .125)**2)
        return (round(fallback[0] + weight*(yaw-fallback[0]), 1),
                round(fallback[1] + weight*(pitch-fallback[1]), 1))
    except (cv2.error, ValueError, FloatingPointError):
        return fallback


def inner_lip_gap(pts: np.ndarray) -> float:
    """Three opposed inner-lip pairs, projected normal to the 52–61 commissure."""
    axis = pts[61] - pts[52]
    normal = np.array([-axis[1], axis[0]])
    delta = pts[[54, 60, 57]] - pts[[66, 62, 70]]
    return round(max(0., float(np.median(delta @ normal)) / max(1., float(axis @ axis))), 4)


def gesture_score(img: np.ndarray, face: dict, faces: list[dict]) -> float:
    """Positive-only evidence of a raised hand, in speaker-relative coordinates."""
    if min(face["w"], face["h"]) < .025 or face.get("is_background"):
        return 0.
    h, w = img.shape[:2]
    x, y, fw, fh = face["x"]*w, face["y"]*h, face["w"]*w, face["h"]*h
    cx = x + fw/2
    left, top = max(0, int(cx-2.65*fw)), max(0, int(y+.18*fh))
    roi = img[top:int(y+2.48*fh), left:int(cx+2.65*fw)]
    if min(roi.shape[:2]) < 6:
        return 0.
    b, g, r = cv2.split(roi.astype(np.int16))
    # Exclude white projection screens and the deep red/brown of wooden lecterns.
    skin = ((r > 74) & (g > 47) & (r-g >= 8) & (r-g < 83) & (g-b >= -6)
            & (g-b < 65) & (r-b > 17) & (r-b < 127)).astype(np.uint8)
    for other in faces:
        ox, oy = other["x"]*w-left, other["y"]*h-top
        ow, oh = other["w"]*w, other["h"]*h
        cv2.rectangle(skin, (int(ox-.2*ow), int(oy-.15*oh)),
                      (int(ox+1.2*ow), int(oy+1.13*oh)), 0, -1)
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 32, 90)
    _, components, stats, centers = cv2.connectedComponentsWithStats(skin)
    scores = []
    for i, ((u, v, sw, sh, n), (mx, my)) in enumerate(zip(stats[1:], centers[1:]), 1):
        area = n/(fw*fh)
        dx, dy = abs(mx + left - cx)/fw, (my + top - y)/fh
        if not (.055 <= area <= .65 and .21 <= sw/fw <= 1.23 and .22 <= sh/fh <= 1.15):
            continue
        if dx > 2.15 or dy < .55 or dy > 2.24 or (dx < .68 and dy < 1.43):
            continue
        pixels = roi[v:v+sh, u:u+sw][components[v:v+sh, u:u+sw] == i]
        blue, green, red = np.median(pixels, axis=0)
        # Warm lettering / brickwork in slides often passes the loose pixel mask.
        if red-blue < 41 or green-blue < 8 or red-green < 22:
            continue
        # Reject similarly coloured structures behind the speaker (e.g. a projected building).
        ring = np.s_[max(0, v-sh//2):v+sh+sh//2, max(0, u-sw//2):u+sw+sw//2]
        surround = roi[ring][:, :, 2][components[ring] != i]
        if not surround.size or abs(red - np.median(surround)) < max(44., 1.5 * pixels[:, 2].std()):
            continue
        patch = edges[max(0,v-1):v+sh+1, max(0,u-1):u+sw+1]
        edge = min(1., np.count_nonzero(patch) / float(sw+sh))
        scores.append(min(1., area/.2) * edge * (.78 if dy > 2 else 1.))
    return round(min(1., max(scores, default=0.) + (.12 if len(scores) > 1 else 0.)), 3)


def _analyze_expression_from_106(
    pts: np.ndarray | None, yaw_deg: float
) -> dict[str, float | None]:
    """
    Analyze eyes and mouth shape from InsightFace 106-pt landmarks:
      - EAR (Eye Aspect Ratio): detects blinking / closed eyes
      - MAR (Mouth Aspect Ratio): outer mouth height / width
      - mouth_width_ratio: outer mouth width / inter-ocular distance (IOD)
      - mouth_pucker (0..1): detects puckered / pursed / 'O'/'U' speaking lips (撅嘴/嘟嘴)
        WITHOUT penalizing natural wide open speaking or smiling mouths!
      - mouth_skew (deg): roll-compensated corner tilt / twisted mouth (歪嘴/撇嘴)
    """
    if pts is None or pts.shape != (106, 2):
        return {
            "ear": None,
            "mar": None,
            "mouth_pucker": None,
            "mouth_width_ratio": None,
            "mouth_skew": None,
        }

    # Roll-normalize coordinates by eye pupil axis (34 -> 88)
    le_c = pts[34]
    re_c = pts[88]
    eye_vec = re_c - le_c
    iod = float(np.linalg.norm(eye_vec))
    if iod < 3.0:
        return {
            "ear": None,
            "mar": None,
            "mouth_pucker": None,
            "mouth_width_ratio": None,
            "mouth_skew": None,
        }

    roll = math.atan2(float(eye_vec[1]), float(eye_vec[0]))
    c, s = math.cos(-roll), math.sin(-roll)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    origin = (le_c + re_c) * 0.5
    p_rot = (pts - origin) @ rot.T

    def eye_ratio(indices: list[int]) -> float:
        sub = p_rot[indices]
        ew = float(sub[:, 0].max() - sub[:, 0].min())
        eh = float(sub[:, 1].max() - sub[:, 1].min())
        return eh / max(1.0, ew)

    re_ear = eye_ratio([33, 35, 36, 37, 39, 40, 41, 42])
    le_ear = eye_ratio([87, 89, 90, 91, 93, 94, 95, 96])
    ear = round(min(re_ear, le_ear) * 0.6 + max(re_ear, le_ear) * 0.4, 4)

    # Outer mouth geometry in roll-normalized frame
    lm_pt = p_rot[52]
    rm_pt = p_rot[61]
    mouth_all = p_rot[52:72]
    mw = float(np.linalg.norm(rm_pt - lm_pt))
    mh = float(mouth_all[:, 1].max() - mouth_all[:, 1].min())
    mar = mh / max(1.0, mw)
    mw_ratio = mw / iod

    # Pucker / 撅嘴 score:
    # Natural wide speaking/smiling has mw_ratio >= 0.72 -> narrow_term == 0 -> NOT penalized!
    # Puckering ('u'/'o'/'ü' or pouting) contracts corners inward (mw_ratio < 0.71) while keeping lips tall/thick.
    narrow_term = float(np.clip((0.72 - mw_ratio) / 0.18, 0.0, 1.0))
    round_term = float(np.clip((mar - 0.36) / 0.22, 0.0, 1.0))
    # Also catch tight closed pouting (抿嘴前突) where outer lip thickness/IOD stays high while width shrinks
    purse_term = float(
        np.clip((0.66 - mw_ratio) / 0.14, 0.0, 1.0)
        * np.clip((mh / iod - 0.27) / 0.12, 0.0, 1.0)
    )
    raw_pucker = max(math.sqrt(narrow_term * round_term), purse_term)
    # Attenuate for strong profile turns (>42° yaw) so side faces are classified as side_face instead
    yaw_weight = float(np.clip((52.0 - abs(yaw_deg)) / 15.0, 0.0, 1.0))
    mouth_pucker = round(raw_pucker * yaw_weight, 4)

    # Mouth skew / 歪嘴: corner tilt relative to horizontal eye line + lateral midline shift
    corner_tilt = abs(math.degrees(math.atan2(float(rm_pt[1] - lm_pt[1]), max(1.0, float(rm_pt[0] - lm_pt[0])))))
    mouth_mid_x = float((lm_pt[0] + rm_pt[0]) * 0.5)
    nose_x = float(p_rot[86, 0])
    # When near frontal (|yaw| < 24°), add lateral mouth twist component
    lateral_deg = 0.0
    if abs(yaw_deg) < 24.0:
        shift = abs(mouth_mid_x - nose_x * 0.5) / iod
        if shift > 0.12:
            lateral_deg = (shift - 0.12) * 85.0
    mouth_skew = round(corner_tilt + lateral_deg, 1)

    return {
        "ear": ear,
        "mar": round(mar, 4),
        "lip_gap": inner_lip_gap(pts),
        "mouth_pucker": mouth_pucker,
        "mouth_width_ratio": round(mw_ratio, 4),
        "mouth_skew": mouth_skew,
    }


class FaceEngine:
    """
    GPU-accelerated (DirectML, auto-fallback CPU) InsightFace buffalo_l engine:
      - det_10g.onnx (SCRFD face detection + 5 keypoints)
      - 2d106det.onnx (106-point landmarks for blink EAR & speaking MAR)
      - w600k_r50.onnx (512-dim ArcFace embeddings)
    Gracefully falls back to OpenCV YuNet + SFace if buffalo_l is unavailable.
    """

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = Path(models_dir)
        self._lock = threading.RLock()
        self.backend_name = "uninitialized"
        self.provider_name = "CPUExecutionProvider"
        self.embedding_dim = 512

        self._det_sess: ort.InferenceSession | None = None
        self._rec_sess: ort.InferenceSession | None = None
        self._lmk_sess: ort.InferenceSession | None = None
        self._yunet: Any = None
        self._sface: Any = None
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

        self._init_sessions()

    def _make_session(self, onnx_path: Path) -> ort.InferenceSession:
        import onnxruntime as ort
        avail = ort.get_available_providers()
        preferred = [p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        try:
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=preferred)
        except Exception:
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.provider_name = sess.get_providers()[0]
        return sess

    def _init_sessions(self) -> None:
        bdir = self.models_dir / "buffalo_l"
        det_p = bdir / "det_10g.onnx"
        rec_p = bdir / "w600k_r50.onnx"
        if det_p.exists() and rec_p.exists():
            try:
                det = self._make_session(det_p)
                rec = self._make_session(rec_p)
            except Exception:
                # A broken or interrupted model installation must not break basic browsing.
                self._try_fallback()
                return
            self._det_sess, self._rec_sess = det, rec
            # Load 2d106det.onnx lazily only when expression/blink analysis is requested (local mode).
            self.backend_name = "insightface_buffalo_l"
            self.embedding_dim = 512
            return

        # Fallback: OpenCV YuNet + SFace from 0.2.1
        self._try_fallback()

    def _try_fallback(self) -> None:
        try:
            fdir = self.models_dir / "fallback"
            y_p = fdir / "face_detection_yunet_2023mar.onnx"
            s_p = fdir / "face_recognition_sface_2021dec.onnx"
            if y_p.exists() and s_p.exists():
                self._yunet = cv2.FaceDetectorYN.create(str(y_p), "", (960, 960), 0.78, 0.3, 5000)
                self._sface = cv2.dnn.readNetFromONNX(str(s_p))
                self.backend_name = "opencv_yunet_sface"
                self.provider_name = "OpenCV-CPU"
                self.embedding_dim = 128
        except (cv2.error, OSError):
            self._yunet = self._sface = None

    def _ensure_lmk_session(self) -> None:
        if self.backend_name != "insightface_buffalo_l" or getattr(self, "_lmk_sess", None) is not None:
            return
        lmk_p = self.models_dir / "buffalo_l" / "2d106det.onnx"
        if lmk_p.exists() and not getattr(self, "_landmarks_failed", False):
            try:
                self._lmk_sess = self._make_session(lmk_p)
            except Exception:
                self._landmarks_failed = True

    def status(self) -> dict[str, Any]:
        lmk_p = self.models_dir / "buffalo_l" / "2d106det.onnx"
        return {
            "ready": self.backend_name != "uninitialized",
            "backend": self.backend_name,
            "provider": self.provider_name,
            "embedding_dim": self.embedding_dim,
            "has_landmarks_106": self._lmk_sess is not None or (
                self.backend_name == "insightface_buffalo_l" and lmk_p.exists()
            ),
        }

    def _detect_scrfd(
        self, img_bgr: np.ndarray, input_size: int = 640, score_thresh: float = 0.48
    ) -> list[tuple[np.ndarray, float, np.ndarray]]:
        assert self._det_sess is not None
        h, w = img_bgr.shape[:2]
        scale = float(input_size) / max(h, w)
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        padded[:nh, :nw] = resized

        blob = cv2.dnn.blobFromImage(
            padded, 1.0 / 128.0, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=True
        )
        in_name = self._det_sess.get_inputs()[0].name
        outputs = self._det_sess.run(None, {in_name: blob})

        strides = (8, 16, 32)
        fmc = 3
        all_boxes: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []
        all_kps: list[np.ndarray] = []

        for idx, stride in enumerate(strides):
            scores = outputs[idx].reshape(-1)
            bbox_preds = outputs[idx + fmc].reshape(-1, 4) * stride
            kps_preds = outputs[idx + fmc * 2].reshape(-1, 10) * stride

            fh, fw = input_size // stride, input_size // stride
            key = (fh, fw, stride)
            centers = self._anchor_cache.get(key)
            if centers is None:
                yy, xx = np.mgrid[:fh, :fw]
                c = np.stack([xx, yy], axis=-1).reshape(-1, 2) * stride
                centers = np.repeat(c, 2, axis=0).astype(np.float32)
                self._anchor_cache[key] = centers

            pos = np.where(scores >= score_thresh)[0]
            if pos.size == 0:
                continue
            sc = scores[pos]
            c_pos = centers[pos]
            bp = bbox_preds[pos]
            kp = kps_preds[pos]

            x1 = c_pos[:, 0] - bp[:, 0]
            y1 = c_pos[:, 1] - bp[:, 1]
            x2 = c_pos[:, 0] + bp[:, 2]
            y2 = c_pos[:, 1] + bp[:, 3]
            boxes = np.stack([x1, y1, x2, y2], axis=-1) / scale

            kps = np.empty((pos.size, 5, 2), dtype=np.float32)
            for k in range(5):
                kps[:, k, 0] = (c_pos[:, 0] + kp[:, k * 2]) / scale
                kps[:, k, 1] = (c_pos[:, 1] + kp[:, k * 2 + 1]) / scale

            all_boxes.append(boxes)
            all_scores.append(sc)
            all_kps.append(kps)

        if not all_boxes:
            return []

        boxes_cat = np.concatenate(all_boxes, axis=0)
        scores_cat = np.concatenate(all_scores, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)
        keep = _nms(boxes_cat, scores_cat, iou_thresh=0.4)

        results: list[tuple[np.ndarray, float, np.ndarray]] = []
        for i in keep:
            b = boxes_cat[i]
            b[0] = np.clip(b[0], 0, w - 1)
            b[1] = np.clip(b[1], 0, h - 1)
            b[2] = np.clip(b[2], 0, w - 1)
            b[3] = np.clip(b[3], 0, h - 1)
            if (b[2] - b[0]) >= 12 and (b[3] - b[1]) >= 12:
                results.append((b, float(scores_cat[i]), kps_cat[i]))
        return results

    def _extract_embedding_arcface(self, aligned_112_bgr: np.ndarray) -> np.ndarray:
        assert self._rec_sess is not None
        blob = cv2.dnn.blobFromImage(
            aligned_112_bgr, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
        )
        in_name = self._rec_sess.get_inputs()[0].name
        feat = self._rec_sess.run(None, {in_name: blob})[0].reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return feat / max(norm, 1e-6)

    def _extract_landmarks_106(self, img_bgr: np.ndarray, bbox: np.ndarray) -> np.ndarray | None:
        if self._lmk_sess is None:
            return None
        x1, y1, x2, y2 = bbox
        bw, bh = float(x2 - x1), float(y2 - y1)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        scale = 192.0 / (max(bw, bh) * 1.5 + 1e-6)
        mat = np.array(
            [[scale, 0.0, 96.0 - cx * scale], [0.0, scale, 96.0 - cy * scale]],
            dtype=np.float32,
        )
        crop = cv2.warpAffine(img_bgr, mat, (192, 192), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (192, 192), (0.0, 0.0, 0.0), swapRB=True)
        in_name = self._lmk_sess.get_inputs()[0].name
        pred = self._lmk_sess.run(None, {in_name: blob})[0].reshape(106, 2)
        pred_px = (pred + 1.0) * 96.0
        # Invert affine transform back to original image space
        inv = cv2.invertAffineTransform(mat)
        ones = np.ones((106, 1), dtype=np.float32)
        pts_img = (np.hstack([pred_px, ones]) @ inv.T).astype(np.float32)
        return pts_img

    def _detect_fallback(self, img_bgr: np.ndarray) -> list[tuple[np.ndarray, float, np.ndarray]]:
        if self._yunet is None:
            return []
        h, w = img_bgr.shape[:2]
        side = 960
        scale = side / float(max(h, w))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        sq = np.zeros((side, side, 3), dtype=np.uint8)
        sq[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        _, faces = self._yunet.detect(sq)
        if faces is None:
            return []
        out = []
        for row in faces:
            x1, y1 = max(0.0, row[0] / scale), max(0.0, row[1] / scale)
            x2, y2 = min(float(w), (row[0] + row[2]) / scale), min(float(h), (row[1] + row[3]) / scale)
            if x2 - x1 < 12 or y2 - y1 < 12:
                continue
            kps = np.array([[row[4 + 2 * k] / scale, row[5 + 2 * k] / scale] for k in range(5)], dtype=np.float32)
            out.append((np.array([x1, y1, x2, y2], dtype=np.float32), float(row[14]), kps))
        return out

    def detect_and_analyze(
        self,
        img_bgr: np.ndarray,
        photo_id: str,
        library_dir: Path,
        settings: AppSettings,
    ) -> list[dict[str, Any]]:
        """Detect faces, extract 512d embeddings + optional 106 landmarks/EAR/MAR + salience filter."""
        if self.backend_name == "uninitialized":
            return []

        h, w = img_bgr.shape[:2]
        with self._lock:
            self._ensure_lmk_session()
            if self._det_sess is not None:
                raw_dets = self._detect_scrfd(img_bgr, input_size=640, score_thresh=0.48)
            else:
                raw_dets = self._detect_fallback(img_bgr)

            if not raw_dets:
                return []

            # Reference largest face for relative group-photo prominence
            max_rel = max(min((b[2] - b[0]) / w, (b[3] - b[1]) / h) for b, _, _ in raw_dets)
            results: list[dict[str, Any]] = []

            for bbox, det_score, kps5 in raw_dets:
                x1, y1, x2, y2 = [float(v) for v in bbox]
                bw, bh = x2 - x1, y2 - y1
                nx, ny, nw, nh = x1 / w, y1 / h, bw / w, bh / h

                # Align face to 112x112
                m_align = _umeyama_similarity(kps5, ARCFACE_DST)
                aligned = cv2.warpAffine(img_bgr, m_align, (112, 112), flags=cv2.INTER_LINEAR, borderValue=0)

                # Face ROI focus sharpness (Laplacian variance on inner 80x80 face)
                gray_face = cv2.cvtColor(aligned[16:96, 16:96], cv2.COLOR_BGR2GRAY)
                sharpness = float(cv2.Laplacian(gray_face, cv2.CV_64F).var())

                # Embedding
                if self._rec_sess is not None:
                    emb = self._extract_embedding_arcface(aligned)
                elif self._sface is not None:
                    blob = cv2.dnn.blobFromImage(aligned, 1.0, (112, 112), (0, 0, 0), swapRB=True)
                    self._sface.setInput(blob)
                    feat = self._sface.forward().reshape(-1).astype(np.float32)
                    emb = feat / max(float(np.linalg.norm(feat)), 1e-6)
                else:
                    emb = None

                pts106 = self._extract_landmarks_106(img_bgr, bbox)
                yaw, pitch = _estimate_pose_from_106(pts106, kps5, w, h)
                expr = _analyze_expression_from_106(pts106, yaw)
                ear = expr["ear"]
                mar = expr["mar"]
                mouth_pucker = expr["mouth_pucker"]
                mouth_width_ratio = expr["mouth_width_ratio"]
                mouth_skew = expr["mouth_skew"]

                # Salience score & intelligent background passerby filtering
                rel_size = min(nw, nh)
                cx_norm = nx + nw * 0.5
                cy_norm = ny + nh * 0.5
                center_bonus = 1.0 - 0.35 * math.hypot(cx_norm - 0.5, cy_norm - 0.45)
                pose_factor = max(0.15, 1.0 - abs(yaw) / 90.0)
                sharp_factor = min(1.0, sharpness / 60.0)
                size_factor = min(1.0, rel_size / 0.08)
                salience = round(
                    float(
                        0.38 * size_factor
                        + 0.28 * sharp_factor
                        + 0.20 * det_score
                        + 0.14 * pose_factor * center_bonus
                    ),
                    4,
                )

                face_id = uuid.uuid4().hex[:16]
                # Save 160x160 padded WebP crop for crisp UI display
                pad = max(bw, bh) * 0.32
                cx0 = max(0, int(round(x1 - pad)))
                cy0 = max(0, int(round(y1 - pad * 1.15)))
                cx1 = min(w, int(round(x2 + pad)))
                cy1 = min(h, int(round(y2 + pad * 0.9)))
                crop_rel = f"cache/faces/{face_id}.webp"
                crop_img = img_bgr[cy0:cy1, cx0:cx1]
                if crop_img.size > 0:
                    crop_resized = cv2.resize(crop_img, (160, 160), interpolation=cv2.INTER_AREA)
                    save_webp(crop_resized, library_dir / crop_rel, quality=85)
                else:
                    crop_rel = ""

                norm_106 = (
                    np.stack([pts106[:, 0] / float(w), pts106[:, 1] / float(h)], axis=-1).round(5).tolist()
                    if pts106 is not None
                    else []
                )
                results.append(
                    {
                        "id": face_id,
                        "photo_id": photo_id,
                        "x": round(nx, 5),
                        "y": round(ny, 5),
                        "w": round(nw, 5),
                        "h": round(nh, 5),
                        "landmarks": kps5.round(1).tolist(),
                        "landmarks_106": norm_106,
                        "embedding": emb,
                        "det_score": round(det_score, 4),
                        "sharpness": round(sharpness, 2),
                        "salience_score": salience,
                        "ear": ear,
                        "mar": mar,
                        "lip_gap": expr.get("lip_gap"),
                        "mouth_pucker": mouth_pucker,
                        "mouth_width_ratio": mouth_width_ratio,
                        "mouth_skew": mouth_skew,
                        "yaw": yaw,
                        "pitch": pitch,
                        "crop_rel_path": crop_rel,
                    }
                )

            # Decide relative focus only once every face has a measured sharpness.
            max_sharp = max((f["sharpness"] for f in results), default=0.)
            for face in results:
                face["is_background"] = not foreground_face(
                    min(face["w"], face["h"]), max_rel, face["sharpness"], face["det_score"],
                    face["yaw"], settings, max_sharpness=max_sharp,
                )
            if results and all(f["is_background"] for f in results):
                best = max(results, key=lambda f: f["salience_score"])
                yaw = abs(best["yaw"] or 0.)
                frontal_distant = (len(results) == 1 and best["det_score"] >= .65
                                   and best["sharpness"] >= 20. and yaw <= 35.)
                if (((best["det_score"] >= .70 and best["sharpness"] >= 12. and yaw <= settings.passerby_max_yaw)
                     or frontal_distant)
                        and not is_defocused(min(best["w"], best["h"]), max_rel, best["sharpness"], max_sharp)):
                    best["is_background"] = False

            results.sort(key=lambda r: r["x"])
            return results
