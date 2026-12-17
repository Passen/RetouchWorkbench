"""Fit roll and two vanishing directions from straight lines in a small original."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Upright:
    straighten: float = 0.
    perspective_x: float = 0.
    perspective_y: float = 0.


@dataclass
class _Fit:
    tilt: float
    slope: float
    weight: float
    span: float


def _fit_axis(pos: np.ndarray, dev: np.ndarray, weight: np.ndarray) -> _Fit | None:
    # Lines on the same edge (and rows of lettering) are not independent evidence.
    if len(pos) < 2:
        return None
    order = np.argsort(-weight)[:96]
    pos, dev, weight = pos[order], dev[order], weight[order]
    bins = np.clip(((pos + .6) * 25).astype(int), 0, 30)
    weight = weight / np.maximum(1., np.bincount(bins, weights=weight)[bins] / .55)
    # Deterministic consensus over well-separated pairs, plus pure-roll candidates.
    i, j = np.triu_indices(len(pos), 1)
    valid = np.abs(pos[i] - pos[j]) > .22
    i, j = i[valid], j[valid]
    m = (dev[i] - dev[j]) / (pos[i] - pos[j])
    b = np.r_[dev[i] - m * pos[i], dev]
    m = np.r_[m, np.zeros_like(dev)]
    allowed = (np.abs(b) < .17) & (np.abs(m) < .46)
    if not allowed.any():
        return None
    b, m = b[allowed], m[allowed]
    err = dev - (b[:, None] + m[:, None] * pos)
    quality = (np.maximum(1 - (err / .016)**2, 0) * weight).sum(axis=1)
    best = int(np.argmax(quality))
    good = np.abs(err[best]) < .014
    x, y, w = pos[good], dev[good], weight[good]
    if w.sum() < max(.38, .55 * weight.sum()) or np.ptp(x) < .14:
        return None
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    span = float(np.ptp(x))
    slope = 0.
    # Refuse perspective extrapolation from one side of the frame.
    if span >= .31 and x.min() < -.06 and x.max() > .06 and w.sum() >= .60:
        slope = float(np.sum(w*(x-xm)*(y-ym)) / np.sum(w*(x-xm)**2))
        if abs(slope) * span < .009:
            slope = 0.
    elif abs(m[best]) * span > .018:
        return None
    tilt = float(ym - slope * xm)
    return _Fit(tilt, slope, float(w.sum()), span)


def _structure(image: np.ndarray, faces: Sequence[dict]) -> tuple[_Fit | None, _Fit | None]:
    h, w = image.shape[:2]
    if min(h, w) < 80:
        return None, None
    scale = min(1., 800 / max(h, w))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return None, None
    x1, y1, x2, y2 = lines[:, 0].astype(float).T
    x, y = (x1 + x2 - w + 1) / 2, (y1 + y2 - h + 1) / 2
    dx, dy = x2 - x1, y2 - y1
    length = np.hypot(dx, dy)
    valid = length >= max(34, min(w, h) * .09)
    for face in faces:
        fx, fy, fw, fh = (float(face[k]) for k in ("x", "y", "w", "h"))
        valid &= ~((np.abs(x/w + .5 - fx - fw/2) < .58*fw) & (np.abs(y/h + .5 - fy - fh/2) < .62*fh))

    # Intersect each horizontal with x=0 and each vertical with y=0. Their
    # angular deviations are affine in that intercept under a homography.
    hor = valid & (np.abs(dy) < .26 * np.abs(dx))
    ver = valid & (np.abs(dx) < .26 * np.abs(dy))
    hd, vd = dy[hor]/dx[hor], -dx[ver]/dy[ver]
    hp, vp = (y[hor] - x[hor]*hd)/h, (x[ver] + y[ver]*vd)/w
    hw, vw = length[hor]/w, length[ver]/h
    horizontal, vertical = _fit_axis(hp, hd, hw), _fit_axis(vp, vd, vw)
    screen = np.mean(gray > 215) > .16
    if screen and not vertical:
        # A tight crop may show just one jamb and several much shorter
        # uprights on the lectern. Use those only with a long screen edge.
        more = (length >= .047*h) & (np.abs(dx) < .1*np.abs(dy))
        dev = -dx[more]/dy[more]
        pos = (x[more] + y[more]*dev)/w
        if np.any(vw > .4) and np.any(hw > .32):
            vertical = _fit_axis(pos, dev, length[more]/h)
            if not vertical and np.any(np.abs(pos) < .13):
                edge = (np.abs(pos) > .36) & (length[more] > .34*h)
                middle = (np.abs(pos) < .13) & (np.abs(dev) < .055)
                if edge.any() and middle.sum() >= 3:
                    base = float(np.median(dev[middle]))
                    slope = float(np.median((dev[edge]-base)/pos[edge]))
                    if .015 < abs(slope) < .14 and np.median(abs(dev[middle]-base)) < .01:
                        vertical = _Fit(base, slope, .7, .4)
    if screen and vertical and (not horizontal or abs(horizontal.tilt-vertical.tilt) > .022
                                or not horizontal.slope):
        # Off-axis screens recede much faster than walls. A wall fixes roll,
        # so a strong remote border still constrains the other vanishing point.
        remote = (np.abs(hp) > .18) & (hw > .15)
        if remote.any() and hw[remote].sum() > .5 and vertical.span >= .28:
            slopes = (hd[remote] - vertical.tilt) / hp[remote]
            order = np.argsort(slopes)
            weights = hw[remote][order] * abs(hp[remote][order])
            slope = float(slopes[order[np.searchsorted(np.cumsum(weights), weights.sum()*.5)]])
            support = np.abs(slopes - slope) < max(.025, abs(slope)*.45)
            if .012 < abs(slope) < .55 and hw[remote][support].sum() >= .44:
                # Apply partial keystone to avoid stretching a face or clipping a lectern.
                amount = math.copysign(.055 * math.tanh(abs(slope)*w/h / .11), slope)
                horizontal = _Fit(vertical.tilt, amount*h/w, float(hw[remote].sum()), .4)
    return horizontal, vertical


def projection(w: int, h: int, correction: Upright) -> tuple[np.ndarray, float]:
    """Centered homography + largest safe centered crop at the source aspect ratio."""
    angle = math.radians(correction.straighten)
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c, s, 0], [-s, c, 0],
                       [correction.perspective_x / (100*w), correction.perspective_y / (100*h), 1.]])
    # Inverse-map all four corners. Each edge inequality is linear in crop scale.
    half = np.array([(w-1)/2, (h-1)/2])
    corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half
    inverse = corners @ np.linalg.inv(matrix)[:, :2].T
    bound = np.abs(inverse[:, :2]) / np.maximum(half - 1, 1) - inverse[:, 2:]
    return matrix, 1 / max(1., float(bound.max()))


def _largest_rotated_rect(w: int, h: int, angle_rad: float) -> tuple[int, int]:
    """Compute largest axis-aligned inscribed rectangle inside a rotated w x h image (no black borders)."""
    angle = abs(angle_rad) % math.pi
    if angle > math.pi / 2:
        angle = math.pi - angle
    if angle < 1e-6:
        return w, h
    sin_a = math.sin(angle)
    cos_a = math.cos(angle)
    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)
    if side_short <= 2.0 * sin_a * cos_a * side_long:
        x = 0.5 * side_short
        wr, hr = (x / sin_a, x / cos_a) if width_is_longer else (x / cos_a, x / sin_a)
    else:
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr = (w * cos_a - h * sin_a) / cos_2a
        hr = (h * cos_a - w * sin_a) / cos_2a
    return max(1, int(math.floor(wr))), max(1, int(math.floor(hr)))


def upright_transform(w: int, h: int, correction: Upright) -> tuple[np.ndarray,int,int]:
    """Source pixel to aligned pixel transform, including the implicit edge trim."""
    if not (correction.perspective_x or correction.perspective_y):
        if abs(correction.straighten) < .05:
            return np.eye(3), w, h
        mat = cv2.getRotationMatrix2D((w/2,h/2), correction.straighten, 1.)
        nw, nh = _largest_rotated_rect(w,h,math.radians(correction.straighten))
        mat[:,2] -= [(w-nw)//2, (h-nh)//2]
        return np.vstack((mat, [0.,0.,1.])), nw, nh
    matrix, scale = projection(w, h, correction)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    origin = np.array([[1, 0, -(w-1)/2], [0, 1, -(h-1)/2], [0, 0, 1.]])
    offset = np.array([[1, 0, (nw-1)/2], [0, 1, (nh-1)/2], [0, 0, 1.]])
    return offset @ matrix @ origin, nw, nh


def warp_upright(image: np.ndarray, correction: Upright) -> np.ndarray:
    h, w = image.shape[:2]
    transform, nw, nh = upright_transform(w,h,correction)
    if not (correction.perspective_x or correction.perspective_y):
        if abs(correction.straighten) < .05:
            return image
        return cv2.warpAffine(image, transform[:2], (nw,nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return cv2.warpPerspective(image, transform, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _safe(w: int, h: int, correction: Upright, faces: Sequence[dict]) -> bool:
    matrix, scale = projection(w, h, correction)
    if scale**2 < (.81 if faces else .74):
        return False
    for face in faces:
        x, y, fw, fh = (float(face[k]) for k in ("x", "y", "w", "h"))
        # Protect hair and chins where the source has room. Also bound local stretch.
        if face.get("_title"):
            box = np.array([[x-.006, y-.006], [x+fw+.006, y+fh+.006]])
        else:
            box = np.array([[x-.06*fw, y-.16*fh], [x+1.06*fw, y+1.08*fh]])
        (l, t), (r, b) = (np.clip(box, 0, 1) - .5) * [w, h]
        projected = np.array([[l, t, 1], [r, t, 1], [r, b, 1], [l, b, 1]]) @ matrix.T
        if np.max(np.abs(projected[:, 2] - 1)) > .065:
            return False
        if np.any(np.abs(projected[:, :2] / projected[:, 2:]) > .5 * scale * np.array([w, h])):
            return False
    return True


def _screen_titles(image: np.ndarray) -> list[dict]:
    """Protect large type on a pale slide, including the implicit upright crop."""
    h, w = image.shape[:2]
    if min(w,h) < 100:
        return []
    # Work at most at analysis resolution even if called on a large original.
    if max(h,w) > 800:
        k = 800/max(w,h)
        return _screen_titles(cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    band = image[int(.08*h):h//2]
    light = band.min(axis=2)
    if np.mean(light > 212) < .59:
        return []
    ink = (light < 192).astype(np.uint8)
    ink[(light > 212).mean(axis=1) < .45] = 0
    # Join adjacent strokes and characters, then reject solid borders and windows.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w//28), max(3, h//42)))
    line = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    boxes = []
    for x,y,bw,bh,_ in cv2.connectedComponentsWithStats(line)[2][1:]:
        if not (.025*h <= bh < .26*h and .2*w < bw < .95*w):
            continue
        patch = ink[y:y+bh, x:x+bw]
        if .035 < patch.mean() < .52:
            boxes.append(dict(x=x/w, y=(y+int(.08*h))/h, w=bw/w, h=bh/h, _title=True))
    return boxes


def estimate_upright(image: np.ndarray, faces: Sequence[dict] = (), max_deg: float = 7.,
                     mode: Literal["auto", "level", "vertical"] = "auto") -> Upright:
    if mode not in ("auto", "level", "vertical"):
        raise ValueError("未知矫正模式")
    subjects = [f for f in faces if not f.get("is_background") and f["w"] > 0 and f["h"] > 0]
    h, w = image.shape[:2]
    hor, ver = _structure(image, subjects)
    if not hor and not ver:
        return Upright()
    if hor and ver:
        # A receding stage edge is not the horizon. Prefer independent uprights.
        if abs(hor.tilt - ver.tilt) > .022:
            if ver.span < .28 or ver.weight < .6:
                return Upright()
            hor = None
            tilt = ver.tilt
        else:
            tilt = (hor.weight * hor.tilt + ver.weight * ver.tilt) / (hor.weight + ver.weight)
    else:
        axis = hor or ver
        if axis.span < .22 or axis.weight < .52:
            return Upright()
        tilt = axis.tilt
    angle = math.degrees(math.atan(tilt))
    if abs(angle) > max_deg:
        return Upright()
    mv, mh = ver.slope if ver else 0., hor.slope if hor else 0.
    px = 100 * (mh*w/h + tilt*mv) / (1 + tilt**2)
    py = 100 * (-mv*h/w + tilt*mh) / (1 + tilt**2)
    if mode != "auto":
        px = 0.
    if mode == "level":
        py = 0.
    # Do not magnify weak convergence or stretch group portraits at the edges.
    limit = 10. if subjects else 20.
    ratio = min(1., limit / max(1., abs(px), abs(py)))
    protected = subjects + _screen_titles(image)
    for amount in (1., .85, .7, .55, .45, .4, .35, .3, .25):
        def trim(value, threshold):
            return round(value*amount, 2) if abs(value) >= threshold else 0.
        correction = Upright(trim(angle, .12), trim(px * ratio, 1.2), trim(py * ratio, 1.2))
        if _safe(w, h, correction, protected):
            return correction
    return Upright()


FULL_FRAME = (0., 0., 1., 1.)


def _protected_box(w: int, h: int, face: dict, correction: Upright) -> np.ndarray:
    x, y, fw, fh = (float(face[k]) for k in ("x", "y", "w", "h"))
    center = x + fw*.5
    box = np.array([[center-1.65*fw, y-.55*fh], [center+1.65*fw, y+2.3*fh]])
    (l, t), (r, b) = np.clip(box, 0, 1) * [w, h]
    transform, nw, nh = upright_transform(w, h, correction)
    points = np.array([[l,t,1], [r,t,1], [r,b,1], [l,b,1]]) @ transform.T
    return points[:, :2] / points[:, 2:] / [nw, nh]


def suggest_smart_crop(image: np.ndarray, faces: Sequence[dict], correction: Upright) -> tuple[float, ...]:
    """Return normalized bounds in the upright view. The caller already applied 'turn'."""
    subjects = [f for f in faces if not f.get("is_background")]
    h, w = image.shape[:2]
    if len(subjects) != 1 or min(h, w) < 100 or w < h:
        return FULL_FRAME
    face = subjects[0]
    if min(face["w"], face["h"]) < .024:
        return FULL_FRAME
    protected = _protected_box(w, h, face, correction)
    if any(vars(correction).values()):
        image = warp_upright(image, correction)
    h, w = image.shape[:2]
    b, g, r = cv2.split(image.astype(np.int16))
    gray = (r + 2*g + b) / 4
    screen = (gray > 207) & (b > 176)
    # Already tightly framed, or insufficient evidence for a screen.
    if screen.mean() > .68 and screen[:max(2,h//25)].mean() > .8 and face["h"] > .095:
        return FULL_FRAME
    if not .14 < screen.mean() < .81 or screen[int(.18*h):int(.48*h),w//4:3*w//4].mean() < .47:
        return FULL_FRAME
    wood = (r-b > 50) & (r > 98) & (g > b+14)
    border = wood | (gray < 52)
    columns = border[int(.14*h):int(.54*h)].mean(axis=0)
    def margin(profile):
        visible = np.flatnonzero(profile[:int(w*.19)] > .52)
        if len(visible) < w*.006 or visible[0] > w*.065:
            return 0.
        # Stop at the first genuine break in an edge band.
        breaks = np.flatnonzero(np.diff(visible) > .018*w)
        end = visible[breaks[0]] if len(breaks) else visible[-1]
        return max(0., end/w - .003)
    left, right = margin(columns), margin(columns[::-1])
    floor = float(np.mean(border[int(.94*h):,w//2:]))
    if left + right < .015 and floor < .65:
        return FULL_FRAME
    # Reserve the lower foreground occupied by the lectern, logo and lettering.
    podium = (r > g*1.35) & (r > b*1.45) & (r > 52) & (g < 106) & (b < 95)
    podium[:int(h*.63)] = False
    bands = np.flatnonzero(podium.mean(axis=1) > .065)
    bottom = .055 if floor >= .65 else .018
    if len(bands):
        bottom = min(bottom, max(0., 1 - (bands[-1]+1)/h - .025))
    cut = min(.165, left+right if left+right >= .012 else bottom)
    # Limit top trim to avoid removing titles; do not remove screen content on the sides.
    cw = max(1.-cut, (1.-bottom-.075)*1.5*h/w)
    ch = cw*w/(1.5*h)
    if cw*ch < .65 or max(cw,ch) > 1 or min(cw,ch) > .985:
        return FULL_FRAME
    cx = (1.-cw)*left/max(.001,left+right) if left+right else (1.-cw)*.5
    cy = max(0., 1.-ch-bottom)
    if cx > left+.012 or 1-cx-cw > right+.012 or cy > .08:
        return FULL_FRAME
    if np.any(protected < [cx,cy]) or np.any(protected > [cx+cw,cy+ch]):
        return FULL_FRAME
    for title in _screen_titles(image):
        if (title["x"] < cx or title["x"] + title["w"] > cx+cw or title["y"] < cy):
            return FULL_FRAME
    if len(bands):
        active = np.flatnonzero(podium[bands].mean(axis=0) > .25)
        # Ignore isolated sidewall slats outside the presenter area.
        center = protected[:,0].mean()
        if len(active):
            runs = np.split(active, np.flatnonzero(np.diff(active) > .035*w)+1)
            active = min(runs, key=lambda run: abs(float(run.mean())/w - center))
        if len(active) and (active[0]/w < cx or active[-1]/w > cx+cw):
            return FULL_FRAME
    return tuple(round(float(v), 6) for v in (cx,cy,cw,ch))
