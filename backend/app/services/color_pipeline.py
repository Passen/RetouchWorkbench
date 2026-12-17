from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from ..config import StyleProfile
from ..models import LightStats, Recipe

SCENES = {
    "auto": "自动判断光线",
    "standard": "一般室内 / 日常",
    "auditorium": "报告厅 / 大屏",
    "group": "人物 / 颁奖合影",
    "classroom": "教室听课 / 座谈教研",
    "daylight": "室外 / 日光",
    "stage": "暗背景 / 舞台",
}

LOOKS = {
    "natural": "真实纪实",
    "clear": "明亮通透",
    "formal": "正式大气",
    "festival": "鲜艳喜庆",
    "flag_day": "升旗日光",
}

# Precomputed sRGB <-> Linear lookup tables
_IDX256 = np.arange(256, dtype=np.float32)
_LIN_LUT = np.where(
    _IDX256 <= 10,
    _IDX256 / 3294.6,
    ((_IDX256 / 255.0 + 0.055) / 1.055) ** 2.4,
).astype(np.float32)

_U65536 = np.arange(65536, dtype=np.float32) / 65535.0
_SRGB_LUT = np.clip(
    np.round(
        255.0
        * np.where(
            _U65536 <= 0.0031308,
            12.92 * _U65536,
            1.055 * np.power(np.maximum(_U65536, 1e-8), 1.0 / 2.4) - 0.055,
        )
    ),
    0,
    255,
).astype(np.uint8)

_GAIN_STEPS = 4096


def _fade(t: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _outside(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x)) - x


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _encode_srgb_scalar(u: np.ndarray) -> np.ndarray:
    return np.where(u <= 0.0031308, 12.92 * u, 1.055 * np.power(np.maximum(u, 1e-8), 1.0 / 2.4) - 0.055)


def _build_gain_table(r: Recipe) -> np.ndarray:
    x = np.arange(1, _GAIN_STEPS + 1, dtype=np.float64) / _GAIN_STEPS
    t = _encode_srgb_scalar(x)
    stops = (
        r.exposure
        + r.midtones * 0.016 * _fade((t - 0.055) / 0.38) * (1.0 - _fade((t - 0.50) / 0.40))
        + r.contrast * 0.014 * (t - 0.48) * 2.0
        + r.shadows * 0.018 * (1.0 - _fade((t - 0.06) / 0.58))
        + r.highlights * 0.021 * _fade((t - 0.43) / 0.50)
        + r.blacks * .038 * (1. - _fade((t - .035) / .37))
        + r.whites * .032 * _fade((t - .58) / .38)
    )
    if r.process >= 3 and r.exposure > .35 and r.highlights < -25:
        # Retain shadow depth and midtone separation during high-key fill.
        mix = float(_fade((r.exposure-.35)/.65) * _fade((-r.highlights-25)/18))
        stops += mix * (-1.04*(1 - _fade((t-.095)/.45))
                        + .45*_fade((t-.50)/.25)*(1 - _fade((t-.74)/.22)))
    k = np.power(2.0, stops)
    y = (x * k) / (1.0 - x + x * k)
    if r.process >= 3:
        # Even a steep negative shoulder must retain positive local contrast.
        # Reserve some slope up to pure white, without moving either endpoint.
        y = np.minimum(np.maximum.accumulate(y - .14*x), .86) + .14*x
    else:
        y = np.maximum.accumulate(y)
    gains = np.empty(_GAIN_STEPS + 1, dtype=np.float32)
    gains[1:] = (y / x).astype(np.float32)
    gains[0] = gains[1]
    return gains


def measure_light(img_bgr: np.ndarray, faces: Sequence[dict] | None = None) -> LightStats:
    """Ported from Develop.Measure: 16-zone neutral WB, quantiles, red/sky/near-white, face median."""
    h, w = img_bgr.shape[:2]
    n = max(1, h * w)
    b = img_bgr[:, :, 0].astype(np.int32)
    g = img_bgr[:, :, 1].astype(np.int32)
    r = img_bgr[:, :, 2].astype(np.int32)

    luma = (54 * r + 183 * g + 19 * b + 128) >> 8
    spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    p005, p02, p10, p50, p90, p98, p995 = np.rint(
        np.percentile(luma, [.5, 2, 10, 50, 90, 98, 99.5])
    ).astype(int)
    body = luma[(luma >= 12) & (luma < 226)]
    body_median = int(np.median(body)) if body.size >= .06*n else -1
    channel_clip = float(np.mean(np.maximum(np.maximum(r, g), b) >= 251))
    color75 = int(round(float(np.percentile(spread, 75))))
    near_white = float(np.mean(luma >= 243))
    red_area = float(np.mean((r >= 120) & (r > g + 60) & (r > b + 54)))

    top_h = max(1, int(h * 0.4))
    sky_mask = (
        (b[:top_h] > r[:top_h] + 26)
        & (b[:top_h] > g[:top_h] + 6)
        & (g[:top_h] >= r[:top_h])
        & (luma[:top_h] >= 100)
    )
    sky = float(np.sum(sky_mask)) / float(n)

    # 16-zone neutral candidate consensus WB
    neutral_mask = (luma >= 70) & (luma <= 242) & (spread <= np.minimum(38, luma * .22)) & (np.maximum(r, b) < 250)
    for f in faces or ():
        # Skin, lips and specular highlights are poor white-balance references.
        fx, fy, fw, fh = (float(f.get(k, 0)) for k in ("x", "y", "w", "h"))
        neutral_mask[max(0, int(fy*h)):int((fy+fh)*h), max(0, int(fx*w)):int((fx+fw)*w)] = False
    relative = 150. / np.maximum(luma, 70).astype(np.float32)
    rb_diff = (r - b) * relative
    mg_diff = ((r + b).astype(np.float32) * .5 - g) * relative

    votes_a: list[float] = []
    votes_b: list[float] = []
    min_zone_px = max(24, n // 600)
    for zy in range(4):
        y0, y1 = (zy * h) // 4, ((zy + 1) * h) // 4
        for zx in range(4):
            x0, x1 = (zx * w) // 4, ((zx + 1) * w) // 4
            zm = neutral_mask[y0:y1, x0:x1]
            if int(np.count_nonzero(zm)) >= min_zone_px:
                votes_a.append(float(np.median(rb_diff[y0:y1, x0:x1][zm])))
                votes_b.append(float(np.median(mg_diff[y0:y1, x0:x1][zm])))

    neutral_zones = 0
    warm_val = 0.0
    mag_val = 0.0
    if votes_a and p90 - p10 >= 24:
        med_a = float(np.median(votes_a))
        med_b = float(np.median(votes_b))
        agree = sum(1 for a, c in zip(votes_a, votes_b) if abs(a - med_a) <= 4.0 and abs(c - med_b) <= 4.0)
        mixed = min(votes_a) < -6 and max(votes_a) > 6
        if not mixed and agree >= (3 if near_white > .08 else 5) and agree >= len(votes_a) * 0.72:
            neutral_zones = agree
            if abs(med_a) >= 5.0:
                warm_val = med_a
            if abs(med_b) >= 4.0:
                mag_val = med_b

    # Foreground face luminance median
    face_cast = []
    face_readings: list[tuple[float, float, float]] = []
    for f in faces or []:
        if f.get("is_background"):
            continue
        fw, fh = float(f.get("w", 0.0)), float(f.get("h", 0.0))
        if fw >= 0.98 and fh >= 0.98:
            continue
        fx, fy = float(f.get("x", 0.0)), float(f.get("y", 0.0))
        left = int(_clamp((fx + fw * 0.22) * w, 0, w))
        right = int(_clamp((fx + fw * 0.78) * w, 0, w))
        top = int(_clamp((fy + fh * 0.23) * h, 0, h))
        bottom = int(_clamp((fy + fh * 0.79) * h, 0, h))
        if (right - left) * (bottom - top) >= 36:
            # A warm cheek can lose red-channel detail well before the luma clips.
            region = img_bgr[top:bottom, left:right]
            peak = float(np.percentile(region.max(axis=2), 95))
            blue, green, red = np.median(region, axis=(0,1))
            if red > green > blue and red-green > 12:
                face_cast.append(max(0., green-blue - 15.))
            face_readings.append((float(np.median(luma[top:bottom, left:right])), fw * fh, peak))

    # Use group median for the scene, lower faces for local fill, brightest cheek for headroom.
    largest = max((area for _, area, _ in face_readings), default=0.0)
    subjects = [(value, peak) for value, area, peak in face_readings if area >= largest * .20]
    medians = [value for value, _ in subjects]
    face_median = int(round(float(np.median(medians)))) if subjects else -1
    face_low = int(np.percentile(medians, 15, method="lower")) if subjects else -1
    face_peak = int(max((peak for _, peak in subjects), default=-1))
    return LightStats(
        p005=p005,
        p995=p995,
        body_median=body_median,
        channel_clip=round(channel_clip, 5),
        p02=p02,
        p10=p10,
        p50=p50,
        p90=p90,
        p98=p98,
        face_median=face_median,
        face_low=face_low,
        face_peak=face_peak,
        face_warm=float(np.median(face_cast)) if face_cast else 0.,
        near_white=round(near_white, 5),
        red_area=round(red_area, 5),
        color75=color75,
        neutral_zones=neutral_zones,
        warm=round(warm_val, 3),
        magenta=round(mag_val, 3),
        sky=round(sky, 5),
    )


def classify_scene(s: LightStats) -> str:
    if s.near_white > .095 and s.p02 < 95 and s.p90 > 232:
        return "auditorium"
    if s.p50 < 64 and s.p10 < 22 and s.p90 < 185 and s.near_white < 0.025:
        return "stage"
    if s.p10 < 64 and s.p50 < 138 and (s.near_white > 0.027 or s.p90 > 228):
        return "auditorium"
    if s.face_median >= 0:
        return "group"
    if s.sky > 0.085 and s.p50 > 100:
        return "daylight"
    return "standard"


def adapt_profile(profile: StyleProfile, s: LightStats) -> dict[str, float]:
    dist = (
        abs(profile.mid - s.p50) / 105.0
        + abs(profile.tone_range - (s.p90 - s.p10)) / 165.0
        + abs(profile.color75 - s.color75) / 170.0
    )
    if profile.paired:
        count_w = 0.65 if profile.count == 1 else (0.8 if profile.count == 2 else 1.0)
        z = _clamp(1.25 - dist * 0.6, 0.22, 1.0) * count_w
        return {k: float(v) * z for k, v in profile.offset.items()}
    amount = _clamp(1.5 - dist, 0.0, 1.0) * (0.5 if profile.count == 1 else 1.0)
    return {
        "exposure": _clamp((profile.mid - s.p50) / 310.0, -0.105, 0.105) * amount,
        "contrast": _clamp((profile.tone_range - (s.p90 - s.p10)) * 0.13, -6.0, 6.0) * amount,
        "vibrance": _clamp((profile.color75 - s.color75) * 0.32, -9.0, 9.0) * amount,
    }


def _suggest_flag_day(s: LightStats, strength: int, requested_scene: str) -> Recipe:
    incompatible = requested_scene not in ("auto", "daylight")
    extreme = (
        s.p50 < 59
        or s.p50 > 191
        or s.p90 < 149
        or s.p10 > 105
        or s.near_white > 0.21
        or s.color75 < 12
        or s.red_area > 0.89
        or (s.p90 - s.p10) < 80
    )
    uncertain = requested_scene == "auto" and (
        s.red_area < 0.065
        or s.p98 < 207
        or s.near_white > 0.105
        or s.p50 < 76
        or s.p50 > 163
        or s.p10 > 78
        or (s.p90 - s.p10) < 121
        or s.color75 < 40
    )
    if incompatible or extreme or uncertain:
        basic = suggest_recipe(s, strength=strength, scene=requested_scene, look="natural")
        reason = "手选场景与日光不符" if incompatible else ("光线或色彩相差较大" if extreme else "自动匹配不足，室外可手选日光")
        basic.diagnosis = f"升旗日光未启用 · {reason}\n" + basic.diagnosis
        return basic

    z = 0.53 if strength == 0 else (1.24 if strength == 2 else 1.0)
    ev = _outside(s.p50, 100, 132) / 140.0
    if ev > 0 and (s.p90 > 232 or s.near_white > 0.04):
        ev *= 0.4
    if s.face_median >= 0:
        if s.face_median >= 173:
            ev = min(0.0, ev)
        if s.face_median < 119:
            ev = max(0.0, ev)
    shadow = _outside(s.p10, 27, 51) * 0.56
    if 0 <= s.face_median < 105:
        shadow = max(shadow, min(14.0, (105 - s.face_median) * 0.4))
    highlight = min(0.0, _outside(s.p98, 239, 246) * 1.2) + min(0.0, _outside(s.p90, 209, 237) * 0.5)
    contrast = _outside(s.p90 - s.p10, 158, 209) * 0.16
    if contrast > 0 and (s.p98 > 246 or s.p10 < 27):
        contrast = 0.0
    color = _outside(s.color75, 81, 134) * 0.28
    if s.red_area > 0.36:
        color = min(0.0, color)
    if s.red_area > 0.075:
        color *= 0.72

    def sc(v: float, lo: float, hi: float) -> float:
        return float(round(_clamp(v * z, lo, hi)))

    r = Recipe(
        process=2,
        look=LOOKS["flag_day"],
        exposure=round(_clamp(ev * z, -0.18, 0.20), 2),
        contrast=sc(contrast, -6, 8),
        highlights=sc(highlight, -17, 0),
        shadows=sc(shadow, -7, 15),
        vibrance=sc(color, -6, 9),
    )
    same = r.exposure == 0 and r.shadows == 0 and r.highlights == 0 and r.contrast == 0 and r.vibrance == 0
    note = "接近参考区间，保留原色调" if same else "保留白平衡，限制红色增艳"
    info = f"升旗日光参考 · {note}\n暗部 {s.p10}   中间调 {s.p50}   亮部 {s.p90}"
    if s.face_median >= 0:
        info += f"   人脸 {s.face_median}"
    r.diagnosis = info
    return r


def _endpoints(s: LightStats, stage: bool, screen: bool, face: bool) -> tuple[float, float]:
    """Estimate a soft toe and shoulder independently of exposure and fill."""
    black = s.p005 if s.p005 >= 0 else s.p02
    white = s.p995 if s.p995 >= 0 else s.p98
    flat = s.p90 - s.p10 < 35
    blacks = whites = 0.
    if not flat and not stage and s.p50 < 185:
        # Leave intentional high-key images and the black floor of a stage alone.
        blacks = -_clamp((black - 13) * .48, 0, 18)
        if black < 4 and s.p10 < 22:
            blacks = _clamp((22 - s.p10) * .24, 0, 5)
    if white >= 246 or s.near_white > .01:
        whites = -_clamp((s.p98 - 237) * .48 + min(9., 85*s.near_white), 0, 18)
    elif not flat and not stage and not screen and s.channel_clip < .012 and s.face_peak < 218:
        whites = _clamp((233 - white) * .54, 0, 13 if face else 21)
    if s.face_peak > 240:
        whites = min(whites, -(s.face_peak - 240)*.45)
    return whites, blacks


def suggest_recipe(
    s: LightStats,
    strength: int = 1,
    scene: str = "auto",
    look: str = "natural",
    profile: StyleProfile | None = None,
    learned_offset: dict[str, float] | None = None,
    auto_face_lift: bool = True,
    horizon_angle: float = 0.0,
    auto_portrait_glow: float = 48.0,
    auto_de_shine: float = 40.0,
    auto_eye_bright: float = 35.0,
    auto_subject_pop: bool = True,
) -> Recipe:
    """Meter the original once, then combine scene protection, creative look and strength."""
    if look == "flag_day" and profile is None:
        r = _suggest_flag_day(s, strength, scene)
        r.straighten = round(horizon_angle, 2)
        return r

    resolved_scene = classify_scene(s) if scene == "auto" else scene
    stage = resolved_scene == "stage"
    screen = resolved_scene == "auditorium"
    group = resolved_scene == "group"
    z = 0.53 if strength == 0 else (1.24 if strength == 2 else 1.0)
    face = s.face_median >= 0
    rich_red = s.red_area > 0.075
    tone_range = s.p90 - s.p10

    whites, blacks = _endpoints(s, stage, screen, face)
    # A projection screen occupying most of the frame should not set the exposure
    # of the speaker. The bright area still participates in highlight protection.
    middle = s.body_median if screen and s.body_median >= 0 and s.near_white > .07 else s.p50
    ev = _outside(middle, 102, 160) / 116.0
    if s.p90 > 215 and ev > 0:
        ev *= 0.48
    if s.p10 > 110 and ev < 0:
        ev *= 0.46
    if screen:
        ev *= 0.55
    if face:
        subject = _outside(s.face_median, 108, 188) / 98.0
        if s.face_median > 178:
            ev = min(ev, 0.0)
        if s.face_median < 120:
            ev = max(ev, 0.0)
        ev = ev * (0.24 if group else 0.4) + 0.7 * subject

    sh = _clamp((58 - s.p10) * 0.34, 0, 18) * _clamp((141 - s.p50) / 60.0, 0, 1)
    hi = -_clamp((s.p98 - 224) * 0.48, 0, 15) * _clamp((s.p90 - 155) / 68.0, 0, 1)
    if screen:
        if s.p10 < 70:
            sh += 10
        hi = min(hi, -_clamp((s.p98 - 195) * 0.44, 0, 26))
    if screen and s.p10 < 72:
        sh = max(sh, _clamp((80 - s.p10) * .48, 10, 28))
    if face and s.face_median < 100:
        sh += min(15.0, (100 - s.face_median) * 0.4)

    contrast = min(8.0, (128 - tone_range) * 0.16) if 45 < tone_range < 128 else 0.0
    color = 0.
    if 8 < s.color75 < 74 and tone_range > 45:
        color = _clamp((74 - s.color75)*.19, 0, 10)
    elif s.color75 > 145:
        color = -_clamp((s.color75 - 145)*.15, 0, 10)
    red = 0.0
    mid = 0.0
    if face and s.face_median < 125 and s.face_peak < 220:
        mid = min(9., (125 - s.face_median) * .23)
    elif face and s.face_median > 188:
        mid = max(-7., (188 - s.face_median) * .22)

    if look == "clear":
        if s.p50 < 150 and (not face or s.face_median < 165):
            ev += 0.128
        if s.p10 < 95:
            sh += 9
        contrast += 3
        if s.p98 > 220:
            hi -= 7
        color = 12
        mid = 5 if s.p50 > 182 else 17
    elif look == "formal":
        contrast += 9 if tone_range > 184 else 14
        hi -= 11 if s.p98 > 204 else 3
        mid = 3 if s.p50 < 90 else -3
        color = -9
        red = -7
    elif look == "festival":
        color = 25
        red = -3 if rich_red else 8
        contrast += 8
        mid = 9
        if s.p50 < 138 and (not face or s.face_median < 160):
            ev += 0.07

    if group:
        contrast *= 0.68
    if resolved_scene == "daylight" and s.p98 > 216:
        hi -= 5

    warm = -_clamp(s.warm * 0.52, -7, 7)
    tint = -_clamp(s.magenta * 0.71, -7, 7)
    title = LOOKS.get(look, "真实纪实")

    indoor = resolved_scene in ("standard", "auditorium", "classroom", "group")
    backlit = not stage and face and (screen or s.near_white > .08)
    if indoor and look == "natural":
        contrast = max(contrast, 11. if screen else 9.)
        color = min(color, 2.)
    if backlit:
        # Meter the speaker independently of the projection surface. A bright
        # cheek limits the global adjustment; reserve shadow fill for the face.
        gap = max(0., 185 - s.face_median)
        peak = _clamp((s.face_peak - 220) / 35., 0, 1)
        if gap > 0:
            ev = max(ev, min(1.15, gap / 26. + min(.30, gap*.02)) * (1 - .10*peak))
            sh = max(sh, min(36., .60*gap))
            mid += min(24., gap*.60)
        hi = min(hi, -44 - min(12., 16*s.near_white))
        whites = min(whites, -9.)
        if s.face_warm > 0 and s.warm >= 0:
            warm = min(warm, -min(12., s.face_warm*.48))
    if indoor and s.warm > 0:
        warm = min(warm, -min(12., s.warm*.8))

    learned_applied = False
    if profile is not None:
        d = adapt_profile(profile, s)
        ev += d.get("exposure", 0.0)
        contrast += d.get("contrast", 0.0)
        sh += d.get("shadows", 0.0)
        hi += d.get("highlights", 0.0)
        whites += d.get("whites", 0.0)
        blacks += d.get("blacks", 0.0)
        warm += d.get("warmth", 0.0)
        tint += d.get("tint", 0.0)
        color += d.get("vibrance", 0.0)
        red += d.get("reds", 0.0)
        title = f"个人 · {profile.name}"
    elif learned_offset:
        # Smooth scene-bucketed self-learning offset, subject to all downstream safety clamps.
        ev += float(learned_offset.get("exposure", 0.0))
        contrast += float(learned_offset.get("contrast", 0.0))
        sh += float(learned_offset.get("shadows", 0.0))
        hi += float(learned_offset.get("highlights", 0.0))
        whites += float(learned_offset.get("whites", 0.0))
        blacks += float(learned_offset.get("blacks", 0.0))
        mid += float(learned_offset.get("midtones", 0.0))
        warm += float(learned_offset.get("warmth", 0.0))
        tint += float(learned_offset.get("tint", 0.0))
        color += float(learned_offset.get("vibrance", 0.0))
        red += float(learned_offset.get("reds", 0.0))
        learned_applied = any(abs(float(v)) > 1e-4 for v in learned_offset.values())

    if learned_applied and backlit:
        hi = min(hi, -42.)
        whites = min(whites, -6.)
    if stage:
        # Dim audience seating needs more light than a dark stage with a spotlit face.
        dim = face and s.face_median < 108 and s.p90 < 155 and s.face_peak < 215
        ev = _clamp(ev, -.18, .63 if dim else .18)
        sh = min(20. if dim else 6., sh)
        warm = tint = 0.0
        color *= 0.68
        if look == "clear":
            sh = min(23. if dim else 12., sh + 6)
    if face and s.face_median > 170:
        mid = min(3.0, mid)
    if s.p50 > 182 and s.p10 > 118 and not (face and s.face_median > 190):
        ev = max(-0.12, ev)
    if s.near_white > 0.2:
        mid *= 0.6
    if screen and not backlit:
        ev = _clamp(ev, -0.28, 0.41 if face else 0.26)
    if s.near_white > 0.1:
        if not backlit:
            ev = min(ev, 0.16)
        if not face or s.face_median < 160:
            ev = max(ev, -.08)
        hi = min(hi, -18 - min(10., s.near_white*30))
    if face and s.face_median >= 180:
        ev = min(ev, 0.0)
    if rich_red:
        red = min(0.0, red)
        color *= 0.72
    if s.color75 > 110:
        color *= 0.62
    if s.channel_clip > .035:
        color = min(color, 4.)
        whites = min(whites, 0.)
    if s.color75 == 0 and s.neutral_zones > 0:
        warm = tint = 0.0

    # Backlit face local lift + commercial translucent portrait defaults
    face_lift = 0.0
    portrait_glow = 0.0
    de_shine = 0.0
    eye_bright = 0.0
    subject_pop = 0.0
    bg_dim = 0.0
    if face:
        low = s.face_low if s.face_low >= 0 else s.face_median
        if auto_face_lift and low < 126:
            gap = max(0.0, (130 - low) * 0.80)
            if s.p50 > low + 12:
                gap *= 1.25
            face_lift = float(round(_clamp(gap * z, 0.0, 56.0)))
        if backlit and auto_face_lift:
            face_lift = max(face_lift, round(min(75., max(0., 160-low) * 1.48 * z)))
        # Taper brightening for light skin highlights. Keep de-shine independent.
        room = _clamp((192 - s.face_median) / 62, 0.0, 1.0)
        portrait_glow = float(round(_clamp(auto_portrait_glow * z * (.55 + .45 * room), 0.0, 75.0)))
        de_shine = float(round(_clamp(auto_de_shine * z, 0.0, 70.0)))
        eye_bright = float(round(_clamp(auto_eye_bright * z, 0.0, 65.0)))
        if auto_subject_pop:
            # Avoid stacking maximum face lift, subject lighting and global exposure.
            amount = (22 + 12 * _clamp((140 - s.face_median) / 40, 0, 1)) * room
            subject_pop = float(round(_clamp(amount * z - .24 * face_lift, 0, 48)))
            bright_bg = screen or s.near_white > .03 or s.p50 > s.face_median + 30
            bg_dim = float(round(_clamp((22 if bright_bg else 9) * z * _clamp((s.p50 - 42) / 55,0,1), 0, 36)))
        if not backlit and (s.near_white > .05 or (s.p98 > 240 and s.p50 > s.face_median + 25)):
            ev = min(ev, .12 / z)
        if s.face_peak > 218:
            risk = _clamp((s.face_peak - 218) / 30, 0, 1)
            if not backlit:
                ev = min(ev, (.24 - .22 * risk) / z)
                mid = min(mid, 9.0 - 7.0 * risk)
            hi = min(hi, -9.0 * risk)
            subject_pop = round(subject_pop * (1 - risk * .90))
        if learned_applied and learned_offset:
            # Respect opt-outs and keep learned positive lift inside the same highlight headroom.
            def lift(key: str) -> float:
                amount = float(learned_offset.get(key, 0.))
                if amount <= 0:
                    return amount
                headroom = _clamp((248 - s.face_peak) / 30., 0., 1.)
                return amount * headroom * room

            if auto_face_lift:
                face_lift = float(round(_clamp(face_lift + lift("face_lift"), 0.0, 75.0)))
            portrait_glow = float(round(_clamp(portrait_glow + (lift("portrait_glow") if auto_portrait_glow else 0.), 0.0, 75.0)))
            de_shine = float(round(_clamp(de_shine + float(learned_offset.get("de_shine", 0.0)), 0.0, 70.0)))
            eye_bright = float(round(_clamp(eye_bright + float(learned_offset.get("eye_bright", 0.0)), 0.0, 65.0)))
            if auto_subject_pop:
                subject_pop = float(round(_clamp(subject_pop + lift("subject_pop"), 0.0, 48.0)))
                bg_dim = float(round(_clamp(bg_dim + float(learned_offset.get("bg_dim", 0.0)), 0.0, 36.0)))

    scene_label = ("估计" if scene == "auto" else "指定") + " · " + SCENES.get(resolved_scene, resolved_scene)
    info = f"{scene_label}\n暗部 {s.p10}   中间调 {s.p50}   亮部 {s.p90}"
    if face:
        info += f"   人脸 {s.face_median}"
    wb_note = (
        "保留现场色光"
        if stage
        else ("保留原白平衡" if warm == 0 and tint == 0 else f"微调白平衡（{s.neutral_zones} 区一致）")
    )
    info += "\n" + wb_note
    if screen:
        info += " · 保护亮屏"
    if rich_red:
        info += " · 大片红色限幅"
    if portrait_glow > 0:
        info += f" · 人像通透精修 {int(portrait_glow)}"
    if subject_pop > 0:
        info += f" · 主体分离提亮 {int(subject_pop)}"
    if face_lift > 0:
        info += f" · 逆光补脸 +{int(face_lift)}"
    if learned_applied:
        info += " · 个人习惯微调"
    if abs(horizon_angle) >= 0.3:
        info += f" · 水平矫正 {horizon_angle:+.1f}°"

    def sc(v: float, lo: float, hi: float) -> float:
        return float(round(_clamp(v * z, lo, hi)))

    base_texture = sc(10., 0, 12) if indoor else 0.
    base_clarity = sc(6., 0, 9) if indoor else 0.
    base_sharpness = sc(28., 0, 32) if indoor else 0.
    base_sharpen_mask = 60. if indoor else 0.
    base_denoise = sc(16., 0, 20) if indoor else 0.
    if learned_applied and learned_offset:
        base_texture = float(round(_clamp(base_texture + float(learned_offset.get("texture", 0.0)), -30.0, 40.0)))
        base_clarity = float(round(_clamp(base_clarity + float(learned_offset.get("clarity", 0.0)), -30.0, 35.0)))
        base_sharpness = float(round(_clamp(base_sharpness + float(learned_offset.get("sharpness", 0.0)), 0.0, 65.0)))
        base_sharpen_mask = float(round(_clamp(base_sharpen_mask + float(learned_offset.get("sharpen_mask", 0.0)), 0.0, 100.0)))
        base_denoise = float(round(_clamp(base_denoise + float(learned_offset.get("denoise", 0.0)), 0.0, 45.0)))

    return Recipe(
        process=3,
        look=title,
        diagnosis=info,
        exposure=round(_clamp(ev * z, -0.42, 1.15 if backlit else .75), 2),
        contrast=sc(contrast, -14, 18),
        highlights=sc(hi, -58, 12),
        shadows=sc(sh, -14, 44),
        whites=sc(whites, -22, 25),
        blacks=sc(blacks, -22, 8),
        midtones=sc(mid, -20, 24),
        warmth=sc(warm, -12, 12),
        tint=sc(tint, -10, 10),
        saturation=0.0,
        vibrance=sc(color, -22, 26),
        reds=sc(red, -20, 10),
        texture=base_texture,
        clarity=base_clarity,
        sharpness=base_sharpness,
        sharpen_mask=base_sharpen_mask,
        denoise=base_denoise,
        straighten=round(horizon_angle, 2),
        face_lift=face_lift,
        skin_smooth=0.0,
        portrait_glow=portrait_glow,
        de_shine=de_shine,
        eye_bright=eye_bright,
        subject_pop=subject_pop,
        bg_dim=bg_dim,
    )


def _apply_tone_strip(out: np.ndarray, recipe: Recipe, table: np.ndarray) -> None:
    b = out[:, :, 0]
    g = out[:, :, 1]
    r = out[:, :, 2]

    high = np.maximum(np.maximum(r, g), b).astype(np.float32)
    low = np.minimum(np.minimum(r, g), b).astype(np.float32)
    spread = high - low
    sat = spread / np.maximum(1.0, high)

    rf = r.astype(np.float32)
    gf = g.astype(np.float32)
    bf = b.astype(np.float32)

    warm_m = _fade((rf - bf - 5.0) / 30.0) * _fade((rf - gf + 3.0) / 20.0)
    skin_m = warm_m * _fade((gf - bf + 4.0) / 17.0) * (1.0 - _fade((sat - 0.48) / 0.30))
    reds_m = _fade((rf - np.maximum(gf, bf) - 8.0) / 42.0) * (1.0 - _fade((gf - bf - 5.0) / 42.0))
    wb_mask = (1.0 - _fade((high - 192.0) / 63.0)) * (1.0 - 0.76 * reds_m) * (1.0 - 0.38 * skin_m)

    wr = float(2.0 ** (0.008 * recipe.warmth + 0.003 * recipe.tint) - 1.0)
    wg = float(2.0 ** (-0.005 * recipe.tint) - 1.0)
    wb = float(2.0 ** (-0.008 * recipe.warmth + 0.003 * recipe.tint) - 1.0)

    R = _LIN_LUT[r] * (1.0 + wr * wb_mask)
    G = _LIN_LUT[g] * (1.0 + wg * wb_mask)
    B = _LIN_LUT[b] * (1.0 + wb * wb_mask)

    L = 0.2126 * R + 0.7152 * G + 0.0722 * B
    pos = L > 0.0

    idx_f = np.clip(L * _GAIN_STEPS, 0.0, float(_GAIN_STEPS))
    idx_i = np.minimum(idx_f.astype(np.int32), _GAIN_STEPS - 1)
    frac = idx_f - idx_i.astype(np.float32)
    k = table[idx_i] + frac * (table[idx_i + 1] - table[idx_i])

    upper = np.maximum(R, np.maximum(G, B))
    k_gt1 = k > 1.0
    if np.any(k_gt1):
        damp = 1.0 - _fade((upper - 0.60) / 0.40) * _fade(sat / 0.65)
        # Avoid pushing already warm highlights into single-channel clipping.
        damp *= 1.0 - skin_m * _fade((high - 207.0) / 45.0)
        k = np.where(k_gt1, 1.0 + (k - 1.0) * damp, k)

    Y = np.minimum(1.0, L * k)
    chroma = (
        recipe.vibrance * 0.014 * (1.0 - _fade((sat - 0.14) / 0.68)) * (1.0 - 0.88 * skin_m) * (1.0 - 0.75 * reds_m)
        + recipe.reds * 0.012 * reds_m * (1.0 - 0.80 * skin_m)
    )
    scale = k * np.maximum(0.0, 1.0 + recipe.saturation * 0.01 + chroma)

    # Avoid saturating warm skin as strong positive fill approaches the red boundary.
    if recipe.exposure > .35 and recipe.process >= 3:
        room = np.maximum(.001, .935 - Y)
        risk = _fade(((upper-L) * scale / room - .67) / .45)
        scale *= 1 - .25 * risk * skin_m * min(1., (recipe.exposure - .35)*2)

        relief = _fade((warm_m + skin_m)*.6) * _fade((gf - bf - 5)/50)
        scale *= 1 - .26 * relief * min(1., (recipe.exposure - .35)*2) * _fade(-recipe.warmth/10)

    # Gamut boundary pullback preserving hue
    up_mask = upper > L + 1e-7
    scale = np.where(up_mask, np.minimum(scale, (1.0 - Y) / np.maximum(upper - L, 1e-7)), scale)
    lower = np.minimum(R, np.minimum(G, B))
    lo_mask = lower < L - 1e-7
    scale = np.where(lo_mask, np.minimum(scale, Y / np.maximum(L - lower, 1e-7)), scale)

    out_b = np.where(pos, Y + (B - L) * scale, 0.0)
    out_g = np.where(pos, Y + (G - L) * scale, 0.0)
    out_r = np.where(pos, Y + (R - L) * scale, 0.0)

    out[:, :, 0] = _SRGB_LUT[np.clip(np.round(out_b * 65535.0), 0, 65535).astype(np.int32)]
    out[:, :, 1] = _SRGB_LUT[np.clip(np.round(out_g * 65535.0), 0, 65535).astype(np.int32)]
    out[:, :, 2] = _SRGB_LUT[np.clip(np.round(out_r * 65535.0), 0, 65535).astype(np.int32)]


def _detail_strips(out: np.ndarray, recipe: Recipe) -> None:
    """Luminance-only spatial detail. Keep immutable overlap across strip boundaries."""
    h, w = out.shape[:2]
    halo = 20 if recipe.clarity else 6
    rows = max(halo, 180_000 // w)
    prior = out[:0]
    for y in range(0, h, rows):
        end = min(h, y + rows)
        block = np.concatenate((prior, out[y:end+halo]), axis=0)
        region = slice(len(prior), len(prior)+end-y)
        prior = out[end-halo:end].copy() if end >= halo else out[:end].copy()
        lum = cv2.cvtColor(block, cv2.COLOR_BGR2GRAY).astype(np.float32)
        fine = cv2.GaussianBlur(lum, (5, 5), 1.15)
        delta = np.zeros_like(lum)
        if recipe.sharpness:
            diff = lum - fine
            amount = _fade((np.abs(diff)-2.) / 6.)
            if recipe.sharpen_mask:
                gx = cv2.Sobel(fine, cv2.CV_32F, 1, 0, scale=.125)
                gy = cv2.Sobel(fine, cv2.CV_32F, 0, 1, scale=.125)
                gate = _fade((cv2.magnitude(gx, gy) - 2.) / 12.)
                amount *= 1. - .01 * recipe.sharpen_mask * (1. - gate)
            delta += recipe.sharpness * .01 * np.clip(diff, -10., 10.) * amount
        if recipe.texture or recipe.clarity:
            medium = cv2.GaussianBlur(lum, (13, 13), 2.4)
            # Suppress noise in flat fields and roll off on high-contrast silhouettes.
            protect = _fade((lum - 10.) / 38.) * _fade((251. - lum) / 43.)
            if recipe.texture:
                band = fine - medium
                gate = _fade((np.abs(band) - .65) / 2.8)
                delta += recipe.texture * .012 * band * gate * protect / (1 + (band/15.)**2)
            if recipe.clarity:
                band = medium - cv2.GaussianBlur(lum, (41, 41), 7.)
                gate = _fade((np.abs(band) - 1.) / 3.)
                delta += recipe.clarity * .009 * band * gate * protect / (1 + (band/19.)**2)
        if recipe.sharpen_mask or recipe.texture or recipe.clarity:
            delta *= _fade((255.-block.max(axis=2).astype(np.float32))/20.) * _fade(lum/20.)
        change = np.rint(delta[region]).astype(np.int16)
        for channel in range(3):
            plane = out[y:end,:,channel]
            plane[:] = np.clip(plane + change, 0, 255)


def apply_color_pipeline(img_bgr: np.ndarray, recipe: Recipe) -> np.ndarray:
    """Render the current adjustments with a tiled NumPy pipeline."""
    out = img_bgr.copy()

    if recipe.denoise > 0:
        alpha = min(0.6, recipe.denoise * 0.006)
        step = max(1, 300_000 // out.shape[1])
        for y in range(0, len(out), step):
            start = max(0, y-1)
            soft = cv2.GaussianBlur(img_bgr[start:y+step+1], (3, 3), 1.0)
            dst = out[y:y+step]
            cv2.addWeighted(dst, 1-alpha, soft[y-start:y-start+len(dst)], alpha, 0., dst=dst)

    has_color = any(
        abs(v) > 1e-6
        for v in (
            recipe.midtones,
            recipe.exposure,
            recipe.contrast,
            recipe.shadows,
            recipe.highlights,
            recipe.whites,
            recipe.blacks,
            recipe.warmth,
            recipe.tint,
            recipe.saturation,
            recipe.vibrance,
            recipe.reds,
        )
    )

    if has_color:
        # Pointwise operations need no overlap. Keep denoise and sharpening outside the strips.
        table = _build_gain_table(recipe)
        rows = max(1, 300_000 // out.shape[1])
        for top in range(0, out.shape[0], rows):
            _apply_tone_strip(out[top:top + rows], recipe, table)

    if recipe.sharpness > 0 or recipe.texture or recipe.clarity:
        _detail_strips(out, recipe)
    return out


def calibrate_style_from_samples(
    name: str,
    scene: str,
    finished_imgs: Sequence[np.ndarray],
    original_imgs: Sequence[np.ndarray | None],
) -> StyleProfile:
    """Ported from Reference.cs Calibration.Learn & Compile."""
    paired = any(o is not None for o in original_imgs)
    stats_list: list[LightStats] = []
    deltas: list[dict[str, float]] = []
    improvements: list[float] = []

    for fin, orig in zip(finished_imgs, original_imgs):
        fin_s = cv2.resize(fin, (min(fin.shape[1], 800), int(round(fin.shape[0] * min(fin.shape[1], 800) / fin.shape[1])))) if max(fin.shape[:2]) > 800 else fin
        if orig is None:
            stats_list.append(measure_light(fin_s))
            continue
        ratio_diff = abs((orig.shape[1] * fin.shape[0]) / float(max(1, orig.shape[0] * fin.shape[1])) - 1.0)
        if ratio_diff > 0.015:
            continue
        orig_s = cv2.resize(orig, (fin_s.shape[1], fin_s.shape[0]), interpolation=cv2.INTER_AREA)
        a = cv2.resize(orig_s, (120, max(12, int(round(120 * orig_s.shape[0] / orig_s.shape[1])))), interpolation=cv2.INTER_AREA)
        b = cv2.resize(fin_s, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        cor = float(cv2.matchTemplate(ga, gb, cv2.TM_CCOEFF_NORMED)[0, 0])
        if min(float(ga.std()), float(gb.std())) < 10.0 or cor < 0.94:
            continue

        st = measure_light(orig_s)
        basic = suggest_recipe(st, strength=1, scene=scene, look="natural", auto_face_lift=False)
        keys = ["exposure", "contrast", "highlights", "shadows", "whites", "blacks", "warmth", "tint", "vibrance", "reds"]
        limits = [0.33, 14.0, 22.0, 22.0, 18.0, 16.0, 10.0, 9.0, 20.0, 12.0]
        v = [0.0] * len(keys)

        def make_recipe() -> Recipe:
            d = basic.model_dump()
            for k, val in zip(keys, v):
                d[k] = float(d[k]) + val if k not in ("vibrance", "reds") else val
            return Recipe.model_validate(d)

        def loss(r: Recipe) -> float:
            pred = apply_color_pipeline(a, r)
            diff = np.minimum(cv2.absdiff(pred, b), 24)
            return float(diff.mean())

        first = loss(basic)
        best_cost = first
        for step in (0.75, 0.4, 0.2, 0.1):
            for i in range(len(keys)):
                prior = v[i]
                best_v = prior
                for sign in (1.0, -1.0):
                    v[i] = _clamp(prior + limits[i] * step * sign, -limits[i], limits[i])
                    reg = 0.10 * sum(abs(v[j] / limits[j]) for j in range(len(keys)))
                    cost = loss(make_recipe()) + reg
                    if cost + 0.003 < best_cost:
                        best_cost = cost
                        best_v = v[i]
                v[i] = best_v

        final_loss = loss(make_recipe())
        stats_list.append(st)
        deltas.append(dict(zip(keys, v)))
        improvements.append(0.0 if first < 0.01 else max(0.0, 1.0 - final_loss / first))

    if not stats_list:
        raise ValueError("没有符合条件的有效样片")

    offset = {}
    if paired and deltas:
        for k in deltas[0]:
            offset[k] = float(np.median([d[k] for d in deltas]))

    return StyleProfile(
        name=name.strip(),
        scene=scene,
        paired=paired and bool(deltas),
        count=len(stats_list),
        mid=float(np.median([s.p50 for s in stats_list])),
        tone_range=float(np.median([s.p90 - s.p10 for s in stats_list])),
        color75=float(np.median([s.color75 for s in stats_list])),
        offset=offset,
        improvement=float(np.median(improvements)) if improvements else 0.0,
    )
