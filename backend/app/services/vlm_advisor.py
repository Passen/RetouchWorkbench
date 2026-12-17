from __future__ import annotations

import base64
import json
import re
from typing import Any, Sequence

import cv2
import httpx
import numpy as np

from ..config import AppSettings
from ..models import CullFacts, LightStats
from .selection import classify_photo

VLM_PRESETS: dict[str, dict[str, str]] = {
    "gemini": {
        "label": "Google Gemini (OpenAI 兼容)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
    },
    "qwen": {
        "label": "阿里百炼 · 通义千问 Qwen-VL",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-vl-plus",
    },
    "doubao": {
        "label": "字节火山方舟 · 豆包 Vision",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "model": "doubao-1-5-vision-pro-32k-250115",
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow (Qwen2.5-VL)",
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-VL-72B-Instruct",
    },
    "ollama": {
        "label": "本机 Ollama (纯本地免费视觉模型)",
        "base_url": "http://127.0.0.1:11434/v1",
        "model": "qwen2.5vl:7b",
    },
    "custom": {
        "label": "自定义 OpenAI 兼容接口 / 中转站",
        "base_url": "",
        "model": "",
    },
}

EVENT_SEGMENTS: list[str] = [
    "领导致辞",
    "颁奖授牌",
    "合影留念",
    "签约仪式",
    "舞台演出",
    "观众互动",
    "校园环境",
    "活动现场",
]

VLM_SYSTEM_PROMPT = """你是一位资深的高校新闻中心首席摄影总监，负责为学校官网、公众号和宣传稿筛选与点评校园活动和领导讲话照片。
请严格从“能否直接发新闻稿”的专业审美角度审视照片，并只输出一个合法 JSON 对象（不要输出任何 Markdown 代码块或多余说明文字）。

评判核心原则：
1. 优先抬头、眼睛睁开、自然微张嘴讲话的瞬间。抿嘴或紧闭嘴唇轻扣，撅嘴、歪嘴明显扣分。合影微笑不扣分。全景按整体曝光、清晰度和构图评价，不要以观众个别低头、闭眼或侧脸判断整张照片。特写只评价清晰主体，忽略虚化背景与边缘残脸的表情。
   mouth_natural 指讲话者口型自然微张。has_gesture 指清楚可见且不遮脸的演讲手势，有则加分，未抬手不扣分。
   ppt_clean 指大屏封面或大标题完整清晰，优于切字或密集正文。白色大屏不能作为主体过曝依据。无关或看不清的字段用 null。
2. 讲话或合影时【明显低头看稿】不行。
3. 【话筒/手势/前排人头遮挡主角面部】不行。
4. 【构图残缺】（切到领导头顶、横幅文字被截断、边缘闯入多余半个路人）需要指出。
5. 结合内容归入最贴切的活动环节（只能从以下 8 个中选 1 个）：
   "领导致辞" | "颁奖授牌" | "合影留念" | "签约仪式" | "舞台演出" | "观众互动" | "校园环境" | "活动现场"

严格 JSON 输出格式：
{
  "event_segment": "领导致辞",
  "aesthetic_score": 86,
  "publish_tier": "hero" | "pick" | "backup" | "filtered",
  "issues": [],
  "has_gesture": true,
  "mouth_natural": true,
  "ppt_clean": true,
  "ai_comment": "25字以内简明专业摄影点评",
  "retouch_hint": {
    "backlit_face": false,
    "need_de_shine": false,
    "bg_distracting": false
  }
}

其中 issues 数组只能包含以下枚举值（无问题则为空数组 []）：
- "mic_block" (话筒/手势/杂物挡脸)
- "mouth_bad" (撅嘴/口型尴尬/表情崩坏)
- "head_down" (明确低头看稿)
- "eyes_closed" (闭眼/明显眯眼)
- "bad_crop" (构图切头/切横幅/边缘穿帮)
- "blurry" (主体糊片/脱焦)
- "exposure_bad" (主体严重过曝/死黑)

publish_tier 判定标准：
- "hero": 90分以上，神态端庄大气、构图完整，适合做新闻稿封面/头条首图
- "pick": 78-89分，清晰自然无硬伤，可直接用于发稿
- "backup": 65-77分，无严重硬伤但构图/瞬态一般，作为备选
- "filtered": 有明显硬伤（issues 非空且影响发稿，或低于65分），归入分类废片池"""


def _extract_json_obj(text: str) -> dict[str, Any]:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        raw = raw[start : end + 1]
    return json.loads(raw)


def _encode_thumb_b64(img_bgr: np.ndarray, max_side: int = 512, quality: int = 78) -> str:
    h, w = img_bgr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        img_bgr = cv2.resize(img_bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("缩略图编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def analyze_photo_with_vlm(
    img_bgr: np.ndarray,
    settings: AppSettings,
    local_context: str = "",
) -> dict[str, Any]:
    """Call any OpenAI-compatible Vision LLM (Gemini / Qwen-VL / Doubao / Ollama / Custom)."""
    base_url = settings.vlm_base_url.rstrip("/")
    if not base_url or not settings.vlm_model:
        raise ValueError("请先填写视觉大模型的接口地址 (Base URL) 与模型名")
    if settings.vlm_preset != "ollama" and not settings.vlm_api_key.strip():
        raise ValueError("请先填写视觉大模型的 API Key")

    b64 = _encode_thumb_b64(img_bgr, max_side=512, quality=78)
    url = f"{base_url}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.vlm_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.vlm_api_key.strip()}"

    user_text = "请审阅这张校园活动照片并按 JSON 格式输出发稿审美评价。"
    if local_context:
        user_text += f"\n本地传感器参考：{local_context}"

    payload: dict[str, Any] = {
        "model": settings.vlm_model.strip(),
        "temperature": 0.2,
        "max_tokens": 350,
        "messages": [
            {"role": "system", "content": VLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}},
                ],
            },
        ],
    }

    with httpx.Client(timeout=45.0) as client:
        resp = client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            raise RuntimeError(f"VLM API 错误 ({resp.status_code}): {resp.text[:240]}")
        data = resp.json()

    content = data["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return _normalize_review(_extract_json_obj(str(content)))


def _normalize_review(parsed: dict[str, Any]) -> dict[str, Any]:
    seg = str(parsed.get("event_segment", "活动现场")).strip()
    if seg not in EVENT_SEGMENTS:
        seg = "活动现场"
    score = int(max(0, min(100, round(float(parsed.get("aesthetic_score", 75))))))
    tier = str(parsed.get("publish_tier", "backup")).strip().lower()
    if tier not in ("hero", "pick", "backup", "filtered"):
        tier = "hero" if score >= 90 else ("pick" if score >= 78 else ("backup" if score >= 65 else "filtered"))
    valid_issues = {"mic_block", "mouth_bad", "head_down", "eyes_closed", "bad_crop", "blurry", "exposure_bad"}
    issues = [str(i) for i in (parsed.get("issues") or []) if str(i) in valid_issues]
    comment = str(parsed.get("ai_comment", "")).strip()[:80]
    hint = parsed.get("retouch_hint") if isinstance(parsed.get("retouch_hint"), dict) else {}

    signals = {k: parsed[k] for k in ("has_gesture", "mouth_natural", "ppt_clean")
               if isinstance(parsed.get(k), bool)}
    if signals:
        delta = 3 * signals.get("has_gesture", False) + 2 * signals.get("ppt_clean", False)
        if "mouth_natural" in signals:
            delta += 2 if signals["mouth_natural"] else -4
        score = max(0, min(100, score + delta))
        if not issues and tier != "filtered" and delta:
            tier = "hero" if score >= 90 else "pick" if score >= 78 else "backup"

    return {
        **signals,
        "event_segment": seg,
        "aesthetic_score": score,
        "publish_tier": tier,
        "issues": issues,
        "ai_comment": comment,
        "retouch_hint": hint,
    }


def test_vlm_connection(settings: AppSettings) -> dict[str, Any]:
    """Quick 1-image ping to verify user's VLM API key and endpoint."""
    test_img = np.full((128, 192, 3), (60, 75, 95), dtype=np.uint8)
    cv2.putText(test_img, "CAMPUS", (28, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 240, 245), 2)
    res = analyze_photo_with_vlm(test_img, settings, local_context="连通性测试图")
    return {"ok": True, "model": settings.vlm_model, "sample": res}


def offline_tier(score: int, filtered: bool) -> str:
    if filtered:
        return "filtered"
    return "hero" if score >= 91 else "pick" if score >= 80 else "backup"


def infer_offline_editorial_metadata(
    facts: CullFacts,
    light: LightStats,
    faces: Sequence[dict[str, Any]],
    is_burst_best: bool = True,
    *, total_faces: int = 0,
) -> dict[str, Any]:
    """
    100% offline fallback editorial classifier so the '活动智能出片报告' works richly
    even before a VLM API key is configured!
    """
    kind, fg = classify_photo(faces, total_faces)
    n_fg = len(fg)
    max_area = max((float(f.get("w", 0)) * float(f.get("h", 0)) for f in fg), default=0.0)

    if kind == "crowd":
        segment = "观众互动"
    elif n_fg == 0:
        segment = "校园环境" if light.sky > 0.08 else "活动现场"
    elif n_fg == 1:
        segment = "领导致辞" if (max_area >= 0.012 or light.p10 < 65) else "活动现场"
    elif n_fg == 2:
        segment = "颁奖授牌" if max_area >= 0.008 else "活动现场"
    elif n_fg <= 6:
        segment = "合影留念" if light.p50 >= 90 else "舞台演出"
    else:
        segment = "合影留念" if max_area >= 0.002 else "观众互动"

    # Compute local aesthetic score from sharpness, exposure balance, expression & composition
    score = int(facts.score)
    tier = offline_tier(score, bool(facts.filter_categories) or not is_burst_best)
    if tier == "filtered":
        reason_str = "、".join(facts.flags[:2]) if facts.flags else "连拍非最佳帧"
        comment = f"建议筛除：{reason_str}"
    elif tier == "hero":
        comment = "本地初评优秀：主体清晰、神态自然、曝光均衡，适合作为核心发稿图"
    elif tier == "pick":
        comment = "本地初评良好，画面清晰，可供选用"
    else:
        comment = "本地初评一般：可作为备选画面"

    return {
        "event_segment": segment,
        "aesthetic_score": score,
        "publish_tier": tier,
        "ai_comment": comment,
    }
