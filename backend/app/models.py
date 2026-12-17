from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class Recipe(BaseModel):
    model_config = {"allow_inf_nan": False}
    process: int = 2
    look: str = "真实纪实"
    diagnosis: str = ""
    exposure: float = 0.0
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    midtones: float = 0.0
    warmth: float = 0.0
    tint: float = 0.0
    saturation: float = 0.0
    vibrance: float = 0.0
    reds: float = 0.0
    texture: float = Field(0., ge=-100, le=100)
    clarity: float = Field(0., ge=-100, le=100)
    sharpen_mask: float = Field(0., ge=0, le=100)
    sharpness: float = 0.0
    denoise: float = 0.0
    turn: int = 0
    straighten: float = 0.0
    perspective_x: float = Field(0.0, ge=-35, le=35)
    perspective_y: float = Field(0.0, ge=-35, le=35)
    crop_x: float = 0.0
    crop_y: float = 0.0
    crop_w: float = 1.0
    crop_h: float = 1.0
    face_lift: float = 0.0
    skin_smooth: float = 0.0
    portrait_glow: float = 0.0
    de_shine: float = 0.0
    eye_bright: float = 0.0
    subject_pop: float = 0.0
    bg_dim: float = 0.0


class LightStats(BaseModel):
    p005: int = -1
    p995: int = -1
    body_median: int = -1
    channel_clip: float = 0.0
    p02: int = 0
    p10: int = 0
    p50: int = 128
    p90: int = 220
    p98: int = 240
    face_median: int = -1
    face_low: int = -1
    face_peak: int = -1
    face_warm: float = 0.
    near_white: float = 0.0
    red_area: float = 0.0
    color75: int = 50
    neutral_zones: int = 0
    warm: float = 0.0
    magenta: float = 0.0
    sky: float = 0.0


class CullFacts(BaseModel):
    rank_score: float = 0.
    gesture_score: float = 0.
    mouth_state: str = ""
    lip_gap: float | None = None
    ear_reference: float | None = None
    eye_openness: float | None = None
    face_median: int = -1
    luma: float = 128.0
    dark_ratio: float = 0.0
    white_ratio: float = 0.0
    global_sharpness: float = 100.0
    face_sharpness: float | None = None
    min_ear: float | None = None
    max_mar: float | None = None
    max_mouth_pucker: float | None = None
    min_mouth_width_ratio: float | None = None
    max_mouth_skew: float | None = None
    max_yaw: float | None = None
    max_pitch_down: float | None = None
    horizon_angle: float = 0.0
    score: int = 80
    flags: list[str] = Field(default_factory=list)
    filter_categories: list[str] = Field(default_factory=list)


class FaceBox(BaseModel):
    id: str
    photo_id: str
    x: float
    y: float
    w: float
    h: float
    det_score: float = 0.0
    sharpness: float = 0.0
    salience_score: float = 0.0
    ear: float | None = None
    mar: float | None = None
    mouth_pucker: float | None = None
    mouth_width_ratio: float | None = None
    mouth_skew: float | None = None
    yaw: float | None = None
    pitch: float | None = None
    is_background: bool = False
    crop_url: str = ""
    person_id: str | None = None
    person_name: str | None = None
    suggested_person_id: str | None = None
    suggested_person_name: str | None = None
    cluster_id: int | None = None
    assignment_source: str = "unassigned"
    confidence: float = 0.0


class PhotoSummary(BaseModel):
    id: str
    file_name: str
    has_raw: bool = False
    use_raw: bool = False
    batch_name: str = ""
    stage: str = ""
    tags: str = ""
    captured_at: str = ""
    width: int = 0
    height: int = 0
    burst_group_id: int = 0
    is_burst_best: bool = True
    cull_score: int = 80
    cull_flags: list[str] = Field(default_factory=list)
    ai_filtered: bool = False
    filter_categories: list[str] = Field(default_factory=list)
    event_segment: str = "活动现场"
    aesthetic_score: int = 75
    publish_tier: str = "backup"
    ai_comment: str = ""
    vlm_analyzed: bool = False
    facts: CullFacts = Field(default_factory=CullFacts)
    light: LightStats | None = None
    pick: str = ""
    stars: int = 0
    reviewed: bool = False
    manual: bool = False
    exclude_from_learning: bool = False
    scanned: bool = False
    recipe: Recipe = Field(default_factory=Recipe)
    thumb_url: str = ""
    edited_thumb_url: str = ""
    person_names: list[str] = Field(default_factory=list)
    face_count: int = 0
    faces: list[FaceBox] = Field(default_factory=list)


class ImportRequest(BaseModel):
    folder_path: str
    batch_name: str = ""
    recursive: bool = True
    import_mode: Literal["reference", "copy", "move"] | None = None
    scene: str = "auto"
    look: str = "natural"
    strength: int = 1
    run_face_scan: bool = True


class BatchSyncRequest(BaseModel):
    source_photo_id: str
    target_photo_ids: list[str] = Field(default_factory=list)
    same_scene_auto: bool = False
    time_window_minutes: int = Field(15, ge=0)
    sync_geometry: bool = False


class ExportRequest(BaseModel):
    q: str = ""
    photo_ids: list[str] = Field(default_factory=list)
    only_picked: bool = True
    only_reviewed: bool = False
    batch_name: str = ""
    person_ids: list[str] = Field(default_factory=list)
    output_dir: str
    specs: list[dict[str, Any]] = Field(
        default_factory=lambda: [{"name": "高清原寸", "max_side": 0, "quality": 100}]
    )
    write_keywords: bool = True
    group_by_person: bool = False


class JobState(BaseModel):
    id: str
    kind: str
    status: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    progress: float = 0.0
    current: int = 0
    total: int = 0
    message: str = ""
    result: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
