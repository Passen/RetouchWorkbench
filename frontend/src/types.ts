export interface Recipe {
  process: number
  look: string
  diagnosis: string
  exposure: number
  contrast: number
  highlights: number
  shadows: number
  whites: number
  blacks: number
  midtones: number
  warmth: number
  tint: number
  saturation: number
  vibrance: number
  reds: number
  texture: number
  clarity: number
  sharpen_mask: number
  sharpness: number
  denoise: number
  turn: number
  straighten: number
  perspective_x: number
  perspective_y: number
  crop_x: number
  crop_y: number
  crop_w: number
  crop_h: number
  face_lift: number
  skin_smooth: number
  portrait_glow: number
  de_shine: number
  eye_bright: number
  subject_pop: number
  bg_dim: number
}

export interface CullFacts {
  rank_score?: number
  gesture_score?: number
  mouth_state?: string
  lip_gap?: number | null
  eye_openness?: number | null
  ear_reference?: number | null
  luma: number
  dark_ratio: number
  white_ratio: number
  global_sharpness: number
  face_sharpness: number | null
  min_ear: number | null
  max_mar: number | null
  max_mouth_pucker: number | null
  min_mouth_width_ratio: number | null
  max_mouth_skew: number | null
  max_yaw: number | null
  max_pitch_down: number | null
  horizon_angle: number
  score: number
  flags: string[]
  filter_categories: string[]
}

export interface FaceBox {
  id: string
  photo_id: string
  x: number
  y: number
  w: number
  h: number
  det_score: number
  sharpness: number
  salience_score: number
  ear: number | null
  mar: number | null
  mouth_pucker: number | null
  mouth_width_ratio: number | null
  mouth_skew: number | null
  yaw: number | null
  pitch: number | null
  is_background: boolean
  crop_url: string
  person_id: string | null
  person_name: string | null
  suggested_person_id: string | null
  suggested_person_name: string | null
  cluster_id: number | null
  assignment_source: 'unassigned' | 'auto' | 'suggested' | 'manual'
  confidence: number
}

export interface PhotoSummary {
  id: string
  file_name: string
  has_raw: boolean
  use_raw: boolean
  batch_name: string
  stage: string
  tags: string
  captured_at: string
  width: number
  height: number
  burst_group_id: number
  is_burst_best: boolean
  cull_score: number
  cull_flags: string[]
  ai_filtered: boolean
  filter_categories: string[]
  event_segment: string
  aesthetic_score: number
  publish_tier: 'hero' | 'pick' | 'backup' | 'filtered' | string
  ai_comment: string
  vlm_analyzed: boolean
  facts: CullFacts
  pick: '' | 'P' | 'X'
  stars: number
  reviewed: boolean
  manual: boolean
  exclude_from_learning?: boolean
  scanned: boolean
  recipe: Recipe
  thumb_url: string
  edited_thumb_url: string
  person_names: string[]
  face_count: number
  faces: FaceBox[]
}

export interface BatchInfo {
  batch_name: string
  count: number
  picked_count: number
  latest_at: string
}

export interface JobState {
  id: string
  kind: string
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: number
  current: number
  total: number
  message: string
  result: Record<string, any>
  error: string | null
}

export interface SystemInfo {
  settings: {
    library_dir: string
    models_dir: string
    import_mode: 'reference'
    default_look: string
    default_scene: string
    default_strength: number
    use_raw_when_available: boolean
    auto_straighten: boolean
    auto_smart_crop: boolean
    auto_learn_develop?: boolean
    auto_learn_cull?: boolean
    auto_face_lift: boolean
    auto_portrait_glow: number
    auto_de_shine: number
    auto_eye_bright: number
    auto_subject_pop: boolean
    passerby_min_rel_size: number
    passerby_min_sharpness: number
    passerby_max_yaw: number
    cull_max_pitch_down: number
    cull_mouth_pucker_threshold: number
    face_auto_threshold: number
    face_suggest_threshold: number
    face_cluster_eps: number
    vlm_enabled: boolean
    vlm_preset: string
    vlm_base_url: string
    vlm_api_key: string
    vlm_model: string
    custom_profiles: Array<{ name: string; scene: string; paired: boolean; count: number }>
  }
  face_engine: {
    deferred?: boolean
    ready: boolean
    backend: string
    provider: string
    embedding_dim: number
    has_landmarks_106: boolean
  }
  matte_engine?: {
    deferred?: boolean
    ready: boolean
    provider: string
  }
  library_stats: {
    library_dir: string
    photo_count: number
    person_count: number
  }
  scenes: Record<string, string>
  looks: Record<string, string>
  filter_categories: Record<string, string>
  vlm_presets?: Record<string, { label: string; base_url: string; model: string }>
}

export interface PersonPick {
  group_id: string
  label: string
  kind: 'person' | 'wide' | 'crowd' | 'group'
  batch_name: string
  total_photos: number
  cover_url: string
  primary: PhotoSummary
  alternatives: PhotoSummary[]
  reasons: string[]
}

export interface EditorialReport {
  person_picks?: PersonPick[]
  batch: string
  summary: {
    total: number
    hero_count: number
    pick_count: number
    recommended_count: number
    backup_count: number
    filtered_count: number
    vlm_analyzed_count: number
  }
  segments: Array<{
    segment: string
    total_in_segment: number
    recommended_count: number
    photos: PhotoSummary[]
  }>
  all_recommended: PhotoSummary[]
  key_people: Array<{
    id: string
    name: string
    role_tag: string
    cover_url: string
    photo_count: number
  }>
  filter_counts: Record<string, number>
}

export interface TasteSceneProfile {
  scene: string
  label: string
  sample_count: number
  xmp_seed_count: number
  version: number
  history_count: number
  can_rollback: boolean
  offsets: Record<string, number>
  highlights: string[]
  crop_rate: number | null
  fit_improvement_pct: number | null
  updated_at: string
}

export interface TasteCullModel {
  sample_count: number
  pair_count: number
  version: number
  history_count: number
  can_rollback: boolean
  weights: Record<string, number>
  highlights: string[]
  baseline_accuracy: number | null
  holdout_accuracy: number | null
  updated_at: string
}

export interface TasteSummary {
  auto_learn_develop: boolean
  auto_learn_cull: boolean
  develop_scenes: TasteSceneProfile[]
  cull_model: TasteCullModel
}
