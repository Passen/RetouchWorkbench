import type {
  BatchInfo,
  EditorialReport,
  JobState,
  PhotoSummary,
  Recipe,
  SystemInfo,
  TasteSummary,
} from './types'

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let msg = `请求失败 (${res.status})`
    try {
      const data = await res.json()
      if (data?.detail) msg = typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail)
    } catch {
      /* ignore */
    }
    throw new Error(msg)
  }
  return res.json() as Promise<T>
}

export const api = {
  getSystemInfo: (loadEngines = false) =>
    request<SystemInfo>(loadEngines ? '/api/system/info' : '/api/system/info?load_engines=false'),
  removeBatch: (batch_name: string) =>
    request<{ removed_photos: number; batch_name: string }>('/api/photos/batches/remove', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_name }),
    }),
  updateSettings: (patch: Record<string, any>) =>
    request('/api/system/settings', {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    }),
  pickFolder: (title: string) =>
    request<{ path: string }>(`/api/system/pick-folder?${new URLSearchParams({ title })}`, { method: 'POST' }),
  openFolder: (path: string) =>
    request('/api/system/open-folder', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),
  listJobs: () => request<JobState[]>('/api/system/jobs'),
  getJob: (jobId: string) => request<JobState>(`/api/system/jobs/${jobId}`),
  cancelJob: (jobId: string) => request(`/api/system/jobs/${jobId}/cancel`, { method: 'POST' }),
  testVlm: (body: { vlm_preset: string; vlm_base_url: string; vlm_api_key: string; vlm_model: string }) =>
    request<{ ok: boolean; model: string; sample: any }>('/api/system/test-vlm', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  listBatches: () => request<BatchInfo[]>('/api/photos/batches'),
  getEditorialReport: (batch = '', signal?: AbortSignal) =>
    request<EditorialReport>(`/api/photos/report${batch ? `?batch=${encodeURIComponent(batch)}` : ''}`, { signal }),
  startVlmAnalyze: (batchName = '', onlyUnanalyzed = true) =>
    request<JobState>('/api/photos/vlm-analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ batch_name: batchName, only_unanalyzed: onlyUnanalyzed }),
    }),
  listPhotos: (
    params: {
      batch?: string
      bucket?: string
      filterCategory?: string
      includeRescued?: boolean
      q?: string
      limit?: number
      offset?: number
    },
    signal?: AbortSignal
  ) => {
    const sp = new URLSearchParams()
    if (params.batch) sp.set('batch', params.batch)
    if (params.bucket) sp.set('bucket', params.bucket)
    if (params.filterCategory) sp.set('filter_category', params.filterCategory)
    if (params.includeRescued) sp.set('include_rescued', 'true')
    if (params.q) sp.set('q', params.q)
    if (params.limit) sp.set('limit', String(params.limit))
    if (params.offset) sp.set('offset', String(params.offset))
    return request<{
      total: number
      counts: Record<string, number>
      filter_counts: Record<string, number>
      items: PhotoSummary[]
    }>(`/api/photos?${sp.toString()}`, { signal })
  },
  recullPhotos: () => request<{ updated: number; ai_filtered: number }>('/api/photos/re-cull', { method: 'POST' }),
  revealPhoto: (id: string) =>
    request<{ revealed: string; folder: string; file_name: string }>(`/api/photos/${id}/reveal`, { method: 'POST' }),
  getPhoto: (id: string, includeBg = false) =>
    request<PhotoSummary>(`/api/photos/${id}?include_bg=${includeBg ? 'true' : 'false'}`),
  patchPhoto: (id: string, body: Record<string, any>) =>
    request<PhotoSummary>(`/api/photos/${id}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  autoRetouch: (
    id: string,
    scene: string,
    look: string,
    strength: number,
    mode: 'all' | 'geometry' | 'tone' | 'crop' = 'all',
    upright_mode: 'auto' | 'level' | 'vertical' = 'auto',
    apply_crop = false
  ) =>
    request<PhotoSummary>(`/api/photos/${id}/auto-retouch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scene, look, strength, mode, upright_mode, apply_crop }),
    }),
  resetPhoto: (id: string, toNeutral = false) =>
    request<PhotoSummary>(`/api/photos/${id}/reset?to_neutral=${toNeutral ? 'true' : 'false'}`, {
      method: 'POST',
    }),
  compareLooks: (id: string, scene = 'auto', strength = 1) =>
    request<Array<{ key: string; title: string; recipe: Recipe; image: string }>>(
      `/api/photos/${id}/compare-looks?scene=${encodeURIComponent(scene)}&strength=${strength}`,
      { method: 'POST' }
    ),
  livePreviewBlob: async (
    id: string,
    recipe: Recipe,
    signal?: AbortSignal,
    maxSide = 1400,
    quality = 84
  ): Promise<string> => {
    const res = await fetch(`/api/photos/${id}/preview?max_side=${maxSide}&quality=${quality}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(recipe),
      signal,
    })
    if (!res.ok) throw new Error('预览生成失败')
    const blob = await res.blob()
    return URL.createObjectURL(blob)
  },
  startBatchSync: (body: {
    source_photo_id: string
    same_scene_auto?: boolean
    time_window_minutes?: number
    sync_geometry?: boolean
  }) =>
    request<JobState>('/api/photos/batch-sync-job', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  startImportFolder: (body: {
    folder_path: string
    batch_name?: string
    recursive?: boolean
    import_mode?: 'reference'
    scene?: string
    look?: string
    strength?: number
    run_face_scan?: boolean
  }) =>
    request<JobState>('/api/photos/import', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  startExport: (body: Record<string, any>) =>
    request<JobState>('/api/photos/export', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  learnStyle: async (formData: FormData) =>
    request('/api/photos/learn-style', { method: 'POST', body: formData }),
  finalizeLearning: (id: string) =>
    request<{ learned: boolean }>(`/api/photos/${id}/finalize-learning`, { method: 'POST' }),

  // Local self-learning taste management
  getTasteSummary: () => request<TasteSummary>('/api/taste/summary'),
  importLightroomXmp: (body: { finished_dir: string; originals_dir?: string; scene?: string; recursive?: boolean }) =>
    request<{
      imported: number
      paired: number
      skipped: number
      scenes_updated: string[]
      errors: string[]
      summary: TasteSummary
    }>('/api/taste/import-xmp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  rollbackTaste: (body: { kind: 'develop' | 'cull'; scene?: string; version?: number }) =>
    request<{ kind: string; scene: string; active_version: number; summary: TasteSummary }>('/api/taste/rollback', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  resetTaste: (body: { kind: 'develop' | 'cull' | 'all'; scene?: string }) =>
    request<{ reset: string; scene: string; summary: TasteSummary }>('/api/taste/reset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  retrainTaste: () =>
    request<{ develop_scenes: string[]; cull_active: boolean; summary: TasteSummary }>('/api/taste/retrain', {
      method: 'POST',
    }),
}
