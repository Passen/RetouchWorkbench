import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowLeft, Crop, Undo2, Redo2, History, ClipboardPaste,
  Check,
  ChevronLeft,
  ChevronRight,
  Columns,
  Copy,
  RotateCw,
  RotateCcw,
  Star,
  X,
  SlidersHorizontal,
  ChevronDown,
  ChevronUp,
} from 'lucide-react'
import { CropOverlay, Histogram, fitRatio, frameOf, fullFrame, modules, type Frame } from './DevelopTools'
import { api } from '../api'
import type { PhotoSummary, Recipe, SystemInfo, JobState } from '../types'

interface ReviewStudioProps {
  photos: PhotoSummary[]
  idx: number
  setIdx: React.Dispatch<React.SetStateAction<number>>
  saveQueue: React.MutableRefObject<Promise<void>>
  saveReview: React.RefObject<(() => Promise<void>) | null>
  suspended: boolean
  sysInfo: SystemInfo
  activeJob: JobState | null
  onJobStarted: (job: JobState) => void
  onBack: () => void
  onPhotoUpdated: (updated: PhotoSummary) => void
  onToast: (msg: string) => void
}

const SMART_SLIDERS: Array<{ key: keyof Recipe; label: string; min: number; max: number; step: number; fmt?: (v: number) => string }> = [
  { key: 'portrait_glow', label: '肤色通透', min: 0, max: 100, step: 1 },
  { key: 'de_shine', label: '减少油光', min: 0, max: 100, step: 1 },
  { key: 'eye_bright', label: '眼神提亮', min: 0, max: 100, step: 1 },
  { key: 'subject_pop', label: '主体提亮', min: 0, max: 100, step: 1 },
  { key: 'bg_dim', label: '背景压暗', min: 0, max: 100, step: 1 },
  { key: 'exposure', label: '曝光 (EV)', min: -2, max: 2, step: 0.05, fmt: (v) => `${v > 0 ? '+' : ''}${v.toFixed(2)}` },
]

const PRO_SLIDER_GROUPS: Array<{
  title: string
  items: Array<{ key: keyof Recipe; label: string; min: number; max: number; step: number; fmt?: (v: number) => string }>
}> = [
  {
    title: '构图与局部光效',
    items: [
      { key: 'straighten', label: '水平矫正', min: -12, max: 12, step: 0.1, fmt: (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)}°` },
      { key: 'perspective_y', label: '垂直透视', min: -35, max: 35, step: .1, fmt: v => v.toFixed(1) },
      { key: 'perspective_x', label: '水平透视', min: -35, max: 35, step: .1, fmt: v => v.toFixed(1) },
      { key: 'face_lift', label: '面部补光', min: 0, max: 100, step: 1 },
      { key: 'skin_smooth', label: '柔化皮肤', min: 0, max: 100, step: 1 },
    ],
  },
  {
    title: '光影',
    items: [
      { key: 'highlights', label: '高光压制', min: -100, max: 100, step: 1 },
      { key: 'shadows', label: '阴影拉回', min: -100, max: 100, step: 1 },
      { key: 'whites', label: '白色色阶', min: -100, max: 100, step: 1 },
      { key: 'blacks', label: '黑色色阶', min: -100, max: 100, step: 1 },
      { key: 'midtones', label: '中间调', min: -100, max: 100, step: 1 },
      { key: 'contrast', label: '对比度', min: -100, max: 100, step: 1 },
    ],
  },
  {
    title: '颜色与细节',
    items: [
      { key: 'warmth', label: '色温偏移', min: -100, max: 100, step: 1 },
      { key: 'tint', label: '色调', min: -100, max: 100, step: 1 },
      { key: 'vibrance', label: '自然饱和度', min: -100, max: 100, step: 1 },
      { key: 'reds', label: '红色浓度', min: -100, max: 100, step: 1 },
      { key: 'saturation', label: '全局饱和度', min: -100, max: 100, step: 1 },
      { key: 'texture', label: '质感', min: -100, max: 100, step: 1 },
      { key: 'clarity', label: '清晰度', min: -100, max: 100, step: 1 },
      { key: 'sharpen_mask', label: '锐化蒙版', min: 0, max: 100, step: 1 },
      { key: 'sharpness', label: '亮度锐化', min: 0, max: 100, step: 1 },
      { key: 'denoise', label: '轻度降噪', min: 0, max: 100, step: 1 },
    ],
  },
]

type RenderTask = { photoId: string; recipe: Recipe; seq: number; fast: boolean }

function AdjustmentNumber({ item, value, apply }: {
  item: typeof SMART_SLIDERS[number]; value: number; apply: (next: number) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const cancel = useRef(false)
  const origin = useRef(value)
  const { min, max, step } = item
  const normalize = (v: number) => {
    const ticks = Math.round((Math.max(min, Math.min(max, v)) - min) / step)
    return Number((min + ticks * step).toFixed(4))
  }
  const parse = (s: string) => /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$/.test(s.trim()) && Number.isFinite(Number(s))
    ? normalize(Number(s)) : value
  return <input className="adjustment-number" inputMode="decimal" role="spinbutton" aria-label={item.label + '数值'}
    aria-valuemin={min} aria-valuemax={max} aria-valuenow={value}
    value={draft ?? (item.fmt ? item.fmt(value) : Math.round(value))}
    onFocus={e => {
      cancel.current = false
      origin.current = value
      e.currentTarget.select()
    }}
    onChange={e => setDraft(e.target.value)}
    onBlur={e => {
      const next = cancel.current ? origin.current : draft === null ? value : parse(e.currentTarget.value)
      setDraft(null)
      if (next !== value) apply(next)
    }}
    onKeyUp={e => e.stopPropagation()}
    onKeyDown={e => {
      e.stopPropagation()
      if (e.nativeEvent.isComposing) return
      if (e.key === 'Escape' || e.key === 'Enter') {
        e.preventDefault()
        cancel.current = e.key === 'Escape'
        e.currentTarget.blur()
      } else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
        e.preventDefault()
        const next = normalize((draft === null ? value : parse(e.currentTarget.value)) + (e.key === 'ArrowUp' ? step : -step))
        setDraft(String(next))
        if (next !== value) apply(next)
      }
    }} />
}

function frameKey(r: Recipe) {
  return [r.turn, r.straighten, r.perspective_x, r.perspective_y, r.crop_x, r.crop_y, r.crop_w, r.crop_h].join('/')
}

export const ReviewStudio: React.FC<ReviewStudioProps> = ({
  photos,
  idx, setIdx, saveReview, saveQueue, suspended,
  sysInfo,
  onBack, activeJob, onJobStarted,
  onPhotoUpdated,
  onToast,
}) => {
  const [photo, setPhoto] = useState<PhotoSummary>(photos[idx])
  const [recipe, setRecipe] = useState<Recipe>(photos[idx].recipe)
  const [rightTab, setRightTab] = useState<'edit' | 'meta'>('edit')
  const [compareMode, setCompareMode] = useState<'single' | 'split' | 'side'>('single')
  const [splitPos, setSplitPos] = useState(50)
  const [peekOriginal, setPeekOriginal] = useState(false)
  const filmstrip = useRef<HTMLDivElement>(null)
  useEffect(() => {
    filmstrip.current?.children[idx]?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [idx])
  const [showProSliders, setShowProSliders] = useState(false)

  const [previewUrl, setPreviewUrl] = useState<string>('')
  const [origUrl, setOrigUrl] = useState<string>('')
  const [alignedOrigUrl, setAlignedOrigUrl] = useState<string>('')
  const [previewFrame, setPreviewFrame] = useState('')
  const [rendering, setRendering] = useState(false)
  const [developing, setDeveloping] = useState<'all' | 'geometry' | 'tone' | 'crop' | 'reset' | null>(null)
  const transformed = !!(recipe.turn || recipe.perspective_x || recipe.perspective_y ||
    Math.abs(recipe.straighten) >= .05 || recipe.crop_x || recipe.crop_y || recipe.crop_w < .999 || recipe.crop_h < .999)
  const splitUrl = previewFrame === frameKey(recipe) ? (transformed ? alignedOrigUrl : origUrl) : ''
  const [scene, setScene] = useState(sysInfo.settings.default_scene)
  const [look, setLook] = useState(sysInfo.settings.default_look)
  const [strength, setStrength] = useState(sysInfo.settings.default_strength)
  const [compareModal, setCompareModal] = useState<Array<{ key: string; title: string; recipe: Recipe; image: string }> | null>(null)
  const [metaTags, setMetaTags] = useState('')
  const [metaStage, setMetaStage] = useState('')

  const [histogramFrame, setHistogramFrame] = useState<{ image: HTMLImageElement } | null>(null)
  const [crop, setCrop] = useState<Frame | null>(null)
  const [cropUrl, setCropUrl] = useState('')
  const [aspect, setAspect] = useState(1.5)
  const [ratio, setRatio] = useState(1.5)
  const [copyOpen, setCopyOpen] = useState(false)
  const [checked, setChecked] = useState(Object.keys(modules).filter(k => k !== '构图透视与裁剪'))
  const [clipboard, setClipboard] = useState<Partial<Recipe> | null>(null)
  const [historyOpen, setHistoryOpen] = useState(false)
  type Step = { name: string; recipe: Recipe; manual: boolean }
  const [history, setHistory] = useState<{ steps: Step[]; index: number }>({ steps: [], index: 0 })
  const slider = useRef({ key: '', at: 0, dragging: false })
  const startHistory = (p: PhotoSummary) => {
    slider.current.key = ''
    setHistory({ steps: [{ name: '打开时', recipe: p.recipe, manual: p.manual }], index: 0 })
  }
  function record(next: Recipe, name: string, manual = true, key = '') {
    const now = Date.now()
    const last = slider.current
    const merge = !!key && last.key === key && (last.dragging || now-last.at < 420)
    slider.current = { key, at: now, dragging: last.dragging }
    setHistory(prev => {
      const steps = prev.steps.slice(0, prev.index+1)
      if (merge && steps.length > 1) steps.pop()
      steps.push({ name, recipe: next, manual })
      if (steps.length > 41) steps.shift()
      return { steps, index: steps.length-1 }
    })
  }

  const abortRef = useRef<AbortController | null>(null)
  const latestPending = useRef<RenderTask | null>(null)
  const finalFrame = useRef<RenderTask | null>(null)
  const debounceRef = useRef<number | null>(null)
  const blobUrlRef = useRef<string>('')
  const alignedBlobRef = useRef<string>('')
  const activeId = useRef(photo.id)
  const leavingPick = useRef(photo.pick)
  const learnEnabled = useRef(false)
  learnEnabled.current = sysInfo.settings.auto_learn_develop ?? true
  const loadSeq = useRef(0)
  const decisionSeq = useRef(0)
  const pendingSave = useRef<(() => Promise<void>) | null>(null)
  const failedSave = useRef('')
  const flushSave = useCallback(() => {
    const save = pendingSave.current
    pendingSave.current = null
    if (save) {
      const id = activeId.current
      saveQueue.current = saveQueue.current.then(save).then(() => {
        if (failedSave.current === id) failedSave.current = ''
      }).catch(e => {
        failedSave.current = id
        onToast('保存失败 · ' + e.message)
      })
    }
    return saveQueue.current
  }, [onToast, saveQueue])

  React.useImperativeHandle(saveReview, () => async () => {
    await flushSave()
    if (failedSave.current === activeId.current) throw new Error('调整未保存，请检查原片后重新调整')
  }, [flushSave])

  const loadFullPhoto = useCallback(
    async (id: string) => {
      if (id !== activeId.current) return
      const seq = ++loadSeq.current
      const decision = decisionSeq.current
      await flushSave()
      const full = await api.getPhoto(id, false)
      if (seq !== loadSeq.current || id !== activeId.current) return
      if (decision === decisionSeq.current) {
        leavingPick.current = full.pick
        setPhoto(full)
      }
      setRecipe(full.recipe)
      setHistory(prev => prev.steps.length > 1 ? prev : {
        steps: [{ name: '打开时', recipe: full.recipe, manual: full.manual }], index: 0,
      })
      setMetaTags(full.tags)
      setMetaStage(full.stage)
      setOrigUrl(`/api/photos/${id}/preview?original=true&max_side=1400&t=${Date.now()}`)
      setPreviewFrame(frameKey(full.recipe))
      setPreviewUrl(`/api/photos/${id}/preview?original=false&max_side=1400&t=${Date.now()}`)
    },
    [flushSave]
  )

  React.useLayoutEffect(() => {
    const target = photos[idx]
    if (target) {
      activeId.current = target.id
      leavingPick.current = target.pick
      setPhoto(target)
      setRecipe(target.recipe)
      startHistory(target)
      setHistogramFrame(null)
      setCrop(null)
      setCopyOpen(false)
      setPreviewFrame('')
      setPreviewUrl(target.thumb_url)
      setOrigUrl('')
      setAlignedOrigUrl('')
      setRendering(false)
      loadFullPhoto(target.id).catch(e => onToast(e.message))
    }
    return () => {
      const id = activeId.current
      const flushed = flushSave()
      // The final manual/exclusion state lives on the server after *all* queued writes.
      if (id && leavingPick.current === 'P' && learnEnabled.current) {
        saveQueue.current = flushed.then(async () => {
          if (failedSave.current !== id) await api.finalizeLearning(id)
        }).catch(e => onToast('记录定稿失败 · ' + e.message))
      }
      activeId.current = ''
      decisionSeq.current++
      loadSeq.current++
      if (debounceRef.current) window.clearTimeout(debounceRef.current)
      abortRef.current?.abort()
      abortRef.current = null
      latestPending.current = finalFrame.current = null
      slider.current.dragging = false
      if (blobUrlRef.current) URL.revokeObjectURL(blobUrlRef.current)
      blobUrlRef.current = ''
      if (alignedBlobRef.current) URL.revokeObjectURL(alignedBlobRef.current)
      alignedBlobRef.current = ''
    }
  }, [idx, photos[idx]?.id, loadFullPhoto, flushSave, saveQueue, onToast])

  // Keep split-view before/after aligned when rotation, perspective, or crop is active.
  React.useLayoutEffect(() => {
    // Never compare with an uncropped original or the previous alignment while loading.
    if (alignedBlobRef.current) URL.revokeObjectURL(alignedBlobRef.current)
    alignedBlobRef.current = ''
    setAlignedOrigUrl('')
    if (compareMode !== 'split' || !transformed) return
    const photoId = photo.id
    const geomOnly: Recipe = {
      process: 3, look: '原片', diagnosis: '',
      exposure: 0, contrast: 0, highlights: 0, shadows: 0, whites: 0, blacks: 0,
      midtones: 0, warmth: 0, tint: 0, saturation: 0, vibrance: 0, reds: 0,
      texture: 0, clarity: 0, sharpen_mask: 0, sharpness: 0, denoise: 0,
      turn: recipe.turn, straighten: recipe.straighten,
      perspective_x: recipe.perspective_x, perspective_y: recipe.perspective_y,
      crop_x: recipe.crop_x, crop_y: recipe.crop_y, crop_w: recipe.crop_w, crop_h: recipe.crop_h,
      face_lift: 0, skin_smooth: 0, portrait_glow: 0, de_shine: 0, eye_bright: 0, subject_pop: 0, bg_dim: 0,
    }
    const ctrl = new AbortController()
    const timer = window.setTimeout(async () => {
      try {
        const url = await api.livePreviewBlob(photoId, geomOnly, ctrl.signal)
        if (ctrl.signal.aborted || activeId.current !== photoId) {
          URL.revokeObjectURL(url)
          return
        }
        alignedBlobRef.current = url
        setAlignedOrigUrl(url)
      } catch {
        if (!ctrl.signal.aborted && activeId.current === photoId) {
          onToast('对齐原片失败，暂时只显示修后图。请重新打开滑动对比。')
        }
      }
    }, 90)
    return () => {
      window.clearTimeout(timer)
      ctrl.abort()
    }
  }, [
    compareMode, transformed, photo.id, photo.use_raw, onToast,
    recipe.turn, recipe.straighten, recipe.perspective_x, recipe.perspective_y,
    recipe.crop_x, recipe.crop_y, recipe.crop_w, recipe.crop_h,
  ])

  // Keep one request in flight. During a drag, show the completed frame even if the thumb has advanced.
  const pump = useCallback(async function pumpFrame(): Promise<void> {
    const task = latestPending.current
    if (abortRef.current || !task) return
    latestPending.current = null
    const ctrl = new AbortController()
    abortRef.current = ctrl
    setRendering(true)
    try {
      const url = await api.livePreviewBlob(task.photoId, task.recipe, ctrl.signal, task.fast ? 768 : 1400, task.fast ? 76 : 84)
      if (ctrl.signal.aborted || activeId.current !== task.photoId ||
          (task.seq !== loadSeq.current && !(task.fast && latestPending.current))) {
        URL.revokeObjectURL(url)
        return
      }
      if (blobUrlRef.current) URL.revokeObjectURL(blobUrlRef.current)
      blobUrlRef.current = url
      setPreviewFrame(frameKey(task.recipe))
      setPreviewUrl(url)
    } catch (e: any) {
      if (!ctrl.signal.aborted && task.seq === loadSeq.current) onToast('预览失败 · ' + e.message)
    } finally {
      if (abortRef.current === ctrl) {
        abortRef.current = null
        if (latestPending.current) void pumpFrame()
        else setRendering(false)
      }
    }
  }, [onToast])

  const settle = useCallback(() => {
    if (debounceRef.current) window.clearTimeout(debounceRef.current)
    if (finalFrame.current) {
      latestPending.current = finalFrame.current
      finalFrame.current = null
      void pump()
    }
    if (!slider.current.dragging) void flushSave()
  }, [pump, flushSave])

  const finishDrag = () => {
    if (!slider.current.dragging) return
    slider.current.dragging = false
    settle()
  }

  const triggerLiveRender = useCallback((photoId: string, nextRecipe: Recipe, persist: boolean, manual = true) => {
    if (photoId !== activeId.current) return
    const seq = ++loadSeq.current
    if (debounceRef.current) window.clearTimeout(debounceRef.current)
    if (persist) {
      const decision = decisionSeq.current
      pendingSave.current = async () => {
        const updated = await api.patchPhoto(photoId, { recipe: nextRecipe, manual })
        if (activeId.current === photoId && seq === loadSeq.current && decision === decisionSeq.current) setPhoto(updated)
        onPhotoUpdated(updated)
      }
    }
    const task = { photoId, recipe: nextRecipe, seq, fast: false }
    finalFrame.current = task
    latestPending.current = slider.current.dragging ? { ...task, fast: true } : null
    if (slider.current.dragging) void pump()
    debounceRef.current = window.setTimeout(settle, 140)
  }, [onPhotoUpdated, pump, settle])

  const jump = (index: number) => {
    const target = history.steps[index]
    if (crop || developing || !target || index === history.index) return
    slider.current.key = ''
    setHistory({ ...history, index })
    setRecipe(target.recipe)
    triggerLiveRender(photo.id, target.recipe, true, target.manual)
  }

  const applyEdit = (next: Recipe, name: string) => {
    record(next, name)
    setRecipe(next)
    triggerLiveRender(photo.id, next, true)
  }

  const inspector = useRef<HTMLDivElement>(null)
  const startCrop = () => {
    if (developing || crop) return
    setCompareMode('single')
    setPeekOriginal(false)
    setRightTab('edit')
    inspector.current?.scrollTo(0, 0)
    setCrop(frameOf(recipe))
    setRatio(1.5)
    setCropUrl('')
  }
  const cropping = !!crop
  useEffect(() => {
    if (!cropping) return
    const ctrl = new AbortController()
    let url = ''
    api.livePreviewBlob(photo.id, { ...recipe, ...fullFrame }, ctrl.signal).then(next => {
      if (ctrl.signal.aborted) { URL.revokeObjectURL(next); return }
      url = next
      setCropUrl(next)
    }).catch(e => {
      if (!ctrl.signal.aborted) { setCrop(null); onToast(e.message) }
    })
    return () => { ctrl.abort(); if (url) URL.revokeObjectURL(url) }
  }, [cropping, photo.id, recipe, onToast])

  const finishCrop = () => {
    if (!crop || !cropUrl || developing) return
    const next = { ...recipe, ...crop }
    setCrop(null)
    if (frameKey(recipe) !== frameKey(next)) applyEdit(next, '裁剪')
  }
  const suggestCrop = async () => {
    if (developing) return
    setDeveloping('crop')
    try {
      await flushSave()
      if (failedSave.current === photo.id) throw new Error('请先保存调整')
      const result = await api.autoRetouch(photo.id, scene, look, strength, 'crop')
      if (activeId.current !== result.id) return
      if (result.recipe.crop_w >= .999 && result.recipe.crop_h >= .999) {
        onToast('当前构图建议保留全幅，可手动调整')
      }
      setCrop(prev => prev && frameOf(result.recipe))
      setRatio(result.recipe.crop_w === 1 && Math.abs(aspect-1.5) > .01 ? 0 : 1.5)
    } catch (e: any) { onToast(e.message) }
    finally { setDeveloping(null) }
  }

  const copySettings = () => {
    const selected: Partial<Recipe> = {}
    for (const [name, keys] of Object.entries(modules)) {
      if (checked.includes(name)) for (const key of keys) selected[key] = recipe[key]
    }
    setClipboard(selected)
    setCopyOpen(false)
    onToast('已复制 ' + checked.length + ' 组参数')
  }

  const updateSlider = (key: keyof Recipe, val: number) => {
    const next = { ...recipe, [key]: val }
    const name = SMART_SLIDERS.find(i => i.key === key)?.label ||
      PRO_SLIDER_GROUPS.flatMap(g => g.items).find(i => i.key === key)?.label || '调整'
    record(next, name, true, key)
    setRecipe(next)
    triggerLiveRender(photo.id, next, true)
  }

  // Queue metadata behind the last slider save synchronously, before navigation can run cleanup.
  function writeDecision(fields: Partial<PhotoSummary>, autoNext = false) {
    const id = photo.id
    const seq = ++decisionSeq.current
    if (fields.pick !== undefined) leavingPick.current = fields.pick
    const pending = flushSave()
    saveQueue.current = pending.then(async () => {
      if (failedSave.current === id && (fields.reviewed || fields.pick === 'P')) {
        throw new Error('调整尚未保存，请检查原片')
      }
      const updated = await api.patchPhoto(id, fields)
      onPhotoUpdated(updated)
      if (activeId.current !== id) return
      setPhoto(prev => prev.id !== id ? prev : {
        ...prev, pick: updated.pick, stars: updated.stars, reviewed: updated.reviewed,
        exclude_from_learning: seq === decisionSeq.current ? updated.exclude_from_learning : prev.exclude_from_learning,
      })
      if (autoNext && seq === decisionSeq.current && idx < photos.length - 1) setIdx(idx + 1)
    }).catch(e => {
      if (activeId.current === id && seq === decisionSeq.current) {
        if (fields.exclude_from_learning !== undefined) setPhoto(prev => ({ ...prev, exclude_from_learning: !fields.exclude_from_learning }))
        if (fields.pick !== undefined) leavingPick.current = photo.pick
      }
      onToast(e.message)
    })
    return saveQueue.current
  }
  const doPick = (pick: '' | 'P' | 'X', autoNext = true) => writeDecision({ pick }, autoNext && pick !== '')
  const doStars = (stars: number) => writeDecision({ stars })
  const toggleReviewed = () => writeDecision({ reviewed: !photo.reviewed })

  const back = async () => {
    if (developing) return
    if (crop) { setCrop(null); return }
    await flushSave()
    if (failedSave.current === photo.id) { onToast('调整尚未保存，请检查原片'); return }
    onBack()
  }

  // Keyboard shortcuts
  useEffect(() => {
    if (suspended) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (crop) {
        if (e.key === 'Escape' || e.key === 'Enter') {
          e.preventDefault()
          if (e.key === 'Escape') setCrop(null)
          else finishCrop()
        }
        return
      }
      if (developing || (compareModal && e.key !== 'Escape')) return
      const tag = (e.target as HTMLElement)?.tagName
      if ((e.ctrlKey || e.metaKey) && ['z','y'].includes(e.key.toLowerCase()) &&
          (tag !== 'INPUT' || (e.target as HTMLInputElement).type === 'range') && tag !== 'TEXTAREA') {
        e.preventDefault()
        jump(history.index + (e.shiftKey || e.key.toLowerCase() === 'y' ? 1 : -1))
        return
      }
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.ctrlKey || e.metaKey) return
      if (e.key === 'Escape') {
        if (compareModal) setCompareModal(null)
        else if (copyOpen) setCopyOpen(false)
        else void back()
      } else if (e.key === 'ArrowRight') setIdx((i) => Math.min(photos.length - 1, i + 1))
      else if (e.key === 'ArrowLeft') setIdx((i) => Math.max(0, i - 1))
      else if (e.key.toLowerCase() === 'p') doPick('P')
      else if (e.key.toLowerCase() === 'x') doPick('X')
      else if (e.key.toLowerCase() === 'u') doPick('', false)
      else if (e.key.toLowerCase() === 'r') toggleReviewed()
      else if (e.key === '\\') setPeekOriginal(true)
      else if (['1', '2', '3', '4', '5'].includes(e.key)) doStars(Number(e.key))
    }
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.key === '\\') setPeekOriginal(false)
    }
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
    }
  })

  const handleAutoRetouch = async (mode: 'all' | 'geometry' | 'tone', upright: 'auto' | 'level' | 'vertical' = 'auto') => {
    if (developing) return
    setDeveloping(mode)
    try {
      await flushSave()
      if (activeId.current !== photo.id) return
      if (failedSave.current === photo.id) throw new Error('上次调整未保存，请检查原片路径')
      const updated = await api.autoRetouch(photo.id, scene, look, strength, mode, upright)
      if (activeId.current !== updated.id) return
      record(updated.recipe, mode === 'all' ? '一键初修' : mode === 'tone' ? '自动调色' :
        ({ auto: '双轴矫正', level: '水平矫正', vertical: '垂直矫正' })[upright], updated.manual)
      setPhoto(updated)
      setRecipe(updated.recipe)
      onPhotoUpdated(updated)
      triggerLiveRender(updated.id, updated.recipe, false)
      const r = updated.recipe
      if (mode === 'geometry') {
        onToast(r.straighten || r.perspective_x || r.perspective_y
          ? '已矫正构图，保留当前调色' : '未检测到需要矫正的可靠线条，使用原始透视')
      } else {
        onToast(mode === 'tone' ? '已自动调色，保留当前构图和人像调整' : '已按原片重新初修')
      }
    } catch (e: any) {
      onToast(e.message)
    } finally {
      setDeveloping(null)
    }
  }

  const handleReset = async (neutral: boolean) => {
    setDeveloping('reset')
    try {
      await flushSave()
      const updated = await api.resetPhoto(photo.id, neutral)
      if (activeId.current !== updated.id) return
      record(updated.recipe, neutral ? '恢复原片' : '重置初修', updated.manual)
      setPhoto(updated)
      setRecipe(updated.recipe)
      onPhotoUpdated(updated)
      triggerLiveRender(updated.id, updated.recipe, false)
    } catch (e: any) { onToast(e.message) }
    finally { setDeveloping(null) }
  }

  const [startingSync, setStartingSync] = useState(false)
  const jobBusy = activeJob?.status === 'queued' || activeJob?.status === 'running'
  const handleBatchSync = async () => {
    if (jobBusy || startingSync) return
    setStartingSync(true)
    try {
      await flushSave()
      if (failedSave.current === photo.id) throw new Error('调整未保存，无法同步')
      onJobStarted(await api.startBatchSync({ source_photo_id: photo.id, same_scene_auto: true, time_window_minutes: 20 }))
    } catch (e: any) { onToast(e.message) }
    finally { setStartingSync(false) }
  }

  useEffect(() => {
    if (activeJob?.kind !== 'batch-sync' || !['done', 'cancelled'].includes(activeJob.status)) return
    // A user may have navigated onto an updated frame while the worker was running.
    const id = activeId.current
    if (activeJob.result.updated_ids?.includes(id) && !pendingSave.current && !crop && !developing) {
      void loadFullPhoto(id).catch(e => onToast(e.message))
    }
  }, [activeJob?.id, activeJob?.status])

  const handleCompareLooks = async () => {
    await flushSave()
    const items = await api.compareLooks(photo.id, scene, strength)
    if (activeId.current === photo.id) setCompareModal(items)
  }

  const adjustment = (item: typeof SMART_SLIDERS[number]) => {
    const value = Number(recipe[item.key] ?? 0)
    const pos = (n: number) => Math.max(0, Math.min(100, (n - item.min) * 100 / (item.max - item.min))) + '%'
    return (
      <div className="adjustment" key={item.key}>
        <span title="双击归零" onDoubleClick={() => { if (value !== 0) updateSlider(item.key, 0) }}>{item.label}</span>
        <input type="range" aria-label={item.label} min={item.min} max={item.max} step={item.step} value={value}
          style={{ '--start': pos(Math.min(0, value)), '--end': pos(Math.max(0, value)) } as React.CSSProperties}
          onPointerDown={() => { slider.current = { key: '', at: 0, dragging: true } }}
          onLostPointerCapture={finishDrag} onPointerUp={finishDrag} onPointerCancel={finishDrag}
          onChange={e => updateSlider(item.key, Number(e.target.value))} />
        <AdjustmentNumber key={photo.id} item={item} value={value} apply={next => updateSlider(item.key, next)}/>
      </div>
    )
  }

  return (
    <div className="review">
      <div className="review-tools">
        <div>
          <button onClick={back} title="返回 (Esc)"><ArrowLeft size={16}/> 返回</button>
          <span className="quiet">{idx + 1} / {photos.length}</span>
          <span className="truncate file-name" title={photo.file_name}>{photo.file_name}</span>
          {!crop && photo.has_raw && (
            <button
              onClick={async () => {
                try {
                  await flushSave()
                  const updated = await api.patchPhoto(photo.id, { use_raw: !photo.use_raw })
                  if (activeId.current !== updated.id) return
                  setPhoto(updated)
                  onPhotoUpdated(updated)
                  await loadFullPhoto(photo.id)
                  onToast(updated.use_raw ? '已切换为 RAW 源文件解码' : '已切换为 JPG 极速模式')
                } catch (e: any) {
                  onToast(e.message)
                }
              }}
              aria-pressed={photo.use_raw}
            >{photo.use_raw ? '切换 JPG' : '切换 RAW'}</button>
          )}
        </div>
        <div>
          <button disabled={!!developing} aria-pressed={cropping} onClick={crop ? finishCrop : startCrop}><Crop size={15}/>{crop ? '完成' : '裁剪'}</button>
          <button disabled={cropping} aria-pressed={compareMode !== 'single'}
            onClick={() => setCompareMode(compareMode === 'single' ? 'split' : compareMode === 'split' ? 'side' : 'single')}>
            <Columns size={15} />{compareMode === 'single' ? '对比原图' : compareMode === 'split' ? '滑动对比' : '并排对比'}
          </button>
          <button disabled={cropping} onPointerDown={() => setPeekOriginal(true)} onPointerUp={() => setPeekOriginal(false)}
            onPointerLeave={() => setPeekOriginal(false)} onPointerCancel={() => setPeekOriginal(false)}
            onKeyDown={e => { if (e.key === ' ') setPeekOriginal(true) }}
            onKeyUp={() => setPeekOriginal(false)} onBlur={() => setPeekOriginal(false)}
            aria-pressed={peekOriginal}>按住看原片</button>
        </div>
        <div>
          <button disabled={cropping} onClick={() => doPick('P')} aria-pressed={photo.pick === 'P'} title="入选 (P)"><Check size={16}/>入选</button>
          <button disabled={cropping} onClick={() => doPick('X')} className="reject" aria-pressed={photo.pick === 'X'} title="淘汰 (X)"><X size={15}/>淘汰</button>
          <button onClick={toggleReviewed} aria-pressed={photo.reviewed} title="复核 (R)">{photo.reviewed ? '已复核' : '标为已复核'}</button>
        </div>
      </div>

      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Center Image Canvas + Filmstrip */}
        <div className="flex-1 flex flex-col min-w-0 relative">
          <div className="image-stage">
            {/* Prev / Next Arrows */}
            <button
              disabled={cropping || idx === 0}
              onClick={() => setIdx((i) => Math.max(0, i - 1))}
              className="step-photo left-3" aria-label="上一张"
            >
              <ChevronLeft size={22} />
            </button>
            <button
              disabled={cropping || idx >= photos.length - 1}
              onClick={() => setIdx((i) => Math.min(photos.length - 1, i + 1))}
              className="step-photo right-3" aria-label="下一张"
            >
              <ChevronRight size={22} />
            </button>

            {crop ? (
              cropUrl ? <div className="image-fit crop-fit">
                <img src={cropUrl} className="review-photo" alt="未裁剪画面" draggable={false} onLoad={e => {
                  const el = e.currentTarget
                  const a = el.naturalWidth/el.naturalHeight
                  setAspect(a)
                  setHistogramFrame({ image: el })
                  const existing = recipe.crop_w / recipe.crop_h * a
                  if (recipe.crop_w === 1 && recipe.crop_h === 1) {
                    setRatio(1.5)
                    if (Math.abs(existing-1.5) > .005) setCrop(fitRatio(fullFrame, 1.5/a))
                  } else {
                    setRatio(Math.abs(existing-1.5) < .012 ? 1.5 : Math.abs(existing-16/9) < .012 ? 16/9 : 0)
                  }
                }} />
                <CropOverlay frame={crop} ratio={ratio/aspect} onChange={setCrop}/>
              </div> : <div className="quiet">正在载入完整画面…</div>
            ) : compareMode === 'side' ? (
              <div className="grid grid-cols-2 grid-rows-1 gap-3 w-full h-full items-center">
                <div className="relative h-full flex items-center justify-center bg-transparent overflow-hidden">
                  <img src={origUrl} alt="原片" className="w-full h-full object-contain" />
                  <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/65 text-xs text-white">原片</span>
                </div>
                <div className="relative h-full flex items-center justify-center bg-transparent overflow-hidden">
                  <img key={photo.id} onLoad={e => setHistogramFrame({ image: e.currentTarget })} src={previewUrl} alt="修后" className="w-full h-full object-contain" />
                  <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/65 text-xs text-white font-semibold">修后成片</span>
                </div>
              </div>
            ) : (
              <div className="image-fit">
                <img
                  key={photo.id}
                  onLoad={e => {
                    // Keep the image and split curtain at the same display size across preview resolutions.
                    const image = e.currentTarget
                    image.style.width = `min(100cqw, ${100 * image.naturalWidth / image.naturalHeight}cqh)`
                    if (!peekOriginal) setHistogramFrame({ image })
                  }}
                  src={peekOriginal && origUrl ? origUrl : previewUrl}
                  alt={photo.file_name}
                  onError={() => {
                    if (previewUrl === photo.thumb_url) return
                    setPreviewFrame('')
                    setPreviewUrl(photo.thumb_url)
                    setPeekOriginal(false)
                    onToast('无法读取原片，请检查本地文件路径')
                  }}
                  className="review-photo"
                />

                {/* Split Before/After Curtain */}
                {compareMode === 'split' && !peekOriginal && splitUrl && (
                  <>
                    <img
                      src={splitUrl}
                      alt="原片对比"
                      style={{ clipPath: `inset(0 ${100 - splitPos}% 0 0)` }}
                      className="absolute inset-0 w-full h-full object-contain pointer-events-none"
                    />
                    <div
                      style={{ left: `${splitPos}%` }}
                      className="absolute inset-y-0 w-0.5 bg-white shadow-sm pointer-events-none"
                    />
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={splitPos}
                      onChange={(e) => setSplitPos(Number(e.target.value))}
                      aria-label="原片对比位置" className="absolute inset-x-0 bottom-3 mx-auto w-64 max-w-full z-20"
                    />
                  </>
                )}

                {(peekOriginal || rendering) && (
                  <span className="absolute top-3 left-3 px-2 py-1 rounded-md bg-black/65 text-xs text-white">
                    {peekOriginal ? '原片' : '正在渲染…'}
                  </span>
                )}
              </div>
            )}
          </div>
          <div className="filmstrip" ref={filmstrip}>
            {photos.map((p, i) => <button key={p.id} disabled={cropping} onClick={() => setIdx(i)} aria-pressed={i === idx}
              data-pick={p.pick} title={p.file_name}>
              <img loading="lazy" src={p.thumb_url} alt={p.file_name} />
              {p.pick === 'P' && <Check size={14} />}
            </button>)}
          </div>
        </div>

        <aside className="inspector">
          <div className="inspector-top">
            <div className="score-row">
              <span className="truncate">{photo.event_segment} · {photo.aesthetic_score} 分</span>
              <div className="flex">
                {[1, 2, 3, 4, 5].map(s => <button key={s} aria-label={s + ' 星'} onClick={() => doStars(photo.stars === s ? 0 : s)}>
                  <Star size={16} className={s <= photo.stars ? 'fill-amber-500 text-amber-500' : 'text-gray-400'} />
                </button>)}
              </div>
            </div>
            {photo.ai_filtered && photo.pick !== 'P' && (
              <div className="bg-amber-50 border border-amber-200 rounded-lg px-2.5 py-1.5 flex items-center justify-between gap-2 text-xs">
                <span className="text-amber-700 truncate">
                  筛除原因 · {photo.filter_categories.map((c) => sysInfo.filter_categories[c] || c).join(' · ')}
                </span>
                <button
                  onClick={() => doPick('P', false)}
                  className="px-2 py-0.5 rounded bg-blue-600 text-white font-semibold shrink-0"
                >
                  恢复入选
                </button>
              </div>
            )}

            <div className="switcher">
              <button onClick={() => setRightTab('edit')} aria-pressed={rightTab === 'edit'}>调整</button>
              <button disabled={cropping} onClick={() => setRightTab('meta')} aria-pressed={rightTab === 'meta'}>信息</button>
            </div>
          </div>

          <div className="inspector-scroll" ref={inspector}>
            {rightTab === 'edit' && (
              <fieldset disabled={!!developing} className="min-w-0" aria-busy={!!developing}>
                <Histogram frame={histogramFrame} />
                {crop ? (
                  <section className="edit-options crop-settings">
                    <h3>裁剪</h3>
                    <div className="switcher">
                      {([['3:2', 1.5], ['16:9', 16/9], ['自由', 0]] as const).map(([label, value]) =>
                        <button key={label} aria-pressed={ratio === value} onClick={() => {
                          setRatio(value)
                          setCrop(fitRatio(crop, value/aspect))
                        }}>{label}</button>)}
                    </div>
                    <div className="grid grid-cols-2 gap-2 mt-4">
                      <button onClick={suggestCrop}>{developing === 'crop' ? '正在分析…' : '智能建议'}</button>
                      <button onClick={() => { setCrop(fullFrame); setRatio(0) }}>还原无裁剪</button>
                      <button onClick={() => setCrop(null)}>取消</button>
                      <button className="tint-btn" disabled={!cropUrl} onClick={finishCrop}>完成裁剪</button>
                    </div>
                    <p className="quiet mt-4">拖动边框调整范围，拖动框内移动位置。按 Enter 完成，Esc 取消。</p>
                  </section>
                ) : <>
                <div className="edit-history">
                  <button onClick={() => jump(history.index-1)} disabled={history.index <= 0} title="撤销 (Ctrl+Z)"><Undo2 size={15}/>撤销</button>
                  <button onClick={() => jump(history.index+1)} disabled={history.index+1 >= history.steps.length} title="重做 (Ctrl+Y)"><Redo2 size={15}/>重做</button>
                  <button aria-expanded={historyOpen} onClick={() => setHistoryOpen(!historyOpen)}><History size={15}/>历史记录</button>
                </div>
                {historyOpen && <div className="history-list">
                  {history.steps.map((step,i) => <button key={i} aria-current={i === history.index ? 'step' : undefined}
                    onClick={() => jump(i)}>{i + 1}　{step.name}{i === history.index && <Check size={14}/>}</button>).reverse()}
                </div>}
                <div className="edit-options">
                  <h3>自动初修</h3>
                  <div className="grid grid-cols-2 gap-1.5">
                    <select aria-label="光线场景" value={scene} onChange={(e) => setScene(e.target.value)} className="bg-white border border-gray-200 rounded px-2 py-1.5">
                      {Object.entries(sysInfo.scenes).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select>
                    <select aria-label="风格" value={look} onChange={(e) => setLook(e.target.value)} className="bg-white border border-gray-200 rounded px-2 py-1.5">
                      {Object.entries(sysInfo.looks).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                      {sysInfo.settings.custom_profiles.map((p) => <option key={p.name} value={p.name}>个人 · {p.name}</option>)}
                    </select>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <select aria-label="初修强度" value={strength} onChange={(e) => setStrength(Number(e.target.value))} className="bg-white border border-gray-200 rounded px-1.5 py-1.5">
                      <option value={0}>保守</option>
                      <option value={1}>标准</option>
                      <option value={2}>深度</option>
                    </select>
                    <button className="col-span-2" onClick={handleCompareLooks}>对比风格</button>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button className="tint-btn" onClick={() => handleAutoRetouch('all')}
                      title={sysInfo.settings.auto_straighten ? '自动矫正、调色和人像初修' : '按设置只调色和修饰人像'}>
                      {developing === 'all' ? '初修中…' : '一键初修'}
                    </button>
                    <button onClick={() => handleAutoRetouch('geometry')} title="自动矫正（双轴），保留调色" aria-label="自动矫正（双轴）">
                      {developing === 'geometry' ? '矫正中…' : '自动矫正'}
                    </button>
                    <button onClick={() => handleAutoRetouch('tone')} title="只调光线和颜色，保留构图和人像调整">
                      {developing === 'tone' ? '调色中…' : '自动调色'}
                    </button>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button onClick={() => handleAutoRetouch('geometry', 'level')}>仅水平</button>
                    <button onClick={() => handleAutoRetouch('geometry', 'vertical')} title="校平并修正垂直透视">仅垂直</button>
                    <button onClick={startCrop}><Crop size={14}/>裁剪</button>
                  </div>
                  <div className="grid grid-cols-3 gap-1.5">
                    <button onClick={() => applyEdit({ ...recipe, turn: (recipe.turn + 1) % 4,
                      crop_x: Math.max(0, 1-recipe.crop_y-recipe.crop_h), crop_y: recipe.crop_x,
                      crop_w: recipe.crop_h, crop_h: recipe.crop_w,
                      perspective_x: -recipe.perspective_y, perspective_y: recipe.perspective_x }, '旋转')}>
                      <RotateCw size={13}/>旋转</button>
                    <button onClick={() => handleReset(false)}><RotateCcw size={13}/>重置初修</button>
                    <button onClick={() => handleReset(true)}>恢复原片</button>
                  </div>
                </div>
                <section className="adjustments">
                  <h3>人像与光线</h3>
                  {SMART_SLIDERS.map(adjustment)}
                </section>
                <button className="advanced" aria-expanded={showProSliders} onClick={() => setShowProSliders(v => !v)}>
                  <SlidersHorizontal size={16}/>更多调整
                  {showProSliders ? <ChevronUp size={15}/> : <ChevronDown size={15}/>}
                </button>
                {showProSliders && PRO_SLIDER_GROUPS.map(group =>
                  <section className="adjustments" key={group.title}>
                    <h3>{group.title}</h3>{group.items.map(adjustment)}
                  </section>
                )}
                <div className="edit-options">
                  <div className="grid grid-cols-2 gap-2">
                    <button aria-expanded={copyOpen} onClick={() => setCopyOpen(!copyOpen)}><Copy size={14}/>复制参数</button>
                    <button disabled={!clipboard} onClick={() => applyEdit({ ...recipe, ...clipboard }, '粘贴参数')}>
                      <ClipboardPaste size={14}/>粘贴参数</button>
                  </div>
                  {copyOpen && <div className="copy-list">
                    {Object.keys(modules).map(name => <label key={name}>
                      <input type="checkbox" checked={checked.includes(name)} onChange={e =>
                        setChecked(e.target.checked ? [...checked, name] : checked.filter(v => v !== name))} />{name}
                    </label>)}
                    <button disabled={!checked.length} className="tint-btn" onClick={copySettings}>复制所选参数</button>
                  </div>}
                </div>
                <button className="sync-edits" disabled={jobBusy || startingSync || developing !== null || cropping} onClick={handleBatchSync}>
                  <Copy size={14} />{startingSync ? '准备同步…' : jobBusy && activeJob?.kind === 'batch-sync'
                    ? `正在同步 ${activeJob.current} / ${activeJob.total}` : '同步到同场景照片'}
                </button>
                <label className="flex items-center justify-between gap-2 text-xs text-gray-500 mt-2.5 px-1 cursor-pointer">
                  <span>本张不计入个人习惯</span>
                  <input
                    type="checkbox"
                    checked={Boolean(photo.exclude_from_learning)}
                    onChange={async (e) => {
                      const excluded = e.target.checked
                      setPhoto(prev => ({ ...prev, exclude_from_learning: excluded }))
                      await writeDecision({ exclude_from_learning: excluded })
                    }}
                  />
                </label>
                </>}
              </fieldset>
            )}

            {rightTab === 'meta' && (
              <div className="space-y-3">
                <h3>照片信息</h3>
                {photo.ai_comment && (
                  <div className="bg-gray-100 rounded-lg px-2.5 py-1.5 text-xs text-gray-700 flex items-start gap-1.5">
                    <span>{photo.ai_comment}</span>
                  </div>
                )}
                <div className="text-xs text-gray-500 flex flex-wrap gap-x-3 gap-y-0.5">
                  {photo.facts.face_sharpness !== null && <span>人脸清晰度 {photo.facts.face_sharpness}</span>}
                  {photo.facts.max_pitch_down !== null && (
                    <span className={photo.facts.max_pitch_down >= sysInfo.settings.cull_max_pitch_down ? 'text-red-700 font-medium' : ''}>
                      低头角 {photo.facts.max_pitch_down > 0 ? `+${photo.facts.max_pitch_down}°` : `${photo.facts.max_pitch_down}°`}
                    </span>
                  )}
                  {photo.facts.max_mouth_pucker !== null && (
                    <span className={photo.facts.max_mouth_pucker >= sysInfo.settings.cull_mouth_pucker_threshold ? 'text-red-700 font-medium' : ''}>
                      撅嘴指数 {photo.facts.max_mouth_pucker.toFixed(2)}
                    </span>
                  )}
                  {photo.facts.min_ear !== null && <span>眼部开合 {photo.facts.min_ear.toFixed(2)}</span>}
                </div>
                {recipe.diagnosis && <p className="whitespace-pre-line text-gray-600 leading-relaxed">{recipe.diagnosis}</p>}
                <div>
                  <label className="text-gray-500 block mb-1">拍摄时间</label>
                  <div className="text-gray-700 font-mono">{photo.captured_at}</div>
                </div>
                <div>
                  <label className="text-gray-500 block mb-1">分辨率 & 活动批次</label>
                  <div className="text-gray-700">{photo.width} × {photo.height} · {photo.batch_name}</div>
                </div>
                <div>
                  <label className="text-gray-500 block mb-1">环节备注</label>
                  <input value={metaStage} onChange={(e) => setMetaStage(e.target.value)} placeholder="例如：开幕致辞 / 颁奖" className="w-full bg-white border border-gray-200 rounded px-2.5 py-1.5" />
                </div>
                <div>
                  <label className="text-gray-500 block mb-1">自定义标签（空格分隔）</label>
                  <input value={metaTags} onChange={(e) => setMetaTags(e.target.value)} placeholder="例如：主席台 校庆 精选" className="w-full bg-white border border-gray-200 rounded px-2.5 py-1.5" />
                </div>
                <button
                  onClick={async () => {
                    const updated = await api.patchPhoto(photo.id, { stage: metaStage, tags: metaTags })
                    setPhoto(updated)
                    onPhotoUpdated(updated)
                    onToast('归类信息已保存')
                  }}
                  className="w-full py-2 rounded-lg bg-blue-600 text-white font-medium"
                >
                  保存归类信息
                </button>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Multi-Style Compare Modal */}
      {compareModal && (
        <div role="dialog" aria-modal="true" aria-label="对比风格" className="compare-sheet fixed inset-0 z-50 flex items-center justify-center p-6">
          <div className="bg-white border border-gray-200 rounded-2xl w-full max-w-5xl max-h-[90vh] flex flex-col overflow-hidden">
            <div className="px-5 py-3 border-b border-gray-200 flex items-center justify-between">
              <div className="font-semibold text-sm">对比风格 · 点击应用</div>
              <button autoFocus aria-label="关闭对比" onClick={() => setCompareModal(null)} className="icon-control"><X size={18} /></button>
            </div>
            <div className="p-4 grid grid-cols-2 md:grid-cols-3 gap-3.5 overflow-y-auto">
              {compareModal.map((item) => (
                <button
                  key={item.key}
                  onClick={async () => {
                    applyEdit(item.recipe, '风格 · ' + item.title)
                    setCompareModal(null)
                    onToast(`已应用「${item.title}」`)
                  }}
                  className="group text-left bg-gray-100 border border-gray-200 hover:border-blue-200 rounded-xl overflow-hidden transition"
                >
                  <img src={item.image} alt={item.title} className="w-full aspect-[3/2] object-contain" />
                  <div className="px-3 py-2 flex items-center justify-between text-xs">
                    <span className="font-medium text-gray-900 group-hover:text-blue-700">{item.title}</span>
                    <span className="text-xs font-mono text-gray-500">EV {item.recipe.exposure >= 0 ? '+' : ''}{item.recipe.exposure.toFixed(2)}</span>
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
