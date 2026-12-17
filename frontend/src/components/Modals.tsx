import React, { useEffect, useRef, useState } from 'react'
import { X, Check, Cpu, Sliders, Loader2 } from 'lucide-react'
import { api } from '../api'
import type { JobState, PhotoSummary, SystemInfo, TasteSummary } from '../types'

function Sheet({onClose, children}: {onClose: () => void; children: React.ReactNode}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const node = ref.current!
    node.showModal()
    return () => node.close()
  }, [])
  return <dialog ref={ref} className="sheet" aria-labelledby="sheet-title" onCancel={e => { e.preventDefault(); onClose() }}>
    {children}
  </dialog>
}

function useFolderPicker(title: string, onSelect: (path: string) => void, onError: (message: string) => void) {
  const [picking, setPicking] = useState(false)
  const browse = async () => {
    if (picking) return
    setPicking(true)
    onError('')
    try {
      const { path } = await api.pickFolder(title)
      if (path) onSelect(path)
    } catch (error) {
      onError(error instanceof Error ? error.message : '请选择文件夹或直接粘贴路径。')
    } finally {
      setPicking(false)
    }
  }
  return { picking, browse }
}

function BrowseButton({ picking, browse, label = '浏览…' }: {
  picking: boolean; browse: () => void; label?: string
}) {
  return <button type="button" onClick={browse} disabled={picking} aria-busy={picking}
    className="browse-button" aria-live="polite">
    {picking ? <><Loader2 size={15} className="motion-safe:animate-spin" />选择中</> : label}
  </button>
}

const folderName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? ''

interface ImportModalProps {
  sysInfo: SystemInfo
  onClose: () => void
  onJobStarted: (job: JobState) => void
}

export const ImportModal: React.FC<ImportModalProps> = ({ sysInfo, onClose, onJobStarted }) => {
  const [folderPath, setFolderPath] = useState('')
  const [batchName, setBatchName] = useState('')
  const [scene, setScene] = useState(sysInfo.settings.default_scene)
  const [look, setLook] = useState(sysInfo.settings.default_look)
  const [strength, setStrength] = useState(sysInfo.settings.default_strength)
  const [recursive, setRecursive] = useState(true)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')

  const picker = useFolderPicker('选择照片文件夹', path => {
    setFolderPath(path)
    setBatchName(name => !name || name === folderName(folderPath) ? folderName(path) : name)
  }, setErr)

  const submit = async () => {
    setErr('')
    setBusy(true)
    try {
      if (!folderPath.trim()) throw new Error('请先选择或输入照片文件夹路径')
      const job = await api.startImportFolder({
        folder_path: folderPath.trim(),
        batch_name: batchName.trim(),
        recursive,
        import_mode: 'reference',
        scene,
        look,
        strength,
        run_face_scan: true,
      })
      onJobStarted(job)
      onClose()
    } catch (e: any) {
      setErr(e.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <Sheet onClose={onClose}>
      <div className="bg-white border border-gray-200 rounded-xl w-full max-w-xl shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-gray-200">
          <h3 id="sheet-title" className="font-semibold text-base text-gray-900">打开本地文件夹</h3>
          <button onClick={onClose} aria-label="关闭" className="icon-control"><X size={18} /></button>
        </div>

        <div className="p-5 space-y-4 text-sm">
          <p className="text-sm text-gray-600 leading-relaxed">
            修图参数保存在本机，成片另存，原片保持不变。
          </p>

          <div className="space-y-2">
            <label className="text-xs text-gray-500">照片所在文件夹（自动配对同名 RAW + JPG）</label>
            <div className="flex gap-2">
              <input
                value={folderPath} readOnly={picker.picking} aria-label="照片所在文件夹"
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="例如 D:\Photos\2026-Event"
                className="flex-1 bg-white border border-gray-200 rounded-lg px-3 py-2 text-gray-900 focus:outline-none focus:border-blue-200"
              />
              <BrowseButton {...picker} />
            </div>
            <div className="flex items-center gap-5 pt-1 text-xs text-gray-700">
              <label className="flex items-center gap-1.5 cursor-pointer">
                <input type="checkbox" checked={recursive} onChange={(e) => setRecursive(e.target.checked)} />
                包含子文件夹
              </label>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="text-xs text-gray-500 block mb-1">活动 / 批次名称</label>
              <input
                value={batchName}
                onChange={(e) => setBatchName(e.target.value)}
                placeholder="自动取文件夹名"
                className="w-full bg-white border border-gray-200 rounded-lg px-3 py-1.5 text-gray-900"
              />
            </div>
            <div>
              <label className="text-xs text-gray-500 block mb-1">光线场景</label>
              <select value={scene} onChange={(e) => setScene(e.target.value)} className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5">
                {Object.entries(sysInfo.scenes).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
            </div>
            <div>
              <label className="text-xs text-gray-500 block mb-1">初始修图风格</label>
              <select value={look} onChange={(e) => setLook(e.target.value)} className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5">
                {Object.entries(sysInfo.looks).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                {sysInfo.settings.custom_profiles.map((p) => <option key={p.name} value={p.name}>个人 · {p.name}</option>)}
              </select>
            </div>
            <div>
              <label className="text-xs text-gray-500 block mb-1">自动初修强度</label>
              <select value={strength} onChange={(e) => setStrength(Number(e.target.value))} className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5">
                <option value={0}>轻度</option>
                <option value={1}>标准</option>
                <option value={2}>较强</option>
              </select>
            </div>
          </div>

          {err && <div role="alert" className="text-xs text-red-700 bg-red-50 px-3 py-2 rounded-lg">{err}</div>}
        </div>

        <div className="flex justify-end gap-2 px-5 py-3.5 bg-gray-100 border-t border-gray-200">
          <button onClick={onClose} className="px-4 py-1.5 text-sm text-gray-700 hover:text-gray-900">取消</button>
          <button
            disabled={busy || picker.picking}
            onClick={submit}
            className="px-5 py-1.5 text-sm font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg disabled:opacity-50"
          >
            {busy ? '正在启动...' : '打开并自动初修'}
          </button>
        </div>
      </div>
    </Sheet>
  )
}

interface ExportModalProps {
  single: PhotoSummary | null
  query: string
  activeBatch: string
  onClose: () => void
  onJobStarted: (job: JobState) => void
}

export const ExportModal: React.FC<ExportModalProps> = ({ single, query, activeBatch, onClose, onJobStarted }) => {
  const [outputDir, setOutputDir] = useState('')
  const [onlyPicked, setOnlyPicked] = useState(!single)
  const [onlyReviewed, setOnlyReviewed] = useState(false)
  const [writeKeywords, setWriteKeywords] = useState(true)
  const [specHigh, setSpecHigh] = useState(true)
  const [specWechat, setSpecWechat] = useState(false)
  const [specSmall, setSpecSmall] = useState(false)
  const [err, setErr] = useState('')

  const picker = useFolderPicker('选择导出目标文件夹', setOutputDir, setErr)

  const submit = async () => {
    setErr('')
    if (!outputDir.trim()) return setErr('请选择导出目录')
    const specs: Array<{ name: string; max_side: number; quality: number }> = []
    if (specHigh) specs.push({ name: '高清原寸', max_side: 0, quality: 100 })
    if (specWechat) specs.push({ name: '公众号1920', max_side: 1920, quality: 100 })
    if (specSmall) specs.push({ name: '微信小图1280', max_side: 1280, quality: 95 })
    if (!specs.length) return setErr('请至少勾选一种导出尺寸')
    try {
      const job = await api.startExport({
        only_picked: onlyPicked,
        only_reviewed: onlyReviewed,
        batch_name: single ? '' : activeBatch,
        person_ids: [],
        photo_ids: single ? [single.id] : [],
        q: single ? '' : query,
        output_dir: outputDir.trim(),
        specs,
        write_keywords: writeKeywords,
        group_by_person: false,
      })
      onJobStarted(job)
      onClose()
    } catch (e: any) {
      setErr(e.message)
    }
  }

  return (
    <Sheet onClose={onClose}>
      <div className="bg-white border border-gray-200 rounded-xl w-full max-w-lg shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-gray-200">
          <h3 id="sheet-title" className="font-semibold text-base">成片另存为 JPG</h3>
          <button onClick={onClose} aria-label="关闭" className="icon-control"><X size={18} /></button>
        </div>
        <div className="p-5 space-y-4 text-sm">
          <div className="text-xs text-gray-500 bg-gray-100 rounded-lg p-3 space-y-1">
            <div>导出范围：<span className="text-gray-700">{single?.file_name || activeBatch || '全部活动'}</span></div>
            {!single && query && <div>检索词 · {query}</div>}
          </div>

          <div className="space-y-1.5">
            <label className="text-xs text-gray-500">输出目录</label>
            <div className="flex gap-2">
              <input
                value={outputDir} readOnly={picker.picking} aria-label="输出目录"
                onChange={(e) => setOutputDir(e.target.value)}
                placeholder="例如 D:\Exports"
                className="flex-1 bg-white border border-gray-200 rounded-lg px-3 py-2 text-gray-900"
              />
              <BrowseButton {...picker} />
            </div>
          </div>

          <div className="space-y-2">
            <div className="text-xs text-gray-500">输出规格（可同时导出多套）</div>
            <div className="flex flex-wrap gap-4 text-xs text-gray-700">
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={specHigh} onChange={(e) => setSpecHigh(e.target.checked)} /> 原尺寸最高画质 (Q100 · 4:4:4)</label>
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={specWechat} onChange={(e) => setSpecWechat(e.target.checked)} /> 公众号 1920px (Q100 · 4:4:4)</label>
              <label className="flex items-center gap-1.5"><input type="checkbox" checked={specSmall} onChange={(e) => setSpecSmall(e.target.checked)} /> 微信小图 1280px (Q95 · 4:4:4)</label>
            </div>
          </div>

          <div className="space-y-2 text-xs text-gray-700 pt-1">
            {!single && <label className="flex items-center gap-2"><input type="checkbox" checked={onlyPicked} onChange={(e) => setOnlyPicked(e.target.checked)} /> 仅导出已标「入选 (P)」的照片</label>}
            {!single && <label className="flex items-center gap-2"><input type="checkbox" checked={onlyReviewed} onChange={(e) => setOnlyReviewed(e.target.checked)} /> 仅导出已完成人工复核的照片</label>}
            <label className="flex items-center gap-2"><input type="checkbox" checked={writeKeywords} onChange={(e) => setWriteKeywords(e.target.checked)} /> 保留 EXIF 并写入标签（关闭后不保留 EXIF）</label>
          </div>

          {err && <div role="alert" className="text-xs text-red-700 bg-red-50 px-3 py-2 rounded-lg">{err}</div>}
        </div>
        <div className="flex justify-end gap-2 px-5 py-3.5 bg-gray-100 border-t border-gray-200">
          <button onClick={onClose} className="px-4 py-1.5 text-sm text-gray-700">取消</button>
          <button disabled={picker.picking} onClick={submit} className="px-5 py-1.5 text-sm font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg">开始导出</button>
        </div>
      </div>
    </Sheet>
  )
}

interface SettingsModalProps {
  sysInfo: SystemInfo
  onClose: () => void
  onSaved: () => void | Promise<void>
  onTasteChanged: () => void
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ sysInfo, onClose, onSaved, onTasteChanged }) => {
  const s = sysInfo.settings
  const [libraryDir, setLibraryDir] = useState(s.library_dir)
  const [smartCrop, setSmartCrop] = useState(s.auto_smart_crop ?? false)
  const [autoLearnDevelop, setAutoLearnDevelop] = useState(s.auto_learn_develop ?? true)
  const [autoLearnCull, setAutoLearnCull] = useState(s.auto_learn_cull ?? true)
  const [autoStraighten, setAutoStraighten] = useState(s.auto_straighten)
  const [autoFaceLift, setAutoFaceLift] = useState(s.auto_face_lift)
  const [autoPortraitGlow, setAutoPortraitGlow] = useState(s.auto_portrait_glow ?? 48)
  const [autoDeShine, setAutoDeShine] = useState(s.auto_de_shine ?? 40)
  const [autoEyeBright, setAutoEyeBright] = useState(s.auto_eye_bright ?? 35)
  const [autoSubjectPop, setAutoSubjectPop] = useState(s.auto_subject_pop ?? true)
  const [useRaw, setUseRaw] = useState(s.use_raw_when_available)
  const [minRelSize, setMinRelSize] = useState(s.passerby_min_rel_size)
  const [maxPitchDown, setMaxPitchDown] = useState(s.cull_max_pitch_down ?? 21.0)
  const [puckerThresh, setPuckerThresh] = useState(s.cull_mouth_pucker_threshold ?? 0.48)
  const [autoThresh, setAutoThresh] = useState(s.face_auto_threshold)
  const [clusterEps, setClusterEps] = useState(s.face_cluster_eps)
  const [vlmEnabled, setVlmEnabled] = useState(s.vlm_enabled ?? false)
  const [vlmPreset, setVlmPreset] = useState(s.vlm_preset ?? 'gemini')
  const [vlmBaseUrl, setVlmBaseUrl] = useState(s.vlm_base_url ?? '')
  const [vlmApiKey, setVlmApiKey] = useState(s.vlm_api_key ?? '')
  const [vlmModel, setVlmModel] = useState(s.vlm_model ?? 'gemini-2.5-flash')
  const [testingVlm, setTestingVlm] = useState(false)
  const [styleName, setStyleName] = useState('')
  const [styleScene, setStyleScene] = useState('auto')
  const [finFiles, setFinFiles] = useState<FileList | null>(null)
  const [origFiles, setOrigFiles] = useState<FileList | null>(null)
  const [msg, setMsg] = useState('')
  const [saving, setSaving] = useState(false)
  const [pickerError, setPickerError] = useState('')
  const picker = useFolderPicker('选择本机索引与缓存目录', setLibraryDir, setPickerError)
  const [taste, setTaste] = useState<TasteSummary | null>(null)
  const [tasteBusy, setTasteBusy] = useState(false)
  const [xmpDir, setXmpDir] = useState('')
  const [xmpScene, setXmpScene] = useState('auto')
  const xmpPicker = useFolderPicker('选择 Lightroom 历史成片目录', setXmpDir, setMsg)
  useEffect(() => {
    let closed = false
    api.getTasteSummary().then(data => { if (!closed) setTaste(data) }).catch(e => { if (!closed) setMsg(e.message) })
    return () => { closed = true }
  }, [])
  const [engines, setEngines] = useState(sysInfo)
  const [engineError, setEngineError] = useState(false)
  const deferred = engines.face_engine.deferred || engines.matte_engine?.deferred
  useEffect(() => {
    if (!deferred) return
    let closed = false
    api.getSystemInfo(true).then(info => {
      if (!closed) setEngines(info)
    }).catch(() => {
      if (!closed) setEngineError(true)
    })
    return () => { closed = true }
  }, [deferred])

  const save = async () => {
    setSaving(true)
    try {
      await api.updateSettings({
        library_dir: libraryDir,
        auto_straighten: autoStraighten,
        auto_smart_crop: smartCrop,
        auto_learn_develop: autoLearnDevelop,
        auto_learn_cull: autoLearnCull,
        auto_face_lift: autoFaceLift,
        auto_portrait_glow: autoPortraitGlow,
        auto_de_shine: autoDeShine,
        auto_eye_bright: autoEyeBright,
        auto_subject_pop: autoSubjectPop,
        use_raw_when_available: useRaw,
        passerby_min_rel_size: minRelSize,
        cull_max_pitch_down: maxPitchDown,
        cull_mouth_pucker_threshold: puckerThresh,
        face_auto_threshold: autoThresh,
        face_cluster_eps: clusterEps,
        vlm_enabled: vlmEnabled,
        vlm_preset: vlmPreset,
        vlm_base_url: vlmBaseUrl.trim(),
        vlm_api_key: vlmApiKey.trim(),
        vlm_model: vlmModel.trim(),
      })
      if (libraryDir !== s.library_dir) {
        window.location.reload()
        return
      }
      if (
        maxPitchDown !== (s.cull_max_pitch_down ?? 21.0) ||
        puckerThresh !== (s.cull_mouth_pucker_threshold ?? 0.48)
      ) {
        await api.recullPhotos()
      }
      await onSaved()
      onClose()
    } catch (e: any) {
      setMsg(e.message)
    } finally {
      setSaving(false)
    }
  }

  const runXmpSeed = async () => {
    if (!xmpDir.trim()) return setMsg('请先选择包含 Lightroom XMP 的历史成片目录')
    setTasteBusy(true)
    setMsg('')
    try {
      const res = await api.importLightroomXmp({ finished_dir: xmpDir.trim(), scene: xmpScene })
      setTaste(res.summary)
      setMsg(`已导入或更新 ${res.imported} 张 · 配对 ${res.paired} 张 · 跳过重复或无参数 ${res.skipped} 张${res.errors.length ? ' · 读取失败 ' + res.errors[0] : ''}`)
    } catch (e: any) {
      setMsg(e.message)
    } finally {
      setTasteBusy(false)
    }
  }

  const runTasteAction = async (fn: () => Promise<{ summary: TasteSummary }>, doneMsg: string) => {
    setTasteBusy(true)
    setMsg('')
    try {
      const res = await fn()
      setTaste(res.summary)
      onTasteChanged()
      setMsg(doneMsg)
    } catch (e: any) {
      setMsg(e.message)
    } finally {
      setTasteBusy(false)
    }
  }

  const trainStyle = async () => {
    if (!styleName.trim() || !finFiles?.length) return setMsg('请填写风格名称并选择历史成片')
    const fd = new FormData()
    fd.append('name', styleName.trim())
    fd.append('scene', styleScene)
    Array.from(finFiles).forEach((f) => fd.append('finished_files', f))
    if (origFiles) Array.from(origFiles).forEach((f) => fd.append('original_files', f))
    try {
      await api.learnStyle(fd)
      setMsg(`个人风格「${styleName}」学习成功！`)
      setStyleName('')
      onSaved()
    } catch (e: any) {
      setMsg(e.message)
    }
  }

  return (
    <Sheet onClose={onClose}>
      <div className="bg-white border border-gray-200 rounded-xl w-full max-w-2xl max-h-[88vh] flex flex-col shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-gray-200">
          <h3 id="sheet-title" className="font-semibold text-base flex items-center gap-2"><Sliders size={16} className="text-blue-700" /> 工作台设置</h3>
          <button onClick={onClose} aria-label="关闭" className="icon-control"><X size={18} /></button>
        </div>
        <div className="p-5 overflow-y-auto space-y-5 text-sm">
          <div className="engine-note">
            <Cpu size={19} />
            <div>
              <strong>本机处理引擎</strong>
              <p>{engineError ? '暂时无法读取引擎状态' : deferred ? '正在检查本机引擎…' : <>
                {engines.face_engine.backend.replace('insightface_buffalo_l', 'InsightFace')}
                {' · '}{engines.face_engine.provider.replace('DmlExecutionProvider', 'DirectML').replace('ExecutionProvider', '')}
                {engines.face_engine.embedding_dim > 0 && ` · ${engines.face_engine.embedding_dim} 维`}
                {engines.matte_engine?.ready && ' · MODNet 主体分离'}
              </>}</p>
            </div>
          </div>

          <div className="space-y-2">
            <label className="text-xs text-gray-500">本机工作目录 · 请使用本机硬盘</label>
            <div className="flex gap-2">
              <input value={libraryDir} readOnly={picker.picking} aria-label="本机工作目录" onChange={(e) => setLibraryDir(e.target.value)} className="flex-1 bg-white border border-gray-200 rounded-lg px-3 py-1.5 text-gray-900" />
              <BrowseButton {...picker} label="更改…" />
            </div>
            {pickerError && <p role="alert" className="text-xs text-red-700">{pickerError}</p>}
          </div>

          {/* Hybrid Vision LLM Configuration */}
          <div className="settings-section space-y-3">
            <div className="flex items-center justify-between">
              <div className="font-semibold text-blue-700 flex items-center gap-1.5 text-sm">
                视觉分析（可选）
              </div>
              <label className="flex items-center gap-2 text-xs text-blue-700 cursor-pointer">
                <input type="checkbox" checked={vlmEnabled} onChange={(e) => setVlmEnabled(e.target.checked)} />
                打开文件夹时自动分析
              </label>
            </div>
            <p className="text-xs text-gray-500 leading-relaxed">
              先在本机按人物选出 3–5 张候选，另选全景和合影。只将候选缩略图（长边最多 512 像素）发到所选服务，复核表情、手势、遮挡和大屏标题。
            </p>
            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div>
                <label className="text-gray-500 block mb-1">模型平台预设</label>
                <select
                  value={vlmPreset}
                  onChange={(e) => {
                    const k = e.target.value
                    setVlmPreset(k)
                    setVlmApiKey('')
                    const p = sysInfo.vlm_presets?.[k]
                    if (p && k !== 'custom') {
                      setVlmBaseUrl(p.base_url)
                      setVlmModel(p.model)
                    }
                  }}
                  className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5"
                >
                  {Object.entries(sysInfo.vlm_presets || {}).map(([k, p]) => (
                    <option key={k} value={k}>{p.label}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-gray-500 block mb-1">模型名称 (Model)</label>
                <input value={vlmModel} onChange={(e) => setVlmModel(e.target.value)} placeholder="例如 gemini-2.5-flash / qwen-vl-plus" className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5" />
              </div>
              <div className="col-span-2">
                <label className="text-gray-500 block mb-1">接口地址 (Base URL)</label>
                <input value={vlmBaseUrl} onChange={(e) => {setVlmBaseUrl(e.target.value); setVlmApiKey('')}} placeholder="https://..." className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5" />
              </div>
              <div className="col-span-2 flex gap-2 items-end">
                <div className="flex-1">
                  <label className="text-gray-500 block mb-1">API Key（本机 Ollama 可留空）</label>
                  <input type="password" autoComplete="new-password" onFocus={e => e.target.select()} value={vlmApiKey} onChange={(e) => setVlmApiKey(e.target.value)} placeholder="sk-... 或 AIza..." className="w-full bg-white border border-gray-200 rounded-lg px-2.5 py-1.5" />
                </div>
                <button
                  disabled={testingVlm}
                  onClick={async () => {
                    setTestingVlm(true)
                    setMsg('')
                    try {
                      const r = await api.testVlm({
                        vlm_preset: vlmPreset,
                        vlm_base_url: vlmBaseUrl.trim(),
                        vlm_api_key: vlmApiKey.trim(),
                        vlm_model: vlmModel.trim(),
                      })
                      setMsg(`✓ 视觉大模型连通成功！模型：${r.model}，测试回复：${r.sample?.ai_comment || 'OK'}`)
                    } catch (e: any) {
                      setMsg(`× 连通失败：${e.message}`)
                    } finally {
                      setTestingVlm(false)
                    }
                  }}
                  className="px-3.5 py-1.5 rounded-lg bg-blue-50 hover:bg-blue-100 border border-blue-200 text-blue-700 whitespace-nowrap"
                >
                  {testingVlm ? '测试中...' : '测试连通性'}
                </button>
              </div>
            </div>
          </div>

          {/* Commercial Portrait Retouch Defaults */}
          <div className="grid grid-cols-3 gap-4 border-t border-gray-200 pt-4 text-xs">
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>肤色通透</span><span>{autoPortraitGlow}</span></div>
              <input type="range" min={0} max={80} step={2} value={autoPortraitGlow} onChange={(e) => setAutoPortraitGlow(Number(e.target.value))} className="w-full" />
            </div>
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>减少油光</span><span>{autoDeShine}</span></div>
              <input type="range" min={0} max={80} step={2} value={autoDeShine} onChange={(e) => setAutoDeShine(Number(e.target.value))} className="w-full" />
            </div>
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>眼神提亮</span><span>{autoEyeBright}</span></div>
              <input type="range" min={0} max={70} step={2} value={autoEyeBright} onChange={(e) => setAutoEyeBright(Number(e.target.value))} className="w-full" />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 text-xs">
            <label className="flex items-center gap-2"><input type="checkbox" checked={autoSubjectPop} onChange={(e) => setAutoSubjectPop(e.target.checked)} /> 分别调整主体和背景亮度</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={autoStraighten} onChange={(e) => setAutoStraighten(e.target.checked)} /> 自动矫正水平与透视</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={smartCrop} onChange={e => setSmartCrop(e.target.checked)} /> 导入时自动应用 3:2 贴屏裁剪建议</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={autoFaceLift} onChange={(e) => setAutoFaceLift(e.target.checked)} /> 逆光/暗脸自动局部柔光提亮</label>
            <label className="flex items-center gap-2"><input type="checkbox" checked={useRaw} onChange={(e) => setUseRaw(e.target.checked)} /> RAW+JPG 同时存在时优先解码 RAW</label>
          </div>

          <div className="grid grid-cols-3 gap-4 border-t border-gray-200 pt-4 text-xs">
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>路人最小脸占比</span><span>{(minRelSize * 100).toFixed(1)}%</span></div>
              <input type="range" min={0.01} max={0.06} step={0.002} value={minRelSize} onChange={(e) => setMinRelSize(Number(e.target.value))} className="w-full" />
            </div>
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>自动打标置信阈值</span><span>{autoThresh.toFixed(2)}</span></div>
              <input type="range" min={0.48} max={0.82} step={0.02} value={autoThresh} onChange={(e) => setAutoThresh(Number(e.target.value))} className="w-full" />
            </div>
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>聚类宽松度</span><span>{clusterEps.toFixed(2)}</span></div>
              <input type="range" min={0.28} max={0.58} step={0.02} value={clusterEps} onChange={(e) => setClusterEps(Number(e.target.value))} className="w-full" />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-4 border-t border-gray-200 pt-4 text-xs">
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>讲话低头判定阈值（越小越严）</span><span>{maxPitchDown.toFixed(0)}°</span></div>
              <input type="range" min={14} max={32} step={1} value={maxPitchDown} onChange={(e) => setMaxPitchDown(Number(e.target.value))} className="w-full" />
            </div>
            <div>
              <div className="flex justify-between text-gray-700 mb-1"><span>撅嘴/口型不佳阈值（越小越严）</span><span>{puckerThresh.toFixed(2)}</span></div>
              <input type="range" min={0.34} max={0.72} step={0.02} value={puckerThresh} onChange={(e) => setPuckerThresh(Number(e.target.value))} className="w-full" />
            </div>
          </div>

          <div className="border-t border-gray-200 pt-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="font-medium text-gray-800">个人审美与习惯（本机自学习）</div>
              <span className="text-xs text-gray-500">仅存本机 SQLite</span>
            </div>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={autoLearnDevelop} onChange={(e) => setAutoLearnDevelop(e.target.checked)} />
                定稿自动进化修图习惯（复核 / 入选离开 / 导出）
              </label>
              <label className="flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={autoLearnCull} onChange={(e) => setAutoLearnCull(e.target.checked)} />
                自动进化选片排序口味（P/X、备选替换、打星）
              </label>
            </div>

            {taste && (
              <div className="space-y-2.5 text-xs">
                <div className="grid grid-cols-2 gap-2">
                  {taste.develop_scenes.map((sc) => (
                    <div key={sc.scene} className="bg-gray-50 border border-gray-200 rounded-lg p-2.5 space-y-1.5">
                      <div className="flex items-center justify-between gap-1">
                        <strong className="text-gray-800 truncate">{sc.label}</strong>
                        <span className="text-gray-500 shrink-0">
                          {sc.sample_count > 0 ? `已学 ${sc.sample_count} 张${sc.xmp_seed_count > 0 ? ` (XMP ${sc.xmp_seed_count})` : ''}` : '默认标准'}
                        </span>
                      </div>
                      {sc.highlights.length > 0 ? (
                        <div className="flex flex-wrap gap-1">
                          {sc.highlights.map((h) => (
                            <span key={h} className="px-1.5 py-0.5 rounded bg-blue-50 text-blue-700 border border-blue-100">{h}</span>
                          ))}
                          {sc.fit_improvement_pct !== null && (
                            <span className="px-1.5 py-0.5 rounded bg-emerald-50 text-emerald-700 border border-emerald-100">
                              留出贴合 {sc.fit_improvement_pct >= 0 ? '+' : ''}{sc.fit_improvement_pct}%
                            </span>
                          )}
                        </div>
                      ) : (
                        <p className="text-gray-400">暂无定稿样本，定稿后自动平滑微调</p>
                      )}
                      {(sc.can_rollback || sc.sample_count > 0 || sc.version > 0) && (
                        <div className="flex items-center justify-between pt-0.5">
                          <span className="text-gray-400">{sc.version > 0 ? `v${sc.version}` : '未启用'}</span>
                          <div className="flex gap-2">
                            {sc.can_rollback && (
                              <button
                                disabled={saving || tasteBusy}
                                onClick={() => runTasteAction(() => api.rollbackTaste({ kind: 'develop', scene: sc.scene }), `已回退「${sc.label}」修图习惯`)}
                                className="text-blue-700 hover:underline"
                              >回退</button>
                            )}
                            {(sc.sample_count > 0 || sc.version > 0) && (
                              <button
                                disabled={saving || tasteBusy}
                                onClick={() => runTasteAction(() => api.resetTaste({ kind: 'develop', scene: sc.scene }), `已重置「${sc.label}」为默认调色标准`)}
                                className="text-red-600 hover:underline"
                              >重置</button>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <div className="bg-gray-50 border border-gray-200 rounded-lg p-2.5 space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <strong className="text-gray-800">选片排序偏好模型</strong>
                    <span className="text-gray-500">
                      {taste.cull_model.sample_count > 0
                        ? `反馈 ${taste.cull_model.sample_count} 条 · 成对比较 ${taste.cull_model.pair_count} 组${taste.cull_model.holdout_accuracy !== null ? ` · 留出拟合 ${taste.cull_model.holdout_accuracy}% (基准 ${taste.cull_model.baseline_accuracy}%)` : ''}`
                        : '尚未积累选片反馈（使用默认物理排序）'}
                    </span>
                  </div>
                  {taste.cull_model.highlights.length > 0 && (
                    <div className="flex flex-wrap gap-1">
                      {taste.cull_model.highlights.map((h) => (
                        <span key={h} className="px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-700 border border-indigo-100">{h}</span>
                      ))}
                    </div>
                  )}
                  {(taste.cull_model.can_rollback || taste.cull_model.sample_count > 0 || taste.cull_model.version > 0) && (
                    <div className="flex items-center justify-between pt-0.5">
                      <span className="text-gray-400">{taste.cull_model.version > 0 ? `v${taste.cull_model.version}` : '未启用'}</span>
                      <div className="flex gap-2">
                        {taste.cull_model.can_rollback && (
                          <button
                            disabled={saving || tasteBusy}
                            onClick={() => runTasteAction(() => api.rollbackTaste({ kind: 'cull' }), '已回退选片排序偏好版本')}
                            className="text-blue-700 hover:underline"
                          >回退版本</button>
                        )}
                        {(taste.cull_model.sample_count > 0 || taste.cull_model.version > 0) && (
                          <button
                            disabled={saving || tasteBusy}
                            onClick={() => runTasteAction(() => api.resetTaste({ kind: 'cull' }), '已重置选片排序偏好为默认规则')}
                            className="text-red-600 hover:underline"
                          >重置</button>
                        )}
                      </div>
                    </div>
                  )}
                </div>

                <div className="bg-blue-50/60 border border-blue-100 rounded-lg p-2.5 space-y-2">
                  <div className="font-medium text-blue-900">Lightroom 历史成片 XMP 一键冷启动（只读解析）</div>
                  <div className="flex gap-2">
                    <input
                      value={xmpDir}
                      readOnly={xmpPicker.picking}
                      onChange={(e) => setXmpDir(e.target.value)}
                      placeholder="例如：D:\Photos\Event\Exported"
                      className="flex-1 bg-white border border-gray-200 rounded px-2.5 py-1.5 text-gray-900"
                    />
                    <BrowseButton {...xmpPicker} label="浏览…" />
                  </div>
                  <div className="flex items-center gap-2">
                    <select value={xmpScene} onChange={(e) => setXmpScene(e.target.value)} className="bg-white border border-gray-200 rounded px-2 py-1.5">
                      {Object.entries(sysInfo.scenes).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                    </select>
                    <button
                      disabled={!taste || tasteBusy || xmpPicker.picking || saving}
                      onClick={runXmpSeed}
                      className="px-3 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-700 text-white font-medium"
                    >
                      {tasteBusy ? '解析中…' : '导入 XMP 冷启动'}
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="border-t border-gray-200 pt-4 space-y-2.5">
            <div className="font-medium text-gray-700 flex items-center gap-1.5">从历史样片学习调色风格</div>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <input value={styleName} onChange={(e) => setStyleName(e.target.value)} placeholder="风格名，如：A7M4 礼堂会议" className="bg-white border border-gray-200 rounded px-2.5 py-1.5" />
              <select value={styleScene} onChange={(e) => setStyleScene(e.target.value)} className="bg-white border border-gray-200 rounded px-2.5 py-1.5">
                {Object.entries(sysInfo.scenes).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <label className="bg-white border border-gray-200 rounded p-2 cursor-pointer">
                <div className="text-gray-500 mb-1">必选：你修好的历史成片</div>
                <input type="file" multiple accept=".jpg,.jpeg,.png" onChange={(e) => setFinFiles(e.target.files)} className="w-full" />
              </label>
              <label className="bg-white border border-gray-200 rounded p-2 cursor-pointer">
                <div className="text-gray-500 mb-1">可选：同名原片（配对拟合）</div>
                <input type="file" multiple accept=".jpg,.jpeg,.png" onChange={(e) => setOrigFiles(e.target.files)} className="w-full" />
              </label>
            </div>
            <button onClick={trainStyle} className="px-3.5 py-1.5 text-xs bg-gray-100 hover:bg-gray-200 text-blue-700 border border-blue-200 rounded-lg">
              开始拟合个人风格
            </button>
          </div>
          {msg && <div className="text-xs text-blue-700 bg-blue-50 px-3 py-2 rounded-lg">{msg}</div>}
        </div>
        <div className="flex justify-end gap-2 px-5 py-3.5 bg-gray-100 border-t border-gray-200">
          <button onClick={onClose} className="px-4 py-1.5 text-sm text-gray-700">取消</button>
          <button disabled={saving || picker.picking || tasteBusy} onClick={save} className="px-5 py-1.5 text-sm font-medium bg-blue-600 hover:bg-blue-700 text-white rounded-lg flex items-center gap-1">
            <Check size={15} /> 保存设置
          </button>
        </div>
      </div>
    </Sheet>
  )
}
type ConfirmProps = { busy: boolean; onClose: () => void; onConfirm: () => void }

function Confirmation({ title, button, busy, onClose, onConfirm, children }: ConfirmProps & {
  title: string; button: string; children: React.ReactNode
}) {
  return <Sheet onClose={() => { if (!busy) onClose() }}>
    <div className="confirmation">
      <h3 id="sheet-title">{title}</h3>
      <div>{children}</div>
      <footer className="flex justify-end gap-2">
        <button disabled={busy} onClick={onClose}>取消</button>
        <button disabled={busy} onClick={onConfirm}>{busy ? '处理中…' : button}</button>
      </footer>
    </div>
  </Sheet>
}

export function ConfirmRemove({ batch, ...props }: ConfirmProps & { batch: string }) {
  return <Confirmation {...props} title="移除活动" button="确认移除">
    <strong>{batch || '未命名活动'}</strong>
    <p>仅从修图工作台移除该活动记录与本机缓存，绝不删除原片文件，且会保留已学习的个人修图与选片习惯。</p>
    <p>此活动的调整参数与入选标记将一并移除，操作无法撤销。</p>
  </Confirmation>
}
