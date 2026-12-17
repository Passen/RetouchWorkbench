import React, { useCallback, useEffect, useState } from 'react'
import {
  Folder,
  Share,
  HardDrive,
  Images,
  Search,
  Settings,
  GalleryHorizontalEnd,
  X,
  CheckCircle2,
  Loader2,
  FolderOpen,
} from 'lucide-react'
import { api } from './api'
import { EditorialReportView } from './components/EditorialReportView'
import { LibraryView } from './components/LibraryView'
import { ConfirmRemove, ExportModal, ImportModal, SettingsModal } from './components/Modals'
import { ReviewStudio } from './components/ReviewStudio'
import type {
  BatchInfo,
  EditorialReport,
  JobState,
  PhotoSummary,
  SystemInfo,
} from './types'

export default function App() {
  const [sysInfo, setSysInfo] = useState<SystemInfo | null>(null)
  const [view, setView] = useState<'report' | 'library' | 'review'>('report')
  const [returnView, setReturnView] = useState<'report' | 'library'>('report')

  const [reportMode, setReportMode] = useState<'people' | 'segments'>('people')
  const [expandedPick, setExpandedPick] = useState('')
  const [report, setReport] = useState<EditorialReport | null>(null)
  const [photos, setPhotos] = useState<PhotoSummary[]>([])
  const [reviewList, setReviewList] = useState<PhotoSummary[]>([])
  const [counts, setCounts] = useState<Record<string, number>>({})
  const [filterCounts, setFilterCounts] = useState<Record<string, number>>({})
  const [batches, setBatches] = useState<BatchInfo[]>([])

  const [activeBatch, setActiveBatch] = useState('')
  const [activeBucket, setActiveBucket] = useState('all')
  const [activeFilterCategory, setActiveFilterCategory] = useState('')
  const [includeRescued, setIncludeRescued] = useState(false)
  const [reculling, setReculling] = useState(false)
  const [searchInput, setSearchInput] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [reviewIndex, setReviewIndex] = useState(0)

  const [showImport, setShowImport] = useState(false)
  const [showExport, setShowExport] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const [activeJob, setActiveJob] = useState<JobState | null>(null)
  const [toast, setToast] = useState('')
  const saveQueue = React.useRef<Promise<void>>(Promise.resolve())
  const saveReview = React.useRef<(() => Promise<void>) | null>(null)
  useEffect(() => {
    document.title = '修图工作台'
  }, [])
  const [removing, setRemoving] = useState<string | null>(null)
  const [deleting, setDeleting] = useState(false)
  const jobBusy = activeJob?.status === 'running' || activeJob?.status === 'queued'
  const [total, setTotal] = useState(0)
  const [loadingMore, setLoadingMore] = useState(false)
  const listVersion = React.useRef(0)
  const listAbort = React.useRef<AbortController | null>(null)
  const workspace = React.useRef<HTMLDivElement>(null)
  const albumOffset = React.useRef(0)

  const rememberAlbum = () => {
    albumOffset.current = workspace.current?.querySelector('main')?.scrollTop ?? 0
  }
  React.useLayoutEffect(() => {
    if (view === 'review' || !albumOffset.current) return
    const main = workspace.current?.querySelector('main')
    if (main && view === returnView) main.scrollTop = albumOffset.current
    albumOffset.current = 0
  }, [view, returnView])

  const trackJob = (job: JobState) => setActiveJob({ ...job, status: 'queued' })

  const showToast = useCallback((msg: string) => {
    setToast(msg)
    window.setTimeout(() => setToast((cur) => (cur === msg ? '' : cur)), 5000)
  }, [])

  const infoSeq = React.useRef(0)
  const loadSystem = useCallback(async () => {
    const seq = ++infoSeq.current
    const info = await api.getSystemInfo()
    if (seq !== infoSeq.current) return
    setSysInfo(info)
  }, [])

  const batchSeq = React.useRef(0)
  const loadBatches = useCallback(async () => {
    const version = ++batchSeq.current
    const next = await api.listBatches()
    if (version === batchSeq.current) setBatches(next)
  }, [])

  const [revision, refreshView] = React.useReducer((n: number) => n + 1, 0)

  const loadPhotos = useCallback(
    async (offset = 0) => {
      const version = ++listVersion.current
      if (!offset) {
        listAbort.current?.abort()
        listAbort.current = new AbortController()
      }
      const signal = listAbort.current?.signal
      try {
        const p = await api.listPhotos(
          {
            batch: activeBatch,
            bucket: activeBucket,
            filterCategory: activeBucket === 'ai_filtered' ? activeFilterCategory : '',
            includeRescued: activeBucket === 'ai_filtered' ? includeRescued : false,
            q: searchQuery,
            limit: 240,
            offset,
          },
          signal
        )
        if (version !== listVersion.current) return
        setTotal(p.total)
        setPhotos((prev) => (offset ? [...new Map([...prev, ...p.items].map((it) => [it.id, it])).values()] : p.items))
        setCounts(p.counts)
        setFilterCounts(p.filter_counts || {})
      } catch (err: any) {
        if (err?.name === 'AbortError') return
        throw err
      }
    },
    [activeBatch, activeBucket, activeFilterCategory, includeRescued, searchQuery]
  )

  useEffect(() => {
    Promise.all([loadSystem(), loadBatches()]).catch((e) => showToast(e.message))
  }, [loadSystem, loadBatches, showToast])

  useEffect(() => {
    if (!sysInfo || view !== 'library') return
    loadPhotos().catch((e) => showToast(e.message))
    return () => {
      listVersion.current++
      listAbort.current?.abort()
    }
  }, [loadPhotos, sysInfo, view, revision, showToast])

  useEffect(() => {
    if (!sysInfo || view !== 'report') return
    const controller = new AbortController()
    api
      .getEditorialReport(activeBatch, controller.signal)
      .then((rep) => {
        if (!controller.signal.aborted) setReport(rep)
      })
      .catch((e) => {
        if (!controller.signal.aborted) showToast(e.message)
      })
    return () => controller.abort()
  }, [sysInfo, view, activeBatch, revision, showToast])

  const removeAlbum = async () => {
    if (removing === null || deleting) return
    setDeleting(true)
    try {
      await saveQueue.current
      const result = await api.removeBatch(removing)
      setRemoving(null)
      if (activeBatch === removing) setActiveBatch('')
      setReviewList([])
      setReport(null)
      refreshView()
      await Promise.all([loadBatches(), loadSystem()])
      showToast(`已移除 ${result.removed_photos} 张照片的活动记录，原片已保留`)
    } catch (e: any) {
      setRemoving(null)
      showToast(e.message)
    } finally {
      setDeleting(false)
    }
  }

  // Reconnect after a refresh without replacing a job started in this tab.
  useEffect(() => {
    if (!sysInfo) return
    let closed = false
    api
      .listJobs()
      .then((jobs) => {
        const running = jobs.find(
          (job) => ['batch-sync', 'import'].includes(job.kind) && ['queued', 'running'].includes(job.status)
        )
        if (running && !closed) setActiveJob((prev) => prev ?? running)
      })
      .catch(() => {})
    return () => {
      closed = true
    }
  }, [sysInfo])

  // Poll active background job
  useEffect(() => {
    if (!activeJob || ['done', 'failed', 'cancelled'].includes(activeJob.status)) return
    let pending = false
    let stopped = false
    const timer = window.setInterval(async () => {
      if (pending) return
      pending = true
      try {
        const latest = await api.getJob(activeJob.id)
        if (stopped) return
        setActiveJob(latest)
        if (latest.kind === 'batch-sync' && ['cancelled', 'done'].includes(latest.status)) {
          const changed = new Set<string>(latest.result.updated_ids ?? [])
          setReviewList((list) =>
            list.map((p) => {
              if (!changed.has(p.id)) return p
              const url = p.thumb_url.split('?')[0] + '?sync=' + latest.id
              return { ...p, thumb_url: url, edited_thumb_url: url }
            })
          )
          refreshView()
          showToast(
            latest.status === 'cancelled'
              ? `同步已取消，已保留 ${latest.result.synced ?? 0} 张调整`
              : latest.message
          )
        } else if (latest.status === 'done') {
          if (latest.kind === 'import' && latest.result?.batch_name) {
            setActiveBatch(latest.result.batch_name)
            setView('report')
          }
          if (latest.kind !== 'export') {
            refreshView()
            await Promise.all([loadSystem(), latest.kind === 'import' && loadBatches()])
          }
          showToast(latest.result?.errors?.[0] || latest.message || '后台任务已完成')
          if (latest.result?.failed || latest.kind === 'import') setActiveJob(null)
        } else if (latest.status === 'failed') {
          showToast(`任务失败：${latest.error || latest.message}`)
        }
      } catch {
        /* retry a transient polling failure */
      } finally {
        pending = false
      }
    }, 600)
    return () => {
      stopped = true
      window.clearInterval(timer)
    }
  }, [activeJob, loadBatches, loadSystem, showToast])

  const handleQuickPick = async (photo: PhotoSummary, pick: '' | 'P' | 'X') => {
    const updated = await api.patchPhoto(photo.id, { pick })
    setPhotos((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
    if (pick === 'P' && photo.ai_filtered) {
      showToast(`已将 ${photo.file_name} 恢复为入选照片`)
    }
    refreshView()
  }

  const handleAcceptAllInSegment = async (segPhotos: PhotoSummary[]) => {
    for (const p of segPhotos) {
      if (p.pick !== 'P') {
        await api.patchPhoto(p.id, { pick: 'P' })
      }
    }
    refreshView()
    showToast(`已将该环节 ${segPhotos.length} 张推荐图全部标为入选`)
  }

  const handleRecull = async () => {
    setReculling(true)
    try {
      const res = await api.recullPhotos()
      refreshView()
      showToast(`已按最新规则重评 ${res.updated} 张照片，已筛除 ${res.ai_filtered} 张`)
    } finally {
      setReculling(false)
    }
  }

  const handleRunVlm = async () => {
    try {
      const job = await api.startVlmAnalyze(activeBatch, false)
      trackJob(job)
    } catch (e: any) {
      showToast(e.message)
      setShowSettings(true)
    }
  }

  const reviewing = view === 'review'
  const selectBatch = (batch: string) => {
    setActiveBatch(batch)
  }
  const brand = (
    <div className="brand">
      <svg width="32" height="32" viewBox="0 0 36 36" fill="none" aria-hidden>
        <rect x="2" y="8" width="26" height="24" rx="6" transform="rotate(-11 2 8)" fill="#80c3f2" />
        <rect x="7" y="7" width="27" height="25" rx="6.5" fill="#1673de" stroke="white" strokeWidth="1.8" />
        <circle cx="25" cy="15" r="3" fill="#ffda7c" />
        <path d="M11 24.5 16.5 17 23 24.5Z" fill="white" />
        <path d="M19 24.5 25 19 30 24.5Z" fill="#a5e4fd" />
      </svg>
      <span>修图工作台</span>
    </div>
  )

  return (
    <div className={'studio' + (reviewing ? ' reviewing' : '')}>
      {!reviewing && (
        <aside className="sidebar">
          {brand}
          <nav aria-label="工作区">
            <button aria-current={view === 'report' ? 'page' : undefined} onClick={() => setView('report')}>
              <GalleryHorizontalEnd />
              精选
            </button>
            <button aria-current={view === 'library' ? 'page' : undefined} onClick={() => setView('library')}>
              <Images />
              图库
            </button>
          </nav>
          <div className="rail-content">
            <section className="rail-group">
              <h2>活动相簿</h2>
              <div className="rail-list">
                <button aria-pressed={!activeBatch} onClick={() => selectBatch('')}>
                  <Folder />
                  <span>全部活动</span>
                  <small>{batches.reduce((sum, b) => sum + b.count, 0)}</small>
                </button>
                {batches.map((b) => (
                  <div className="album-row" key={b.batch_name}>
                    <button
                      title={b.batch_name}
                      aria-pressed={activeBatch === b.batch_name}
                      onClick={() => selectBatch(b.batch_name)}
                    >
                      <Folder />
                      <span>{b.batch_name || '未命名活动'}</span>
                      <small>{b.count}</small>
                    </button>
                    <button
                      className="album-remove"
                      aria-label={'移除活动 ' + b.batch_name}
                      disabled={jobBusy}
                      title="从修图工作台移除"
                      onClick={() => setRemoving(b.batch_name)}
                    >
                      <X />
                    </button>
                  </div>
                ))}
              </div>
            </section>
          </div>
          <div className="rail-foot">
            <HardDrive size={16} />
            <span>修图工作台 · {sysInfo?.library_stats.photo_count ?? 0} 张照片</span>
          </div>
        </aside>
      )}

      <div className="workspace" ref={workspace}>
        <header className="studio-toolbar">
          {reviewing && brand}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              setSearchQuery(searchInput.trim())
              setView('library')
            }}
            role="search"
            className="studio-search"
          >
            <Search size={17} />
            <input
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="搜索活动、文件名、日期或标签"
              aria-label="搜索图库"
            />
            {(searchInput || searchQuery) && (
              <button
                type="button"
                onClick={() => {
                  setSearchInput('')
                  setSearchQuery('')
                }}
                aria-label="清空搜索"
              >
                <X size={13} />
              </button>
            )}
          </form>

          <div className="toolbar-actions">
            <button onClick={() => setShowImport(true)} className="control secondary">
              <FolderOpen size={16} /> 打开文件夹
            </button>
            <button
              onClick={async () => {
                try {
                  if (view === 'review') await saveReview.current?.()
                  setShowExport(true)
                } catch (e: any) {
                  showToast(e.message)
                }
              }}
              className="control primary"
            >
              <Share size={16} /> {view === 'review' ? '另存本张' : '成片另存'}
            </button>
            <button
              onClick={async () => {
                try {
                  await saveReview.current?.()
                  await saveQueue.current
                  setShowSettings(true)
                } catch (e: any) {
                  showToast(e.message)
                }
              }}
              title="设置"
              className="icon-control"
              aria-label="设置"
            >
              <Settings size={19} />
            </button>
          </div>
        </header>

        {view === 'report' && (
          <EditorialReportView
            report={report}
            mode={reportMode}
            onMode={setReportMode}
            expanded={expandedPick}
            onExpand={setExpandedPick}
            activeBatch={activeBatch}
            sysInfo={sysInfo}
            onOpenImport={() => setShowImport(true)}
            onOpenSettings={() => setShowSettings(true)}
            onRunVlm={handleRunVlm}
            onStartCuratedReview={(list, startIdx = 0) => {
              if (!list.length) return
              rememberAlbum()
              setReviewList(list)
              setReviewIndex(startIdx)
              setReturnView('report')
              setView('review')
            }}
            onJumpWasteCategory={(cat) => {
              setSearchQuery('')
              setSearchInput('')
              setActiveBucket('ai_filtered')
              setActiveFilterCategory(cat)
              setView('library')
            }}
            onQuickPick={handleQuickPick}
            onAcceptAllInSegment={handleAcceptAllInSegment}
          />
        )}

        {view === 'library' && (
          <LibraryView
            total={total}
            loadingMore={loadingMore}
            onMore={async () => {
              setLoadingMore(true)
              try {
                await loadPhotos(photos.length)
              } catch (e: any) {
                showToast(e.message)
              } finally {
                setLoadingMore(false)
              }
            }}
            photos={photos}
            counts={counts}
            filterCounts={filterCounts}
            filterCategories={sysInfo?.filter_categories || {}}
            batches={batches}
            activeBatch={activeBatch}
            activeBucket={activeBucket}
            activeFilterCategory={activeFilterCategory}
            includeRescued={includeRescued}
            reculling={reculling}
            onSelectBucket={(b) => {
              setActiveBucket(b)
              if (b !== 'ai_filtered') setActiveFilterCategory('')
            }}
            onSelectFilterCategory={setActiveFilterCategory}
            onToggleIncludeRescued={setIncludeRescued}
            onRecull={handleRecull}
            onOpenReview={(i) => {
              rememberAlbum()
              setReviewList(photos)
              setReviewIndex(i)
              setReturnView('library')
              setView('review')
            }}
            onQuickPick={handleQuickPick}
            onOpenImport={() => setShowImport(true)}
          />
        )}

        {view === 'review' && sysInfo && reviewList[reviewIndex] && (
          <ReviewStudio
            photos={reviewList}
            idx={reviewIndex}
            setIdx={setReviewIndex}
            saveReview={saveReview}
            activeJob={activeJob}
            onJobStarted={trackJob}
            saveQueue={saveQueue}
            suspended={showImport || showExport || showSettings}
            sysInfo={sysInfo}
            onBack={() => {
              setView(returnView)
              if (returnView === 'report') refreshView()
            }}
            onPhotoUpdated={(updated) => {
              setReviewList((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
              setPhotos((prev) => prev.map((p) => (p.id === updated.id ? updated : p)))
            }}
            onToast={showToast}
          />
        )}

        <footer className="status-bar" role="status">
          <div className="flex items-center gap-3 min-w-0">
            {activeJob && ['queued', 'running'].includes(activeJob.status) ? (
              <div className="flex min-w-0 items-center gap-2 text-blue-700">
                <Loader2 size={12} className="animate-spin" />
                <span className="truncate">{activeJob.message}</span>
                <div
                  role="progressbar"
                  aria-label="后台任务进度"
                  aria-valuenow={Math.round(activeJob.progress * 100)}
                  className="w-28 shrink-0 h-1.5 bg-gray-200 rounded-full overflow-hidden"
                >
                  <div
                    className="h-full bg-blue-600 transition-all"
                    style={{ width: `${Math.round(activeJob.progress * 100)}%` }}
                  />
                </div>
                <button
                  onClick={() => api.cancelJob(activeJob.id).catch((e) => showToast(e.message))}
                  className="shrink-0 text-red-700 hover:underline"
                >
                  取消
                </button>
              </div>
            ) : toast ? (
              <span className="text-blue-700 truncate" title={toast}>
                {toast}
              </span>
            ) : activeJob?.status === 'done' && activeJob.result?.output_dir ? (
              <div className="flex items-center gap-2 text-blue-700">
                <CheckCircle2 size={12} />
                <span>已导出 {activeJob.result.exported} 份成片</span>
                <button
                  onClick={() => api.openFolder(activeJob.result.output_dir)}
                  className="underline flex items-center gap-1 text-blue-700"
                >
                  <FolderOpen size={11} /> 打开导出目录
                </button>
              </div>
            ) : (
              <span className="truncate">
                {reviewing
                  ? '← → 切换照片　 P 入选　 X 淘汰　 1–5 评分　 R 复核'
                  : '原片保留在原位置，调整自动保存在本机'}
              </span>
            )}
          </div>

          {sysInfo && <span className="shrink-0">{sysInfo.library_stats.photo_count} 张照片</span>}
        </footer>
      </div>

      {removing !== null && (
        <ConfirmRemove batch={removing} busy={deleting} onClose={() => setRemoving(null)} onConfirm={removeAlbum} />
      )}
      {showImport && sysInfo && (
        <ImportModal sysInfo={sysInfo} onClose={() => setShowImport(false)} onJobStarted={trackJob} />
      )}
      {showExport && (
        <ExportModal
          single={view === 'review' ? reviewList[reviewIndex] : null}
          query={view === 'library' ? searchQuery : ''}
          activeBatch={activeBatch}
          onClose={() => setShowExport(false)}
          onJobStarted={trackJob}
        />
      )}
      {showSettings && sysInfo && (
        <SettingsModal
          sysInfo={sysInfo}
          onClose={() => setShowSettings(false)}
          onTasteChanged={refreshView}
          onSaved={async () => {
            refreshView()
            await Promise.all([loadSystem(), loadBatches()])
            showToast('设置已保存')
          }}
        />
      )}
    </div>
  )
}
