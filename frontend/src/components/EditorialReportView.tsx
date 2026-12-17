import React from 'react'
import { Check, CheckCheck, ChevronRight, FolderPlus, Play, SlidersHorizontal } from 'lucide-react'
import { EmptyAlbum, PhotoGrid } from './PhotoGrid'
import type { EditorialReport, PhotoSummary, SystemInfo } from '../types'

interface EditorialReportViewProps {
  report: EditorialReport | null
  mode: 'people' | 'segments'
  onMode: (mode: 'people' | 'segments') => void
  expanded: string
  onExpand: (id: string) => void
  activeBatch: string
  sysInfo: SystemInfo | null
  onOpenImport: () => void
  onOpenSettings: () => void
  onRunVlm: () => void
  onStartCuratedReview: (photos: PhotoSummary[], startIndex?: number) => void
  onJumpWasteCategory: (category: string) => void
  onQuickPick: (photo: PhotoSummary, pick: '' | 'P' | 'X') => void
  onAcceptAllInSegment: (photos: PhotoSummary[]) => void
}

export const EditorialReportView: React.FC<EditorialReportViewProps> = ({
  report, mode, onMode, expanded, onExpand,
  activeBatch,
  sysInfo,
  onOpenImport,
  onOpenSettings,
  onRunVlm,
  onStartCuratedReview,
  onJumpWasteCategory,
  onQuickPick,
  onAcceptAllInSegment,
}) => {
  const filterCategories = sysInfo?.filter_categories || {}
  const vlmReady = Boolean(
    sysInfo?.settings.vlm_enabled && sysInfo.settings.vlm_base_url &&
      sysInfo?.settings.vlm_model &&
      (sysInfo?.settings.vlm_preset === 'ollama' || sysInfo?.settings.vlm_api_key)
  )

  if (!report) return <div className="waiting" role="status">正在读取照片…</div>
  if (!report.summary.total) {
    return (
      <EmptyAlbum title="从一个文件夹开始" hint="选择本机照片，按活动浏览与选片。调整保存在本机，原片留在原位置。">
        <button className="control primary" onClick={onOpenImport}><FolderPlus size={16} />打开本地文件夹</button>
        <button className="link" onClick={onOpenSettings}>查看工作台设置</button>
      </EmptyAlbum>
    )
  }

  const { summary, segments, all_recommended, filter_counts } = report
  const groups = report.person_picks ?? []
  const byPerson = mode === 'people' && groups.length > 0
  const review = byPerson
    ? Array.from(new Map(groups.map(g => [g.primary.id, g.primary])).values())
    : all_recommended
  const reasons = Object.entries(filterCategories).filter(([key]) => filter_counts[key] > 0)
  const order = new Map(all_recommended.map((photo, i) => [photo.id, i]))
  return (
    <main className="album-scroll" key={activeBatch}>
      <div className="page-heading">
        <div className="min-w-0">
          <h1 title={activeBatch}>{activeBatch || '精选照片'}</h1>
          <div className="page-meta">
            <span>共 {summary.total} 张</span><span>推荐 {summary.recommended_count} 张</span>
            <span>封面候选 {summary.hero_count} 张</span>
            {summary.vlm_analyzed_count > 0 && <span>已分析 {summary.vlm_analyzed_count} 张</span>}
          </div>
        </div>
        <div className="page-actions">
          <button className="control subtle" onClick={vlmReady ? onRunVlm : onOpenSettings}>
            <SlidersHorizontal size={15} />{vlmReady ? '候选终评' : '分析设置'}
          </button>
          <button className="control tinted" disabled={!review.length}
            onClick={() => onStartCuratedReview(review, 0)}>
            <Play size={14} fill="currentColor" />开始审片
          </button>
        </div>
      </div>
      {groups.length > 0 && (
        <div className="report-switch" role="group" aria-label="精选视图">
          <button aria-pressed={byPerson} onClick={() => onMode('people')}
            title="单人照按人物保底，会场全景、观众席全景和多人合影各选一组">按人物保底</button>
          <button aria-pressed={!byPerson} onClick={() => onMode('segments')}>按活动环节</button>
        </div>
      )}
      {byPerson && (
        <div className="picks-grid">
          {groups.map(group => {
            const { primary, alternatives, group_id: id } = group
            const open = expanded === id
            const list = [primary, ...alternatives]
            const pickButton = (photo: PhotoSummary) => {
              const picked = photo.pick === 'P'
              return <button className="link pick-action" aria-pressed={picked}
                aria-label={(picked ? '取消入选 ' : '入选 ') + photo.file_name}
                onClick={() => onQuickPick(photo, picked ? '' : 'P')}>
                <Check size={14} />{picked ? '已入选' : '入选'}
              </button>
            }
            return (
              <section className="picks-group" key={id} aria-label={group.label}>
                <div className="picks-heading">
                  {group.kind === 'person' && <img src={group.cover_url} alt="" loading="lazy" />}
                  <h2 className="truncate">{group.label}</h2>
                  <span className="truncate">{!activeBatch && group.batch_name ? group.batch_name + ' · ' : ''}{group.total_photos} 张</span>
                  {alternatives.length > 0 && (
                    <button className="link" aria-expanded={open} aria-controls={'choices-' + id}
                      onClick={() => onExpand(open ? '' : id)}>
                      {open ? '收起' : alternatives.length + ' 张备选'}<ChevronRight size={14} />
                    </button>
                  )}
                </div>
                <button className="pick-image" onClick={() => onStartCuratedReview(list, 0)}
                  title={primary.file_name + ' · 点击审片'}>
                  <img src={primary.thumb_url} alt={primary.file_name} loading="lazy" />
                  <span>主推</span>
                </button>
                <div className="picks-caption">
                  <span className="truncate" title={primary.file_name}>{group.reasons.join(' · ')}</span>
                  {pickButton(primary)}
                </div>
                {open && (
                  <div className="picks-choices" id={'choices-' + id}>
                    {alternatives.map((photo, i) => (
                      <div key={photo.id}>
                        <button className="pick-image" onClick={() => onStartCuratedReview(list, i + 1)}
                          title={[photo.file_name, ...photo.cull_flags].join(' · ')}>
                          <img src={photo.thumb_url} alt={photo.file_name} loading="lazy" />
                          {photo.ai_filtered && photo.pick !== 'P' && <span>待复核</span>}
                        </button>
                        {pickButton(photo)}
                      </div>
                    ))}
                  </div>
                )}
              </section>
            )
          })}
        </div>
      )}
      {!byPerson && segments.map(seg => (
        <section key={seg.segment} className="segment">
          <div className="section-row">
            <h2>{seg.segment}</h2>
            <span>推荐 {seg.recommended_count} / {seg.total_in_segment} 张</span>
            <button className="link" onClick={() => onAcceptAllInSegment(seg.photos)}>
              <CheckCheck size={16} />本组全部入选
            </button>
          </div>
          <PhotoGrid photos={seg.photos} curated onPick={onQuickPick}
            onOpen={i => onStartCuratedReview(all_recommended, order.get(seg.photos[i].id) ?? 0)} />
        </section>
      ))}
      {!byPerson && !segments.length && <p className="quiet py-6">本次没有推荐照片，可到图库查看全部照片或检查筛除原因。</p>}
      <div className="reasons">
        <button className="link" onClick={() => onJumpWasteCategory('')}>已筛除 {summary.filtered_count} 张 <ChevronRight size={14} /></button>
        {reasons.map(([key, label]) => <button key={key} onClick={() => onJumpWasteCategory(key)}>{label} {filter_counts[key]}</button>)}
      </div>
    </main>
  )
}
