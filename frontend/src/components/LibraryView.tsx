import React from 'react'
import { FolderPlus, RefreshCw } from 'lucide-react'
import { EmptyAlbum, PhotoGrid } from './PhotoGrid'
import type { BatchInfo, PhotoSummary } from '../types'

interface LibraryViewProps {
  total: number
  loadingMore: boolean
  onMore: () => void
  photos: PhotoSummary[]
  counts: Record<string, number>
  filterCounts: Record<string, number>
  filterCategories: Record<string, string>
  batches: BatchInfo[]
  activeBatch: string
  activeBucket: string
  activeFilterCategory: string
  includeRescued: boolean
  reculling: boolean
  onSelectBucket: (bucket: string) => void
  onSelectFilterCategory: (cat: string) => void
  onToggleIncludeRescued: (v: boolean) => void
  onRecull: () => void
  onOpenReview: (index: number) => void
  onQuickPick: (photo: PhotoSummary, pick: '' | 'P' | 'X') => void
  onOpenImport: () => void
}

const BUCKETS = [
  { key: 'all', label: '全部' },
  { key: 'best', label: '推荐' },
  { key: 'ai_filtered', label: '已筛除' },
  { key: 'burst', label: '连拍组' },
  { key: 'picked', label: '已入选' },
  { key: 'unreviewed', label: '待复核' },
  { key: 'rejected', label: '已淘汰' },
]

export const LibraryView: React.FC<LibraryViewProps> = ({
  total,
  loadingMore,
  onMore,
  photos,
  counts,
  filterCounts,
  filterCategories,
  batches,
  activeBatch,
  activeBucket,
  activeFilterCategory,
  includeRescued,
  reculling,
  onSelectBucket,
  onSelectFilterCategory,
  onToggleIncludeRescued,
  onRecull,
  onOpenReview,
  onQuickPick,
  onOpenImport,
}) => {
  const isFilteredView = activeBucket === 'ai_filtered'

  if (!batches.length && !photos.length) {
    return (
      <EmptyAlbum
        title="打开本地照片"
        hint="直接读取 JPG 或同名 RAW 与 JPG，原片保留在原位置，调整保存在本机。"
      >
        <button className="control primary" onClick={onOpenImport}>
          <FolderPlus size={16} />
          打开本地文件夹
        </button>
      </EmptyAlbum>
    )
  }

  const heading = activeBatch || '所有照片'

  return (
    <main className="album-scroll" key={activeBatch + activeBucket + activeFilterCategory}>
      <div className="page-heading">
        <div className="min-w-0">
          <h1 title={heading}>{heading}</h1>
          <div className="page-meta">
            <span>{total.toLocaleString()} 张照片</span>
            <span>本地图库</span>
          </div>
        </div>
        <div className="page-actions">
          <button
            disabled={reculling}
            className="control subtle"
            onClick={onRecull}
            title="根据最新筛选设置重新评估全部照片"
          >
            <RefreshCw size={15} className={reculling ? 'animate-spin' : ''} />
            {reculling ? '正在评估…' : '重新评估'}
          </button>
        </div>
      </div>
      <div className="category-tabs" role="group" aria-label="按选片状态筛选">
        {BUCKETS.map(({ key, label }) => (
          <button key={key} aria-pressed={activeBucket === key} onClick={() => onSelectBucket(key)}>
            {label}
            <span>{counts[key] ?? 0}</span>
          </button>
        ))}
      </div>
      {isFilteredView && (
        <div className="reasons">
          <button aria-pressed={!activeFilterCategory} onClick={() => onSelectFilterCategory('')}>
            全部原因
          </button>
          {Object.entries(filterCategories).map(([key, label]) => (
            <button key={key} aria-pressed={activeFilterCategory === key} onClick={() => onSelectFilterCategory(key)}>
              {label} {filterCounts[key] ?? 0}
            </button>
          ))}
          <label>
            <input
              type="checkbox"
              checked={includeRescued}
              onChange={(e) => onToggleIncludeRescued(e.target.checked)}
            />
            包含已恢复入选
          </label>
        </div>
      )}
      {photos.length === 0 ? (
        <EmptyAlbum title="没有符合条件的照片" hint="尝试切换活动或清除搜索词。" />
      ) : (
        <>
          <PhotoGrid
            photos={photos}
            filtered={isFilteredView}
            onOpen={onOpenReview}
            onPick={onQuickPick}
          />
          {photos.length < total && (
            <button onClick={onMore} disabled={loadingMore} className="control more">
              {loadingMore ? '加载中…' : `继续加载 · 已显示 ${photos.length} / ${total} 张`}
            </button>
          )}
        </>
      )}
    </main>
  )
}
