import React from 'react'
import { Check, Flag, Layers, RotateCcw, Star, X } from 'lucide-react'
import type { PhotoSummary } from '../types'

type GridProps = {
  photos: PhotoSummary[]
  curated?: boolean
  filtered?: boolean
  onOpen: (index: number) => void
  onPick: (photo: PhotoSummary, pick: '' | 'P' | 'X') => void
}

export function PhotoGrid({ photos, curated, filtered, onOpen, onPick }: GridProps) {
  return (
    <div className="photo-grid">
      {photos.map((photo, index) => {
        const picked = photo.pick === 'P'
        const rejected = photo.pick === 'X'
        const flags = [...photo.cull_flags]
        if (photo.filter_categories.includes('burst_dup')) flags.push('连拍非最佳')
        const score = curated ? photo.aesthetic_score : photo.cull_score
        const people = photo.person_names.join('、')
        const cover = curated && photo.publish_tier === 'hero'
        const status = picked
          ? '已入选'
          : rejected
          ? '已淘汰'
          : photo.ai_filtered
          ? '已筛除'
          : cover
          ? '封面推荐'
          : photo.is_burst_best
          ? '推荐'
          : ''
        const detail = [photo.file_name, status, people, flags.join('、'), photo.ai_comment, score + ' 分']
          .filter(Boolean)
          .join('\n')
        return (
          <article key={photo.id} className="photo-tile" data-pick={photo.pick}>
            <div className="photo-frame">
              <button className="photo-open" type="button" onClick={() => onOpen(index)} title={detail}>
                <img
                  src={photo.thumb_url}
                  alt={photo.file_name}
                  loading="lazy"
                  decoding="async"
                  className={photo.height > 0 && Math.abs(photo.width / photo.height - 1.5) > 0.08 ? 'uncropped' : ''}
                />
              </button>
              {picked && (
                <span className="pick-mark" title="已入选">
                  <Check size={13} strokeWidth={3} />
                </span>
              )}
              {rejected && (
                <span className="pick-mark rejected" title="已淘汰">
                  <X size={13} strokeWidth={3} />
                </span>
              )}
              <div className="tile-actions">
                <button
                  title={picked ? '取消入选' : '标为入选'}
                  aria-pressed={picked}
                  onClick={() => onPick(photo, picked ? '' : 'P')}
                >
                  <Check size={16} />
                </button>
                <button
                  title={rejected ? '撤销淘汰' : '淘汰'}
                  aria-pressed={rejected}
                  onClick={() => onPick(photo, rejected ? '' : 'X')}
                >
                  <X size={16} />
                </button>
              </div>
              <div className="tile-info">
                {photo.has_raw && <span>RAW</span>}
                {photo.burst_group_id > 0 && (
                  <span>
                    <Layers size={12} /> {photo.burst_group_id}
                  </span>
                )}
                <span>{score} 分</span>
              </div>
            </div>
            <div className="photo-caption" title={detail}>
              {cover && <Flag size={12} className="cover-flag" fill="currentColor" aria-label="封面推荐" />}
              <span className="truncate">{photo.file_name}</span>
              {photo.stars > 0 && (
                <span className="star-count">
                  <Star size={11} fill="currentColor" />
                  {photo.stars}
                </span>
              )}
              {filtered && !picked ? (
                <button className="restore" onClick={() => onPick(photo, 'P')}>
                  <RotateCcw size={12} />
                  恢复入选
                </button>
              ) : (
                <span className={'tile-note truncate' + (photo.ai_filtered && !picked ? ' caution' : '')}>
                  {photo.ai_filtered && !picked ? flags[0] || '已筛除' : people}
                </span>
              )}
            </div>
            {filtered && flags.length > 0 && (
              <p className="filter-reason" title={flags.join('、')}>
                {flags.join(' · ')}
              </p>
            )}
          </article>
        )
      })}
    </div>
  )
}

export function EmptyAlbum({ title, hint, children }: { title: string; hint: string; children?: React.ReactNode }) {
  return (
    <div className="empty-album">
      <div className="empty-illustration" aria-hidden>
        <svg viewBox="0 0 136 101" fill="none">
          <rect x="13" y="26" width="89" height="64" rx="7" transform="rotate(-13 13 26)" fill="#fff" stroke="#d8dce3" />
          <rect x="18" y="29" width="80" height="53" rx="4" transform="rotate(-13 18 29)" fill="#ffe2b9" />
          <g transform="rotate(7 79 53)">
            <rect x="31" y="16" width="93" height="70" rx="7" fill="white" stroke="#d6dce5" />
            <rect x="36" y="21" width="83" height="56" rx="4" fill="#cce4ff" />
            <circle cx="94" cy="38" r="7" fill="#fffefa" />
            <path d="M36 61 64 36 Q66 34 69 37L106 77H40Q36 77 36 73Z" fill="#7fb1ee" />
            <path d="M36 69 61 59 Q70 55 78 61L88 67 100 57 Q106 52 112 56L119 60V73Q119 77 115 77H40Q36 77 36 73Z" fill="#427dd4" />
          </g>
        </svg>
      </div>
      <h2>{title}</h2>
      <p>{hint}</p>
      {children}
    </div>
  )
}
