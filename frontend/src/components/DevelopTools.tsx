import React, { useEffect, useRef, useState } from 'react'
import type { Recipe } from '../types'

export type Frame = Pick<Recipe, 'crop_x' | 'crop_y' | 'crop_w' | 'crop_h'>
export const fullFrame: Frame = { crop_x: 0, crop_y: 0, crop_w: 1, crop_h: 1 }
export const frameOf = ({ crop_x, crop_y, crop_w, crop_h }: Frame): Frame =>
  ({ crop_x, crop_y, crop_w, crop_h })

export const modules = {
  '光影曝光': ['process', 'exposure', 'highlights', 'shadows', 'whites', 'blacks', 'contrast', 'midtones'],
  '白平衡色彩': ['warmth', 'tint', 'vibrance', 'saturation', 'reds'],
  '质感与锐化': ['texture', 'clarity', 'sharpness', 'sharpen_mask', 'denoise'],
  '构图透视与裁剪': ['turn', 'straighten', 'perspective_x', 'perspective_y', 'crop_x', 'crop_y', 'crop_w', 'crop_h'],
  '人像精修': ['face_lift', 'skin_smooth', 'portrait_glow', 'eye_bright', 'de_shine', 'subject_pop', 'bg_dim'],
} satisfies Record<string, (keyof Recipe)[]>

export function Histogram({ frame }: { frame: { image: HTMLImageElement } | null }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [clips, setClips] = useState([0, 0])
  useEffect(() => {
    const image = frame?.image
    if (!image?.naturalWidth || !canvas.current) return
    const ctx = canvas.current.getContext('2d')
    const source = document.createElement('canvas')
    const scale = Math.min(1, 600 / Math.max(image.naturalWidth, image.naturalHeight))
    source.width = Math.max(1, Math.round(image.naturalWidth * scale))
    source.height = Math.max(1, Math.round(image.naturalHeight * scale))
    const src = source.getContext('2d')
    if (!src || !ctx) return
    src.drawImage(image, 0, 0, source.width, source.height)
    const pix = src.getImageData(0, 0, source.width, source.height).data
    const bins = Array.from({ length: 4 }, () => new Uint32Array(256))
    let black = 0, white = 0
    for (let i = 0; i < pix.length; i += 4) {
      const r = pix[i], g = pix[i + 1], b = pix[i + 2]
      bins[0][r]++
      bins[1][g]++
      bins[2][b]++
      bins[3][(54 * r + 183 * g + 19 * b + 128) >> 8]++
      if (Math.max(r,g,b) <= 2) black++
      if (Math.max(r,g,b) >= 253) white++
    }
    setClips([black * 400 / pix.length, white * 400 / pix.length])
    const peaks = bins.map(b => Math.max(...b))
    const ceiling = Math.log1p(Math.max(...peaks))
    ctx.clearRect(0, 0, 512, 124)
    ;['#ec526975', '#18a87570', '#297cec78', '#34405448'].forEach((color, channel) => {
      ctx.fillStyle = color
      ctx.beginPath()
      ctx.moveTo(0, 124)
      bins[channel].forEach((v, i) => ctx.lineTo(2*i+1, 124-118*Math.log1p(v)/ceiling))
      ctx.lineTo(512, 124)
      ctx.fill()
    })
  }, [frame])
  return <div className="histogram">
    <canvas width="512" height="124" ref={canvas} aria-label="RGB 与亮度直方图" />
    {['暗部死黑', '高光溢出'].map((label,i) =>
      <span key={label} data-active={clips[i] > .1} title={label + ' ' + clips[i].toFixed(2) + '%'} />)}
  </div>
}

const bound = (v: number, max: number, min = 0) => Math.min(max, Math.max(min, v))

export function fitRatio(f: Frame, ratio: number): Frame {
  if (!ratio) return f
  const w = Math.min(f.crop_w, f.crop_h * ratio)
  const h = w / ratio
  return { crop_x: f.crop_x + (f.crop_w - w)/2, crop_y: f.crop_y + (f.crop_h - h)/2, crop_w: w, crop_h: h }
}

function resize(f: Frame, handle: string, dx: number, dy: number, ratio: number): Frame {
  const { crop_x: x, crop_y: y, crop_w: w, crop_h: h } = f
  if (!handle) return { ...f, crop_x: bound(x + dx, 1-w), crop_y: bound(y + dy, 1-h) }
  const sx = handle.includes('w') ? -1 : handle.includes('e') ? 1 : 0
  const sy = handle.includes('n') ? -1 : handle.includes('s') ? 1 : 0
  const ax = x + (1-sx)*w/2, ay = y + (1-sy)*h/2
  const maxW = sx === 0 ? 2*Math.min(ax, 1-ax) : sx < 0 ? ax : 1-ax
  const maxH = sy === 0 ? 2*Math.min(ay, 1-ay) : sy < 0 ? ay : 1-ay
  let nw = bound(w + dx * sx, maxW, .05)
  let nh = bound(h + dy * sy, maxH, .05)
  if (ratio) {
    const width = !sx || (sy && Math.abs(dy)*ratio > Math.abs(dx)) ? nh*ratio : nw
    nw = bound(width, Math.min(maxW, maxH*ratio), Math.max(.05, .05*ratio))
    nh = nw / ratio
  }
  return { crop_x: Math.max(0,ax-(1-sx)*nw/2), crop_y: Math.max(0,ay-(1-sy)*nh/2), crop_w: nw, crop_h: nh }
}

export function CropOverlay({ frame, ratio, onChange }: {
  frame: Frame; ratio: number; onChange: (f: Frame) => void
}) {
  const root = useRef<HTMLDivElement>(null)
  const drag = useRef<{ handle: string; x: number; y: number; initial: Frame } | null>(null)
  return <div className="crop-overlay" ref={root} onPointerMove={e => {
    const d = drag.current
    if (!d || !root.current) return
    const rect = root.current.getBoundingClientRect()
    onChange(resize(d.initial, d.handle, (e.clientX-d.x)/rect.width, (e.clientY-d.y)/rect.height, ratio))
  }} onLostPointerCapture={() => { drag.current = null }}>
    <div className="crop-window" style={{
      left: frame.crop_x*100+'%', top: frame.crop_y*100+'%',
      width: frame.crop_w*100+'%', height: frame.crop_h*100+'%',
    }} onPointerDown={e => {
      if (e.button !== 0) return
      e.preventDefault()
      drag.current = { initial: frame, x: e.clientX, y: e.clientY, handle: (e.target as HTMLElement).dataset.handle || '' }
      e.currentTarget.setPointerCapture(e.pointerId)
    }}>
      {['nw','n','ne','e','se','s','sw','w'].map(key =>
        <span key={key} data-handle={key} style={{
          cursor: key+'-resize', left: key.includes('w') ? 0 : key.includes('e') ? '100%' : '50%',
          top: key.includes('n') ? 0 : key.includes('s') ? '100%' : '50%',
        }}/>)}
    </div>
  </div>
}
