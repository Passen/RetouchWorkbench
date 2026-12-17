// Run after building frontend/dist. Only an ephemeral, synthetic local album is used.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const { spawn } = require('node:child_process')
const { chromium } = require('playwright')

const fixture = `
import json, os, tempfile, uvicorn
from pathlib import Path
import cv2, numpy as np
with tempfile.TemporaryDirectory(prefix="rw-browser-") as d:
    root = Path(d)
    cfg = root / "test.json"
    cfg.write_text(json.dumps(dict(library_dir=str(root/"lib"),vlm_enabled=False)),encoding="utf8")
    os.environ["RETOUCH_CONFIG"] = str(cfg)
    from app.main import app
    from app.routers.photos import _ingest_single_pair
    from app.runtime import runtime
    assert runtime.library_dir == root/"lib"
    for i in range(2):
        img = np.full((640,960,3), (48,110,171), np.uint8)
        img[20:570,100:920] = (240,247,250)
        cv2.putText(img,"Studio "+str(i),(240,260),cv2.FONT_HERSHEY_SIMPLEX,2,(115,70,28),4)
        original = root / ("photo"+str(i)+".jpg")
        original.write_bytes(cv2.imencode(".jpg",img)[1].tobytes())
        pid,_=_ingest_single_pair(original,None,"Study",scene="auto",look="natural",strength=1,run_face_scan=False)
        runtime.db.insert_faces(pid,[dict(id="f"+str(i),x=.26,y=.38,w=.09,h=.12,sharpness=90,cluster_id=1)])
    import sys, threading
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1",port=0,access_log=False))
    def stop():
        sys.stdin.read()
        server.should_exit=True
    threading.Thread(target=stop,daemon=True).start()
    try:
        server.run()
    finally:
        runtime.db.close()
`

async function run() {
  const backend = path.resolve(__dirname, '../../backend')
  const pyBin = process.env.PYTHON_BIN || path.join(backend, '.venv/Scripts/python.exe')
  const server = spawn(pyBin, ['-B', '-X', 'utf8', '-c', fixture], { cwd: backend, windowsHide: true })
  let browser
  try {
    const url = await new Promise((resolve, reject) => {
      server.stderr.on('data', data => {
        const m = data.toString().match(/http:\/\/127\.0\.0\.1:\d+/)
        if (m) resolve(m[0])
        else if (!data.toString().startsWith('INFO')) console.log(data.toString())
      })
      server.on('exit', code => reject(Error('Server quit ' + code)))
      setTimeout(() => reject(Error('Timeout')), 20000).unref()
    })
    browser = await chromium.launch({ executablePath: process.env.CHROME_PATH, headless: true })
    const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } })
    page.setDefaultTimeout(8500)
    const errors = []
    page.on('pageerror', e => errors.push(String(e)))
    page.on('response', r => { if (r.status() >= 400) errors.push([r.status(), r.url()]) })
    await page.route('**/*', rt => rt.request().url().startsWith(url) ? rt.continue() : rt.abort())
    const btn = name => page.getByRole('button', { name, exact: true })
    const change = async action => {
      const done = page.waitForResponse(r => r.request().method() === 'PATCH' && r.url().includes('/api/photos/'))
      await action()
      const resp = await done
      assert.ok(resp.ok())
      return (await resp.json()).recipe
    }
    await page.goto(url)
    await page.locator('.picks-group .pick-image').first().click()
    await page.waitForFunction(() => document.querySelector('.review-photo')?.naturalWidth > 500)
    await page.waitForFunction(() => document.querySelector('.histogram canvas')?.getContext('2d').getImageData(0, 0, 512, 124).data.some(x => x > 0))
    console.log('Histogram ready')
    assert.equal(await page.title(), '修图工作台')
    assert.equal(await page.getByRole('button', { name: /人脸框|^人物/ }).count(), 0)
    const field = page.getByRole('spinbutton', { name: '曝光 (EV)数值' })
    await field.fill('0.437')
    assert.equal((await change(() => field.press('Enter'))).exposure, 0.45)
    await field.fill('99')
    assert.equal((await change(() => field.blur())).exposure, 2)
    await field.focus()
    assert.equal((await change(() => field.press('ArrowDown'))).exposure, 1.95)
    await field.press('Enter')
    await field.fill('bad')
    await field.blur()
    assert.equal(await field.inputValue(), '+1.95')
    await field.focus()
    for (const key of ['p', 'r', 'x', 'u', '5', 'ArrowRight', 'Escape']) await field.press(key)
    assert.equal(await field.inputValue(), '+1.95')
    assert.equal(await page.locator('.filmstrip button:first-child').getAttribute('aria-pressed'), 'true')
    assert.equal((await change(() => page.getByText('曝光 (EV)', { exact: true }).dblclick())).exposure, 0)

    const range = page.getByRole('slider', { name: '曝光 (EV)' })
    await page.waitForFunction(() => document.querySelector('.review-photo')?.naturalWidth === 960)
    const fullSize = await page.locator('.review-photo').boundingBox()
    const histogram = await page.locator('.histogram canvas').evaluate(canvas => canvas.toDataURL())
    const bounds = await range.boundingBox()
    const move = ratio => page.mouse.move(bounds.x + ratio * bounds.width, bounds.y + bounds.height / 2, { steps: 8 })
    let fast = 0, writes = 0
    page.on('request', req => {
      if (req.method() === 'POST' && req.url().includes('preview?max_side=768&quality=76')) fast++
      if (req.method() === 'PATCH') writes++
    })
    await move(0.25)
    await page.mouse.down()
    await page.waitForFunction(() => document.querySelector('.review-photo')?.naturalWidth === 768)
    const duringDrag = await page.locator('.review-photo').boundingBox()
    assert.ok(Math.abs(fullSize.width - duringDrag.width) < 2, 'Preview changed display size while dragging')
    await page.waitForFunction(before => document.querySelector('.histogram canvas').toDataURL() !== before, histogram)
    const src = await page.locator('.review-photo').getAttribute('src')
    await move(0.78)
    await page.waitForFunction(old => {
      const img = document.querySelector('.review-photo')
      return img?.naturalWidth === 768 && img.src !== old
    }, src)
    assert.ok(fast >= 2)
    assert.equal(writes, 0)
    const hd = page.waitForResponse(r => r.url().includes('preview?max_side=1400&quality=84') && r.request().method() === 'POST')
    await move(0.58)
    await change(() => page.mouse.up())
    await hd
    await page.waitForFunction(() => document.querySelector('.review-photo')?.naturalWidth === 960)
    assert.equal(writes, 1)
    console.log('Numeric input, shortcuts, continuous preview and HD release OK')

    await btn('裁剪').first().click()
    await page.waitForFunction(() => document.querySelector('.crop-fit img')?.naturalWidth > 500)
    assert.equal(await page.locator('[data-handle]').count(), 8)
    await btn('智能建议').click()
    await page.waitForFunction(() => parseFloat(document.querySelector('.crop-window')?.style.width) < 99)
    const shift = async (target, x, y) => {
      const rect = await target.boundingBox()
      const px = rect.x + rect.width / 2, py = rect.y + rect.height / 2
      await page.mouse.move(px, py)
      await page.mouse.down()
      await page.mouse.move(px + x, py + y, { steps: 6 })
      await page.mouse.up()
    }
    await shift(page.locator('[data-handle=se]'), -105, -75)
    await shift(page.locator('.crop-window'), -17, 8)
    const box = await page.locator('.crop-window').boundingBox()
    assert.ok(Math.abs(box.width / box.height - 1.5) < 0.01)
    const edited = await change(() => page.keyboard.press('Enter'))
    assert.ok(edited.crop_w < 0.92 && edited.crop_x >= 0 && edited.crop_x + edited.crop_w <= 1.00001)
    assert.equal((await change(() => page.keyboard.press('Control+z'))).crop_w, 1)
    assert.equal((await change(() => page.keyboard.press('Control+y'))).crop_w, edited.crop_w)
    await btn('裁剪').last().click()
    await page.waitForFunction(() => document.querySelector('.crop-fit img')?.naturalWidth > 500)
    await btn('16:9').click()
    const wide = await page.locator('.crop-window').boundingBox()
    assert.ok(Math.abs(wide.width / wide.height - 16 / 9) < 0.01)
    await btn('还原无裁剪').click()
    assert.equal((await change(() => btn('完成裁剪').click())).crop_w, 1)
    await btn('裁剪').first().click()
    await page.keyboard.press('Escape')
    await page.locator('.crop-overlay').waitFor({ state: 'hidden' })
    console.log('Crop, restore, undo and redo OK')

    await btn('更多调整').click()
    const texture = page.locator('.adjustment').filter({ hasText: '质感' }).locator('input[type=range]')
    await change(() => texture.evaluate(el => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
      for (const n of [22, 35, 60]) { set.call(el, n); el.dispatchEvent(new Event('input', { bubbles: true })) }
    }))
    assert.equal((await change(() => page.keyboard.press('Control+z'))).texture, 10)
    assert.equal((await change(() => page.keyboard.press('Control+Shift+z'))).texture, 60)
    await btn('复制参数').click()
    for (const name of ['光影曝光', '白平衡色彩', '人像精修']) await page.getByLabel(name, { exact: true }).uncheck()
    await btn('复制所选参数').click()
    await btn('下一张').click()
    await page.waitForFunction(() => document.querySelector('.filmstrip button:nth-child(2)')?.ariaPressed === 'true' && document.querySelector('.review-photo')?.naturalWidth > 500)
    const pasted = await change(() => btn('粘贴参数').click())
    assert.equal(pasted.texture, 60)
    assert.equal(pasted.crop_w, 1)
    assert.equal((await change(() => page.keyboard.press('Control+z'))).texture, 10)
    await btn('历史记录').click()
    await change(() => page.locator('.history-list button').first().click())
    await btn('标为已复核').click()
    await btn('已复核').waitFor()
    await page.keyboard.press('Escape')
    await page.locator('.picks-group').first().waitFor()
    console.log('Slider coalescing, history jump, partial paste, return OK')

    const info = await (await page.request.get(url + '/api/system/info?load_engines=false')).json()
    const temp = path.dirname(info.settings.library_dir)
    const originals = () => [0, 1].map(i => fs.readFileSync(path.join(temp, 'photo' + i + '.jpg')))
    const originalBytes = originals()
    await page.getByPlaceholder('搜索活动、文件名、日期或标签').waitFor()
    await btn('成片另存').click()
    assert.equal(await page.getByLabel('原尺寸最高画质 (Q100 · 4:4:4)').isChecked(), true)
    assert.equal(await page.getByLabel('公众号 1920px (Q100 · 4:4:4)').isChecked(), false)
    await page.keyboard.press('Escape')
    await page.locator('.album-row button').first().click()
    await btn('移除活动 Study').click()
    assert.match(await page.locator('dialog').innerText(), /绝不删除原片文件.*保留已学习/)
    await btn('确认移除').click()
    await page.getByText('修图工作台 · 0 张照片').waitFor()
    assert.deepEqual(originals(), originalBytes)
    assert.equal(await page.locator('.album-row').count(), 0)
    assert.deepEqual(errors, [])
    console.log('RetouchWorkbench local navigation, export and safe album removal OK')
  } finally {
    if (browser) await browser.close()
    server.stdin.end()
    const done = new Promise(resolve => server.once('exit', resolve))
    const timer = setTimeout(() => server.kill(), 5000)
    if (server.exitCode === null) await done
    clearTimeout(timer)
  }
}

run().catch(e => { console.error(e); process.exitCode = 1 })
