// End-to-end Playwright test for Stage 2B self-learning UI & opt-out flow (ephemeral synthetic library).
const assert = require('node:assert/strict')
const path = require('node:path')
const { spawn } = require('node:child_process')
const { chromium } = require('playwright')

const fixture = `
import json, os, tempfile, uvicorn
from pathlib import Path
import cv2, numpy as np
with tempfile.TemporaryDirectory(prefix="rw-taste-ui-") as d:
    root = Path(d)
    cfg = root / "test.json"
    cfg.write_text(json.dumps(dict(library_dir=str(root/"lib"),vlm_enabled=False)),encoding="utf8")
    os.environ["RETOUCH_CONFIG"] = str(cfg)
    from app.main import app
    from app.routers.photos import _ingest_single_pair
    from app.runtime import runtime
    assert runtime.library_dir == root/"lib"
    src = root / "高一教室听课"
    src.mkdir()
    for i in range(2):
        img = np.full((480,720,3), (120,132,145), np.uint8)
        if i == 0:
            cv2.rectangle(img, (40,40), (340,420), (80,95,110), -1)
        else:
            cv2.rectangle(img, (380,40), (680,420), (80,95,110), -1)
        cv2.putText(img,"Class "+str(i),(120,240),cv2.FONT_HERSHEY_SIMPLEX,2,(40,50,60),3)
        original = src / ("photo"+str(i)+".jpg")
        original.write_bytes(cv2.imencode(".jpg",img)[1].tobytes())
        pid,_=_ingest_single_pair(original,None,"高一教室听课",scene="auto",look="natural",strength=1,run_face_scan=False)
        runtime.db.insert_faces(pid,[dict(id="f"+str(i),x=.26,y=.38,w=.09,h=.12,sharpness=90,cluster_id=1)])
    import sys, threading, time
    from app.routers import photos
    original_thumb = photos._refresh_edited_thumb
    def slow_thumb(*args, **kwargs):
        if kwargs.get("suffix", "").startswith("_sync"):
            time.sleep(1.8)
        return original_thumb(*args, **kwargs)
    photos._refresh_edited_thumb = slow_thumb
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
  const server = spawn(pyBin, ['-B', '-X', 'utf8', '-c', fixture], {
    cwd: backend,
    windowsHide: true,
  })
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
    const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } })
    page.setDefaultTimeout(8500)
    const errors = []
    page.on('pageerror', e => errors.push(String(e)))
    page.on('response', r => { if (r.status() >= 400) errors.push([r.status(), r.url()]) })
    await page.route('**/*', rt => rt.request().url().startsWith(url) ? rt.continue() : rt.abort())

    await page.goto(url)
    // Enter ReviewStudio on first photo
    await page.locator('.picks-group .pick-image').first().click()
    await page.waitForFunction(() => document.querySelector('.review-photo')?.naturalWidth > 400)

    const waitPatch = async (fn) => {
      const [resp] = await Promise.all([
        page.waitForResponse(r => r.request().method() === 'PATCH' && r.url().includes('/api/photos/')),
        fn(),
      ])
      assert.ok(resp.ok())
      return resp.json()
    }

    // Adjust exposure slider, mark reviewed (R) -> triggers finalized develop learning
    const exp = page.locator('.adjustment').filter({ hasText: '曝光' }).locator('input[type=range]')
    await waitPatch(() => exp.evaluate(el => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
      set.call(el, '0.45')
      el.dispatchEvent(new Event('input', { bubbles: true }))
    }))
    await waitPatch(() => page.getByRole('button', { name: '标为已复核' }).click())

    // Slow one synthetic thumbnail to exercise the real job/status/cancel endpoints.
    const sync = page.getByRole('button', { name: '同步到同场景照片' })
    const [started] = await Promise.all([
      page.waitForResponse(r => r.url().endsWith('/batch-sync-job')), sync.click(),
    ])
    const job = await started.json()
    assert.equal(job.kind, 'batch-sync')
    await page.getByRole('progressbar', { name: '后台任务进度' }).waitFor()
    await page.getByRole('button', { name: '取消', exact: true }).click()
    await page.getByText('同步已取消，已保留 0 张调整').waitFor()
    const cancelled = await page.request.get(url + '/api/system/jobs/' + job.id)
    assert.equal((await cancelled.json()).status, 'cancelled')
    await sync.click()
    await page.getByText(/已同步 1 张/).waitFor()
    // Verify single-photo exclude toggle works
    const exclBox = page.getByLabel('本张不计入个人习惯')
    await exclBox.scrollIntoViewIfNeeded()
    assert.equal(await exclBox.isChecked(), false)
    await waitPatch(() => exclBox.check())
    assert.equal(await exclBox.isChecked(), true)
    await waitPatch(() => exclBox.uncheck())

    // Move to second photo, edit, mark reviewed so classroom scene has active learned habit
    await Promise.all([
      page.waitForResponse(r => r.request().method() === 'GET' && /\/api\/photos\/[a-f0-9]+(\?|$)/.test(r.url())),
      page.getByRole('button', { name: '下一张' }).click(),
    ])
    await page.waitForFunction(() => document.querySelector('.filmstrip button:nth-child(2)')?.ariaPressed === 'true'
      && document.querySelector('.review-photo')?.naturalWidth > 400)
    await waitPatch(() => exp.evaluate(el => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set
      set.call(el, '0.65')
      el.dispatchEvent(new Event('input', { bubbles: true }))
    }))
    await waitPatch(() => page.getByRole('button', { name: '标为已复核' }).click())

    // Open Settings modal -> verify transparent taste panel shows learned classroom scene & reset works
    await page.getByRole('button', { name: '设置', exact: true }).click()
    const dlg = page.locator('dialog[open]')
    await dlg.getByText('个人审美与习惯（本机自学习）').waitFor()
    await dlg.getByText('已学 1 张').first().waitFor()
    if (process.env.SCREENSHOT) {
      await dlg.getByText('个人审美与习惯（本机自学习）').scrollIntoViewIfNeeded()
      await page.screenshot({ path: process.env.SCREENSHOT })
    }
    await Promise.all([
      page.waitForResponse(r => r.url().includes('/api/taste/reset') && r.ok()),
      dlg.getByRole('button', { name: '重置', exact: true }).first().click(),
    ])
    await dlg.getByText('已重置').waitFor()
    // Save and leave before the debounced slider PATCH has resolved. The server must
    // see the final edit first, even if the next photo is already being displayed.
    await dlg.getByRole('button', { name: '取消', exact: true }).click()
    const order = []
    await page.route('**/api/photos/*', async rt => {
      if (rt.request().method() === 'PATCH' && rt.request().postDataJSON().recipe) {
        await new Promise(resolve => setTimeout(resolve, 180))
      }
      await rt.continue()
    })
    page.on('response', r => {
      if (r.request().method() === 'PATCH' && r.url().includes('/api/photos/')) order.push('patch')
      if (r.url().endsWith('/finalize-learning')) order.push('final')
    })
    await waitPatch(() => page.getByRole('button', { name: '入选', exact: true }).click())
    const done = page.waitForResponse(r => r.url().endsWith('/finalize-learning'))
    await exp.evaluate(el => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, '0.8')
      el.dispatchEvent(new Event('input', { bubbles: true }))
    })
    await page.getByRole('button', { name: '上一张' }).click()
    const final = await done
    assert.equal((await final.json()).learned, true)
    assert.deepEqual(order.slice(-2), ['patch', 'final'])
    const latest = await page.request.get(final.url().replace('/finalize-learning', ''))
    assert.equal((await latest.json()).recipe.exposure, .8)
    await page.getByRole('button', { name: '返回', exact: true }).click()
    await page.getByRole('button', { name: '设置', exact: true }).click()
    await dlg.getByText('已学 1 张').first().waitFor()
    await dlg.getByLabel(/自动进化选片排序/).uncheck()
    await dlg.getByRole('button', { name: '保存设置' }).click()
    await dlg.waitFor({ state: 'hidden' })
    await page.getByRole('button', { name: '设置', exact: true }).click()
    assert.equal(await dlg.getByLabel(/自动进化选片排序/).isChecked(), false)
    assert.equal((await (await page.request.get(url + '/api/taste/summary')).json()).auto_learn_cull, false)
    assert.deepEqual(errors, [])
    console.log('Stage 2B taste UI, opt-out, finalized learning and reset OK')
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
