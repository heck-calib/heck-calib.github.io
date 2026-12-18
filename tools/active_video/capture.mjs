// Record one method of the Active Configuration Selection viewer, frame by frame.
// Node 22+. Usage: node capture.mjs <base-url> <method> <out-dir> [width height]
//
// The page runs under a virtual clock (performance.now and requestAnimationFrame
// are replaced), so playback is exactly the viewer's 0.5x autoplay at 30 fps no
// matter how slowly headless Chrome renders. Before every screenshot the script
// waits for pending point-cloud fetches and photographs, then redraws at the
// same instant, so no frame shows a half-loaded capture.
//
// Writes <out-dir>/<method>/NNNNN.png plus <out-dir>/<method>.json listing, for
// every frame, the step label the viewer showed.
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const [base, method, out, W = '960', H = '540'] = process.argv.slice(2);
if (!base || !method || !out) throw Error('usage: capture.mjs <base-url> <method> <out-dir> [width height]');
const width = Number(W), height = Number(H);
const FPS = 30, END_HOLD_FRAMES = 105; // the viewer's 3.5 s END_HOLD_MS
const scale = width / 960;
const LABELS = { checkerboard: 'Checkerboard', structured: 'Structured motion', heck: 'HECK (ours)' };
const COLORS = { checkerboard: '#c2802a', structured: '#2f9a6a', heck: '#995bc6' };

const dir = path.join(out, method);
await fs.rm(dir, { recursive: true, force: true });
await fs.mkdir(dir, { recursive: true });
const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'heck-active-chrome-'));
const args = ['--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--disable-dev-shm-usage', '--disable-background-networking', '--disable-extensions', '--no-first-run',
  '--disable-component-update', '--password-store=basic', '--no-proxy-server', '--hide-scrollbars',
  '--disable-features=HttpsUpgrades,UseDnsHttpsSvcbAlpn', '--force-color-profile=srgb',
  '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'];
const chrome = spawn(process.env.CHROME || 'google-chrome', args, { stdio: 'ignore' });
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function poll(fn, message, tries = 600) {
  for (let i = 0; i < tries; i++) {
    const value = await fn();
    if (value) return value;
    await wait(50);
  }
  throw Error(message || 'Timed out');
}

// Installed before any page script runs.
const CLOCK = `(() => {
  let now = 0, queue = [], id = 0;
  performance.now = () => now;
  window.requestAnimationFrame = cb => { queue.push(cb); return ++id; };
  window.cancelAnimationFrame = () => {};
  delete window.IntersectionObserver; // the viewer then starts at once and stays active
  window.__pending = 0;
  window.__loads = 0;
  const realFetch = window.fetch.bind(window);
  window.fetch = (...a) => {
    window.__pending++;
    return realFetch(...a).finally(() => { window.__pending--; window.__loads++; });
  };
  document.addEventListener('load', e => { if (e.target.tagName === 'IMG') window.__loads++; }, true);
  window.__advance = dt => {
    now += dt;
    const q = queue; queue = [];
    for (const cb of q) cb(now);
    return now;
  };
})();`;

const STYLE = `
  html, body { overflow: hidden !important; }
  #calibration .cal-stage { position: fixed !important; left: 0; top: 0; z-index: 99999;
    width: ${width}px !important; height: ${height}px !important; aspect-ratio: auto !important; }
  #calibration .cal-add, #calibration .cal-board { font-size: ${22 * scale}px !important;
    padding: ${9 * scale}px ${14 * scale}px !important; border-radius: ${10 * scale}px !important; }
  #calibration .cal-add { left: ${14 * scale}px !important; top: ${14 * scale}px !important; gap: ${10 * scale}px !important; }
  #calibration .cal-board { right: ${14 * scale}px !important; top: ${14 * scale}px !important; }
  #calibration .cal-board::before { width: ${11 * scale}px; height: ${11 * scale}px; margin-right: ${9 * scale}px; }
  #calibration .cal-off-screen { font-size: ${17 * scale}px !important; }
  .cap-tag { position: absolute; left: ${14 * scale}px; bottom: ${14 * scale}px; z-index: 2;
    background: #fafafaF5; color: #2d2a2c; border-radius: ${10 * scale}px; padding: ${9 * scale}px ${14 * scale}px;
    font: 700 ${23 * scale}px "Avenir Next", "Inter", "Helvetica Neue", Arial, sans-serif; }
  .cap-tag::before { content: ''; display: inline-block; width: ${13 * scale}px; height: ${13 * scale}px;
    border-radius: 50%; margin-right: ${10 * scale}px; vertical-align: ${scale}px; background: ${COLORS[method]}; }
`;

let ws;
try {
  const port = (await poll(() => fs.readFile(path.join(profile, 'DevToolsActivePort'), 'utf8').catch(() => null),
    'Chrome CDP did not start')).split('\n')[0];
  const endpoint = `http://127.0.0.1:${port}`;
  const tab = await poll(async () => (await (await fetch(`${endpoint}/json/list`)).json())
    .find(t => t.type === 'page'), 'No Chrome tab');
  ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let seq = 0;
  const requests = new Map();
  const errors = [];
  const send = (m, params = {}) => new Promise((resolve, reject) => {
    const id = ++seq;
    const timeout = setTimeout(() => { requests.delete(id); reject(Error(`CDP timed out: ${m}`)); }, 60000);
    requests.set(id, { resolve, reject, timeout });
    ws.send(JSON.stringify({ id, method: m, params }));
  });
  ws.onmessage = ({ data }) => {
    const msg = JSON.parse(data);
    if (msg.id && requests.has(msg.id)) {
      const p = requests.get(msg.id);
      requests.delete(msg.id);
      clearTimeout(p.timeout);
      if (msg.error) p.reject(Error(JSON.stringify(msg.error)));
      else p.resolve(msg.result);
    } else if (msg.method === 'Runtime.exceptionThrown' ||
      (msg.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(msg.params.type))) {
      errors.push(JSON.stringify(msg.params).slice(0, 400));
    }
  };
  await Promise.all(['Page.enable', 'Runtime.enable'].map(m => send(m)));
  const js = async expression => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails).slice(0, 800));
    return r.result.value;
  };
  await send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
  await send('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-reduced-motion', value: 'no-preference' }] });
  await send('Page.addScriptToEvaluateOnNewDocument', { source: CLOCK });
  await send('Page.navigate', { url: base });
  await poll(() => js(`document.readyState === 'complete'`), 'page did not load');
  await js(`(() => {
    const s = document.createElement('style'); s.textContent = ${JSON.stringify(STYLE)}; document.head.append(s);
    const tag = document.createElement('div'); tag.className = 'cap-tag'; tag.textContent = ${JSON.stringify(LABELS[method])};
    document.querySelector('#calibration .cal-stage').append(tag);
    window.scrollTo(0, 0);
  })()`);

  // Mount at virtual time 0, then select the method (restarts its playback at step 0).
  await poll(() => js(`window.__advance(0), !document.querySelector('#calibration [data-method="${method}"]').disabled`),
    'viewer did not mount', 1200);
  await js(`document.querySelector('#calibration [data-method="${method}"]').click()`);

  const state = () => js(`(() => {
    const rgb = document.querySelector('#calibration [data-cal="rgb"]');
    return { pending: window.__pending, loads: window.__loads,
      photoWaiting: Boolean(rgb.dataset.requested) && rgb.dataset.ready !== rgb.dataset.requested,
      shown: !document.querySelector('#calibration [data-cal="add-panel"]').hidden,
      label: document.querySelector('#calibration [data-cal="step-label"]').textContent,
      add: document.querySelector('#calibration [data-cal="add"]').textContent };
  })()`);
  // Let loads finish, redrawing at the same instant until nothing new arrives.
  async function settle() {
    let s = await state();
    for (let i = 0; i < 400; i++) {
      if (s.pending || s.photoWaiting || !s.shown) {
        await wait(15);
        await js('window.__advance(0)');
        s = await state();
        continue;
      }
      const before = s.loads;
      await js('window.__advance(0)');
      s = await state();
      if (s.loads === before && !s.pending && !s.photoWaiting) return s;
    }
    throw Error('loads did not settle: ' + JSON.stringify(s));
  }
  async function shoot(n) {
    const r = await send('Page.captureScreenshot', { format: 'png', clip: { x: 0, y: 0, width, height, scale: 1 } });
    await fs.writeFile(path.join(dir, String(n).padStart(5, '0') + '.png'), Buffer.from(r.data, 'base64'));
  }

  const frames = [];
  let s = await settle();
  const last = Number(/of (\d+)/.exec(s.label)[1]);
  await shoot(0);
  frames.push({ label: s.label, add: s.add });
  const dt = 1000 / FPS;
  let n = 1;
  for (;;) {
    await js(`window.__advance(${dt})`);
    s = await settle();
    await shoot(n);
    frames.push({ label: s.label, add: s.add });
    if (n % 100 === 0) console.error(`${method}: frame ${n} ${s.label} ${s.add}`);
    n++;
    if (s.label === `Step ${last} of ${last}` && frames.at(-2).label !== s.label) break;
    if (n > 5000) throw Error('playback did not reach the last step');
  }
  // The final estimate is held for END_HOLD_MS; capture one more frame to confirm it is static.
  await js(`window.__advance(${dt})`);
  await settle();
  await shoot(n);
  frames.push({ label: s.label, add: s.add });
  await fs.writeFile(path.join(out, `${method}.json`),
    JSON.stringify({ method, fps: FPS, width, height, endHoldFrames: END_HOLD_FRAMES, last, frames, errors }, null, 1));
  console.error(`${method}: ${frames.length} frames, ${errors.length} console errors/warnings`);
} finally {
  ws?.close();
  chrome.kill();
  await wait(300);
  await fs.rm(profile, { recursive: true, force: true }).catch(() => {});
}
