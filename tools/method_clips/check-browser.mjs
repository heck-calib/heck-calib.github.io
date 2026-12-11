// Exercise the four Method clips on the running static preview. Node 22+.
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const base = process.argv[2] || 'http://127.0.0.1:44329/';
const out = process.argv[3] || '/tmp/heck-method-review';
await fs.mkdir(out, { recursive: true });
const profile = await fs.mkdtemp(path.join(os.tmpdir(), 'heck-method-chrome-'));
const args = ['--headless=new', '--use-angle=swiftshader', '--enable-unsafe-swiftshader',
  '--disable-dev-shm-usage', '--disable-background-networking', '--disable-extensions', '--no-first-run',
  '--incognito', '--disable-component-update', '--password-store=basic', '--no-proxy-server',
  '--disable-features=HttpsUpgrades,UseDnsHttpsSvcbAlpn,FirstPartySets,RelatedWebsiteSets',
  '--remote-debugging-port=0', `--user-data-dir=${profile}`, 'about:blank'];
if (process.env.CHROME_NO_SANDBOX === '1') args.unshift('--no-sandbox');
const chrome = spawn(process.env.CHROME || 'google-chrome', args, { stdio: 'ignore' });
const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
async function poll(fn, message) {
  for (let i = 0; i < 175; i++) {
    const value = await fn();
    if (value) return value;
    await wait(100);
  }
  throw Error(message || 'Timed out');
}
const names = ['motion', 'candidates', 'refine', 'score'];
const sample = {motion: 7.45, candidates: 17.4, refine: 11.45, score: 1.75};
const response = [];
const consoleEvents = [];
const tests = [];
let ws;
try {
  const port = (await poll(() => fs.readFile(path.join(profile, 'DevToolsActivePort'), 'utf8').catch(() => null),
    'Chrome CDP did not start')).split('\n')[0];
  const endpoint = `http://127.0.0.1:${port}`;
  const tab = await poll(async () => (await (await fetch(`${endpoint}/json/list`)).json())
    .find(target => target.type === 'page' && target.url === 'about:blank'), 'No Chrome content tab');
  ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject; });
  let seq = 0;
  const requests = new Map();
  const send = (method, params={}) => new Promise((resolve, reject) => {
    const id = ++seq;
    const timeout = setTimeout(() => { requests.delete(id); reject(Error(`CDP timed out: ${method}`)); }, 20000);
    requests.set(id, {resolve, reject, timeout});
    ws.send(JSON.stringify({id,method,params}));
  });
  ws.onmessage = ({data}) => {
    const msg = JSON.parse(data);
    if (msg.id && requests.has(msg.id)) {
      const pending = requests.get(msg.id);
      requests.delete(msg.id);
      clearTimeout(pending.timeout);
      if (msg.error) pending.reject(Error(JSON.stringify(msg.error)));
      else pending.resolve(msg.result);
    } else if (msg.method === 'Network.responseReceived') {
      const r = msg.params.response;
      response.push({url:r.url, status:r.status, type:r.mimeType});
    } else if (['Log.entryAdded','Runtime.exceptionThrown','Runtime.consoleAPICalled'].includes(msg.method)) {
      consoleEvents.push(msg);
    }
  };
  await Promise.all(['Page.enable','Runtime.enable','Log.enable','Network.enable'].map(method => send(method)));
  await send('Network.setCacheDisabled', {cacheDisabled:true});
  const js = async expression => {
    const r = await send('Runtime.evaluate', {expression,returnByValue:true,awaitPromise:true});
    if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails));
    return r.result.value;
  };
  const selector = id => `document.querySelector('#method section[aria-labelledby="method-${id}"]')`;
  const onVideo = (id, body) => js(`(() => {const s = ${selector(id)}; const v = s.querySelector('video'); ${body}})()`);
  const getVideo = id => onVideo(id, 'return {d:v.duration,t:v.currentTime,paused:v.paused,loop:v.loop,muted:v.muted,inline:v.playsInline,ready:v.readyState,width:v.videoWidth,height:v.videoHeight,error:v.error?.message};');
  const shot = async (name) => {
    const r = await send('Page.captureScreenshot', {format:'png'});
    await fs.writeFile(path.join(out, `${name}.png`), Buffer.from(r.data, 'base64'));
  };
  for (const [tag,width,height] of [['desktop',1280,900],['mobile',390,844]]) {
    await send('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:tag==='mobile'});
    const url = new URL(base);
    url.searchParams.set('method-review', tag);
    assert.equal((await send('Page.navigate',{url:url.href})).errorText, undefined);
    await poll(() => js(`location.search.includes('${tag}') && document.readyState !== 'loading' && document.querySelectorAll('#method h3').length === 4`));
    await poll(() => js(`document.querySelector('#method .loop-fallback')?.naturalWidth > 0 &&
      getComputedStyle(document.querySelector('#method .loop-fallback')).display !== 'none'`), 'pipeline overview missing');
    for (const id of names) {
      await onVideo(id, "v.scrollIntoView({block:'center', behavior:'instant'});");
      const v = await poll(async () => {
        const cur = await getVideo(id);
        return cur.ready >= 2 && !cur.paused && cur.t > .08 && cur;
      }, `${tag}/${id}: did not autoplay once scrolled into view`);
      assert(v.loop && v.muted && v.inline && !v.error, JSON.stringify(v));
      assert(v.width === 1280 && v.height === 720 && v.d >= 6 && v.d <= 22, JSON.stringify(v));
      // Play through a complete end-to-start wrap; no seek is needed, so this
      // also works with the Python server's non-range HTTP implementation.
      await onVideo(id, "s.scrollIntoView({block:'center',behavior:'instant'}); v.playbackRate=2;");
      await poll(async () => { const now=await getVideo(id); return !now.paused && now.t >= sample[id] && now.t <= sample[id]+.6; }, `${tag}/${id}: did not reach the review frame`);
      await shot(`${tag}-${id}`);
      await poll(async () => { const now=await getVideo(id); return !now.paused && now.t > now.d - .65; }, `${tag}/${id}: did not reach the seam`);
      await poll(async () => { const now=await getVideo(id); return !now.paused && now.t > .05 && now.t < 1.4; }, `${tag}/${id}: did not wrap`);
      await onVideo(id, 'v.playbackRate=1;');
      await js('window.scrollTo({top:0,behavior:"instant"});');
      await poll(async () => (await getVideo(id)).paused, `${tag}/${id}: not paused offscreen`);
      tests.push({tag,id,viewport:width,duration:v.d,autoplay:true,wrapped:true,pausedOffscreen:true});
    }
    await js(`document.querySelector('#method-title').scrollIntoView({block:'start',behavior:'instant'});`);
    await wait(250);
    await shot(`${tag}-method-overview`);
  }
  for (const id of names) {
    for (const ext of ['mp4','jpg']) {
      const rx=response.filter(r => new URL(r.url).pathname.endsWith(`/method/${id}.${ext}`));
      assert(rx.some(r=>r.status === 200 || r.status === 206), `No successful HTTP response: ${id}.${ext}`);
      assert(rx.every(r=>r.status < 400), JSON.stringify(rx));
    }
  }
  const errors = consoleEvents.filter(e => e.method==='Runtime.exceptionThrown' ||
      (e.method==='Runtime.consoleAPICalled' && e.params.type==='error') ||
      (e.method==='Log.entryAdded' && e.params.entry.level==='error' &&
        e.params.entry.url?.includes('/static/videos/method/')));
  assert.equal(errors.length, 0, JSON.stringify(errors));
  console.log(JSON.stringify({tests, remainingPlaceholders:[...new Set(response.filter(r=>r.status>=400).map(r=>r.url))]},null,2));
} finally {
  await fs.writeFile(path.join(out,'browser-network.json'), JSON.stringify(response,null,2));
  await fs.writeFile(path.join(out,'browser-console.json'), JSON.stringify(consoleEvents,null,2));
  ws?.close();
  chrome.kill();
}
