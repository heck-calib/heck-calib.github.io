// Tile the three captured methods and an ADD-per-step chart into one looping video.
// Node 22+. Usage: node compose.mjs <stream.json> <capture-dir> <out.mp4> <poster.jpg> [--ffmpeg PATH]
//
// Steps are synchronised: each recorded move ends on the same video frame in all
// three panels. A method whose move is shorter holds its previous capture longer
// before moving, so every panel switches to step k's estimate at the same time.
import { spawnSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

const argv = process.argv.slice(2);
const flag = (name, fallback) => {
  const i = argv.indexOf(name);
  if (i < 0) return fallback;
  return argv.splice(i, 2)[1];
};
const ffmpeg = flag('--ffmpeg', 'ffmpeg');
const crf = flag('--crf', '24');
const [streamPath, capDir, outMp4, outPoster] = argv;
if (!outPoster) throw Error('usage: compose.mjs <stream.json> <capture-dir> <out.mp4> <poster.jpg> [--ffmpeg PATH] [--crf N]');

const ORDER = ['checkerboard', 'structured', 'heck'];
const NAMES = { checkerboard: 'Checkerboard', structured: 'Structured motion', heck: 'HECK (ours)' };
const COLORS = { checkerboard: '#c2802a', structured: '#2f9a6a', heck: '#995bc6' };
const stream = JSON.parse(await fs.readFile(streamPath, 'utf8'));
const caps = {};
for (const m of ORDER) caps[m] = JSON.parse(await fs.readFile(path.join(capDir, `${m}.json`), 'utf8'));
const { width: W, height: H, fps: FPS, endHoldFrames } = caps.heck;
const last = caps.heck.last;
for (const m of ORDER) {
  const c = caps[m];
  if (c.width !== W || c.height !== H || c.fps !== FPS || c.last !== last) throw Error(`${m}: capture settings differ`);
  if (c.errors.length) console.warn(`${m}: ${c.errors.length} console messages during capture`, c.errors.slice(0, 3));
}

// Frame index where each step label first appears.
function boundaries(frames) {
  const b = [];
  frames.forEach((f, i) => {
    const k = Number(/Step (\d+)/.exec(f.label)[1]);
    if (b[k] === undefined) b[k] = i;
  });
  for (let k = 0; k <= last; k++) if (b[k] === undefined) throw Error(`step ${k} never shown`);
  return b;
}
const bounds = Object.fromEntries(ORDER.map(m => [m, boundaries(caps[m].frames)]));

// Build the synchronised timeline: for each output frame, one source frame per method and the chart state.
const timeline = { checkerboard: [], structured: [], heck: [], chart: [] };
for (let k = 0; k < last; k++) {
  const len = Math.max(...ORDER.map(m => bounds[m][k + 1] - bounds[m][k]));
  for (const m of ORDER) {
    const [a, b] = [bounds[m][k], bounds[m][k + 1]];
    for (let i = 0; i < len - (b - a); i++) timeline[m].push(a); // longer hold at the captured step
    for (let i = a; i < b; i++) timeline[m].push(i);
  }
  for (let i = 0; i < len; i++) timeline.chart.push(k);
}
for (let i = 0; i < endHoldFrames; i++) {
  for (const m of ORDER) timeline[m].push(bounds[m][last]);
  timeline.chart.push(last);
}
const total = timeline.chart.length;
console.error(`${total} frames, ${(total / FPS).toFixed(1)} s`);

// The chart reads the measured ADD of each step from the stream, the same values the panels show.
const adds = Object.fromEntries(ORDER.map(m => [m, stream.methods[m].steps.map(s => s.add_cm ?? null)]));
for (const m of ORDER) {
  const k = last;
  const shown = caps[m].frames[bounds[m][k]].add;
  const v = adds[m][k];
  if (v !== null && shown !== (v >= 100 ? `${(v / 100).toFixed(2)} m` : `${v.toFixed(2)} cm`))
    throw Error(`${m}: panel shows ${shown}, stream has ${v}`);
}

const fmt = v => v >= 100 ? `${(v / 100).toFixed(2)} m` : `${v.toFixed(2)} cm`;
function chartSVG(k) {
  const m = { left: 112, right: 40, top: 118, bottom: 158 };
  const pw = W - m.left - m.right, ph = H - m.top - m.bottom;
  const yMin = Math.log10(0.6), yMax = Math.log10(700);
  const x = i => m.left + pw * i / last;
  const y = v => m.top + ph * (yMax - Math.log10(v)) / (yMax - yMin);
  const firstEstimate = Math.min(...ORDER.map(mm => adds[mm].findIndex(v => v !== null)));
  const parts = [];
  parts.push(`<rect width="${W}" height="${H}" fill="#ffffff"/>`);
  parts.push(`<text x="${m.left - 70}" y="58" font-size="30" font-weight="700" fill="#2d2a2c">ADD at each step</text>`);
  parts.push(`<text x="${m.left - 70}" y="88" font-size="22" fill="#6b6570">This placement, log scale</text>`);
  parts.push(`<text x="${W - m.right}" y="58" font-size="30" font-weight="700" fill="#2d2a2c" text-anchor="end">Step ${k} of ${last}</text>`);
  // No-estimate band.
  if (firstEstimate > 0) {
    const x1 = x(firstEstimate - 1) + (x(firstEstimate) - x(firstEstimate - 1)) / 2;
    parts.push(`<rect x="${m.left}" y="${m.top}" width="${x1 - m.left}" height="${ph}" fill="#f4f4f4"/>`);
    parts.push(`<text x="${(m.left + x1) / 2}" y="${m.top + 28}" font-size="20" fill="#8a848d" text-anchor="middle">no estimate yet</text>`);
  }
  for (const [v, label] of [[1, '1 cm'], [2, '2 cm'], [10, '10 cm'], [100, '1 m']]) {
    parts.push(`<line x1="${m.left}" x2="${m.left + pw}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 2 ? '#9a9a9a' : '#e6e6e6'}" stroke-width="${v === 2 ? 2 : 1.5}" ${v === 2 ? 'stroke-dasharray="7 6"' : ''}/>`);
    parts.push(`<text x="${m.left - 12}" y="${y(v) + 6}" font-size="23" fill="#555" text-anchor="end">${label}</text>`);
  }
  for (let i = 0; i <= last; i++) {
    parts.push(`<text x="${x(i)}" y="${m.top + ph + 32}" font-size="22" fill="${i === k ? '#2d2a2c' : '#777'}" font-weight="${i === k ? 700 : 400}" text-anchor="middle">${i}</text>`);
  }
  parts.push(`<line x1="${x(k)}" x2="${x(k)}" y1="${m.top}" y2="${m.top + ph}" stroke="#c9c4cc" stroke-width="2"/>`);
  parts.push(`<text x="${m.left + pw / 2}" y="${m.top + ph + 64}" font-size="22" fill="#555" text-anchor="middle">Calibration step</text>`);
  // Lines up to the current step, ours drawn last.
  for (const mm of ORDER) {
    const pts = adds[mm].map((v, i) => [i, v]).filter(([i, v]) => i <= k && v !== null);
    if (!pts.length) continue;
    const d = pts.map(([i, v], j) => `${j ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
    parts.push(`<path d="${d}" fill="none" stroke="${COLORS[mm]}" stroke-width="${mm === 'heck' ? 4 : 3}" stroke-linejoin="round"/>`);
    for (const [i, v] of pts) parts.push(`<circle cx="${x(i)}" cy="${y(v)}" r="${i === k ? 7 : 5}" fill="${COLORS[mm]}" stroke="#fff" stroke-width="2"/>`);
  }
  // Legend with the current value of each method.
  const ly = H - 40, legendX = [28, 296, 664]; // sized for the longest value, "Structured motion 28.35 cm"
  ORDER.forEach((mm, j) => {
    const lx = legendX[j];
    const v = adds[mm][k];
    parts.push(`<circle cx="${lx + 9}" cy="${ly - 7}" r="8" fill="${COLORS[mm]}"/>`);
    parts.push(`<text x="${lx + 24}" y="${ly}" font-size="21" fill="#2d2a2c"><tspan font-weight="700">${NAMES[mm]}</tspan>` +
      `<tspan fill="#555"> ${v === null ? '—' : fmt(v)}</tspan></text>`);
  });
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"` +
    ` font-family="'Avenir Next', Inter, 'Helvetica Neue', Arial, 'Liberation Sans', sans-serif">` +
    `${parts.join('')}</svg>`;
}

const work = await fs.mkdtemp(path.join(os.tmpdir(), 'heck-active-compose-'));
try {
  // Render each chart state with headless Chrome.
  const chartDir = path.join(work, 'chart');
  await fs.mkdir(chartDir);
  for (let k = 0; k <= last; k++) {
    const html = path.join(work, `chart_${k}.html`);
    await fs.writeFile(html, `<!doctype html><html><body style="margin:0;overflow:hidden">${chartSVG(k)}</body></html>`);
    const profile = await fs.mkdtemp(path.join(work, 'profile-'));
    const r = spawnSync(process.env.CHROME || 'google-chrome', ['--headless=new', '--disable-gpu', '--hide-scrollbars',
      '--password-store=basic', '--no-first-run', '--force-color-profile=srgb', `--user-data-dir=${profile}`,
      `--window-size=${W},${H}`, `--screenshot=${path.join(chartDir, `${k}.png`)}`, `file://${html}`], { stdio: 'pipe' });
    if (r.status !== 0) throw Error(`chart ${k}: ${r.stderr}`);
  }
  // Symlinked, numbered sequences per tile.
  const seqDir = {};
  for (const tile of [...ORDER, 'chart']) {
    seqDir[tile] = path.join(work, `seq_${tile}`);
    await fs.mkdir(seqDir[tile]);
    for (let i = 0; i < total; i++) {
      const src = tile === 'chart' ? path.join(chartDir, `${timeline.chart[i]}.png`)
        : path.join(path.resolve(capDir), tile, String(timeline[tile][i]).padStart(5, '0') + '.png');
      await fs.symlink(src, path.join(seqDir[tile], String(i).padStart(5, '0') + '.png'));
    }
  }
  const inputs = [...ORDER, 'chart'].flatMap(t => ['-framerate', String(FPS), '-i', path.join(seqDir[t], '%05d.png')]);
  const gap = 4; // thin white gutters between tiles
  const filter = `[0]pad=${W + gap}:${H + gap}:0:0:white[a];[1]pad=${W}:${H + gap}:0:0:white[b];` +
    `[2]pad=${W + gap}:${H}:0:0:white[c];[a][b][c][3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0,format=yuv420p[v]`;
  await fs.mkdir(path.dirname(outMp4), { recursive: true });
  const enc = spawnSync(ffmpeg, ['-y', '-hide_banner', '-loglevel', 'error', ...inputs, '-filter_complex', filter,
    '-map', '[v]', '-c:v', 'libx264', '-preset', 'slow', '-crf', crf, '-tune', 'film', '-profile:v', 'high',
    '-movflags', '+faststart', '-r', String(FPS), outMp4], { stdio: 'inherit' });
  if (enc.status !== 0) throw Error('ffmpeg failed');
  // Poster: the final step, all estimates shown.
  const post = spawnSync(ffmpeg, ['-y', '-hide_banner', '-loglevel', 'error', '-sseof', '-1', '-i', outMp4,
    '-frames:v', '1', '-q:v', '3', outPoster], { stdio: 'inherit' });
  if (post.status !== 0) throw Error('poster failed');
  const size = (await fs.stat(outMp4)).size;
  console.log(JSON.stringify({ out: outMp4, frames: total, seconds: +(total / FPS).toFixed(2), mb: +(size / 1e6).toFixed(2) }));
} finally {
  await fs.rm(work, { recursive: true, force: true });
}
