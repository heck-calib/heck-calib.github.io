// Keep validation independent of WebGL (also usable in Node).
export const METHODS = {
  checkerboard: { color: 0xe8bc95, ink: 0xa87048, grip: 0 },
  structured: { color: 0x93bea6, ink: 0x588870, grip: 1 },
  heck: { color: 0x995bc6, ink: 0x643c81, grip: 1 },
};

export async function fetchJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} loading ${url}`);
  return response.json();
}

function requireThat(condition, reason) {
  if (!condition) throw new Error(`Invalid calibration stream: ${reason}`);
}

function vector(value, n) {
  return Array.isArray(value) && value.length === n && value.every(Number.isFinite);
}

function rigid(m) {
  if (!Array.isArray(m) || m.length !== 4 || !m.every(row => vector(row, 4))) return false;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const same = (a, b) => Math.abs(a - b) < 5e-4;
  if (!m[3].every((v, i) => same(v, i === 3 ? 1 : 0))) return false;
  const cross = [m[0][1] * m[1][2] - m[0][2] * m[1][1], m[0][2] * m[1][0] - m[0][0] * m[1][2],
                 m[0][0] * m[1][1] - m[0][1] * m[1][0]];
  return m.slice(0, 3).every((r, i) => m.slice(0, 3).every((s, j) => same(dot(r, s), i === j ? 1 : 0)))
    && same(dot(cross, m[2]), 1);
}

export function normalizeStream(data, kin, streamURL) {
  requireThat(data?.version === 1 && typeof data.synthetic === 'boolean', 'version or synthetic flag');
  requireThat(typeof data.placement === 'string' && data.placement.trim(), 'placement label');
  const { camera, joint_names: names, methods, path_hz: hz = 30, source = '', notes = [] } = data;
  requireThat(Number.isFinite(hz) && hz > 0, 'path_hz');
  requireThat(typeof source === 'string', 'source');
  requireThat(Array.isArray(notes) && notes.every(note => typeof note === 'string'), 'notes');
  const canonical = kin.arm_joint_names;
  const jointOrder = Array.isArray(names) ? canonical.map(name => names.indexOf(name)) : [];
  requireThat(Array.isArray(names) && names.length === 7 &&
    new Set(names).size === 7 && canonical.every(name => names.includes(name)), 'joint_names');
  const k = camera?.intrinsics;
  requireThat(camera?.model === 'zed2i' && rigid(camera.T_base_camera_true), 'camera model or true pose');
  requireThat(k && [k.width, k.height].every(v => Number.isSafeInteger(v) && v > 0) &&
    [k.fx, k.fy].every(v => Number.isFinite(v) && v > 0) && [k.cx, k.cy].every(Number.isFinite), 'intrinsics');
  requireThat(methods && typeof methods === 'object' && !Array.isArray(methods), 'methods');
  const normalized = {};
  for (const [method, block] of Object.entries(methods)) {
    requireThat(Object.hasOwn(METHODS, method), `unknown method ${method}`);
    requireThat(Array.isArray(block?.steps) && block.steps.length, `${method} needs steps`);
    const boardInTCP = block.board_in_tcp ?? null;
    requireThat(boardInTCP === null || (method === 'checkerboard' && rigid(boardInTCP)), `${method}: board_in_tcp`);
    normalized[method] = block.steps.map((s, index) => {
      const id = `${method} step ${index}`;
      requireThat(vector(s?.q, 7), `${id}: q`);
      requireThat(s.T_base_camera_est === null || rigid(s.T_base_camera_est), `${id}: estimate`);
      requireThat(s.add_cm == null || (Number.isFinite(s.add_cm) && s.add_cm >= 0), `${id}: add_cm`);
      requireThat(s.gripper === undefined || (Number.isFinite(s.gripper) && s.gripper >= 0 && s.gripper <= 1), `${id}: gripper`);
      requireThat(s.points === undefined || (typeof s.points === 'string' && s.points.trim()), `${id}: points URL`);
      const readQ = (values, label) => {
        requireThat(vector(values, 7), `${label}: expected 7 joint angles`);
        return canonical.map((name, i) => {
          const value = values[jointOrder[i]];
          const [lo, hi] = kin.joints[name].limits;
          requireThat(value >= lo - 1e-4 && value <= hi + 1e-4, `${label}: ${name} outside limits`);
          return Math.max(lo, Math.min(hi, value));
        });
      };
      const q = readQ(s.q, id);
      requireThat(s.path === undefined || (index > 0 && Array.isArray(s.path)), `${id}: path`);
      const path = s.path?.map((row, i) => readQ(row, `${id}, path sample ${i}`)) ?? null;
      const readURL = key => {
        const value = s[key];
        if (value === undefined) return null;
        requireThat(typeof value === 'string' && value.trim(), `${id}: ${key} URL`);
        const url = new URL(value, streamURL);
        requireThat(['http:', 'https:'].includes(url.protocol), `${id}: ${key} URL must use HTTP(S)`);
        return url.href;
      };
      const board = s.board_in_tcp ?? boardInTCP;
      requireThat(board === null || (method === 'checkerboard' && rigid(board)), `${id}: board_in_tcp`);
      return { q, path, boardInTCP: board, gripper: s.gripper ?? METHODS[method].grip, estimate: s.T_base_camera_est,
        add: s.add_cm ?? null, points: readURL('points'), rgb: readURL('rgb') };
    });
  }
  requireThat(Object.keys(normalized).length, 'no method data');
  return { synthetic: data.synthetic, placement: data.placement, camera, methods: normalized, hz, source, notes };
}

// Index entries are metadata only; the JSON and any media for a placement are
// fetched only when selected. The index URL is the parent of relative stream URLs.
export function normalizeIndex(data, url) {
  requireThat(data?.version === 1 && Array.isArray(data.placements) && data.placements.length, 'placements index');
  const ids = new Set();
  const placements = data.placements.map(entry => {
    requireThat(typeof entry?.id === 'string' && entry.id && !ids.has(entry.id) &&
      typeof entry.label === 'string' && entry.label && typeof entry.stream === 'string' && entry.stream,
    'placement index entry');
    requireThat(entry.note === undefined || typeof entry.note === 'string', 'placement note');
    ids.add(entry.id);
    const stream = new URL(entry.stream, url);
    requireThat(['http:', 'https:'].includes(stream.protocol), 'placement stream URL must use HTTP(S)');
    return { id: entry.id, label: entry.label, url: stream.href, note: entry.note ?? '' };
  });
  requireThat(ids.has(data.default), 'placements index default');
  return { default: data.default, placements };
}

// The measured Checkerboard HD2K images are remapped to the wider HD720
// intrinsics. Detect their neutral RGB(30) coverage matte on all four sides.
// Crop symmetrically so the photo and the three.js projection share the same
// optical center; don't mistake a single dark wall/edge for remap padding.
export function checkerboardMatteZoom(rgba, width, height) {
  const samples = 24;
  const isMatte = (x, y) => {
    const p = 4 * (y * width + x);
    return Math.abs(rgba[p] - 30) < 7 && Math.abs(rgba[p + 1] - 30) < 7 && Math.abs(rgba[p + 2] - 30) < 7;
  };
  const scan = (length, span, at) => {
    for (let i = 0; i <= .14 * length; i++) {
      let dark = 0;
      for (let j = 0; j < samples; j++) dark += at(i, Math.floor((.17 + .66 * j / (samples - 1)) * (span - 1)));
      if (dark < samples - 2) return i / length;
    }
    return 0;
  };
  const ratios = [scan(width, height, (i, j) => isMatte(i, j)),
    scan(width, height, (i, j) => isMatte(width - 1 - i, j)),
    scan(height, width, (i, j) => isMatte(j, i)),
    scan(height, width, (i, j) => isMatte(j, height - 1 - i))];
  return ratios.every(r => r >= .024) ? 1 / (1 - 2 * (Math.max(...ratios) + .004)) : 1;
}
