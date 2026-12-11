import * as THREE from 'three';
import { GLTFLoader } from './vendor/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from './vendor/examples/jsm/libs/meshopt_decoder.module.js';
import { METHODS, fetchJSON, normalizeStream, normalizeIndex, checkerboardMatteZoom } from './stream.js';
import { cameraMatrix, boardMatrix, buildRig, surfaceSampler, CV_TO_VIEW } from './rig.js';

const asset = name => new URL(name, import.meta.url).href;
const ROBOT_DEPTH = 1, OCCLUDER_DEPTH = 2;
const NEAR = 0.025, FAR = 20;
const GLIDE_MS = 1100, STEP_HOLD_MS = 1500, START_HOLD_MS = 1500, END_HOLD_MS = 3500;
const lerp = THREE.MathUtils.lerp;

function applyMatrix(object, matrix) {
  matrix.decompose(object.position, object.quaternion, object.scale);
  object.updateMatrixWorld(true);
}

function makeOpticalCamera(k, matrix) {
  const c = new THREE.PerspectiveCamera(45, k.width / k.height, NEAR, FAR);
  // OpenCV pixel centers have integer coordinates; image bounds are ±0.5 from the outer centers.
  c.projectionMatrix.makePerspective((-.5 - k.cx) * NEAR / k.fx,
    (k.width - .5 - k.cx) * NEAR / k.fx,
    (k.cy + .5) * NEAR / k.fy, (k.cy - k.height + .5) * NEAR / k.fy, NEAR, FAR);
  c.projectionMatrixInverse.copy(c.projectionMatrix).invert();
  applyMatrix(c, matrix);
  return c;
}

function depthSampler(renderer, scene, camera, k) {
  const width = Math.max(1, Math.min(224, Math.round(224 * k.width / k.height)));
  const height = Math.max(1, Math.min(224, Math.round(224 * k.height / k.width)));
  const target = new THREE.WebGLRenderTarget(width, height, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const raw = new Uint8Array(width * height * 4);
  const points = new Float32Array(width * height * 3);
  const material = new THREE.ShaderMaterial({
    vertexShader: `varying float z;
      void main() {
        vec4 view = modelViewMatrix * vec4(position, 1.0);
        z = -view.z;
        gl_Position = projectionMatrix * view;
      }`,
    fragmentShader: `varying float z;
      uniform float mask;
      void main() {
        float n = floor(clamp(z / ${FAR.toFixed(1)}, 0.0, 1.0) * 16777215.0 + 0.5);
        float r = floor(n / 65536.0);
        float g = floor(mod(n, 65536.0) / 256.0);
        gl_FragColor = vec4(r / 255.0, g / 255.0, mod(n, 256.0) / 255.0, mask);
      }`,
    uniforms: { mask: { value: 0 } },
  });
  function sample() {
    renderer.setRenderTarget(target);
    renderer.shadowMap.enabled = false;
    renderer.autoClear = false;
    scene.overrideMaterial = material;
    // Alpha marks robot hits, so the target background must clear to zero alpha.
    renderer.setClearColor(0x000000, 0);
    renderer.clear();
    camera.layers.set(OCCLUDER_DEPTH);
    material.uniforms.mask.value = 0;
    material.uniformsNeedUpdate = true;
    renderer.render(scene, camera);
    camera.layers.set(ROBOT_DEPTH);
    material.uniforms.mask.value = 1;
    material.uniformsNeedUpdate = true;
    renderer.render(scene, camera);
    renderer.readRenderTargetPixels(target, 0, 0, width, height, raw);
    scene.overrideMaterial = null;
    camera.layers.set(0);
    renderer.setRenderTarget(null);
    renderer.autoClear = true;
    renderer.shadowMap.enabled = true;
    let n = 0;
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      if (raw[i + 3] < 128 || (x * 19 + y * 53 + x * y * 7) % 17 < 4) continue;
      const z = (raw[i] * 65536 + raw[i + 1] * 256 + raw[i + 2]) * (FAR / 16777215);
      if (z < NEAR) continue;
      const sx = (x + .5) * k.width / width - .5;
      const sy = k.height - (y + .5) * k.height / height - .5;
      points[n++] = (sx - k.cx) * z / k.fx;
      points[n++] = -(sy - k.cy) * z / k.fy;
      points[n++] = -z;
    }
    return points.subarray(0, n);
  }
  sample.dispose = () => { target.dispose(); material.dispose(); };
  return sample;
}

function makeCloud() {
  const geometry = new THREE.BufferGeometry();
  const buffer = new THREE.BufferAttribute(new Float32Array(60000 * 3), 3).setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute('position', buffer);
  geometry.setDrawRange(0, 0);
  const circle = document.createElement('canvas');
  circle.width = circle.height = 16;
  const ctx = circle.getContext('2d');
  ctx.fillStyle = 'white';
  ctx.beginPath();
  ctx.arc(8, 8, 7.5, 0, Math.PI * 2);
  ctx.fill();
  const cloud = new THREE.Points(geometry, new THREE.PointsMaterial({ color: 0x995bc6,
    size: 2.35, sizeAttenuation: false, map: new THREE.CanvasTexture(circle), alphaTest: .5,
    depthWrite: false, toneMapped: false }));
  cloud.frustumCulled = false;
  cloud.renderOrder = 5;
  cloud.setPoints = xyz => {
    buffer.array.set(xyz);
    buffer.clearUpdateRanges();
    buffer.addUpdateRange(0, xyz.length);
    buffer.needsUpdate = true;
    geometry.setDrawRange(0, xyz.length / 3);
  };
  return cloud;
}

async function loadPoints(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  const b = await response.arrayBuffer();
  if (b.byteLength % 12) throw new Error('Invalid point file length');
  const total = b.byteLength / 12;
  const stride = Math.max(1, Math.ceil(total / 60000));
  const out = new Float32Array(Math.ceil(total / stride) * 3);
  const v = new DataView(b);
  let j = 0;
  for (let i = 0; i < total; i += stride) {
    const x = v.getFloat32(i * 12, true), y = v.getFloat32(i * 12 + 4, true), z = v.getFloat32(i * 12 + 8, true);
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) && z > 0) {
      // Cloud coordinates remain camera local until drawn at T_est.
      out[j++] = x;
      out[j++] = -y;
      out[j++] = -z;
    }
  }
  return out.subarray(0, j);
}

function addLighting(scene) {
  scene.add(new THREE.HemisphereLight(0xfff6e9, 0xcfbba3, 2.36));
  const sun = new THREE.DirectionalLight(0xffe8cc, 1.85);
  sun.position.set(.35, 2.95, 1.45);
  sun.target.position.set(.33, .13, -.1);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1536, 1536);
  Object.assign(sun.shadow.camera, { left: -1.65, right: 1.65, top: 1.45, bottom: -1.45, near: .10, far: 5.3 });
  sun.shadow.normalBias = .002;
  sun.shadow.bias = -.00012;
  sun.shadow.radius = 2;
  scene.add(sun, sun.target);
  const fill = new THREE.DirectionalLight(0xe9edf3, 1.05);
  fill.position.set(-1.6, 1.4, -.85);
  scene.add(fill);
}

export async function mountCalibration(root) {
  const ui = name => root.querySelector(`[data-cal="${name}"]`);
  const panel = root.querySelector('.cal-panel');
  const stage = ui('stage');
  const rgb = ui('rgb');
  const photoFrame = document.createElement('div');
  photoFrame.className = 'cal-photo-frame';
  photoFrame.hidden = true;
  rgb.before(photoFrame);
  photoFrame.append(rgb);
  const fallbackURL = new URL(root.dataset.stream, document.baseURI);
  const indexURL = root.dataset.index ? new URL(root.dataset.index, document.baseURI) : null;
  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.toneMapping = THREE.NeutralToneMapping;
  renderer.toneMappingExposure = .94;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-label', 'Calibration scene from the fixed camera.');
  const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  let model, kin, placementIndex, first, initialStream;
  async function readStream(url) {
    const data = normalizeStream(await fetchJSON(url), kin, url);
    for (const steps of Object.values(data.methods)) for (const step of steps) {
      step.matrix = step.estimate === null ? null : cameraMatrix(step.estimate);
      step.targetBoard = step.boardInTCP === null ? null : boardMatrix(step.boardInTCP);
    }
    return data;
  }
  try {
    const [gltf, metadata, indexData] = await Promise.all([
      loader.loadAsync(asset('lab.glb')), fetchJSON(asset('kinematics.json')),
      indexURL ? fetchJSON(indexURL).then(data => normalizeIndex(data, indexURL)).catch(() => null) : null,
    ]);
    model = gltf.scene;
    kin = metadata;
    placementIndex = indexData;
    first = placementIndex?.placements.find(item => item.id === placementIndex.default);
    if (first) {
      try { initialStream = await readStream(first.url); }
      catch (error) { console.warn('HECK scene: using the example placement:', error); first = null; }
    }
    if (!initialStream) initialStream = await readStream(fallbackURL);
  } catch (error) {
    renderer.dispose();
    throw error;
  }

  const scene = new THREE.Scene();
  scene.add(model);
  addLighting(scene);
  const droid = model.getObjectByName(kin.robot);
  const external = model.getObjectByName('ZED_2i');
  const board = model.getObjectByName('ChArUco');
  const lab = model.getObjectByName('Lab');
  const bench = model.getObjectByName('Schematic_maple_workbench');
  const cart = model.getObjectByName('DROID_cart_deck');
  if (!droid || !external || !board || !bench || !lab) throw new Error('Missing lab or rig nodes in GLB');
  model.traverse(obj => { if (obj.isMesh) obj.receiveShadow = true; });
  const robotMeshes = [];
  droid.traverse(obj => { if (obj.isMesh) robotMeshes.push(obj); });
  const occluders = new Set();
  for (const group of [board, bench, cart]) group?.traverse(obj => {
    if (obj.isMesh) {
      occluders.add(obj);
      obj.layers.enable(OCCLUDER_DEPTH);
      obj.castShadow = true;
    }
  });
  for (const obj of robotMeshes) if (!occluders.has(obj)) {
    obj.layers.enable(ROBOT_DEPTH);
    obj.castShadow = true;
  }
  external.visible = false; // the scene is always seen through this camera
  model.updateWorldMatrix(true, true);
  const computeADD = surfaceSampler(robotMeshes.filter(obj => !occluders.has(obj)));
  const setRobotPose = buildRig(droid, kin);
  board.updateMatrix();
  const fallbackBoard = board.matrix.clone();
  const setPose = step => {
    setRobotPose(step.q, step.gripper);
    if (board.visible) applyMatrix(board, step.targetBoard ?? fallbackBoard);
  };
  const clouds = makeCloud();
  scene.add(clouds);
  const estimate = new THREE.Matrix4();
  const startPos = new THREE.Vector3(), endPos = startPos.clone(), pos = startPos.clone();
  const startRot = new THREE.Quaternion(), endRot = startRot.clone(), rot = startRot.clone();
  const one = new THREE.Vector3(1, 1, 1);
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const buttons = [...root.querySelectorAll('[data-method]')];
  const slider = root.querySelector('#cal-step');
  const playButton = ui('play');
  const speedSelect = ui('speed'), placementSelect = ui('placement');
  const adds = ui('add'), addLabel = ui('add-label');
  const offScreen = document.createElement('small');
  offScreen.textContent = 'Estimate is off screen';
  offScreen.className = 'cal-off-screen';
  offScreen.hidden = true;
  adds.after(offScreen);
  const projection = new THREE.Matrix4(), cropProjection = new THREE.Matrix4(), cloudClip = new THREE.Matrix4();
  const homogeneous = new THREE.Vector4();
  const matteZoom = new Map(), photos = new Map();
  let stream, optical, inverseTrue, readDepth, method, selected;
  let current, index = 0, playing = false, nextAt = 0, photosFor = null, photoFailed = false, lastZoom = 1;
  let active = !('IntersectionObserver' in window), inFrame = active, autoplay = !reduceMotion.matches;
  let transition = null, dirtyPose = true, frame = 0, width = 1, height = 1;
  let nextSample = 0, lastCloud = null, dirtyView = true, lastMeasurement = null;
  let placementToken = 0, hasFrame = false;
  const cache = new Map();

  function requestFrame() {
    if (!frame && active && !document.hidden) frame = requestAnimationFrame(draw);
  }

  function usePoints(url) {
    if (!url) return null;
    const previous = cache.get(url);
    if (previous) return previous.xyz;
    const record = { xyz: null };
    cache.set(url, record);
    if (cache.size > 10) cache.delete(cache.keys().next().value);
    loadPoints(url).then(xyz => {
      record.xyz = xyz;
      lastMeasurement = null;
      dirtyPose = true;
      requestFrame();
    }).catch(error => console.warn('HECK scene: using rendered depth instead of optional points:', error));
    return null;
  }

  function setReadout(m) {
    const matrix = m.matrix;
    clouds.visible = Boolean(matrix);
    const label = matrix && m.add === null ? 'ADD ≈' : 'ADD';
    if (addLabel.textContent !== label) addLabel.textContent = label;
    if (!matrix) {
      adds.textContent = 'No estimate yet';
      return;
    }
    applyMatrix(clouds, matrix);
    const add = m.add ?? computeADD(matrix, inverseTrue);
    const text = add >= 100 ? `${(add / 100).toFixed(2)} m` : `${add.toFixed(2)} cm`;
    if (adds.textContent !== text) adds.textContent = text;
  }

  const hasPhotos = () => Object.values(stream.methods).some(steps => steps.some(step => step.rgb));

  function preloadPhotos() {
    for (const { rgb: url } of stream.methods[method]) if (url && !photos.has(url)) {
      const img = new Image();
      img.src = url;
      photos.set(url, img);
    }
  }

  // Keep the previous photograph of this placement on screen until the next one is ready.
  function syncPhoto() {
    const src = current?.rgb;
    if (src && rgb.dataset.ready !== src && rgb.dataset.requested !== src) {
      rgb.dataset.requested = src;
      rgb.src = src;
    }
    const showPhoto = photosFor === stream && Boolean(rgb.dataset.ready);
    rgb.hidden = photoFrame.hidden = !showPhoto;
    stage.classList.toggle('cal-with-photo', hasPhotos());
    return showPhoto;
  }

  function showStep(i) {
    index = i;
    slider.value = i;
    const label = `Step ${i} of ${stream.methods[method].length - 1}`;
    ui('step-label').textContent = label;
    slider.setAttribute('aria-valuetext', label);
  }

  function updatePose(t) {
    if (!transition) return;
    const { from, to, start, duration, samples, targetIndex } = transition;
    const fraction = THREE.MathUtils.clamp((t - start) / duration, 0, 1);
    if (fraction >= 1) {
      current = to;
      showStep(targetIndex);
      transition = null;
      if (playing) nextAt = t + holdTime(targetIndex);
    } else if (samples) {
      const x = fraction * (samples.length - 1);
      const i = Math.floor(x);
      current = { ...from, q: samples[i].map((q, j) => lerp(q, samples[i + 1][j], x - i)),
        gripper: lerp(from.gripper, to.gripper, fraction) };
    } else {
      const ease = fraction ** 2 * (3 - 2 * fraction);
      let matrix = null;
      if (from.matrix && to.matrix) {
        startPos.setFromMatrixPosition(from.matrix);
        endPos.setFromMatrixPosition(to.matrix);
        startRot.setFromRotationMatrix(from.matrix);
        endRot.setFromRotationMatrix(to.matrix);
        matrix = estimate.compose(pos.lerpVectors(startPos, endPos, ease), rot.slerpQuaternions(startRot, endRot, ease), one);
      }
      current = { q: to.q.map((q, i) => lerp(from.q[i], q, ease)),
        gripper: lerp(from.gripper, to.gripper, ease), targetBoard: from.targetBoard,
        matrix, add: null, points: null, rgb: null };
    }
    dirtyPose = true;
  }

  function holdTime(i) {
    return i === stream.methods[method].length - 1 ? END_HOLD_MS : STEP_HOLD_MS;
  }

  function jump(i, duration = 0, recorded = false, t = performance.now()) {
    const steps = stream.methods[method];
    const target = steps[i];
    // The calibration target stays in a closed grasp throughout the routine.
    const to = method === 'checkerboard' && target.gripper !== 0 ? { ...target, gripper: 0 } : target;
    if (to.points && to.matrix) usePoints(to.points);
    const samples = recorded && to.path ? [steps[i - 1].q, ...to.path, to.q] : null;
    if (samples) duration = 1000 * (samples.length - 1) / (stream.hz * Number(speedSelect.value));
    // Do not relabel a recorded frame until all its samples have played and the
    // camera result for that frame can be displayed. Scrubbing remains direct.
    if (!recorded) showStep(i);
    transition = duration && !reduceMotion.matches ? { from: { ...current, matrix: current.matrix?.clone() },
      to, start: t, duration, samples, targetIndex: i, pausedAt: null } : null;
    if (!transition) {
      current = to;
      showStep(i);
      if (playing) nextAt = t + holdTime(i);
    }
    dirtyPose = true;
    requestFrame();
  }

  function setPlaying(on) {
    playing = on;
    playButton.textContent = on ? 'Pause' : 'Play';
    if (!on && transition?.pausedAt === null) transition.pausedAt = performance.now();
  }

  function beginPlaying() {
    if (playing || stream.methods[method].length < 2) return;
    if (transition && transition.pausedAt !== null) {
      transition.start += performance.now() - transition.pausedAt;
      transition.pausedAt = null;
    } else {
      if (index === stream.methods[method].length - 1) jump(0);
      nextAt = performance.now() + START_HOLD_MS;
    }
    setPlaying(true);
    requestFrame();
  }

  function userPause() {
    autoplay = false;
    setPlaying(false);
  }

  function switchMethod(id) {
    if (!stream.methods[id]) return;
    method = id;
    setPlaying(false);
    for (const btn of buttons) {
      btn.setAttribute('aria-pressed', String(btn.dataset.method === id));
      btn.disabled = !stream.methods[btn.dataset.method];
      btn.hidden = btn.disabled;
    }
    board.visible = id === 'checkerboard';
    preloadPhotos();
    const steps = stream.methods[id];
    const max = steps.length - 1;
    slider.max = max;
    slider.disabled = !max;
    playButton.disabled = !max;
    ui('speed-wrap').hidden = !steps.some(s => s.path !== null);
    lastMeasurement = null;
    jump(0);
  }

  function selectStream(data, entry) {
    stream = data;
    selected = entry;
    const trueMatrix = cameraMatrix(data.camera.T_base_camera_true);
    const k = data.camera.intrinsics;
    inverseTrue = trueMatrix.clone().invert();
    readDepth?.dispose();
    optical = makeOpticalCamera(k, trueMatrix);
    projection.copy(optical.projectionMatrix);
    readDepth = depthSampler(renderer, scene, optical.clone(), k);
    ui('synthetic').hidden = !data.synthetic;
    panel.setAttribute('aria-label', `${data.placement} calibration playback`);
    const notes = [...new Set([data.source, entry?.note, ...data.notes].filter(Boolean))];
    ui('provenance').open = false;
    ui('provenance').hidden = !notes.length;
    ui('notes').replaceChildren(...notes.map(text => {
      const p = document.createElement('p');
      p.textContent = text;
      return p;
    }));
    cache.clear();
    matteZoom.clear();
    photos.clear();
    photosFor = null;
    rgb.dataset.ready = rgb.dataset.requested = '';
    lastCloud = null;
    const preferred = method in data.methods ? method : (data.methods.heck ? 'heck' : Object.keys(data.methods)[0]);
    switchMethod(preferred);
    renderer.shadowMap.needsUpdate = true;
    dirtyView = true;
    requestFrame();
  }

  function photoZoom() {
    if (method !== 'checkerboard') return lastZoom = 1;
    const url = rgb.dataset.ready;
    if (url !== rgb.currentSrc) return lastZoom; // the next photograph is still loading
    if (matteZoom.has(url)) return lastZoom = matteZoom.get(url);
    let zoom = 1;
    try {
      const scratch = document.createElement('canvas');
      scratch.width = rgb.naturalWidth;
      scratch.height = rgb.naturalHeight;
      const context = scratch.getContext('2d', { willReadFrequently: true });
      context.drawImage(rgb, 0, 0);
      const { data } = context.getImageData(0, 0, scratch.width, scratch.height);
      zoom = checkerboardMatteZoom(data, scratch.width, scratch.height);
    } catch {
      // Cross-origin images can be displayed even if pixel access is disallowed.
    }
    matteZoom.set(url, zoom);
    return lastZoom = zoom;
  }

  function cloudIsOffScreen(camera) {
    const count = clouds.geometry.drawRange.count;
    if (!clouds.visible || !count) return false;
    cloudClip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse).multiply(clouds.matrixWorld);
    const xyz = clouds.geometry.attributes.position.array;
    for (let i = 0; i < count * 3; i += 3) {
      homogeneous.set(xyz[i], xyz[i + 1], xyz[i + 2], 1).applyMatrix4(cloudClip);
      const { x, y, z, w } = homogeneous;
      if (w > 0 && Math.abs(x) <= w && Math.abs(y) <= w && Math.abs(z) <= w) return false;
    }
    return true;
  }

  function renderMain() {
    const showPhoto = syncPhoto();
    const w = Math.min(width, height * optical.aspect), h = w / optical.aspect;
    const x = (width - w) / 2, y = (height - h) / 2;
    const zoom = showPhoto ? photoZoom() : 1;
    if (showPhoto) {
      Object.assign(photoFrame.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px` });
      rgb.style.transform = `scale(${zoom})`;
    }
    optical.projectionMatrix.multiplyMatrices(cropProjection.makeScale(zoom, zoom, 1), projection);
    optical.projectionMatrixInverse.copy(optical.projectionMatrix).invert();
    // Over the photograph, the transparent canvas is only a backdrop mask.
    // Draw the robot and board as one opaque, depth-tested foreground so
    // neither hidden geometry nor the photographed fingers can ghost through.
    // The schematic room does not occlude the measured backdrop.
    lab.visible = !hasPhotos();
    renderer.setClearColor(0x393939, showPhoto ? 0 : 1);
    renderer.clear();
    renderer.setClearColor(hasPhotos() ? 0x393939 : 0xd8d5ce, showPhoto ? 0 : 1);
    renderer.setViewport(x, y, w, h);
    renderer.setScissor(x, y, w, h);
    renderer.setScissorTest(true);
    renderer.render(scene, optical);
    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, width, height);
    lab.visible = true;
    offScreen.hidden = !cloudIsOffScreen(optical);
  }

  function draw(t) {
    frame = 0;
    if (playing && !transition && t >= nextAt) {
      if (index + 1 === stream.methods[method].length) {
        jump(0, 0, false, t);
        nextAt = t + START_HOLD_MS;
      } else jump(index + 1, GLIDE_MS, true, t);
    }
    if (transition && transition.pausedAt === null) updatePose(t);
    if (dirtyPose && (!transition || t >= nextSample)) {
      // A recorded path animates the joints but keeps the capture results tied to
      // the previous anchor, including its RGB image and previously sampled cloud.
      if (!transition?.samples || !lastMeasurement) {
        const anchor = transition?.samples ? transition.from : current;
        setPose(anchor);
        droid.updateMatrixWorld(true);
        setReadout(anchor);
        if (anchor.matrix) {
          const supplied = usePoints(anchor.points);
          if (!supplied || supplied !== lastCloud) clouds.setPoints(supplied ?? readDepth());
          lastCloud = supplied;
        }
        lastMeasurement = anchor;
      }
      if (transition?.samples) {
        setPose(current);
        droid.updateMatrixWorld(true);
      }
      renderer.shadowMap.needsUpdate = true;
      dirtyView = true;
      dirtyPose = false;
      nextSample = t + 38;
    }
    if (dirtyView) {
      renderMain();
      dirtyView = false;
      if (!hasFrame && (photosFor === stream || photoFailed || !hasPhotos())) {
        hasFrame = true;
        ui('poster').hidden = true;
        ui('loading').hidden = true;
        ui('add-panel').hidden = false;
      }
    }
    if (transition?.pausedAt === null || playing || dirtyPose || dirtyView) requestFrame();
  }

  function resize() {
    width = Math.max(1, stage.clientWidth);
    height = Math.max(1, stage.clientHeight);
    renderer.setSize(width, height, false);
    dirtyView = true;
    requestFrame();
  }

  function interact(e) {
    if (e.target !== playButton) userPause();
  }
  panel.addEventListener('pointerdown', interact);
  panel.addEventListener('keydown', e => {
    if (e.key !== 'Tab' && e.key !== 'Shift') interact(e);
  });
  buttons.forEach(btn => btn.addEventListener('click', () => {
    // Each method replays from its first frame.
    switchMethod(btn.dataset.method);
    autoplay = !reduceMotion.matches;
    if (autoplay) beginPlaying();
  }));
  slider.addEventListener('input', () => {
    userPause();
    jump(Number(slider.value));
  });
  playButton.addEventListener('click', () => {
    autoplay = false;
    if (playing) setPlaying(false);
    else beginPlaying();
  });
  speedSelect.addEventListener('change', () => {
    userPause();
    if (transition?.samples && transition.pausedAt !== null) {
      const fraction = THREE.MathUtils.clamp((transition.pausedAt - transition.start) / transition.duration, 0, 1);
      transition.duration = 1000 * (transition.samples.length - 1) / (stream.hz * Number(speedSelect.value));
      transition.start = transition.pausedAt - fraction * transition.duration;
    }
  });
  rgb.addEventListener('load', () => {
    if (rgb.currentSrc !== rgb.dataset.requested) return;
    rgb.dataset.ready = rgb.currentSrc;
    photosFor = stream;
    dirtyView = true;
    requestFrame();
  });
  rgb.addEventListener('error', () => {
    rgb.dataset.ready = '';
    photoFailed = true;
    dirtyView = true;
    requestFrame();
  });
  new ResizeObserver(resize).observe(stage);
  if ('IntersectionObserver' in window) {
    new IntersectionObserver(([entry]) => {
      active = entry.isIntersecting;
      inFrame = entry.intersectionRatio >= .32;
      if (active) {
        requestFrame();
        if (inFrame && autoplay) beginPlaying();
      } else setPlaying(false);
    }, { threshold: [0, .32] }).observe(stage);
  }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
    else {
      requestFrame();
      if (inFrame && autoplay) beginPlaying();
    }
  });
  reduceMotion.addEventListener('change', () => {
    if (reduceMotion.matches) userPause();
  });

  canvas.addEventListener('webglcontextlost', e => {
    e.preventDefault();
    active = false;
    setPlaying(false);
    canvas.hidden = true;
    rgb.hidden = photoFrame.hidden = true;
    ui('add-panel').hidden = true;
    ui('poster').hidden = false;
    ui('loading').textContent = 'WebGL was interrupted. Reload to restart the scene.';
    ui('loading').hidden = false;
  });
  photoFrame.after(canvas);
  selectStream(initialStream, first);
  resize();
  if (inFrame && autoplay) beginPlaying();

  ui('placement-panel').hidden = !placementIndex && ui('provenance').hidden;
  placementSelect.parentElement.hidden = !placementIndex;
  if (placementIndex) {
    const options = placementIndex.placements;
    placementSelect.replaceChildren(...options.map(entry => new Option(entry.label, entry.id)));
    placementSelect.value = first?.id ?? '';
    placementSelect.addEventListener('change', async () => {
      const entry = options.find(item => item.id === placementSelect.value);
      const token = ++placementToken;
      userPause();
      ui('loading').textContent = 'Loading placement…';
      ui('loading').hidden = false;
      try {
        const data = await readStream(entry.url);
        if (token !== placementToken) return;
        selectStream(data, entry);
        ui('loading').hidden = true;
        autoplay = !reduceMotion.matches;
        if (autoplay && inFrame) beginPlaying();
      } catch (error) {
        if (token !== placementToken) return;
        placementSelect.value = selected?.id ?? '';
        ui('loading').textContent = 'That placement could not be loaded.';
        console.warn('HECK scene: could not load selected placement:', error);
      }
    });
  }
}
