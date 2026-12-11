// Node 22+: node tools/scene/check.mjs (no npm install).
import { readFile } from 'node:fs/promises';
import { registerHooks } from 'node:module';
import assert from 'node:assert/strict';

const scene = new URL('../../static/scene/', import.meta.url);
const source = name => new URL(name, scene);
const three = source('vendor/build/three.module.min.js');
registerHooks({ resolve: (id, context, next) => next(id === 'three' ? three.href : id, context) });
const THREE = await import(three.href);
const { normalizeStream, checkerboardMatteZoom } = await import(source('stream.js').href);
const { cameraMatrix, boardMatrix, detectedBoardMatrix, buildRig, surfaceSampler, BASE_TO_WORLD } = await import(source('rig.js').href);
const json = async name => JSON.parse(await readFile(source(name), 'utf8'));
const kin = await json('kinematics.json');
const recording = await json('streams/example.json');
const baseURL = 'https://example.org/static/scene/streams/example.json';
const normalized = normalizeStream(recording, kin, baseURL);
assert.equal(normalized.synthetic, true);
for (const [method, n] of Object.entries({ checkerboard: 3, structured: 2, heck: 2 })) {
  const steps = normalized.methods[method];
  assert.equal(steps.length, 9);
  assert.equal(steps.findIndex(step => step.estimate !== null), n);
}
const modified = structuredClone(recording);
modified.synthetic = false;
modified.methods = { heck: { steps: structuredClone(recording.methods.heck.steps.slice(0, 3)) } };
modified.joint_names.reverse();
modified.methods.heck.steps = modified.methods.heck.steps.map(s => ({ ...s, q: [...s.q].reverse() }));
modified.path_hz = 30;
modified.notes = ['Field note'];
modified.source = 'QA';
modified.methods.heck.steps[2].points = 'custom.f32';
modified.methods.heck.steps[2].rgb = 'capture.jpg';
modified.methods.heck.steps[2].path = [modified.methods.heck.steps[1].q];
modified.methods.heck.steps[2].add_cm = null;
const partial = normalizeStream(modified, kin, baseURL);
assert.equal(partial.synthetic, false);
assert.deepEqual(partial.methods.heck[2].q, normalized.methods.heck[2].q);
assert.equal(partial.methods.heck[2].points, new URL('custom.f32', baseURL).href);
assert.equal(partial.methods.heck[2].rgb, new URL('capture.jpg', baseURL).href);
assert.deepEqual(partial.methods.heck[2].path[0], normalized.methods.heck[1].q);
assert.equal(partial.hz, 30);
assert.equal(partial.source, 'QA');
assert.deepEqual(partial.notes, ['Field note']);
assert.throws(() => normalizeStream({ ...modified, path_hz: 0 }, kin, baseURL), /path_hz/);
const rgba = new Uint8Array(200 * 100 * 4);
for (let y = 0; y < 100; y++) for (let x = 0; x < 200; x++) {
  const shade = x < 13 || x >= 187 || y < 6 || y >= 94 ? 30 : 160;
  rgba.set([shade, shade, shade, 255], (y * 200 + x) * 4);
}
const matteZoom = checkerboardMatteZoom(rgba, 200, 100);
assert(matteZoom > 1.15 && matteZoom < 1.18);
rgba.fill(160);
assert.equal(checkerboardMatteZoom(rgba, 200, 100), 1);

modified.methods.heck.steps[2].T_base_camera_est[0][0] += 1;
assert.throws(() => normalizeStream(modified, kin, baseURL), /estimate/);
assert.throws(() => normalizeStream({ ...recording, synthetic: null }, kin, baseURL), /synthetic/);

// A measured TCP attachment overrides the authored mesh pose, and a slip
// recorded in an individual step takes precedence over the method grasp.
const boardFixture = structuredClone(recording);
const b = boardFixture.methods.checkerboard;
const neutral = [[1, 0, 0, .05], [0, 1, 0, -.09], [0, 0, 1, -.11], [0, 0, 0, 1]];
const slipped = structuredClone(neutral);
slipped[0][3] += .015;
b.board_in_tcp = neutral;
b.steps[4].board_in_tcp = slipped;
const boardSteps = normalizeStream(boardFixture, kin, baseURL).methods.checkerboard;
assert.deepEqual(boardSteps[0].boardInTCP, neutral);
assert.deepEqual(boardSteps[4].boardInTCP, slipped);
assert.equal(normalized.methods.checkerboard[0].boardInTCP, null);
const reportedCenter = new THREE.Vector3().setFromMatrixPosition(boardMatrix(slipped));
const expectedCenter = new THREE.Vector3(.205, 0, -.107).applyMatrix4(BASE_TO_WORLD);
assert(reportedCenter.distanceTo(expectedCenter) < 1e-9);
// With the GLB's basis, the local front of the 6 mm slab maps to the
// reported print centre (board x=.14, y=.09, z=0 in OpenCV coordinates).
const reportedPrintCenter = new THREE.Vector3(0, -.003, 0).applyMatrix4(boardMatrix(slipped));
assert(reportedPrintCenter.distanceTo(new THREE.Vector3(.205, 0, -.11).applyMatrix4(BASE_TO_WORLD)) < 1e-9);
b.steps[4].board_in_tcp[3][0] = .9;
assert.throws(() => normalizeStream(boardFixture, kin, baseURL), /board_in_tcp/);

// A recognised board frame is the camera pose times its pose in the OpenCV camera frame.
const seenBoard = [[1, 0, 0, .1], [0, 1, 0, -.2], [0, 0, 1, 1.5], [0, 0, 0, 1]];
const seenOrigin = new THREE.Vector3().setFromMatrixPosition(
  detectedBoardMatrix(recording.camera.T_base_camera_true, seenBoard));
const seenInView = seenOrigin.applyMatrix4(cameraMatrix(recording.camera.T_base_camera_true).invert());
assert(seenInView.distanceTo(new THREE.Vector3(.1, .2, -1.5)) < 1e-9);
assert.equal(normalized.methods.checkerboard[0].boardInCamera, null);

const truth = cameraMatrix(recording.camera.T_base_camera_true);
const forward = new THREE.Vector3(0, 0, -1).transformDirection(truth);
const rows = recording.camera.T_base_camera_true;
const expected = new THREE.Vector3(rows[0][2], rows[1][2], rows[2][2]).transformDirection(BASE_TO_WORLD);
assert(forward.distanceTo(expected) < 1e-8);
const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1));
const add = surfaceSampler([mesh], 50);
for (const [method, expected] of Object.entries({ checkerboard: 2.3, structured: 1.8, heck: 1.5 })) {
  const actual = add(cameraMatrix(normalized.methods[method].at(-1).estimate), truth.clone().invert());
  assert(Math.abs(actual - expected) < 1e-6);
}
// A nonzero hinge anchor must not move during FK (Robotiq follower style).
const root = new THREE.Group();
root.name = 'parent';
const link = new THREE.Group();
link.name = 'link';
root.add(link);
const pivot = new THREE.Vector3(0, -.018, .0065).applyMatrix4(BASE_TO_WORLD);
const spec = { node: 'link', parent: 'parent', rest_pos: [0, .055, .0375], rest_quat_wxyz: [1, 0, 0, 0],
  axis: [1, 0, 0], origin: [0, -.018, .0065], ref: 0 };
const fk = buildRig(root, { arm_joint_names: ['test'], joints: { test: spec },
  gripper: { joints: [], samples_closed_to_open: [[]] } });
fk([0], 1);
const worldPivot = link.localToWorld(pivot.clone());
fk([.7], 1);
assert(link.localToWorld(pivot.clone()).distanceTo(worldPivot) < 1e-9);
console.log('Calibration stream, camera axes, ADD and FK checks passed.');
