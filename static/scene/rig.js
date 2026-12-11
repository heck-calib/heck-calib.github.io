import * as THREE from 'three';

// MJCF/stream base is right-handed +Z up. The GLB exporter changed the
// basis to +Y up; local vectors and rotations in the sidecar need it too.
export const BASE_TO_WORLD = new THREE.Matrix4().makeRotationX(-Math.PI / 2);
const BASIS = new THREE.Quaternion().setFromRotationMatrix(BASE_TO_WORLD);
const INVERSE_BASIS = BASIS.clone().invert();
const WORLD_TO_BASE = BASE_TO_WORLD.clone().invert();
const BOARD_CENTER = new THREE.Matrix4().makeTranslation(.14, .09, .003);
export const CV_TO_VIEW = new THREE.Matrix4().makeRotationX(Math.PI);

export function cameraMatrix(rows) {
  // rows map OpenCV optical xyz to MJCF base. Right-multiplying the flip
  // gives a pose for a three.js camera (+Y up, looks along −Z).
  return new THREE.Matrix4().set(...rows.flat()).premultiply(BASE_TO_WORLD).multiply(CV_TO_VIEW);
}

// A measured board pose maps OpenCV board coordinates to the MJCF TCP frame.
// The mesh is centred on its 300×200×6 mm backing; the OpenCV frame starts at
// the top-left square of the 280×180 mm print, on the front face of the plate.
export function boardMatrix(rows) {
  return new THREE.Matrix4().set(...rows.flat()).multiply(BOARD_CENTER)
    .premultiply(BASE_TO_WORLD).multiply(WORLD_TO_BASE);
}

// Pose of the OpenCV board frame recognised in an image, seen through the fixed camera.
export function detectedBoardMatrix(cameraRows, boardRows) {
  return new THREE.Matrix4().set(...boardRows.flat())
    .premultiply(new THREE.Matrix4().set(...cameraRows.flat())).premultiply(BASE_TO_WORLD);
}

export function buildRig(model, kin) {
  const byJoint = name => {
    const j = kin.joints[name];
    const node = model.getObjectByName(j.node);
    if (!node || node.parent?.name !== j.parent) throw new Error(`GLB is missing rig node ${j.node}`);
    const worldBasis = v => new THREE.Vector3(...v).applyQuaternion(BASIS);
    const axis = worldBasis(j.axis).normalize();
    const pivot = worldBasis(j.origin);
    const restPos = worldBasis(j.rest_pos);
    const [w, x, y, z] = j.rest_quat_wxyz;
    const rest = new THREE.Quaternion(x, y, z, w).normalize().premultiply(BASIS).multiply(INVERSE_BASIS);
    const rotated = new THREE.Vector3();
    const turn = new THREE.Quaternion();
    return angle => {
      turn.setFromAxisAngle(axis, angle - j.ref);
      node.quaternion.multiplyQuaternions(rest, turn);
      rotated.copy(pivot).applyQuaternion(turn).negate().add(pivot).applyQuaternion(rest);
      node.position.copy(restPos).add(rotated);
    };
  };
  const arm = kin.arm_joint_names.map(byJoint);
  const fingers = kin.gripper.joints.map(byJoint);
  const table = kin.gripper.samples_closed_to_open;
  return (q, grip) => {
    arm.forEach((set, i) => set(q[i]));
    const x = grip * (table.length - 1);
    const i = Math.floor(x), j = Math.min(i + 1, table.length - 1);
    fingers.forEach((set, k) => set(THREE.MathUtils.lerp(table[i][k], table[j][k], x - i)));
  };
}

// Deterministic area-weighted triangle sampling, in each mesh's local space:
// articulation and meshopt dequantization transforms then come from matrixWorld.
export function surfaceSampler(meshes, count = 3200) {
  const a = new THREE.Vector3(), b = a.clone(), c = a.clone();
  const u = a.clone(), v = a.clone(), scale = a.clone();
  const p = a.clone(), transformed = a.clone(), delta = new THREE.Matrix4();
  let area = 0;
  const triangles = [];
  for (const mesh of meshes) {
    const positions = mesh.geometry.getAttribute('position');
    const indices = mesh.geometry.index;
    const offset = area;
    const faces = Math.floor((indices?.count ?? positions.count) / 3);
    const prefix = new Float64Array(faces);
    scale.setFromMatrixScale(mesh.matrixWorld);
    const corners = i => {
      const f = 3 * i;
      a.fromBufferAttribute(positions, indices ? indices.getX(f) : f);
      b.fromBufferAttribute(positions, indices ? indices.getX(f + 1) : f + 1);
      c.fromBufferAttribute(positions, indices ? indices.getX(f + 2) : f + 2);
    };
    for (let i = 0; i < faces; i++) {
      corners(i);
      area += u.subVectors(b, a).multiply(scale).cross(v.subVectors(c, a).multiply(scale)).length() / 2;
      prefix[i] = area;
    }
    triangles.push({ mesh, offset, prefix, corners, samples: [] });
  }
  if (!(area > 0)) throw new Error('Robot mesh has no surface area');
  let meshIndex = 0, face = 0, rng = 2026;
  const random = () => ((rng = (Math.imul(rng, 1664525) + 1013904223) >>> 0) / 2 ** 32);
  for (let i = 0; i < count; i++) {
    const t = (i + (0.1 + 0.8 * random())) * area / count;
    while (meshIndex + 1 < triangles.length && t >= triangles[meshIndex + 1].offset) {
      meshIndex++;
      face = 0;
    }
    const group = triangles[meshIndex];
    while (t >= group.prefix[face] && face + 1 < group.prefix.length) face++;
    group.corners(face);
    const r = Math.sqrt(random()), s = random();
    group.samples.push(a.clone().multiplyScalar(1 - r).addScaledVector(b, r * (1 - s)).addScaledVector(c, r * s));
  }
  const samples = triangles.filter(group => group.samples.length).map(({ mesh, samples }) => ({ mesh, samples }));
  return (estimated, inverseTrue) => {
    // ||T_est^-1 p - T_true^-1 p|| = ||p - T_est T_true^-1 p||.
    delta.multiplyMatrices(estimated, inverseTrue);
    let total = 0;
    for (const { mesh, samples: points } of samples) for (const xyz of points) {
      p.copy(xyz).applyMatrix4(mesh.matrixWorld);
      total += p.distanceTo(transformed.copy(p).applyMatrix4(delta));
    }
    return 100 * total / count;
  };
}
