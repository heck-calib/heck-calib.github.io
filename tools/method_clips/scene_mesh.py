#!/usr/bin/env python3
"""Pose the FR3 display rig from the scene builder's lab-raw.glb with Blender.

The Blender glTF importer restores the MJCF Z-up basis. Arm joints come from
replay; the Robotiq opening comes from the corresponding recorded robot state.
"""
import argparse
import json
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('glb', type=Path, help='uncompressed lab-raw.glb from tools/scene/build.py')
    p.add_argument('kinematics', type=Path)
    p.add_argument('motion', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--episode', type=Path, required=True, help='recording with per-frame robot state')
    args = p.parse_args()
    frames = np.load(args.motion)['joints']
    opening = []
    for i,q in enumerate(frames):
        meta = json.loads((args.episode / 'frames' / f'{i:04d}_meta.json').read_text())
        np.testing.assert_allclose(q, meta['qpos'], rtol=0, atol=1e-6)
        # DROID records 1 − (gripper width / max width); the GLB rig takes
        # the open fraction, 0 at closed and 1 at fully open.
        opening.append(float(np.clip(1 - meta['robot_state']['gripper_position'],0,1)))
    kin = json.loads(args.kinematics.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    root = bpy.data.objects['fr3_link0']
    board = bpy.data.objects.get('ChArUco')
    excluded = set(board.children_recursive) | {board} if board else set()
    meshes = [o for o in root.children_recursive if o.type == 'MESH' and o not in excluded]
    names = kin['arm_joint_names'] + kin['gripper']['joints']
    vertices, faces, colors, parts_by_vertex = [], [], [], []
    index = 0
    for o in meshes:
        m = o.data
        m.calc_loop_triangles()
        local_f = np.array([tuple(f.vertices) for f in m.loop_triangles])
        faces.append(local_f + index)
        index += len(m.vertices)
        # Retain the shells/joints contrast of the scene's materials, retinted
        # to the paper's beige robot for the explainer figure.
        slots = [s.material for s in o.material_slots]
        per_slot = []
        for mat in slots:
            principled = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            c = np.array(principled.inputs['Base Color'].default_value[:3]) if principled else [0.5] * 3
            light = np.clip(np.mean(c) ** 0.45, 0, 1)
            per_slot.append(np.array([144, 130, 112]) * (1 - light) + np.array([240, 226, 198]) * light)
        co = np.tile(np.array([229, 218, 198]), (len(m.vertices), 1))
        for f in m.loop_triangles:
            if per_slot:
                co[list(f.vertices)] = per_slot[f.material_index]
        colors.append(co)
        parents = set()
        parent = o.parent
        while parent is not None and parent != root:
            parents.add(parent.name)
            parent = parent.parent
        part = (4 if 'c_housing' in parents else 3 if 'm_bracket' in parents else
                2 if 'g_base_mount' in parents else 1)
        parts_by_vertex.append(np.full(len(m.vertices), part, dtype=np.uint8))
    gripper = bpy.data.objects['g_base']
    gripper_frames = []
    grip_table = np.asarray(kin['gripper']['samples_closed_to_open'])
    for q, amount in zip(frames, opening, strict=True):
        sample = amount * (len(grip_table) - 1)
        lo = int(sample)
        hi = min(lo+1, len(grip_table)-1)
        grip_q = (1 - (sample-lo)) * grip_table[lo] + (sample-lo) * grip_table[hi]
        for name, angle in zip(names, [*q[:7], *grip_q], strict=True):
            j = kin['joints'][name]
            node = bpy.data.objects[j['node']]
            turn = Quaternion(Vector(j['axis']), float(angle) - j['ref'])
            rest = Quaternion(j['rest_quat_wxyz'])
            pivot = Vector(j['origin'])
            node.rotation_mode = 'QUATERNION'
            node.rotation_quaternion = rest @ turn
            node.location = Vector(j['rest_pos']) + rest @ (pivot - (turn @ pivot))
        bpy.context.view_layer.update()
        parts = []
        world_to_base = root.matrix_world.inverted()
        gripper_frames.append(np.array(world_to_base @ gripper.matrix_world))
        for o in meshes:
            m = world_to_base @ o.matrix_world
            p = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
            o.data.vertices.foreach_get('co', p)
            matrix = np.array(m)
            parts.append(p.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        vertices.append(np.concatenate(parts).astype(np.float32))
    np.savez_compressed(args.out, vertices=np.stack(vertices), faces=np.concatenate(faces),
                        colors=np.concatenate(colors).astype(np.uint8),
                        opening=np.asarray(opening), geometry='FR3 + Robotiq 2F-85',
                        component=np.concatenate(parts_by_vertex), gripper_frame=np.stack(gripper_frames))


if __name__ == '__main__':
    main()
