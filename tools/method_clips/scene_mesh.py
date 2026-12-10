#!/usr/bin/env python3
"""Pose the FR3 display rig from the scene builder's lab-raw.glb with Blender.

The Blender glTF importer restores the MJCF Z-up basis. This is a display
mesh only; HECK's actual Panda render/crops are obtained in prepare.py.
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
    args = p.parse_args()
    frames = np.load(args.motion)['joints']
    kin = json.loads(args.kinematics.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.glb.resolve()))
    root = bpy.data.objects['fr3_link0']
    board = bpy.data.objects.get('ChArUco')
    excluded = set(board.children_recursive) | {board} if board else set()
    meshes = [o for o in root.children_recursive if o.type == 'MESH' and o not in excluded]
    names = kin['arm_joint_names'] + kin['gripper']['joints']
    vertices, faces, colors = [], [], []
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
    for q in frames:
        for name, angle in zip(names, [*q[:7], *kin['gripper']['samples_closed_to_open'][-1]]):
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
        for o in meshes:
            m = root.matrix_world.inverted() @ o.matrix_world
            p = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
            o.data.vertices.foreach_get('co', p)
            matrix = np.array(m)
            parts.append(p.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3])
        vertices.append(np.concatenate(parts).astype(np.float32))
    np.savez_compressed(args.out, vertices=np.stack(vertices), faces=np.concatenate(faces),
                        colors=np.concatenate(colors).astype(np.uint8))


if __name__ == '__main__':
    main()
