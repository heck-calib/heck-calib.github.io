"""Build the Blender/glTF lab, DROID visual rig and MJCF FK metadata (metres, Z up).

Run with cip-render's Python. No simulator or project imports are needed.
"""
import argparse
from pathlib import Path
import json
from math import cos, pi, sin
import tomllib
import xml.etree.ElementTree as ET

import bpy
from mathutils import Matrix, Quaternion, Vector
import numpy as np

HOME = Path.home()
WEB = Path(__file__).resolve().parents[2]


def floats(text):
    return tuple(map(float, text.split()))


def props(attrs, key, fallback):
    return floats(attrs[key]) if key in attrs else fallback


def orientation(attrs):
    return Quaternion(props(attrs, 'quat', (1, 0, 0, 0))).normalized()


def place(obj, parent, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    obj.parent = parent
    obj.location = pos
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = quat
    return obj


def empty(name, parent=None, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    obj = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(obj)
    obj.empty_display_size = .025
    return place(obj, parent, pos, quat)


def srgb(rgb):
    channels = bytes.fromhex(rgb)
    return tuple(x / 12.92 if x < .04045 else ((x + .055) / 1.055)**2.4
                 for x in (v / 255 for v in channels)) + (1,)


def material(name, rgba, roughness=.45, metallic=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = rgba
    m.use_nodes = True
    p = m.node_tree.nodes.get('Principled BSDF')
    p.inputs['Base Color'].default_value = rgba
    p.inputs['Roughness'].default_value = roughness
    p.inputs['Metallic'].default_value = metallic
    return m


def painted(name, color, rough=.55, metal=0):
    return material(name, srgb(color), rough, metal)


def box(name, parent, pos, dims, mat, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        mod = obj.modifiers.new('Rounded edges', 'BEVEL')
        mod.width = bevel
        mod.segments = 3
        mod = obj.modifiers.new('Face normals', 'WEIGHTED_NORMAL')
        mod.keep_sharp = True
    if mat:
        obj.data.materials.append(mat)
    return place(obj, parent, pos)


def cylinder(name, parent, pos, radius, depth, mat, quat=(1, 0, 0, 0), vertices=40):
    bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth)
    obj = bpy.context.object
    obj.name = name
    if mat:
        obj.data.materials.append(mat)
    for poly in obj.data.polygons:
        poly.use_smooth = len(poly.vertices) == 4
    return place(obj, parent, pos, quat)


class MJCF:
    """Subset used by the four pinned files: nested defaults, hinge and visual geom types."""

    def __init__(self, path, prefix, palette=None):
        self.xml = ET.parse(path).getroot()
        self.prefix = prefix
        self.meshdir = path.parent / self.xml.find('compiler').get('meshdir', '') if self.xml.find('compiler') is not None else path.parent
        self.defaults = {'': {}}
        self.joints = {}
        self.nodes = {}
        self.home = {}
        self.cache = {}
        palette = palette or {}
        for default in self.xml.findall('default'):
            self.read_defaults(default, {})
        self.meshes = {}
        for mesh in self.xml.findall('asset/mesh'):
            attrs = self.attrs(mesh)
            self.meshes[mesh.get('name', Path(mesh.get('file')).stem)] = attrs
        self.materials = {}
        for mat in self.xml.findall('asset/material'):
            name = mat.get('name')
            self.materials[name] = material(prefix + name, palette.get(name, floats(mat.get('rgba'))),
                                            float(mat.get('roughness', .38)), float(mat.get('metallic', 0)))

    def read_defaults(self, item, parent):
        d = dict(parent)
        for child in item:
            if child.tag != 'default':
                d[child.tag] = {**d.get(child.tag, {}), **child.attrib}
        self.defaults[item.get('class', '')] = d
        for child in item.findall('default'):
            self.read_defaults(child, d)

    def attrs(self, element, inherited=''):
        cls = element.get('class', inherited)
        return {**self.defaults[cls].get(element.tag, {}), **element.attrib}

    def load_mesh(self, name, mat):
        key = (name, mat.name if mat else None)
        if key in self.cache:
            obj = bpy.data.objects.new(name, self.cache[key])
            bpy.context.collection.objects.link(obj)
            return obj
        attrs = self.meshes[name]
        path = self.meshdir / attrs['file']
        if path.suffix == '.obj':
            bpy.ops.wm.obj_import(filepath=str(path), forward_axis='NEGATIVE_Y', up_axis='Z',
                                  use_split_objects=False, use_split_groups=False)
        else:
            bpy.ops.wm.stl_import(filepath=str(path), forward_axis='NEGATIVE_Y', up_axis='Z',
                                  use_scene_unit=False, global_scale=1)
        obj = bpy.context.selected_objects[0]
        obj.name = name
        # MJCF assets are authored in the same XYZ basis as their body. Bake asset-only
        # scale/refpose once, so local body translation is always in metres.
        scale = props(attrs, 'scale', (1, 1, 1))
        inv = Quaternion(props(attrs, 'refquat', (1, 0, 0, 0))).normalized().inverted()
        ref = Vector(props(attrs, 'refpos', (0, 0, 0)))
        for v in obj.data.vertices:
            v.co = inv @ (Vector(tuple(a * b for a, b in zip(v.co, scale))) - ref)
        # Menagerie's split OBJs have non-resolving placeholder MTL references; their
        # individual colours are authored by the explicit MJCF geom materials.
        if mat:
            obj.data.materials.clear()
            obj.data.materials.append(mat)
        elif not obj.data.materials:
            obj.data.materials.append(painted(self.prefix + 'unassigned visual', '777978'))
        if path.suffix == '.obj' and not obj.data.has_custom_normals:
            for poly in obj.data.polygons:
                poly.use_smooth = True
        self.cache[key] = obj.data
        return obj

    def body(self, element, parent, inherited=''):
        cls = element.get('childclass', inherited)
        name = self.prefix + element.get('name')
        pos = props(element.attrib, 'pos', (0, 0, 0))
        quat = orientation(element.attrib)
        node = empty(name, parent, pos, quat)
        self.nodes[name] = node
        for el in element.findall('joint'):
            a = self.attrs(el, cls)
            self.joints[self.prefix + a['name']] = {
                'node': name, 'parent': parent.name, 'axis': props(a, 'axis', (0, 0, 1)),
                'origin': props(a, 'pos', (0, 0, 0)), 'limits': floats(a['range']),
                'rest_pos': pos, 'rest_quat_wxyz': tuple(quat), 'ref': float(a.get('ref', 0)),
            }
        for el in element.findall('geom'):
            a = self.attrs(el, cls)
            if a.get('group', '0') != '2':
                continue
            mat = self.materials.get(a.get('material'))
            pos = props(a, 'pos', (0, 0, 0))
            quat = orientation(a)
            if a['type'] == 'mesh':
                place(self.load_mesh(a['mesh'], mat), node, pos, quat)
            elif a['type'] == 'cylinder':
                radius, half = floats(a['size'])
                cylinder(a['name'], node, pos, radius, 2 * half, mat, quat)
            else:
                raise ValueError(f'Unsupported visual geom: {a}')
        for child in element.findall('body'):
            self.body(child, node, cls)
        return node

    def import_into(self, parent):
        return [self.body(el, parent) for el in self.xml.findall('worldbody/body')]


def apply_hinge(node, joint, angle):
    r = Quaternion(joint['rest_quat_wxyz'])
    turn = Quaternion(joint['axis'], angle - joint['ref'])
    pivot = Vector(joint['origin'])
    node.rotation_quaternion = r @ turn
    node.location = Vector(joint['rest_pos']) + r @ (pivot - turn @ pivot)


def gripper_coupling(grip):
    eq = [el.attrib for el in grip.xml.findall('equality/joint')]
    split = [el.attrib for el in grip.xml.findall('tendon/fixed/joint')]
    anchors = [el.attrib for el in grip.xml.findall('equality/connect')]
    j = grip.joints
    driver_poly = floats(eq[0]['polycoef'])
    driver_right = grip.prefix + eq[0]['joint1']
    driver_left = grip.prefix + eq[0]['joint2']
    ids = [driver_right, driver_left]
    for el in anchors:
        follower, coupler = (grip.prefix + el[k] + '_joint' for k in ('body1', 'body2'))
        spring = j[follower]['parent'] + '_joint'
        ids += [coupler, spring, follower]
    right, left, *mechanism = ids
    angles = np.linspace(*j[left]['limits'], 81)
    table = []
    saved = [np.zeros(3), np.zeros(3)]

    def matrix(key, theta):
        spec = j[key]
        rest = Quaternion(spec['rest_quat_wxyz'])
        pivot = Vector(spec['origin'])
        turn = Quaternion(spec['axis'], theta)
        m = (rest @ turn).to_matrix().to_4x4()
        m.translation = Vector(spec['rest_pos']) + rest @ (pivot - turn @ pivot)
        return m

    # Each connect fixes a point in both link frames. Choose the free linkage
    # degree of freedom so the pad stays parallel to its rest orientation.
    # Solve only one plane (Y/Z in each driver's parent); X is invariant.
    for angle in angles:
        values = [sum(c * angle**i for i, c in enumerate(driver_poly)), angle]
        for s, (eq_anchor, driver) in enumerate(zip(anchors, (right, left))):
            coupler, spring, follower = mechanism[3*s:3*s+3]
            anchor_f = Vector(floats(eq_anchor['anchor']))
            anchor_g = ((matrix(driver, 0) @ matrix(coupler, 0)).inverted()
                        @ (matrix(spring, 0) @ matrix(follower, 0) @ anchor_f))
            drive = matrix(driver, values[s])

            def error(x, stop=None):
                a = matrix(spring, x[1]) @ matrix(follower, x[2]) @ anchor_f
                b = drive @ matrix(coupler, x[0]) @ anchor_g
                return np.array([a.y - b.y, a.z - b.z, .04 * ((x[1] + x[2]) if stop is None else (x[0] - stop))])

            def solve(x, stop=None):
                x = x.copy()
                for _ in range(20):
                    err = error(x, stop)
                    if np.linalg.norm(err) < 4e-8:
                        break
                    jac = np.column_stack([(error(x + d, stop) - error(x - d, stop)) / 2e-4
                                           for d in np.eye(3) * 1e-4])
                    x -= np.linalg.solve(jac, err)
                assert np.linalg.norm(error(x, stop)) < 3e-6, (angle, x, error(x, stop))
                return x

            x = solve(saved[s])
            lo, hi = j[coupler]['limits']
            if not lo <= x[0] <= hi:
                x = solve(x, np.clip(x[0], lo, hi))
            # At the fully closed stop the spring can overshoot by <0.0004 rad.
            clamped = np.array([np.clip(v, *j[k]['limits']) for k, v in zip((coupler, spring, follower), x)])
            assert np.linalg.norm(error(clamped)[:2]) < 4e-5, (angle, x)
            x = clamped
            saved[s] = x
            values.extend(x)
        table.append([round(v, 7) for v in values])
    return {'description': '1 fully open, 0 fully closed. Symmetric tendon; geometric pad-parallel closure, not contact dynamics.',
            'joints': ids, 'driver_equality': eq, 'tendon': split, 'connect': anchors,
            'samples_closed_to_open': table[::-1]}


def build_robot(m, d):
    recipe = tomllib.loads((d / 'assembled/droid/package.toml').read_text())['composition']
    arm_part = tomllib.loads((d / 'parts/arms/fr3/package.toml').read_text())
    root = empty('DROID')
    arm = MJCF(m / 'franka_fr3/fr3.xml', '', {'white': srgb('e5dac6'), 'black': srgb('4b4c4b'),
                                              'gray': srgb('b6b6b2')})
    arm.import_into(root)
    flange = arm_part['interface']['frames']['flange']
    site = arm.xml.find(".//site[@name='attachment_site']")
    assert tuple(flange['origin']['position']) == floats(site.get('pos'))
    flange_node = empty('flange', arm.nodes[flange['link']], flange['origin']['position'], flange['origin']['quat'])
    gripper = MJCF(m / 'robotiq_2f85/2f85.xml', 'g_', {'black': srgb('454747'), 'gray': srgb('888a89')})
    mount_path = d / 'parts/mounts/droid_zed_mini_wrist_mount'
    bracket = MJCF(mount_path / 'model.xml', 'm_', {'printed_polymer': srgb('8b8170')})
    for key, importer in [('eef_arm', gripper), ('mount', bracket)]:
        pose = next(item['pose'] for item in recipe['mounts'] if item['child'] == key)
        mount = empty(key + '_at_flange', flange_node, pose['position'], pose['quat'])
        importer.import_into(mount)
    bracket_part = tomllib.loads((mount_path / 'package.toml').read_text())
    sensor = bracket_part['interface']['frames']['camera_mount']
    sensor_mount = empty('m_camera_mount', bracket.nodes['m_' + sensor['link']], sensor['pose'][:3], sensor['pose'][3:])
    MJCF(d / 'parts/cameras/zed_mini/model.xml', 'c_').import_into(sensor_mount)
    tcp = next(f for f in recipe['frames'] if f['name'] == 'tcp')
    tcp_node = empty('tcp', gripper.nodes[tcp['link']], tcp['origin']['position'], tcp['origin']['quat'])
    joints = {**arm.joints, **gripper.joints}
    home = recipe['keyframes']['home']
    for name, spec in joints.items():
        apply_hinge(bpy.data.objects[spec['node']], spec, home[name])
    return root, tcp_node, {'version': 1, 'local_frame': 'MJCF_Z_UP', 'robot': root.name, 'tcp': tcp_node.name,
                            'arm_joint_names': list(arm.joints), 'home': home, 'joints': joints,
                            'gripper': gripper_coupling(gripper),
                            'tcp_chain': [{ 'node': node.name, 'parent': node.parent.name,
                                            'rest_pos': tuple(node.location),
                                            'rest_quat_wxyz': tuple(node.rotation_quaternion)}
                                          for node in (flange_node, bpy.data.objects['eef_arm_at_flange'],
                                                       gripper.nodes['g_base_mount'], gripper.nodes['g_base'], tcp_node)]}


def board(tcp):
    # DROID droid/misc/parameters.py + calibration/calibration_utils.py at
    # 33ae6a67274f36d2e29525b86f23a56616ef43a7. The shopping list points to
    # Calib.io CCT300200C: 300 × 200 × 6 mm Al/LDPE, 6 mm corner radius.
    import cv2
    print('OpenCV', cv2.__version__, cv2.__file__, flush=True)
    aruco = cv2.aruco
    target = aruco.CharucoBoard((14, 9), .020, .016, aruco.getPredefinedDictionary(aruco.DICT_5X5_100))
    target.setLegacyPattern(True)  # Equivalent to DROID's older CharucoBoard_create.
    w, h = 1500, 1000
    gray = target.generateImage((w, h), marginSize=50, borderBits=1)
    found, _, _, _ = aruco.CharucoDetector(target).detectBoard(gray)
    assert found is not None and len(found) == 13 * 8
    pixels = np.ones((h, w, 4), dtype=np.float32)
    pixels[..., :3] = (gray[::-1, :, None] / 255) * .88 + .006
    image = bpy.data.images.new('DROID ChArUco 14x9 DICT_5X5_100', width=w, height=h, alpha=False)
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    print_mat = painted('Matte ChArUco print', 'ffffff', .76)
    node = print_mat.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = image
    print_mat.node_tree.links.new(node.outputs['Color'], print_mat.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
    back = painted('Composite target aluminium back', 'c2c5c3', .68, .12)
    edge = painted('Composite target LDPE edge', '44474a', .75)

    # Board facing and insertion approximated from ChArUco detection + solvePnP
    # on pose_01/pose_20 RGB, the run's reference camera pose and DROID FK.
    # Camera-facing normal is approximately +TCP X; the long edge is along
    # TCP Y. The plate backs directly against the closed gripper, with no handle.
    horizontal = Vector((0, -1, 0))
    down = Vector((-.087, 0, .996)).normalized()
    inward = horizontal.cross(down)
    basis = Matrix((horizontal, down, inward)).transposed().to_quaternion()
    root = empty('ChArUco', tcp, (.035, .009, -.011), basis)
    width, height, thick, radius = .300, .200, .006, .006
    ring = []
    for i, (cx, cy) in enumerate([(width/2 - radius, height/2 - radius), (-width/2 + radius, height/2 - radius),
                                   (-width/2 + radius, -height/2 + radius), (width/2 - radius, -height/2 + radius)]):
        for j in range(6):
            angle = (i + j / 5) * pi/2
            ring.append((cx + radius*cos(angle), cy + radius*sin(angle)))
    n = len(ring)
    faces = [list(reversed(range(n))), list(range(n, 2*n))]
    faces.extend((a, (a+1) % n, (a+1) % n + n, a+n) for a in range(n))
    mesh = bpy.data.meshes.new('CCT300200C plate')
    mesh.from_pydata([(x, y, z) for z in (-thick/2, thick/2) for x, y in ring], [], faces)
    obj = bpy.data.objects.new('Composite calibration board', mesh)
    bpy.context.collection.objects.link(obj)
    place(obj, root)
    for mat in (print_mat, back, edge):
        mesh.materials.append(mat)
    uv = mesh.uv_layers.new()
    for poly in mesh.polygons:
        poly.material_index = min(poly.index, 2)
        for v in poly.loop_indices:
            co = mesh.vertices[mesh.loops[v].vertex_index].co
            uv.data[v].uv = (co.x/width + .5, .5 - co.y/height)
    return root


def external_camera():
    # Nominal ZED 2i silhouette, authored from dimensions/photos (no vendor mesh).
    # Mesh local Blender +Y is optical forward, +Z up, X right, origin at left lens.
    root = empty('ZED_2i')
    shell = painted('2i charcoal aluminium', '3c4247', .36, .25)
    insert = painted('2i front panel', '24282b', .55)
    trim = painted('2i lens surround', '111719', .35)
    glass = painted('2i coated optics', '335361', .19, .2)
    highlight = painted('2i lens reflection', '617f84', .23, .15)
    grey = painted('2i vents and badge', '777e80', .5)
    box('Stereo camera housing · 175 × 30 × 33 mm', root, (.06, -.015, 0), (.175, .030, .033), shell, .005)
    box('Recessed faceplate', root, (.06, .0001, 0), (.164, .003, .026), insert, .004)
    for x in (0, .12):
        rot = Quaternion((1, 0, 0), pi/2)
        cylinder('Lens trim', root, (x, .002, 0), .0113, .003, trim, rot)
        cylinder('Lens coating', root, (x, .0039, 0), .00825, .001, glass, rot)
        cylinder('Lens pupil', root, (x, .0045, 0), .0048, .00055, trim, rot)
        cylinder('Lens glint', root, (x-.0023, .0049, .0028), .0011, .0003, highlight, rot, 16)
    for x in (.039, .043, .047, .073, .077, .081):
        box('Stereo grille', root, (x, .0018, .002), (.0013, .001, .008), grey, .0004)
    box('Status lamp', root, (.06, .0018, -.006), (.007, .001, .0013), highlight, .0003)
    box('Camera shoe', root, (.06, -.015, -.021), (.035, .022, .010), trim, .002)
    return root


def lab(texture_path):
    root = empty('Lab')
    wall = painted('Mineral-painted wall', 'dfded8', .92)
    floor = painted('Warm concrete floor', 'acaca1', .84)
    rail = painted('Charcoal powdercoat', '373e40', .66, .15)
    wood = painted('Natural white oak · Poly Haven White Oak Veneer', 'e1ceb1', .72)
    # Gently lift the texture toward the reference's blonde unfinished oak.
    # Store the adjustment in the exported texture so offline and web match.
    source = bpy.data.images.load(str(texture_path))
    w, h = source.size
    texels = np.empty(w*h*4, dtype=np.float32)
    source.pixels.foreach_get(texels)
    rgb = texels.reshape(h, w, 4)[..., :3]
    rgb *= .79
    rgb += [.188, .160, .118]
    img = bpy.data.images.new('White Oak Veneer · light finish', width=w, height=h, alpha=False)
    img.pixels.foreach_set(texels)
    # This photo texture does not need the PNG fidelity of the fiducials.
    jpg = texture_path.parent / 'white_oak_light_finish.jpg'
    img.filepath_raw = str(jpg)
    img.file_format = 'JPEG'
    img.save(quality=88)
    img = bpy.data.images.load(str(jpg))
    img.name = 'White Oak Veneer · light finish'
    node = wood.node_tree.nodes.new('ShaderNodeTexImage')
    node.image = img
    wood.node_tree.links.new(node.outputs['Color'], wood.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
    pale = painted('Window frame and skirting', 'f0efea', .7)
    green = painted('Lab storage · sage', '81948e', .68)
    rubber = painted('Bench mat', '464b47', .94)
    glass = painted('Soft daylight through frosted glass', 'edece5', .5)
    glass.node_tree.nodes.get('Principled BSDF').inputs['Emission Color'].default_value = srgb('d4e2ec')
    glass.node_tree.nodes.get('Principled BSDF').inputs['Emission Strength'].default_value = .33
    box('Concrete slab', root, (0, 0, -.82), (6.7, 6.2, .12), floor)
    box('Back wall', root, (-1.76, 0, .68), (.13, 6, 2.9), wall)
    box('Return wall', root, (.72, 2.68, .68), (4.95, .13, 2.9), wall)
    box('Near-side wall', root, (.72, -3.04, .68), (4.95, .13, 2.9), wall)
    box('Near-side skirting', root, (.72, -2.963, -.707), (4.95, .027, .092), pale, .004)
    box('Back skirting', root, (-1.68, 0, -.707), (.027, 6, .092), pale, .004)
    box('Return skirting', root, (.72, 2.60, -.707), (4.95, .027, .092), pale, .004)
    # Large frosted lab windows, against the rear wall.
    for i in range(2):
        y = .59 + .66*i
        box('Window recessed pane', root, (-1.685, y, .97), (.027, .644, .94), glass, .003)
        for yy in (y-.322, y+.322):
            box('Mullion', root, (-1.652, yy, .97), (.06, .026, .99), pale, .004)
    for z in (.49, 1.45):
        box('Window frame', root, (-1.646, .92, z), (.08, 1.35, .039), pale, .004)
    box('Deep sill', root, (-1.606, .92, .455), (.177, 1.40, .033), pale, .005)
    # A separate cabinet and small lab parts provide scale without cluttering the bench.
    box('Storage cabinet carcass', root, (-1.29, 1.64, -.455), (.62, 1.32, .56), green, .015)
    box('Storage cabinet counter', root, (-1.29, 1.64, -.15), (.66, 1.36, .052), wood, .009)
    for y in (1.21, 1.64, 2.07):
        box('Cabinet door', root, (-.974, y, -.433), (.027, .419, .467), green, .008)
        box('Cabinet pull', root, (-.945, y, -.262), (.032, .115, .015), rail, .006)
    for i in range(3):
        y = 1.39 + .27*(i % 2)
        z = -.070 + .105*(i // 2)
        box('Instrument case', root, (-1.33, y, z), (.31, .244, .103), rail, .012)
        box('Instrument case latch', root, (-1.172, y, z+.023), (.016, .065, .031), pale, .003)
    # Schematic DROID cart, with base origin on its dark deck. The wood table
    # is a separate surface in the footage, beside (not beneath) the robot.
    cart = painted('Cart anodized deck', '363b3e', .69, .13)
    silver = painted('Mounting rails', 'a0aaa8', .44, .24)
    box('DROID cart deck', root, (-.045, 0, -.022), (.84, .734, .044), cart, .012)
    box('Cart lower equipment shelf', root, (-.045, 0, -.56), (.79, .69, .044), cart, .010)
    for x in (-.39, .30):
        for y in (-.30, .30):
            box('Cart vertical extrusion', root, (x, y, -.316), (.046, .046, .55), rail, .004)
            box('Cart caster bracket', root, (x, y, -.637), (.055, .06, .055), rail, .004)
            cylinder('Cart caster', root, (x, y, -.708), .052, .033, rubber, Quaternion((1, 0, 0), pi/2))
    for y in (-.087, .087):
        box('Schematic robot mounting rail', root, (.005, y, .004), (.315, .018, .008), silver, .0015)
        for x in (-.125, .128):
            cylinder('Bench fixing bolt', root, (x, y, .010), .0065, .006, rail, vertices=12)
    box('Control enclosure', root, (-.287, .17, .041), (.20, .21, .082), rail, .007)
    box('Controller on lower shelf', root, (-.19, .13, -.485), (.29, .28, .099), cart, .007)
    for y in (-.08, -.127):
        box('Cart side tray', root, (-.15, y, -.553), (.39, .018, .018), silver, .002)
    slab = box('Schematic maple workbench', root, (1.035, .09, -.141), (1.04, 1.08, .052), wood, .010)
    for poly in slab.data.polygons:
        for v in poly.loop_indices:
            co = slab.data.vertices[slab.data.loops[v].vertex_index].co
            slab.data.uv_layers.active.data[v].uv = (co.x/1.04+.5, (co.y/1.08 if abs(poly.normal.z) > .5 else co.z/1.08)+.5)
    for x in (.57, 1.49):
        for y in (-.39, .57):
            box('Table square tube leg', root, (x, y, -.456), (.043, .043, .586), rail, .005)
            box('Table levelling foot', root, (x, y, -.744), (.077, .068, .03), rubber, .006)
        box('Table crossmember', root, (x, .09, -.31), (.041, .95, .038), rail, .004)
    for y in (-.39, .57):
        box('Table apron', root, (1.035, y, -.192), (.93, .042, .046), rail, .004)
    # A muted orange accent wall and whiteboard echo the reference lab without
    # reproducing any of its contents.
    orange = painted('Lab accent wall', 'c77e4e', .94)
    box('Warm wall panel', root, (.63, 2.609, .59), (2.24, .011, 2.67), orange)
    box('Whiteboard rear frame', root, (.42, 2.568, .83), (1.27, .04, .73), silver, .015)
    box('Whiteboard face', root, (.42, 2.545, .83), (1.22, .012, .68), pale, .010)
    box('Whiteboard tray', root, (.42, 2.514, .463), (.64, .075, .021), rail, .004)
    box('Orange rear lab panel', root, (-1.686, -.716, .59), (.012, 2.04, 2.67), orange)
    box('Rear whiteboard frame', root, (-1.653, -.623, .84), (.035, 1.27, .72), silver, .013)
    box('Rear whiteboard face', root, (-1.631, -.623, .84), (.012, 1.22, .67), pale, .010)
    box('Rear whiteboard marker tray', root, (-1.604, -.603, .486), (.07, .75, .019), rail, .003)
    marker = painted('Dry-erase markers', '343952', .42)
    for y, side in ((-.381, rail), (-.51, marker)):
        for x, mat in ((-1.592, side), (-1.607, pale)):
            cylinder('Erase marker', root, (x, y, .503), .007, .011 if mat == side else .086, mat,
                     Quaternion((1, 0, 0), pi/2), vertices=14)
    box('Small board eraser', root, (-1.602, -.828, .501), (.028, .073, .015), rubber, .003)
    return root


def camera_at(name, pos, target, lens):
    data = bpy.data.cameras.new(name)
    data.lens = lens
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    cam.location = pos
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    return cam


def render_checks(work, camera_model, board_root, meta, example_path):
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.samples = 24
    s.cycles.use_denoising = True
    s.render.threads_mode = 'FIXED'
    s.render.threads = 12
    s.render.resolution_x = 1200
    s.render.resolution_y = 760
    s.render.resolution_percentage = 100
    s.world = bpy.data.worlds.new('Soft daylight ambient')
    s.world.use_nodes = True
    s.world.node_tree.nodes.get('Background').inputs[0].default_value = (.79, .77, .73, 1)
    s.world.node_tree.nodes.get('Background').inputs[1].default_value = .24
    for name, pos, power, size, rgb in [('Key', (1.1, -2, 2.7), 235, 2.1, (1, .86, .70)),
                                         ('Window fill', (-1.45, .6, 1.37), 120, 1.5, (.78, .89, 1)),
                                         ('Rim', (1.65, 1.25, 1.75), 60, 1.4, (1, 1, .95))]:
        data = bpy.data.lights.new(name, 'AREA')
        data.energy, data.size, data.color = power, size, rgb
        light = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(light)
        light.location = pos
        light.rotation_euler = (Vector((.25, 0, .28)) - light.location).to_track_quat('-Z', 'Y').to_euler()
    camera_model.location = (1.05, .78, .64)
    camera_model.rotation_quaternion = (Vector((.24, 0, .42)) - camera_model.location).to_track_quat('Y', 'Z')
    rail = painted('Stand powdercoat', '31383a', .64)
    bpy.context.view_layer.update()
    shoe = camera_model.matrix_world @ Vector((.06, -.015, -.025))
    z = 0 if abs(shoe.x + .045) < .42 and abs(shoe.y) < .367 else -.115 if abs(shoe.x - 1.035) < .52 and abs(shoe.y - .09) < .54 else -.76
    cylinder('Illustrative stand', None, (shoe.x, shoe.y, (shoe.z + z) / 2), .014, shoe.z - z, rail)
    box('Stand foot', None, (shoe.x, shoe.y, z + .0095), (.20, .19, .019), rail, .007)
    for name, pos, target, lens in [('blender-room', (2.48, -2.16, 1.48), (.40, .205, .32), 43),
                                     ('blender-wrist', (.70, -.75, .81), (.41, .004, .439), 60),
                                     ('blender-wrist-back', (.27, .70, .36), (.40, .02, .464), 58)]:
        s.camera = camera_at(name, pos, target, lens)
        s.render.filepath = str(work / (name + '.png'))
        bpy.ops.render.render(write_still=True)
    if example_path.exists():
        data = json.loads(example_path.read_text())
        pose = data['methods']['checkerboard']['steps'][4]
        angles = dict(zip(meta['arm_joint_names'], pose['q']))
        angles.update(zip(meta['gripper']['joints'], meta['gripper']['samples_closed_to_open'][0]))
        for name, angle in angles.items():
            spec = meta['joints'][name]
            apply_hinge(bpy.data.objects[spec['node']], spec, angle)
        for obj in board_root.children_recursive:
            obj.hide_render = False
        bpy.context.view_layer.update()
        centre = board_root.matrix_world.translation
        normal = board_root.matrix_world.to_3x3() @ Vector((0, 0, -1))
        s.camera = camera_at('ChArUco close-up', centre + normal*.72 + Vector((0, -.04, .13)), centre + Vector((0, 0, .067)), 43)
        s.render.filepath = str(work / 'blender-charuco.png')
        bpy.ops.render.render(write_still=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--menagerie', type=Path, default=HOME / '.cache/unienv_sim/corpus/mujoco_menagerie')
    p.add_argument('--robots', type=Path, default=HOME / 'Documents/Projects/UniEnvDev/unienv-sim-wrist-cameras/library/robots')
    p.add_argument('--work', type=Path, default=WEB.parent / 'scene_build')
    p.add_argument('--out', type=Path, default=WEB / 'static/scene', help='Kinematics output directory')
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    print('Blender', bpy.app.version_string, bpy.__file__, 'NumPy', np.__version__, np.__file__, flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    root, tcp, meta = build_robot(args.menagerie, args.robots)
    board_root = board(tcp)
    lab(args.work / 'textures/white_oak_veneer_diff_1k.jpg')
    camera = external_camera()
    bpy.ops.export_scene.gltf(filepath=str(args.work / 'lab-raw.glb'), export_format='GLB',
                             export_yup=True, export_apply=True, export_animations=False)
    (args.out / 'kinematics.json').write_text(json.dumps(meta, indent=2) + '\n')
    if args.render:
        for obj in board_root.children_recursive:
            obj.hide_render = True
        render_checks(args.work, camera, board_root, meta, args.out / 'streams/example.json')
        bpy.ops.wm.save_as_mainfile(filepath=str(args.work / 'heck-lab.blend'))


if __name__ == '__main__':
    main()
