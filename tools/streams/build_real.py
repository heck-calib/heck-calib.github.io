#!/usr/bin/env python3
"""Build real stream v1 in a staging directory. Use MUJOCO_GL=egl (headless)."""

import os
os.environ.setdefault("MUJOCO_GL", "egl")  # before importing mujoco

import argparse
import io
import math
from pathlib import Path
import tomllib
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import PIL
from PIL import Image, ImageFilter

from real_common import (DEFAULT_PLACEMENT, JOINTS, METHODS, POSES, PRIVACY_NOTE, PUBLIC_SOURCE,
                         encode, load, matrix, paper_inputs, require)

W, H, HZ = 1280, 720, 30
# DROID's local Polymetis config supplies the Panda URDF to the timing planner.
DROID_TIMING_VEL = np.array([2.175] * 4 + [2.610] * 3)
DROID_HARD_LIMITS = np.array([
    [-2.65, 2.65], [-1.68, 1.68], [-2.80, 2.80], [-2.95, -.16],
    [-2.70, 2.70], [.45, 4.40], [-2.90, 2.90],
])


def interpolate(q0, q1, intervals):
    u = np.arange(1, intervals + 1)[:, None] / intervals
    return q0 + (q1 - q0) * (u**3 * (10 + u * (-15 + 6*u)))


def make_path(method, last, before, after, target, requested, delta):
    """Polymetis rest-to-rest minimum jerk, re-anchored to the recorded endpoints.

    There are no high-rate state traces. Durations exclude RPC/settling/resends.
    Checkerboard uses equal planned joint-space sub-moves; interior measured
    stops weren't logged, so distribute the observed displacement the same way.
    """
    n = max(1, math.ceil(np.max(abs(requested-before))/delta - 1e-9)) if method == "checkerboard" else 1
    path = []
    # Drift between exposure k-1 and the start of the next command is real,
    # but its time course is unknown; join smoothly over 2 or 3 frame intervals.
    gap = float(np.max(abs(before-last)))
    if gap > .0001:
        path.extend(interpolate(last, before, 2 if gap < .01 else 3))
    for i in range(n):
        a = before + (after-before)*(i/n)
        b = before + (after-before)*((i+1)/n)
        cmd_start = before + (requested-before)*(i/n) if i else before
        cmd_end = target if i == n-1 else before + (requested-before)*((i+1)/n)
        dur = np.clip(np.max(8*abs(cmd_end-cmd_start)/DROID_TIMING_VEL), 1., 4.)
        path.extend(interpolate(a, b, round(HZ*dur)))
    return np.round(path[:-1], 4).tolist(), n, gap


def import_model(path):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    meshdir = path.parent / (compiler.get("meshdir", "") if compiler is not None else "")
    for elem in root.findall("asset/mesh"):
        fname = elem.get("file")
        elem.set("name", elem.get("name", Path(fname).stem))
        elem.set("file", str((meshdir / fname).resolve()))
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
    return root


def attach(parent, name, pos, quat):
    return ET.SubElement(parent, "body", name=name, pos=" ".join(map(str, pos)), quat=" ".join(map(str, quat)))


def attach_wrist_camera(root, flange, robots):
    """Load the same visual-only DROID parts and mount poses as the browser rig."""
    recipe = tomllib.loads((robots / "assembled/droid/package.toml").read_text())["composition"]
    wrist_mount = next(m["pose"] for m in recipe["mounts"] if m["child"] == "mount")
    mount_path = robots / "parts/mounts/droid_zed_mini_wrist_mount"
    cam_path = robots / "parts/cameras/zed_mini"
    wrist = attach(flange, "bracket_at_flange", wrist_mount["position"], wrist_mount["quat"])
    parts = [("m_", mount_path), ("c_", cam_path)]
    for prefix, path in parts:
        part = import_model(path / "model.xml")
        for el in part.iter():
            for attr in ("name", "mesh", "material"):
                if attr in el.attrib:
                    el.set(attr, prefix + el.get(attr))
        for b in part.findall("worldbody/body"):
            for g in list(b.findall("geom")):
                if g.get("group") != "2":
                    b.remove(g)
        root.find("asset").extend(part.find("asset"))
        if prefix == "m_":
            wrist.extend(part.find("worldbody"))
            sensor = tomllib.loads((path / "package.toml").read_text())["interface"]["frames"]["camera_mount"]
            at = wrist.find(f"body[@name='m_{sensor['link']}']")
            cam = attach(at, "camera_on_bracket", sensor["pose"][:3], sensor["pose"][3:])
        else:
            cam.extend(part.find("worldbody"))


class Robot:
    def __init__(self, menagerie, kin, table_z, robots=None):
        root = import_model(menagerie / "franka_fr3/fr3.xml")
        gripper = import_model(menagerie / "robotiq_2f85/2f85.xml")
        # Namespace the gripper just as the viewer's DROID composition does.
        for el in gripper.iter():
            for attr in ("name", "class", "childclass", "mesh", "material", "body1", "body2", "joint", "joint1", "joint2", "tendon"):
                if attr in el.attrib:
                    el.set(attr, "g_" + el.get(attr))
        for section in ("default", "asset", "contact", "actuator", "tendon", "equality"):
            dst = root.find(section)
            if dst is None:
                dst = ET.SubElement(root, section)
            dst.extend(gripper.find(section))
        link = root.find(".//body[@name='fr3_link7']")
        site = link.find("site[@name='attachment_site']")
        yaw = np.radians(135 / 2)
        if robots:
            # The flange is rotated −45° relative to the unrotated Menagerie
            # attachment site. Use the exact fixed chain exported by the rig.
            flange_spec, grip_spec, *_ = kin["tcp_chain"]
            require(flange_spec["parent"] == "fr3_link7" and grip_spec["parent"] == "flange",
                    "unexpected flange chain")
            flange = attach(link, "at_flange", flange_spec["rest_pos"], flange_spec["rest_quat_wxyz"])
            adapter = attach(flange, "at_flange_7mm", grip_spec["rest_pos"], grip_spec["rest_quat_wxyz"])
            attach_wrist_camera(root, flange, robots)
        else:
            mount = ET.SubElement(link, "body", name="at_flange", pos=site.get("pos"),
                                  quat=f"{np.cos(yaw)} 0 0 {np.sin(yaw)}")
            adapter = ET.SubElement(mount, "body", name="at_flange_7mm", pos="0 0 .007")
        adapter.extend(gripper.find("worldbody"))
        # Suppress the intentional interface contact only (DROID recipe excludes both).
        for body in ("g_base_mount", "g_base"):
            ET.SubElement(root.find("contact"), "exclude", body1="fr3_link7", body2=body)
        root.remove(root.find("keyframe"))
        world = root.find("worldbody")
        # An infinite tabletop at the inferred real top, conservative laterally.
        ET.SubElement(world, "geom", name="tabletop", type="plane", pos=f"0 0 {table_z}", size="2 2 .05")
        ET.SubElement(world, "camera", name="zed", resolution=f"{W} {H}", sensorsize=f"{W} {H}",
                      focalpixel="523 523", principalpixel="0 0")
        vis = ET.SubElement(root, "visual")
        ET.SubElement(vis, "global", offwidth=str(W), offheight=str(H))
        ET.SubElement(vis, "map", znear=".002", zfar="15")
        self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = mj.MjData(self.m)
        self.ids = [self.m.joint(n).id for n in JOINTS]
        self.limits = self.m.jnt_range[self.ids].copy()
        self.grip_ids = [self.m.joint(n).qposadr[0] for n in kin["gripper"]["joints"]]
        self.grip_rows = np.asarray(kin["gripper"]["samples_closed_to_open"])
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = 0
        self.opt.geomgroup[2] = 1  # only the visible robot surface, never table or collision hulls
        self.opt.sitegroup[:] = 0
        self.cam = self.m.camera("zed").id
        self.table = self.m.geom("tabletop").id
        self.gripper_contact = {i for i in range(self.m.nbody) if self.m.body(i).name.startswith("g_")}
        self.geom_component = np.zeros(self.m.ngeom, dtype=np.uint8)
        for i in range(self.m.ngeom):
            if self.m.geom_group[i] == 2:
                name = self.m.body(self.m.geom_bodyid[i]).name
                self.geom_component[i] = 2 if name.startswith("g_") else 3 if name.startswith("m_") else 4 if name.startswith("c_") else 1
        self.flange_id = self.m.site("attachment_site").id

    def set_q(self, q, grip):
        d = self.d
        d.qpos[:7] = q
        pos = grip*(len(self.grip_rows)-1)
        a, b = int(pos), min(int(pos)+1, len(self.grip_rows)-1)
        d.qpos[self.grip_ids] = (1-pos+a)*self.grip_rows[a] + (pos-a)*self.grip_rows[b]
        mj.mj_kinematics(self.m, d)
        mj.mj_comPos(self.m, d)
        mj.mj_camlight(self.m, d)

    def contacts(self, q, grip):
        self.set_q(q, grip)
        mj.mj_collision(self.m, self.d)
        for c in self.d.contact:
            if c.dist >= -1e-8:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            b1, b2 = (int(self.m.geom_bodyid[g]) for g in (g1, g2))
            if self.table in (g1, g2):
                kind = "table"
            elif b1 in self.gripper_contact and b2 in self.gripper_contact:
                kind = "gripper_internal"
            else:
                kind = "self"
            yield kind, "/".join(sorted((self.m.body(b1).name or "world", self.m.body(b2).name or "world"))), float(c.dist)

    def set_camera(self, k, pose):
        self.m.cam_pos[self.cam] = pose[:3, 3]
        # MuJoCo local (right/up/back) to stream/OpenCV (right/down/forward).
        r = pose[:3, :3] @ np.diag([1., -1., -1.])
        mj.mju_mat2Quat(self.m.cam_quat[self.cam], r.ravel())
        # MuJoCo principal offsets are signed from the optical axis to the
        # image centre, in half-pixel window coordinates.
        self.m.cam_intrinsic[self.cam] = k[0, 0], k[1, 1], W/2-k[0, 2]-.5, H/2-k[1, 2]-.5

    def surfaces(self, renderer, q, grip):
        self.set_q(q, grip)
        renderer.enable_depth_rendering()
        renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        depth = renderer.render()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        seg = renderer.render()
        ids = seg[..., 0]
        labels = np.where((ids >= 0) & (seg[..., 1] == mj.mjtObj.mjOBJ_GEOM), self.geom_component[ids], 0)
        return depth, labels



def warp_maps(src, dst, shape):
    """Nearest depth lookup at the destination rays; no depth averaging across edges."""
    sx, sy = src[0, 0]/dst[0, 0], src[1, 1]/dst[1, 1]
    tx, ty = src[0, 2] - sx*dst[0, 2], src[1, 2] - sy*dst[1, 2]
    x, y = np.rint(sx*np.arange(W) + tx).astype(int), np.rint(sy*np.arange(H) + ty).astype(int)
    valid = ((y >= 0) & (y < shape[0]))[:, None] & ((x >= 0) & (x < shape[1]))[None, :]
    rays = ((x-src[0, 2])/src[0, 0], (y-src[1, 2])/src[1, 1])
    # PIL affine coordinates are measured at pixel boundaries, not pixel centres.
    return x.clip(0, shape[1]-1), y.clip(0, shape[0]-1), valid, rays, (sx, 0, tx+.5*(1-sx), 0, sy, ty+.5*(1-sy))


def rgb_prepare(rgb, warp):
    image = Image.fromarray(rgb)
    if max(abs(warp[0]-1), abs(warp[4]-1), abs(warp[2]), abs(warp[5])) > 1e-8:
        image = image.transform((W,H), Image.Transform.AFFINE, warp, Image.Resampling.BICUBIC,
                                fillcolor=(30, 30, 30))
    return image.resize((960,540), Image.Resampling.LANCZOS)


def rgb_protect(silhouette, method):
    # Dilate in a small image to preserve edges and most of the held board.
    m = Image.fromarray(silhouette).resize((120, 68), Image.Resampling.NEAREST).convert("L")
    m = m.filter(ImageFilter.MaxFilter(25 if method == "checkerboard" else 11))
    return m.resize((960, 540), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(3))


def replace_background(frames, entries, robot_masks):
    """Composite an empty same-run patch. The feather stays in the empty border."""
    outputs = list(frames)
    for step, patches in enumerate(entries):
        if not patches:
            continue
        image = frames[step][1].copy()
        for patch in patches:
            donor = patch["background_step"]
            box = patch["box"]
            require(0 <= donor < len(frames) and donor != step and not entries[donor],
                    f"invalid background reference for {frames[step][0]}: {donor}")
            x0, y0, x1, y1 = box
            require(0 <= x0 < x1 <= 960 and 0 <= y0 < y1 <= 540, f"invalid 960x540 box: {box}")
            require(all(not robot_masks[k].crop(box).getbbox() for k in (step, donor)),
                    f"background patch crosses the robot: {frames[step][0]} step {donor}, {box}")
            w, h = x1-x0, y1-y0
            feather = 3
            x, y = np.arange(w), np.arange(h)
            alpha = np.full((h, w), feather, dtype=float)
            for edge, d in ((x0 > 0, x[None, :]), (x1 < 960, w-1-x[None, :]),
                            (y0 > 0, y[:, None]), (y1 < 540, h-1-y[:, None])):
                if edge:
                    alpha = np.minimum(alpha, d)
            alpha = Image.fromarray(np.rint(alpha*(255/feather)).astype(np.uint8))
            image.paste(frames[donor][1].crop(box), (x0, y0), alpha)
        name, _, protection = frames[step]
        outputs[step] = name, image, protection
    return outputs


def jpg(image, protection, blur):
    if blur:
        image = Image.composite(image, image.filter(ImageFilter.GaussianBlur(blur)), protection)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=80, optimize=True, progressive=True)
    return buffer.getvalue()


def add_board_poses(stream, fit):
    """Attach a measured (or explicitly substituted) grasp for the visual target."""
    block = stream["methods"]["checkerboard"]
    block["board_in_tcp"] = matrix(fit["board_in_tcp"]).tolist()
    for k, pose in fit.get("step_board_in_tcp", {}).items():
        block["steps"][int(k)]["board_in_tcp"] = matrix(pose).tolist()


def build(args, inputs, privacy):
    from fit_board import camera_board_observations, tcp_fk
    from real_depth import filter_robot_points

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    kin = load(args.kinematics)
    robot = Robot(args.menagerie, kin, args.table_z, args.robots)
    edited_notes = load(args.notes)
    board_poses = load(args.board_poses) if args.board_poses else {}
    require(not board_poses or set(board_poses) == set(POSES), "incomplete board grasp file")
    index = {"version": 1, "default": DEFAULT_PLACEMENT, "placements": []}
    qa = {"table_z_m": args.table_z, "frames": {}, "penetrations": {}, "hardware_limit_steps": [],
          "poses_bytes": {}, "background_blur_px": {}, "max_flange_xyz_error_m": 0., "subdivided_checkerboard_steps": 0,
          "max_exposure_to_command_gap_rad": 0., "step_path_q_count": 0, "collision_check_count": 0}
    redactions_used = set()
    if args.overlays:
        args.overlays.mkdir(parents=True, exist_ok=True)
    with mj.Renderer(robot.m, H, W) as renderer:
        renderer.enable_depth_rendering()
        for p in args.placements or POSES:
            meta = load(args.data / "experiments" / p / "pose.json")
            require(not meta.get("caveats") or p in edited_notes, f"unsummarized source caveat for {p}")
            notes = list(edited_notes.get(p, []))
            placement = f"Placement {int(p[-2:])}"
            dst = np.array(inputs[p, "heck"][1]["intrinsics"])
            t_bc = inputs[p, "heck"][3]
            stream = {"version": 1, "synthetic": False, "placement": placement,
                      "source": PUBLIC_SOURCE,
                      "notes": notes, "path_hz": HZ, "camera": {"model": "zed2i", "intrinsics":
                          {"width": W, "height": H, "fx": dst[0,0], "fy": dst[1,1], "cx": dst[0,2], "cy": dst[1,2]},
                          "T_base_camera_true": t_bc.tolist()}, "joint_names": JOINTS, "methods": {}}
            robot.set_camera(dst, t_bc)
            (out / p).mkdir(exist_ok=True)
            points_bytes = 0
            frames = []
            axes = {}
            for m, (d, summary, cond, _, poses, adds) in ((m, inputs[p,m]) for m in METHODS):
                with np.load(d / "episode.npz", allow_pickle=False) as ep:
                    require(np.array_equal(ep["step"][:9].ravel(), np.arange(9)), d)
                    qpos, qbefore, target = [ep[key][:9].astype(np.float64) for key in
                        ("qpos_after", "qpos_before", "joint_target")]
                    # Checkerboard requested_target omits reset in the NPZ; join
                    # explicitly through the summary rows to avoid a one-step shift.
                    requested = np.array([target[0]] + [row["requested_target"] for row in summary["rows"][1:9]])
                    offset = len(ep["step"]) - len(ep["requested_target"])
                    require(offset in (0, 1) and np.array_equal(ep["requested_target"][1-offset:9-offset],
                                                                requested[1:]), (d, "requested_target alignment"))
                    rgb, depth = ep["rgb"][:9], ep["depth_m"][:9]
                require(rgb.shape[1:3] == depth.shape[1:] and rgb.shape[-1] == 3, d)
                if m == "checkerboard":
                    axes = {k: t.tolist() for k, t, *_ in camera_board_observations(d, summary, rgb)}
                steps, run_frames, robot_masks = [], [], []
                entries = [privacy.get(f"{p}/{m}_{k}", []) for k in range(9)]
                grip = .12 if m == "checkerboard" else 1.
                for k in range(9):
                    q = qpos[k]
                    frame = load(d / "frames" / f"{k:04d}_meta.json")
                    require(np.allclose(q, frame["qpos"], atol=1e-7), (d,k,"mismatched qpos"))
                    ksrc = np.array(frame["intrinsics"])
                    x, y, valid, rays, warp = warp_maps(ksrc, dst, depth[k].shape)
                    z = np.where(valid, depth[k][np.ix_(y, x)], np.nan)
                    sim, groups = robot.surfaces(renderer, q, grip)
                    silhouette = groups > 0
                    rng = np.random.default_rng(int(p[-2:])*100 + list(METHODS).index(m)*10 + k)
                    board = matrix(axes[k]) if m == "checkerboard" and k in axes else None
                    if m == "checkerboard" and board is None and board_poses:
                        fit = board_poses[p]
                        grasp = fit.get("step_board_in_tcp", {}).get(str(k), fit["board_in_tcp"])
                        board = np.linalg.inv(t_bc) @ tcp_fk(kin, q) @ matrix(grasp)
                    xyz, labels, pixels, candidates = filter_robot_points(z, rays, sim, groups, dst, t_bc,
                                                                        args.table_z, rng, board)
                    require(len(xyz) > 0, (p, m, k, "empty robot cloud"))
                    record = {"sampled": np.bincount(labels, minlength=5)[1:].tolist(),
                              "available": candidates.tolist()}
                    flange = frame["robot_state"]["cartesian_position"][:3]
                    qa["max_flange_xyz_error_m"] = max(qa["max_flange_xyz_error_m"],
                        float(np.linalg.norm(robot.d.site_xpos[robot.flange_id] - flange)))
                    fname = f"{p}/{m}_{k}"
                    qa["frames"][fname] = record
                    if entries[k]:
                        redactions_used.add(fname)
                    jpath, bpath = fname + ".jpg", fname + ".bin"
                    frame_rgb = rgb_prepare(rgb[k], warp)
                    protection = rgb_protect(silhouette, m)
                    run_frames.append((jpath, frame_rgb, protection))
                    if any(entries):
                        robot_masks.append(Image.fromarray(silhouette).resize((960, 540), Image.Resampling.NEAREST))
                    xyz.tofile(out / bpath)
                    points_bytes += xyz.nbytes
                    if args.overlays and k == 0:
                        preview = np.array(frame_rgb.resize((W,H)))
                        xpix, ypix = pixels.T
                        preview[ypix, xpix] = .4*preview[ypix, xpix] + .6*np.array([50,255,30])
                        Image.fromarray(preview).resize((640,360)).save(args.overlays / f"{p}_{m}.jpg", quality=85)
                    step = {"q": q.tolist(), "T_base_camera_est": poses[k], "add_cm": adds[k],
                            "points": bpath, "rgb": jpath}
                    if m == "checkerboard":
                        step["gripper"] = grip
                    if k:
                        path, n, gap = make_path(m, qpos[k-1], qbefore[k], q, target[k], requested[k], cond["max_joint_delta"])
                        step["path"] = path
                        if m == "checkerboard" and n > 1:
                            qa["subdivided_checkerboard_steps"] += 1
                        qa["max_exposure_to_command_gap_rad"] = max(gap, qa["max_exposure_to_command_gap_rad"])
                    tick = np.array([q] if k == 0 else [qpos[k-1], *step["path"], q])
                    require(np.all((tick >= robot.limits[:,0]) & (tick <= robot.limits[:,1])), (fname,"FR3 limit"))
                    if not np.all((tick >= DROID_HARD_LIMITS[:,0]) & (tick <= DROID_HARD_LIMITS[:,1])):
                        qa["hardware_limit_steps"].append(fname)
                    # Inspect keyframes, all exported samples, and three points
                    # between samples along the browser's piecewise-linear path.
                    dense = np.concatenate((tick[:1], np.concatenate(
                        [tick[:-1] + u*np.diff(tick,axis=0) for u in (.25,.5,.75,1)])))
                    qa["step_path_q_count"] += len(step.get("path", []))
                    qa["collision_check_count"] += len(dense)
                    for sample in dense:
                        for kind, pair, dist in robot.contacts(sample, grip):
                            key = f"{kind}: {pair}"
                            hits = qa["penetrations"].setdefault(key, {})
                            hits[fname] = min(hits.get(fname, 0), dist)
                    steps.append(step)
                stream["methods"][m] = {"steps": steps}
                frames.extend(replace_background(run_frames, entries, robot_masks))
            if any(f.startswith(p+"/") for f in redactions_used):
                notes.append(PRIVACY_NOTE)
            if notes:
                stream["notes"] = [" ".join(notes)]
            # Don't count the optional board metadata against the JSON size
            # budget when choosing the amount of background blur.
            stream_bytes = len(encode(stream).encode())
            # Q80 always; the point count is fixed before choosing JPEG blur.
            for blur in (0., .70, 1.10, 1.40, 1.70, 2.0, 2.3, 2.6):
                binaries = [(name, jpg(frame_rgb, protect, blur))
                            for name, frame_rgb, protect in frames]
                jpg_total = sum(len(b) for _, b in binaries)
                if jpg_total + stream_bytes + points_bytes <= args.budget:
                    break
            qa["background_blur_px"][p] = blur
            for name, binary in binaries:
                (out / name).write_bytes(binary)
            if board_poses:
                add_board_poses(stream, board_poses[p])
            for k, pose in axes.items():
                stream["methods"]["checkerboard"]["steps"][k]["board_in_camera"] = pose
            encoded = encode(stream)
            total = jpg_total + points_bytes + len(encoded.encode())
            (out / f"{p}.json").write_text(encoded, encoding="utf-8")
            entry = {"id": p, "label": placement, "stream": f"{p}.json",
                     "final_add_cm": {m: stream["methods"][m]["steps"][-1]["add_cm"] for m in METHODS}}
            if notes:
                entry["note"] = " ".join(notes)
            index["placements"].append(entry)
            qa["poses_bytes"][p] = total
            print(p, total, "bytes; background filter", blur, flush=True)
    selected_privacy = {f for f in privacy if f.split("/")[0] in (args.placements or POSES)}
    require(selected_privacy == redactions_used, "unrecognized privacy frame key or empty box list")
    if not args.placements:
        (out / "index.json").write_text(encode(index), encoding="utf-8")
    print(f"Placement assets: {sum(qa['poses_bytes'].values()):,} bytes", flush=True)
    args.qa_report.write_text(encode(qa), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ("data", "replay", "paper-model", "output", "menagerie", "robots", "kinematics", "privacy", "qa-report", "overlays"):
        cli.add_argument(f"--{opt}", type=Path)
    cli.add_argument("--notes", type=Path, default=Path(__file__).with_name("real_notes.json"))
    cli.add_argument("--board-poses", type=Path, help="Checkerboard grasp estimates from fit_board.py")
    cli.add_argument("--placements", nargs="+", choices=POSES, help="Build only these placements; leave index untouched")
    cli.add_argument("--metrics-only", action="store_true")
    cli.add_argument("--table-z", type=float, default=-.037)
    cli.add_argument("--budget", type=int, default=1_500_000)
    args = cli.parse_args()
    need = ["data", "replay", "paper_model"]
    if not args.metrics_only:
        need += ["output", "menagerie", "robots", "kinematics", "privacy", "qa_report"]
    for name in need:
        if getattr(args, name) is None:
            cli.error(f"missing --{name.replace('_','-')}")
    print(*(f"{x.__name__} {x.__version__} {x.__file__}" for x in (mj,np,PIL)), sep="\n", flush=True)
    inputs = paper_inputs(args.data, args.replay, args.paper_model)
    if not args.metrics_only:
        build(args, inputs, load(args.privacy))


if __name__ == "__main__":
    main()
