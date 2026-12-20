"""Node `b. Rescue` — 20Hz Physical Contact Primitives & Inner-Loop Fast Evolution (`InnerLoopStore`).

Implements the two-speed inner-loop accumulation approved in the v3 architecture:
  1. Intra-episode Probe Cache (calibrated RGB-D / stereo points & stage outcomes);
  2. Cross-episode `SkillRegistry` (`skills.json`, AST-firewalled & size-bounded);
  3. Cross-episode `EpisodicMemory` (`episodic_memory.json`, non-privileged physical experience cards).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from ..core._locking import file_lock
from ..core.linter import (
    MAX_PROGRAM_BYTES,
    assert_no_privileged_leak,
    validate_non_privileged_python,
)
from ..core.rewind_tree import (
    CANONICAL_SYMPTOM_TAGS as CORE_CANONICAL_SYMPTOM_TAGS,
)
from ..core.rewind_tree import (
    VALID_SYMPTOM_TAGS as CORE_VALID_SYMPTOM_TAGS,
)
from ..core.rewind_tree import (
    canonicalize_symptom_tag,
    canonicalize_symptom_tags,
)

VERIFY_HELPER_PY = 'def verify():\n return bool(robot_capabilities()["task_success"])\n'
SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,47}$")

BASE_PRIMITIVE_NAMES: tuple[str, ...] = (
    "quat_unit",
    "quat_conj",
    "quat_mul",
    "quat_rotate_vec",
    "quat_angle",
    "quat_slerp",
    "quat_step",
    "vec_unit",
    "vec_dot",
    "vec_cross",
    "vec_add",
    "vec_sub",
    "vec_scale",
    "vec_dist",
    "vec_step",
    "resolve_cam",
    "project",
    "camera_ray",
    "triangulate",
    "show",
    "gripper_state",
    "assert_contact_window",
    "local_surface_frame",
    "resolve_goal_quat",
    "align_held_feature",
    "move_eef",
    "move_to_pose",
    "track_target",
    "open_gripper",
    "close_gripper",
    "nudge",
    "reindex_wrist_180",
    "bounded_rotate",
    "rotate_in_place",
    "rotate_about_axis",
    "swing_hinge_arc",
    "guarded_grasp",
    "place_point",
    "press_feature",
    "step_base",
)

RAW_BASE_PRIMITIVES_PY = """
import math

def quat_unit(q):
    qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError("Zero-norm quaternion")
    return [qx / n, qy / n, qz / n, qw / n]

def quat_conj(q):
    qu = quat_unit(q)
    return [-qu[0], -qu[1], -qu[2], qu[3]]

def quat_mul(q1, q2):
    x1, y1, z1, w1 = float(q1[0]), float(q1[1]), float(q1[2]), float(q1[3])
    x2, y2, z2, w2 = float(q2[0]), float(q2[1]), float(q2[2]), float(q2[3])
    return quat_unit([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])

def quat_rotate_vec(q, v):
    qu = quat_unit(q)
    qx, qy, qz, qw = qu[0], qu[1], qu[2], qu[3]
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx, ty, tz = 2.0 * (qy * vz - qz * vy), 2.0 * (qz * vx - qx * vz), 2.0 * (qx * vy - qy * vx)
    return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]

def quat_angle(q1, q2):
    a, b = quat_unit(q1), quat_unit(q2)
    return 2.0 * math.acos(min(1.0, abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3])))

def quat_slerp(q1, q2, frac):
    a, b, t = quat_unit(q1), quat_unit(q2), max(0.0, min(1.0, float(frac)))
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
    if dot < 0.0:
        b, dot = [-b[0], -b[1], -b[2], -b[3]], -dot
    theta = math.acos(min(1.0, dot))
    if theta < 1e-6:
        return a
    s_total = math.sin(theta)
    w1, w2 = math.sin((1.0 - t) * theta) / s_total, math.sin(t * theta) / s_total
    return quat_unit([a[i] * w1 + b[i] * w2 for i in range(4)])

def quat_step(curr_q, target_q, max_rad=0.25):
    ang = quat_angle(curr_q, target_q)
    if ang <= float(max_rad) or ang < 1e-7:
        a, b = quat_unit(curr_q), quat_unit(target_q)
        dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        return [-b[0], -b[1], -b[2], -b[3]] if dot < 0.0 else b
    return quat_slerp(curr_q, target_q, float(max_rad) / ang)

def vec_unit(v):
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    if n < 1e-12:
        raise ValueError("Zero-norm vector")
    return [vx / n, vy / n, vz / n]

def vec_dot(a, b):
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])

def vec_cross(a, b):
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    bx, by, bz = float(b[0]), float(b[1]), float(b[2])
    return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]

def vec_add(a, b):
    return [float(a[0]) + float(b[0]), float(a[1]) + float(b[1]), float(a[2]) + float(b[2])]

def vec_sub(a, b):
    return [float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2])]

def vec_scale(v, s):
    f = float(s)
    return [float(v[0]) * f, float(v[1]) * f, float(v[2]) * f]

def vec_dist(a, b):
    dx, dy, dz = float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)

def vec_step(curr_p, target_p, max_step=0.045):
    d = vec_sub(target_p, curr_p)
    dist = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if dist <= float(max_step) or dist < 1e-9:
        return [float(target_p[0]), float(target_p[1]), float(target_p[2])]
    s = float(max_step) / dist
    return [float(curr_p[0]) + d[0] * s, float(curr_p[1]) + d[1] * s, float(curr_p[2]) + d[2] * s]

def resolve_cam(camera="left"):
    aliases = {"left": "robot0_agentview_left", "head": "robot0_agentview_left", "robot0_agentview_left": "robot0_agentview_left", "right": "robot0_agentview_right", "robot0_agentview_right": "robot0_agentview_right", "hand": "robot0_eye_in_hand", "wrist": "robot0_eye_in_hand", "robot0_eye_in_hand": "robot0_eye_in_hand"}
    key = str(camera)
    if key not in aliases:
        raise ValueError("Unknown camera: " + key)
    return aliases[key]

def project(points_xyz, camera="left"):
    geom = observe_geometry(camera=resolve_cam(camera), pixels=[])
    k_mat, c2w, res_hw = geom["intrinsic"], geom["camera_to_world"], geom["resolution_hw"]
    h, w = float(res_hw[0]), float(res_hw[1])
    try:
        len(points_xyz[0])
        pts, single = list(points_xyz), False
    except TypeError:
        pts, single = [points_xyz], True
    tx, ty, tz = float(c2w[0][3]), float(c2w[1][3]), float(c2w[2][3])
    out = []
    for p in pts:
        dx, dy, dz = float(p[0]) - tx, float(p[1]) - ty, float(p[2]) - tz
        xc = float(c2w[0][0]) * dx + float(c2w[1][0]) * dy + float(c2w[2][0]) * dz
        yc = float(c2w[0][1]) * dx + float(c2w[1][1]) * dy + float(c2w[2][1]) * dz
        zc = float(c2w[0][2]) * dx + float(c2w[1][2]) * dy + float(c2w[2][2]) * dz
        xyz = [round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)]
        if zc <= 1e-4:
            out.append({"xyz": xyz, "uv": None, "depth_m": round(zc, 4), "in_frame": False})
        else:
            u, v = float(k_mat[0][0]) * (xc / zc) + float(k_mat[0][2]), float(k_mat[1][1]) * (yc / zc) + float(k_mat[1][2])
            out.append({"xyz": xyz, "uv": [round(u, 2), round(v, 2)], "depth_m": round(zc, 4), "in_frame": bool((0.0 <= u < w) and (0.0 <= v < h))})
    return out[0] if single else out

def camera_ray(camera, u, v):
    geom = observe_geometry(camera=resolve_cam(camera), pixels=[])
    k_mat, c2w = geom["intrinsic"], geom["camera_to_world"]
    xn, yn = (float(u) - float(k_mat[0][2])) / float(k_mat[0][0]), (float(v) - float(k_mat[1][2])) / float(k_mat[1][1])
    wx = float(c2w[0][0]) * xn + float(c2w[0][1]) * yn + float(c2w[0][2])
    wy = float(c2w[1][0]) * xn + float(c2w[1][1]) * yn + float(c2w[1][2])
    wz = float(c2w[2][0]) * xn + float(c2w[2][1]) * yn + float(c2w[2][2])
    return [float(c2w[0][3]), float(c2w[1][3]), float(c2w[2][3])], vec_unit([wx, wy, wz])

def triangulate(cam_a, uv_a, cam_b, uv_b):
    o1, d1 = camera_ray(cam_a, uv_a[0], uv_a[1])
    o2, d2 = camera_ray(cam_b, uv_b[0], uv_b[1])
    w0, b = vec_sub(o1, o2), vec_dot(d1, d2)
    d, e, den = vec_dot(d1, w0), vec_dot(d2, w0), max(1e-8, 1.0 - b * b)
    p1 = vec_add(o1, vec_scale(d1, (b * e - d) / den))
    p2 = vec_add(o2, vec_scale(d2, (e - b * d) / den))
    mid = vec_scale(vec_add(p1, p2), 0.5)
    return {"point_xyz": [round(mid[0], 5), round(mid[1], 5), round(mid[2], 5)], "ray_gap_m": round(vec_dist(p1, p2), 5)}

def show(points_xyz, labels=None, camera="left", tag="reproj"):
    rc_cam = resolve_cam(camera)
    try:
        len(points_xyz[0])
        pts = list(points_xyz)
    except TypeError:
        pts = [points_xyz]
    projs = project(pts, camera=rc_cam)
    lbls = list(labels) if labels is not None else ["P" + str(i) for i in range(len(pts))]
    records = []
    for idx in range(len(projs)):
        rec = dict(projs[idx])
        rec["label"] = str(lbls[idx]) if idx < len(lbls) else ("P" + str(idx))
        records.append(rec)
    return {"autorescue_show_spec": True, "camera": rc_cam, "tag": str(tag), "projections": records}

def gripper_state(act=None):
    has_caps = isinstance(act, dict) and ("arm_joints" in act) and ("eef_position" in act)
    caps = act if has_caps else robot_capabilities()
    obs = act["observation"] if (isinstance(act, dict) and "observation" in act) else observe()
    vals = obs.get("values", {}) if obs is not None else {}
    qpos = vals.get("robot0_gripper_qpos")
    opening = float(abs(qpos[0] - qpos[1])) if qpos is not None and len(qpos) >= 2 else None
    joints = caps.get("arm_joints", [])
    near = []
    for j in joints:
        raw_n = str(j.get("name", ""))
        jname = raw_n[7:] if raw_n[:7] == "robot0_" else raw_n
        m_rad = j.get("margin_rad")
        is_near = bool(j.get("near_limit")) or (jname in ("joint4", "joint6", "joint7") and m_rad is not None and float(m_rad) <= 0.085)
        if is_near and jname not in near:
            near.append(jname)
    j7 = joints[6] if len(joints) >= 7 else {"qpos": 0.0, "lower": -2.7, "upper": 2.7}
    w_q = float(j7.get("position_rad", j7.get("qpos", 0.0)))
    w_hi = float(j7.get("upper_rad", j7.get("upper", 2.7))) - w_q
    w_lo = w_q - float(j7.get("lower_rad", j7.get("lower", -2.7)))
    base_p = vals.get("robot0_base_pos")
    base_q = vals.get("robot0_base_quat")
    halted = bool(caps.get("halted") or caps.get("success") or obs.get("halted") or obs.get("success"))
    return {"control_step": int(caps.get("control_step", obs.get("control_step", 0))), "eef_position": [float(v) for v in caps["eef_position"]], "eef_quaternion_xyzw": [float(v) for v in caps["eef_quaternion_xyzw"]], "base_position": [round(float(v), 4) for v in base_p] if base_p is not None and len(base_p) >= 3 else None, "base_quaternion_xyzw": [round(float(v), 5) for v in base_q] if base_q is not None and len(base_q) >= 4 else None, "finger_opening_m": round(opening, 5) if opening is not None else None, "grasp_confirmed": bool(opening is not None and 0.002 <= opening <= 0.076), "zero_gap_closed": bool(opening is not None and opening < 0.0015), "near_limit_joints": near, "wrist_roll_rad": w_q, "wrist_pos_margin_rad": round(w_hi, 4), "wrist_neg_margin_rad": round(w_lo, 4), "halted": halted}

def assert_contact_window(state=None, min_open_m=0.002, max_open_m=0.076, min_disp_m=0.0, ref_pos=None):
    st = gripper_state() if (state is None or "finger_opening_m" not in state) else state
    op = st.get("finger_opening_m")
    disp = vec_dist(st["eef_position"], ref_pos) if ref_pos is not None else 0.0
    in_win = bool(op is not None and float(min_open_m) <= float(op) <= float(max_open_m))
    disp_ok = bool(disp >= float(min_disp_m))
    zero_gap = bool(st.get("zero_gap_closed", False))
    ok = bool(in_win and disp_ok and not zero_gap)
    verdict = "GRASP_SOLID" if ok else ("EMPTY_PINCH" if zero_gap else "SLIPPED_OR_AIR")
    return {"assertion_passed": ok, "contact_verdict": verdict, "finger_opening_m": op, "displacement_m": round(disp, 5), "near_limit_joints": st.get("near_limit_joints", []), "control_step": st.get("control_step", 0)}

def local_surface_frame(target_xyz, peer_xyz=None, eef_pos=None, top_mounted=False, pitch_deg=20.0, roll_deg=0.0):
    st_now = gripper_state()
    tp = [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])]
    bp = st_now.get("base_position") if st_now is not None else None
    has_base_ref = bp is not None and math.hypot(bp[0] - tp[0], bp[1] - tp[1]) >= 0.08
    to_base = [bp[0] - tp[0], bp[1] - tp[1], 0.0] if has_base_ref else None
    if eef_pos is not None:
        ep = [float(eef_pos[0]), float(eef_pos[1]), float(eef_pos[2])]
    else:
        ep = bp if has_base_ref else st_now["eef_position"]
    if bool(top_mounted):
        q_lvl = resolve_goal_quat("level", st_now["eef_quaternion_xyzw"] if st_now is not None else [0.70710678, 0.70710678, 0.0, 0.0])
        return {"outward_normal": [0.0, 0.0, 1.0], "shaft_axis": [0.0, 0.0, 1.0], "approach_axis": [0.0, 0.0, -1.0], "approach_quat": q_lvl, "top_mounted": True}
    ref_front = to_base if to_base is not None else [ep[0] - tp[0], ep[1] - tp[1], 0.0]
    out_n = None
    if peer_xyz is not None:
        dx, dy = float(peer_xyz[0]) - tp[0], float(peer_xyz[1]) - tp[1]
        if math.hypot(dx, dy) >= 0.020:
            rt = vec_unit([dx, dy, 0.0])
            cand = [-rt[1], rt[0], 0.0]
            out_n = vec_scale(cand, -1.0) if vec_dot(cand, ref_front) < 0.0 else cand
    if out_n is None:
        out_n = vec_unit(ref_front) if math.hypot(ref_front[0], ref_front[1]) >= 1e-4 else [0.0, -1.0, 0.0]
    if to_base is not None and vec_dot(out_n, to_base) < 0.0:
        out_n = vec_scale(out_n, -1.0)
    shaft_ax = vec_scale(out_n, -1.0)
    th = math.radians(max(-55.0, min(55.0, float(pitch_deg))))
    z_col = vec_unit([shaft_ax[0] * math.cos(th), shaft_ax[1] * math.cos(th), -math.sin(th)])
    x_col = vec_unit(vec_cross([0.0, 0.0, 1.0], shaft_ax))
    y_col = vec_unit(vec_cross(z_col, x_col))
    r00, r01, r02 = x_col[0], y_col[0], z_col[0]
    r10, r11, r12 = x_col[1], y_col[1], z_col[1]
    r20, r21, r22 = x_col[2], y_col[2], z_col[2]
    tr_m = r00 + r11 + r22
    if tr_m > 0.0:
        sq = math.sqrt(tr_m + 1.0) * 2.0
        q_app = quat_unit([(r21 - r12) / sq, (r02 - r20) / sq, (r10 - r01) / sq, 0.25 * sq])
    elif r00 > r11 and r00 > r22:
        sq = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        q_app = quat_unit([0.25 * sq, (r01 + r10) / sq, (r02 + r20) / sq, (r21 - r12) / sq])
    elif r11 > r22:
        sq = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        q_app = quat_unit([(r01 + r10) / sq, 0.25 * sq, (r12 + r21) / sq, (r02 - r20) / sq])
    else:
        sq = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        q_app = quat_unit([(r02 + r20) / sq, (r12 + r21) / sq, 0.25 * sq, (r10 - r01) / sq])
    if abs(float(roll_deg)) > 1e-6:
        rh = 0.5 * math.radians(float(roll_deg))
        q_app = quat_mul(q_app, [0.0, 0.0, math.sin(rh), math.cos(rh)])
    return {"outward_normal": [round(v, 5) for v in out_n], "shaft_axis": [round(v, 5) for v in shaft_ax], "approach_axis": [round(v, 5) for v in z_col], "approach_quat": [round(v, 6) for v in q_app], "top_mounted": False}

def resolve_goal_quat(goal_quat, curr_q):
    if goal_quat is None or goal_quat == "keep":
        return quat_unit(curr_q)
    if goal_quat == "level":
        horiz = math.sqrt(float(curr_q[0]) * float(curr_q[0]) + float(curr_q[1]) * float(curr_q[1]))
        return quat_unit([float(curr_q[0]), float(curr_q[1]), 0.0, 0.0]) if horiz > 1e-6 else [0.70710678, 0.70710678, 0.0, 0.0]
    return quat_unit(goal_quat)

def align_held_feature(feature_xyz, target_xyz, goal_quat="level", state=None):
    if state is None:
        state = gripper_state()
    eef_p, eef_q = state["eef_position"], state["eef_quaternion_xyzw"]
    q_goal = resolve_goal_quat(goal_quat, eef_q)
    feat_p = [float(feature_xyz[0]), float(feature_xyz[1]), float(feature_xyz[2])]
    targ_p = [float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])]
    local_off = quat_rotate_vec(quat_conj(eef_q), vec_sub(feat_p, eef_p))
    world_off = quat_rotate_vec(q_goal, local_off)
    return {"goal_eef_position": vec_sub(targ_p, world_off), "goal_quaternion_xyzw": q_goal, "world_offset_xyz": world_off, "offset_norm_m": round(vec_dist(feat_p, eef_p), 5)}

def move_eef(goal_pos, goal_quat="keep", gripper="keep", max_steps=45, tolerance=0.004, angular_tolerance=0.04, reason="move_eef", state=None):
    if gripper not in ("open", "close", "keep"):
        raise ValueError("gripper must be open, close, or keep")
    budget = max(1, min(95, int(max_steps)))
    goal_p = [float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])]
    if state is None or "eef_position" not in state:
        state = gripper_state()
    start_p, start_q = state["eef_position"], state["eef_quaternion_xyzw"]
    goal_q = resolve_goal_quat(goal_quat, start_q)
    dist_total, ang_total = vec_dist(start_p, goal_p), quat_angle(start_q, goal_q)
    if dist_total > 0.65:
        raise ValueError("Target exceeds 0.65m reach; use an intermediate waypoint")
    n_segs = max(1, int(math.ceil(max(dist_total / 0.045, ang_total / 0.30))))
    used, seg_idx, stalls, unfolded = 0, 0, 0, False
    stop_reason, chunks = "target_reached", []
    while used < budget:
        curr_p, curr_q = state["eef_position"], state["eef_quaternion_xyzw"]
        err_p, err_q = vec_dist(curr_p, goal_p), quat_angle(curr_q, goal_q)
        if err_p <= float(tolerance) and err_q <= float(angular_tolerance) and (used > 0 or gripper == "keep"):
            stop_reason = "target_reached"
            break
        seg_idx += 1
        if seg_idx <= n_segs:
            frac = min(1.0, float(seg_idx) / float(n_segs))
            ref_p = [start_p[i] + (goal_p[i] - start_p[i]) * frac for i in range(3)]
            ref_q = quat_slerp(start_q, goal_q, frac)
        else:
            ref_p, ref_q = goal_p, goal_q
        cmd_p, cmd_q = vec_step(curr_p, ref_p, 0.045), quat_step(curr_q, ref_q, 0.30)
        chunk = min(5, budget - used)
        act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper=gripper, steps=chunk, reason=str(reason))
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        rem_p, rem_q = vec_dist(state["eef_position"], goal_p), quat_angle(state["eef_quaternion_xyzw"], goal_q)
        step_disp, rot_disp = vec_dist(curr_p, state["eef_position"]), quat_angle(curr_q, state["eef_quaternion_xyzw"])
        chunks.append({"control_step": state["control_step"], "eef_position": [round(v, 4) for v in state["eef_position"]], "position_error_m": round(rem_p, 5), "rotation_error_rad": round(rem_q, 5), "finger_opening_m": state["finger_opening_m"]})
        if bool(act.get("success")) or bool(act.get("halted")):
            stop_reason = "environment_halted"
            break
        if rem_p <= float(tolerance) and rem_q <= float(angular_tolerance):
            stop_reason = "target_reached"
            break
        if ((err_p - rem_p) < 0.0006 and (err_q - rem_q) < 0.008) and (step_disp < 0.0008 and rot_disp < 0.010):
            stalls += 1
            if stalls >= 1 and (not unfolded) and (budget - used >= 10) and ("joint2" in state["near_limit_joints"] or "joint4" in state["near_limit_joints"]):
                unfolded = True
                stalls = 0
                back_xy = [curr_p[0] - goal_p[0], curr_p[1] - goal_p[1]]
                b_norm = math.hypot(back_xy[0], back_xy[1])
                rel_xy = [back_xy[0] / b_norm * 0.030, back_xy[1] / b_norm * 0.030] if b_norm > 0.01 else [0.0, 0.0]
                arc_wp = [curr_p[0] + rel_xy[0], curr_p[1] + rel_xy[1], curr_p[2] + 0.055]
                arc_q = quat_slerp(curr_q, goal_q, 0.5)
                act_u = correct_eef(expected_control_step=state["control_step"], position=vec_step(curr_p, arc_wp, 0.045), quaternion_xyzw=quat_step(curr_q, arc_q, 0.28), gripper=gripper, steps=min(5, budget - used), reason=str(reason) + "_unfold")
                used += max(1, int(act_u.get("executed", 5)))
                state = gripper_state(act_u)
                start_p, start_q = state["eef_position"], state["eef_quaternion_xyzw"]
                n_segs = max(1, int(math.ceil(max(vec_dist(start_p, goal_p) / 0.045, quat_angle(start_q, goal_q) / 0.30))))
                seg_idx = 0
                if bool(act_u.get("success")) or bool(act_u.get("halted")):
                    stop_reason = "environment_halted"
                    break
            elif stalls >= 2:
                stop_reason = "stalled"
                break
        else:
            stalls = 0
    final_p, final_q = vec_dist(state["eef_position"], goal_p), quat_angle(state["eef_quaternion_xyzw"], goal_q)
    if (final_p > float(tolerance) or final_q > float(angular_tolerance)) and stop_reason == "target_reached":
        stop_reason = "step_limit"
    return {"stop_reason": stop_reason, "motion_reached": bool(final_p <= max(0.010, float(tolerance)) and final_q <= max(0.08, float(angular_tolerance))), "executed_steps": used, "control_step": state["control_step"], "eef_position": state["eef_position"], "eef_quaternion_xyzw": state["eef_quaternion_xyzw"], "position_error_m": round(final_p, 5), "rotation_error_rad": round(final_q, 5), "finger_opening_m": state["finger_opening_m"], "grasp_confirmed": state["grasp_confirmed"], "zero_gap_closed": state["zero_gap_closed"], "near_limit_joints": state["near_limit_joints"], "wrist_roll_rad": round(state["wrist_roll_rad"], 4), "wrist_pos_margin_rad": state["wrist_pos_margin_rad"], "wrist_neg_margin_rad": state["wrist_neg_margin_rad"], "halted": bool(state.get("halted") or stop_reason == "environment_halted"), "chunks": chunks}

def move_to_pose(goal_pos, goal_quat="keep", gripper="keep", max_steps=40, tolerance=0.004, angular_tolerance=0.04, reason="move_to_pose"):
    return move_eef(goal_pos, goal_quat=goal_quat, gripper=gripper, max_steps=max_steps, tolerance=tolerance, angular_tolerance=angular_tolerance, reason=reason)

def track_target(goal_pos, goal_quat="keep", gripper="keep", max_steps=40, tolerance=0.004, angular_tolerance=0.04, reason="track_target"):
    return move_eef(goal_pos, goal_quat=goal_quat, gripper=gripper, max_steps=max_steps, tolerance=tolerance, angular_tolerance=angular_tolerance, reason=reason)

def open_gripper(steps=25, reason="open_gripper", state=None):
    budget = max(5, min(30, int(steps)))
    if state is None:
        state = gripper_state()
    hold_p, hold_q = state["eef_position"], state["eef_quaternion_xyzw"]
    used, init_open, prev_open = 0, state["finger_opening_m"], state["finger_opening_m"]
    while used < budget and not state.get("halted"):
        chunk = min(5, budget - used)
        act = correct_eef(expected_control_step=state["control_step"], position=vec_step(state["eef_position"], hold_p, 0.045), quaternion_xyzw=quat_step(state["eef_quaternion_xyzw"], hold_q, 0.30), gripper="open", steps=chunk, reason=str(reason))
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        if state.get("halted"):
            break
        curr_open = state["finger_opening_m"]
        if curr_open is not None and (curr_open >= 0.0785 or (used >= 15 and init_open is not None and (curr_open - init_open) >= 0.015 and prev_open is not None and abs(curr_open - prev_open) < 0.0003)):
            break
        prev_open = curr_open
    state["executed_steps"] = used
    return state

def close_gripper(steps=15, reason="close_gripper", state=None):
    budget = max(1, min(25, int(steps)))
    if state is None:
        state = gripper_state()
    hold_p, hold_q = state["eef_position"], state["eef_quaternion_xyzw"]
    used, prev_open = 0, state["finger_opening_m"]
    while used < budget and not state.get("halted"):
        chunk = min(5, budget - used)
        act = correct_eef(expected_control_step=state["control_step"], position=vec_step(state["eef_position"], hold_p, 0.045), quaternion_xyzw=quat_step(state["eef_quaternion_xyzw"], hold_q, 0.30), gripper="close", steps=chunk, reason=str(reason))
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        if state.get("halted"):
            break
        curr_open = state["finger_opening_m"]
        if used >= 5 and curr_open is not None and prev_open is not None and abs(curr_open - prev_open) < 0.0006:
            break
        prev_open = curr_open
    state["executed_steps"] = used
    return state

def nudge(delta_xyz, goal_quat="keep", gripper="keep", steps=5, reason="nudge"):
    if gripper not in ("open", "close", "keep"):
        raise ValueError("gripper must be open, close, or keep")
    state = gripper_state()
    cmd_p = vec_step(state["eef_position"], vec_add(state["eef_position"], delta_xyz), 0.045)
    cmd_q = quat_step(state["eef_quaternion_xyzw"], resolve_goal_quat(goal_quat, state["eef_quaternion_xyzw"]), 0.30)
    act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper=gripper, steps=max(1, min(5, int(steps))), reason=str(reason))
    return gripper_state(act)

def reindex_wrist_180(sign=None, clearance_pos=None, max_steps=55, reason="reindex_wrist_180"):
    budget = max(15, min(80, int(max_steps)))
    state = gripper_state()
    used = 0
    if state["finger_opening_m"] is not None and state["finger_opening_m"] < 0.070:
        op = open_gripper(steps=min(10, budget), reason=str(reason) + "_open", state=state)
        used += int(op.get("executed_steps", 5))
        state = op
    if clearance_pos is not None and used + 15 <= budget and not state.get("halted"):
        cp = [float(clearance_pos[0]), float(clearance_pos[1]), float(clearance_pos[2])]
        if vec_dist(state["eef_position"], cp) > 0.006:
            mv = move_eef(cp, goal_quat="keep", gripper="open", max_steps=min(20, budget - used - 15), reason=str(reason) + "_withdraw", state=state)
            used += int(mv.get("executed_steps", 5))
            state = mv
    hold_p, start_q = list(state["eef_position"]), list(state["eef_quaternion_xyzw"])
    init_w = float(state["wrist_roll_rad"])
    roll_sign = float(sign) if sign in (-1, 1, -1.0, 1.0) else (-1.0 if state["wrist_pos_margin_rad"] <= state["wrist_neg_margin_rad"] else 1.0)
    goal_q = quat_mul(start_q, [0.0, 0.0, math.sin(0.5 * roll_sign * math.pi), math.cos(0.5 * roll_sign * math.pi)])
    n_ramp = 6
    for idx in range(1, 11):
        if used >= budget or state.get("halted"):
            break
        frac = min(1.0, float(idx) / float(n_ramp))
        ang = roll_sign * math.pi * frac
        dq = [0.0, 0.0, math.sin(0.5 * ang), math.cos(0.5 * ang)]
        cmd_q = quat_step(state["eef_quaternion_xyzw"], quat_mul(start_q, dq), 0.32)
        cmd_p = vec_step(state["eef_position"], hold_p, 0.045)
        chunk = min(5, budget - used)
        act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper="open", steps=chunk, reason=str(reason))
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        if state.get("halted"):
            break
        w_delta = abs(float(state["wrist_roll_rad"]) - init_w)
        if idx >= n_ramp and quat_angle(state["eef_quaternion_xyzw"], goal_q) <= 0.10 and (w_delta >= (2.7 - 0.15) or w_delta < 0.02):
            break
    return {"stop_reason": "reindexed_180", "executed_steps": used, "initial_wrist_roll_rad": round(init_w, 4), "final_wrist_roll_rad": round(state["wrist_roll_rad"], 4), "wrist_pos_margin_rad": state["wrist_pos_margin_rad"], "wrist_neg_margin_rad": state["wrist_neg_margin_rad"], "eef_position": state["eef_position"], "eef_quaternion_xyzw": state["eef_quaternion_xyzw"], "finger_opening_m": state["finger_opening_m"], "near_limit_joints": state["near_limit_joints"], "control_step": state["control_step"]}

def bounded_rotate(axis_world, total_angle_rad, pivot_pos=None, step_deg=15.0, gripper="close", max_steps=45, reason="bounded_rotate"):
    if gripper not in ("open", "close", "keep"):
        raise ValueError("gripper must be open, close, or keep")
    budget = max(1, min(190, int(max_steps)))
    axis_u = vec_unit(axis_world)
    state = gripper_state()
    start_p = [state["eef_position"][0], state["eef_position"][1], state["eef_position"][2]]
    pivot_p = [float(pivot_pos[0]), float(pivot_pos[1]), float(pivot_pos[2])] if pivot_pos is not None else start_p
    rel0, start_q = vec_sub(start_p, pivot_p), state["eef_quaternion_xyzw"]
    rel0_perp = vec_sub(rel0, vec_scale(axis_u, vec_dot(rel0, axis_u)))
    lever_r = math.sqrt(vec_dot(rel0_perp, rel0_perp))
    total_angle = float(total_angle_rad)
    direction, target_mag = (1.0 if total_angle >= 0.0 else -1.0), abs(total_angle)
    step_rad = max(0.08, min(0.28, math.radians(float(step_deg))))
    if lever_r > 0.04:
        step_rad = min(step_rad, max(0.032, 0.025 / lever_r))
    n_inc = max(1, int(math.ceil(target_mag / step_rad)))
    used, cmd_prog = 0, 0.0
    prev_min_w = min(state["wrist_pos_margin_rad"], state["wrist_neg_margin_rad"])
    stop_reason, chunks = "rotation_completed", []
    if lever_r > 0.05:
        hp_live = list(pivot_p)
        mid_sample = None
        stall_cnt = 0
        max_iters = max(4, budget // 5 + 4)
        for iter_k in range(max_iters):
            if used >= budget:
                stop_reason = "rotation_budget_reached"
                break
            curr_p = state["eef_position"]
            d0 = math.hypot(curr_p[0] - start_p[0], curr_p[1] - start_p[1])
            if mid_sample is None and d0 >= 0.055:
                mid_sample = list(curr_p)
            elif mid_sample is not None and abs(axis_u[2]) > 0.85 and d0 >= 0.105 and math.hypot(curr_p[0] - mid_sample[0], curr_p[1] - mid_sample[1]) >= 0.045:
                ax0, ay0 = start_p[0], start_p[1]
                bx0, by0 = mid_sample[0], mid_sample[1]
                cx0, cy0 = curr_p[0], curr_p[1]
                d_det = 2.0 * (ax0 * (by0 - cy0) + bx0 * (cy0 - ay0) + cx0 * (ay0 - by0))
                if abs(d_det) > 1e-4:
                    a2, b2, c2 = ax0 * ax0 + ay0 * ay0, bx0 * bx0 + by0 * by0, cx0 * cx0 + cy0 * cy0
                    ux = (a2 * (by0 - cy0) + b2 * (cy0 - ay0) + c2 * (ay0 - by0)) / d_det
                    uy = (a2 * (cx0 - bx0) + b2 * (ax0 - cx0) + c2 * (bx0 - ax0)) / d_det
                    r_fit = math.hypot(curr_p[0] - ux, curr_p[1] - uy)
                    if 0.18 <= r_fit <= 0.90 and math.hypot(ux - pivot_p[0], uy - pivot_p[1]) <= 0.25:
                        hp_live = [0.75 * ux + 0.25 * pivot_p[0], 0.75 * uy + 0.25 * pivot_p[1], pivot_p[2]]
            r0_v = vec_sub(start_p, hp_live)
            r0_p = vec_sub(r0_v, vec_scale(axis_u, vec_dot(r0_v, axis_u)))
            cur_v = vec_sub(curr_p, hp_live)
            cur_p_perp = vec_sub(cur_v, vec_scale(axis_u, vec_dot(cur_v, axis_u)))
            cur_rn = math.sqrt(vec_dot(cur_p_perp, cur_p_perp))
            ach_signed = math.atan2(vec_dot(axis_u, vec_cross(r0_p, cur_p_perp)), vec_dot(r0_p, cur_p_perp)) if cur_rn > 0.03 else 0.0
            ach_mag = max(0.0, direction * ach_signed)
            cmd_prog = min(target_mag, ach_mag + 0.08)
            if ach_mag >= target_mag - 0.015:
                stop_reason = "rotation_completed"
                break
            tang_raw = vec_cross(vec_scale(axis_u, direction), cur_p_perp)
            tang_u = vec_unit(tang_raw) if vec_dot(tang_raw, tang_raw) > 1e-8 else [0.0, 0.0, 0.0]
            step_arc = max(0.014, min(0.036, (target_mag - ach_mag) * max(0.15, cur_rn)))
            cmd_p = [curr_p[0] + tang_u[0] * step_arc, curr_p[1] + tang_u[1] * step_arc, start_p[2] + tang_u[2] * step_arc]
            q_prog = direction * min(target_mag, ach_mag + 0.10)
            hq = 0.5 * q_prog
            sq_r = math.sin(hq)
            goal_q = quat_mul([axis_u[0] * sq_r, axis_u[1] * sq_r, axis_u[2] * sq_r, math.cos(hq)], start_q)
            cmd_q = quat_step(state["eef_quaternion_xyzw"], goal_q, 0.24)
            chunk = min(5, budget - used)
            prev_p = list(curr_p)
            act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper=gripper, steps=chunk, reason=str(reason))
            used += max(1, int(act.get("executed", chunk)))
            state = gripper_state(act)
            step_moved = vec_dist(state["eef_position"], prev_p)
            stall_cnt = (stall_cnt + 1) if step_moved < 0.002 else 0
            chunks.append({"control_step": state["control_step"], "commanded_angle_rad": round(direction * cmd_prog, 4), "achieved_angle_rad": round(ach_signed, 4), "tcp_drift_m": round(max(0.0, step_arc - step_moved), 5), "finger_opening_m": state["finger_opening_m"], "wrist_roll_rad": round(state["wrist_roll_rad"], 4)})
            if bool(act.get("success")) or bool(act.get("halted")):
                stop_reason = "environment_halted"
                break
            if gripper == "close" and state["finger_opening_m"] is not None and state["finger_opening_m"] < 0.0012:
                stop_reason = "jaw_slipped_empty"
                break
            if ("joint6" in state["near_limit_joints"] or "joint7" in state["near_limit_joints"]) and (step_moved < 0.006 or stall_cnt >= 1):
                stop_reason = "wrist_limit_reached"
                break
            if stall_cnt >= 3:
                stop_reason = "arc_stalled"
                break
        end_v = vec_sub(state["eef_position"], hp_live)
        end_p_perp = vec_sub(end_v, vec_scale(axis_u, vec_dot(end_v, axis_u)))
        r0_end = vec_sub(start_p, hp_live)
        r0_end_p = vec_sub(r0_end, vec_scale(axis_u, vec_dot(r0_end, axis_u)))
        ach_end_s = math.atan2(vec_dot(axis_u, vec_cross(r0_end_p, end_p_perp)), vec_dot(r0_end_p, end_p_perp))
        return {"stop_reason": stop_reason, "commanded_angle_rad": round(direction * target_mag, 4), "achieved_angle_rad": round(ach_end_s, 4), "calibrated_hinge_xy": [round(hp_live[0], 4), round(hp_live[1], 4)], "executed_steps": used, "control_step": state["control_step"], "eef_position": state["eef_position"], "eef_quaternion_xyzw": state["eef_quaternion_xyzw"], "finger_opening_m": state["finger_opening_m"], "near_limit_joints": state["near_limit_joints"], "wrist_roll_rad": round(state["wrist_roll_rad"], 4), "wrist_pos_margin_rad": state["wrist_pos_margin_rad"], "wrist_neg_margin_rad": state["wrist_neg_margin_rad"], "chunks": chunks}

    for idx in range(1, n_inc + 1):
        if used >= budget:
            stop_reason = "rotation_budget_reached"
            break
        cmd_prog = min(target_mag, idx * (target_mag / float(n_inc)))
        signed_ang = direction * cmd_prog
        half_ang = 0.5 * signed_ang
        s_ang = math.sin(half_ang)
        q_rot = [axis_u[0] * s_ang, axis_u[1] * s_ang, axis_u[2] * s_ang, math.cos(half_ang)]
        arc_p = vec_add(pivot_p, quat_rotate_vec(q_rot, rel0))
        goal_q = quat_mul(q_rot, start_q)
        cmd_p, cmd_q = vec_step(state["eef_position"], arc_p, 0.045), quat_step(state["eef_quaternion_xyzw"], goal_q, 0.25)
        chunk = min(5, budget - used)
        act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper=gripper, steps=chunk, reason=str(reason))
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        achieved_ang, drift_m = quat_angle(start_q, state["eef_quaternion_xyzw"]), vec_dist(state["eef_position"], arc_p)
        curr_min_w = min(state["wrist_pos_margin_rad"], state["wrist_neg_margin_rad"])
        chunks.append({"control_step": state["control_step"], "commanded_angle_rad": round(signed_ang, 4), "achieved_angle_rad": round(direction * achieved_ang, 4), "tcp_drift_m": round(drift_m, 5), "finger_opening_m": state["finger_opening_m"], "wrist_roll_rad": round(state["wrist_roll_rad"], 4)})
        if bool(act.get("success")) or bool(act.get("halted")):
            stop_reason = "environment_halted"
            break
        if gripper == "close" and state["finger_opening_m"] is not None and state["finger_opening_m"] < 0.0012:
            stop_reason = "jaw_slipped_empty"
            break
        if "joint7" in state["near_limit_joints"] and curr_min_w < 0.25 and curr_min_w <= prev_min_w + 0.005:
            stop_reason = "wrist_limit_reached"
            break
        prev_min_w = curr_min_w
    achieved_total = quat_angle(start_q, state["eef_quaternion_xyzw"])
    return {"stop_reason": stop_reason, "commanded_angle_rad": round(direction * cmd_prog, 4), "achieved_angle_rad": round(direction * achieved_total, 4), "executed_steps": used, "control_step": state["control_step"], "eef_position": state["eef_position"], "eef_quaternion_xyzw": state["eef_quaternion_xyzw"], "finger_opening_m": state["finger_opening_m"], "near_limit_joints": state["near_limit_joints"], "wrist_roll_rad": round(state["wrist_roll_rad"], 4), "wrist_pos_margin_rad": state["wrist_pos_margin_rad"], "wrist_neg_margin_rad": state["wrist_neg_margin_rad"], "chunks": chunks}

def rotate_in_place(axis_world, total_angle_rad, step_deg=15.0, gripper="close", max_steps=45, reason="rotate_in_place"):
    return bounded_rotate(axis_world, total_angle_rad, pivot_pos=None, step_deg=step_deg, gripper=gripper, max_steps=max_steps, reason=reason)

def rotate_about_axis(pivot_pos, axis_world, total_angle_rad, step_deg=15.0, gripper="close", max_steps=165, reason="rotate_about_axis"):
    return bounded_rotate(axis_world, total_angle_rad, pivot_pos=pivot_pos, step_deg=step_deg, gripper=gripper, max_steps=max_steps, reason=reason)

def swing_hinge_arc(hinge_pos, total_angle_rad, axis_world=None, gripper="close", max_steps=170, retract_clear_m=0.0, reason="swing_hinge_arc"):
    ax = axis_world if axis_world is not None else [0.0, 0.0, 1.0]
    st0 = gripper_state()
    hp = [float(hinge_pos[0]), float(hinge_pos[1]), float(hinge_pos[2]) if len(hinge_pos) >= 3 else float(st0["eef_position"][2])]
    budget = max(15, min(210, int(max_steps)))
    arc_budget = budget - (28 if float(retract_clear_m) > 0.005 else 0)
    res = bounded_rotate(ax, total_angle_rad, pivot_pos=hp, step_deg=6.0, gripper=gripper, max_steps=max(15, arc_budget), reason=reason)
    if float(retract_clear_m) > 0.005 and res["stop_reason"] in ("rotation_completed", "rotation_budget_reached", "arc_stalled") and not bool(res.get("halted")):
        rem = budget - int(res["executed_steps"])
        if rem >= 10:
            st_op = open_gripper(steps=min(12, rem), reason=str(reason) + "_release")
            used_extra = int(st_op.get("executed_steps", 5))
            rem2 = rem - used_extra
            if rem2 >= 5 and not st_op.get("halted"):
                app_u = quat_rotate_vec(st_op["eef_quaternion_xyzw"], [0.0, 0.0, 1.0])
                clr_p = vec_sub(st_op["eef_position"], vec_scale(app_u, min(0.18, float(retract_clear_m))))
                mv = move_eef(clr_p, goal_quat="keep", gripper="open", max_steps=min(22, rem2), reason=str(reason) + "_clear_door", state=st_op)
                used_extra += int(mv.get("executed_steps", 5))
                st_op = mv
            res["executed_steps"] = int(res["executed_steps"]) + used_extra
            res["control_step"] = st_op["control_step"]
            res["eef_position"] = st_op["eef_position"]
            res["eef_quaternion_xyzw"] = st_op["eef_quaternion_xyzw"]
            res["finger_opening_m"] = st_op["finger_opening_m"]
            res["released_and_cleared"] = True
    return res

def guarded_grasp(goal_pos, goal_quat="keep", clearance=0.06, lift=0.06, direct=False, reason="guarded_grasp"):
    state = gripper_state()
    t0, gp = state["control_step"], [float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])]
    q_target = resolve_goal_quat(goal_quat, state["eef_quaternion_xyzw"])
    app_u, clear_m = quat_rotate_vec(q_target, [0.0, 0.0, 1.0]), max(0.02, min(0.15, float(clearance)))
    pre_p = vec_sub(gp, vec_scale(app_u, clear_m))
    if state["finger_opening_m"] is not None and state["finger_opening_m"] < 0.065 and not state.get("halted"):
        state = open_gripper(steps=8, reason=str(reason) + "_open", state=state)
    if not direct and not state.get("halted"):
        travel_z = max(state["eef_position"][2], pre_p[2], gp[2] + clear_m)
        if travel_z - state["eef_position"][2] > 0.006:
            rz_steps = max(10, min(25, int(math.ceil((travel_z - state["eef_position"][2]) / 0.015)) + 6))
            state = move_eef([state["eef_position"][0], state["eef_position"][1], travel_z], q_target, gripper="open", max_steps=rz_steps, reason=str(reason) + "_raise", state=state)
        if not state.get("halted"):
            xy_dist = vec_dist(state["eef_position"], [pre_p[0], pre_p[1], travel_z])
            ap_steps = max(20, min(40, int(math.ceil(xy_dist / 0.014)) + 8))
            state = move_eef([pre_p[0], pre_p[1], travel_z], q_target, gripper="open", max_steps=ap_steps, reason=str(reason) + "_approach", state=state)
        if not state.get("halted") and vec_dist(state["eef_position"], pre_p) > 0.010:
            pg_dist = vec_dist(state["eef_position"], pre_p)
            pg_steps = max(12, min(35, int(math.ceil(pg_dist / 0.014)) + 8))
            state = move_eef(pre_p, q_target, gripper="open", max_steps=min(pg_steps, max(12, 120 - (state["control_step"] - t0))), reason=str(reason) + "_pregrasp", state=state)
    elif not state.get("halted"):
        pg_dist = vec_dist(state["eef_position"], pre_p)
        pg_steps = max(20, min(45, int(math.ceil(pg_dist / 0.014)) + 8))
        state = move_eef(pre_p, q_target, gripper="open", max_steps=pg_steps, reason=str(reason) + "_pregrasp", state=state)
    if not state.get("halted"):
        ins_dist = vec_dist(state["eef_position"], gp)
        ins_steps = max(12, min(30, int(math.ceil(ins_dist / 0.012)) + 6))
        state = move_eef(gp, q_target, gripper="open", max_steps=max(12, min(ins_steps, 135 - (state["control_step"] - t0))), reason=str(reason) + "_insert", state=state)
    if state.get("halted"):
        return state
    if vec_dist(state["eef_position"], gp) > 0.025:
        state["stop_reason"] = "unreached_before_pinch"
        state["grasp_confirmed"] = False
        return state
    pinch = close_gripper(steps=15, reason=str(reason) + "_close", state=state)
    if pinch["zero_gap_closed"] and not pinch.get("halted") and (pinch["control_step"] - t0) <= 130:
        state = open_gripper(steps=5, reason=str(reason) + "_reopen", state=pinch)
        if not state.get("halted"):
            state = move_eef(vec_add(gp, vec_scale(app_u, 0.022)), q_target, gripper="open", max_steps=12, reason=str(reason) + "_deep_insert", state=state)
        if not state.get("halted"):
            pinch = close_gripper(steps=10, reason=str(reason) + "_reclose", state=state)
    rem_lift = 165 - (pinch["control_step"] - t0)
    if pinch["grasp_confirmed"] and float(lift) > 0.002 and not pinch.get("halted") and rem_lift >= 5:
        lp = [pinch["eef_position"][0], pinch["eef_position"][1], pinch["eef_position"][2] + float(lift)]
        pinch = move_eef(lp, q_target, gripper="close", max_steps=min(20, rem_lift), reason=str(reason) + "_lift", state=pinch)
    return pinch

def place_point(goal_pos, goal_quat="level", feature_xyz=None, clearance=0.06, retract_m=0.18, reason="place_point"):
    state = gripper_state()
    t0, start_p = state["control_step"], list(state["eef_position"])
    if feature_xyz is not None:
        aligned = align_held_feature(feature_xyz, goal_pos, goal_quat=goal_quat, state=state)
        gp, q_target = aligned["goal_eef_position"], aligned["goal_quaternion_xyzw"]
    else:
        gp, q_target = [float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])], resolve_goal_quat(goal_quat, state["eef_quaternion_xyzw"])
    travel_z = gp[2] + max(0.03, min(0.15, float(clearance)))
    if travel_z - state["eef_position"][2] > 0.006 and not state.get("halted"):
        state = move_eef([state["eef_position"][0], state["eef_position"][1], travel_z], q_target, gripper="close", max_steps=25, reason=str(reason) + "_raise", state=state)
    approach_z = max(gp[2] + 0.025, travel_z)
    if not state.get("halted"):
        xy_d = math.hypot(state["eef_position"][0] - gp[0], state["eef_position"][1] - gp[1])
        ap_budget = max(20, min(45, int(math.ceil(xy_d / 0.014)) + 10))
        state = move_eef([gp[0], gp[1], approach_z], q_target, gripper="close", max_steps=ap_budget, reason=str(reason) + "_approach", state=state)
        if state.get("stop_reason") == "stalled" and math.hypot(state["eef_position"][0] - gp[0], state["eef_position"][1] - gp[1]) > 0.045:
            state["released"], state["verified_success"] = False, False
            return state
        if (math.hypot(state["eef_position"][0] - gp[0], state["eef_position"][1] - gp[1]) > 0.010 or quat_angle(state["eef_quaternion_xyzw"], q_target) > 0.08) and (state["control_step"] - t0) <= 95 and not state.get("halted"):
            state = move_eef([gp[0], gp[1], gp[2] + 0.020], q_target, gripper="close", max_steps=15, reason=str(reason) + "_level_center", state=state)
    desc_budget, desc_used, prev_z = max(12, min(25, 130 - (state["control_step"] - t0))), 0, state["eef_position"][2]
    while desc_used < desc_budget and not state.get("halted"):
        curr_p = state["eef_position"]
        if vec_dist(curr_p, gp) <= 0.005:
            break
        chunk = min(5, desc_budget - desc_used)
        q_desc = quat_step(state["eef_quaternion_xyzw"], q_target, 0.30)
        act = correct_eef(expected_control_step=state["control_step"], position=vec_step(curr_p, gp, 0.035), quaternion_xyzw=q_desc, gripper="close", steps=chunk, reason=str(reason) + "_descend")
        desc_used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        if state.get("halted") or (desc_used >= 10 and abs(state["eef_position"][2] - gp[2]) < 0.018 and (prev_z - state["eef_position"][2]) < 0.0015):
            break
        prev_z = state["eef_position"][2]
    if not state.get("halted"):
        xy_err = math.hypot(state["eef_position"][0] - gp[0], state["eef_position"][1] - gp[1])
        z_err = abs(state["eef_position"][2] - gp[2])
        if xy_err > 0.045 or z_err > 0.045:
            state["stop_reason"] = "descent_unreached_before_release"
            state["released"], state["verified_success"] = False, False
            return state
        state = open_gripper(steps=10, reason=str(reason) + "_release", state=state)
    rel_p = list(state["eef_position"])
    clear_z = rel_p[2] + 0.045
    if not state.get("halted") and (state["control_step"] - t0) <= 145:
        state = move_eef([rel_p[0], rel_p[1], clear_z], "keep", gripper="open", max_steps=6, reason=str(reason) + "_clear_vertical", state=state)
    ret_dist = max(0.0, float(retract_m))
    res = state
    if not state.get("halted") and ret_dist > 0.01:
        dx, dy = start_p[0] - gp[0], start_p[1] - gp[1]
        h_norm = math.sqrt(dx * dx + dy * dy)
        if h_norm > 0.06:
            ux, uy = dx / h_norm, dy / h_norm
            ret_p = [gp[0] + ux * ret_dist, gp[1] + uy * ret_dist, clear_z]
            ret_reason = str(reason) + "_retract_lateral"
        else:
            # Pure vertical placement: retract vertically clear rather than sweeping along a fixed world axis.
            ret_p = [rel_p[0], rel_p[1], max(clear_z, rel_p[2] + min(0.18, ret_dist))]
            ret_reason = str(reason) + "_retract_vertical"
        res = move_eef(ret_p, "keep", gripper="open", max_steps=max(6, min(18, 165 - (state["control_step"] - t0))), reason=ret_reason, state=state)
    res["released"] = True
    res["verified_success"] = bool(res.get("halted"))
    return res

def press_feature(feature_xyz, target_xyz, goal_quat="level", clearance=0.06, retract_m=0.18, reason="press_feature"):
    return place_point(target_xyz, goal_quat=goal_quat, feature_xyz=feature_xyz, clearance=clearance, retract_m=retract_m, reason=reason)

def step_base(forward_cmd=0.0, lateral_cmd=0.0, yaw_cmd=0.0, torso_cmd=0.0, gripper="keep", steps=15, goal_pos=None, goal_quat="keep", reason="step_base"):
    if gripper not in ("open", "close", "keep"):
        raise ValueError("gripper must be open, close, or keep")
    budget = max(1, min(45, int(steps)))
    state = gripper_state()
    holding_obj = bool(gripper == "close" or (gripper == "keep" and state.get("grasp_confirmed")))
    max_b = 0.22 if holding_obj else 1.0
    max_t = 0.25 if holding_obj else 1.0
    bv = [max(-max_b, min(max_b, float(forward_cmd))), max(-max_b, min(max_b, float(lateral_cmd))), max(-max_b, min(max_b, float(yaw_cmd)))]
    tc = max(-max_t, min(max_t, float(torso_cmd)))
    locked_world_p = [float(v) for v in goal_pos] if goal_pos is not None else (list(state["eef_position"]) if holding_obj else None)
    locked_world_q = resolve_goal_quat(goal_quat, state["eef_quaternion_xyzw"]) if (goal_quat != "keep" or holding_obj) else None
    used = 0
    while used < budget and not state.get("halted"):
        chunk = min(5, budget - used)
        cmd_p = vec_step(state["eef_position"], locked_world_p, 0.045) if locked_world_p is not None else state["eef_position"]
        cmd_q = quat_step(state["eef_quaternion_xyzw"], locked_world_q, 0.28) if locked_world_q is not None else state["eef_quaternion_xyzw"]
        act = correct_eef(expected_control_step=state["control_step"], position=cmd_p, quaternion_xyzw=cmd_q, gripper=gripper, steps=chunk, reason=str(reason), base_vel=bv, torso_cmd=tc)
        used += max(1, int(act.get("executed", chunk)))
        state = gripper_state(act)
        if holding_obj and state["finger_opening_m"] is not None and state["finger_opening_m"] < 0.0015:
            state["stop_reason"] = "jaw_slipped_empty"
            break
    state["executed_steps"] = used
    return state
"""


def compress_python_indent(raw_py: str) -> str:
    """Idempotently compress 4-space-indented Python to 1-space indent without corrupting already-compact code."""
    stripped = raw_py.strip()
    indents = [
        len(line) - len(line.lstrip(" "))
        for line in stripped.splitlines()
        if line.strip() and line.startswith(" ")
    ]
    if indents and min(indents) >= 4:
        compact = re.sub(r"(?m)^(    )+", lambda m: " " * (len(m.group(0)) // 4), stripped)
    else:
        compact = stripped
    return re.sub(r"\n{2,}", "\n", compact).strip()


COMPRESSED_BASE_PRIMITIVES_PY = compress_python_indent(RAW_BASE_PRIMITIVES_PY)

AUTORESCUE_V3_SKILL_MD = """# AutoRescue v3 — 4-Node Agentic Rescue Harness & Stage Primitives

You operate the **AutoRescue** inner-loop recovery harness (`Call Head -> Rescue -> Rewind Head -> Return Head`).
Every observation and tool is strictly non-privileged (camera RGB/RGB-D + calibration + proprioception + Boolean `verify()`).

## 1. 4-Node Workflow
1. **Call Head (`branch_observation` + `select_initial_anchor`)**:
   - Start with `branch_observation()` to inspect the **5-Frame History Filmstrip (`F_0..F_4`)** and active `S_0` anchor.
   - If an earlier frame `F_i` (`0..4`) precedes an unintended collision or cocked contact, call `select_initial_anchor(frame_index=i, diagnosis=...)` before committing `S_1`.
2. **Rescue (`define_program` + `run_feedback_program`)**:
   - Decompose recovery into crisp, clean physical sub-stages (e.g., Stage 1: stereo ground + approach + pinch; Stage 2: rotary stroke / seating) rather than sprawling blind scripts.
   - All stage primitives below (plus any Round-Accumulated Inner-Loop Skills) are pre-loaded in `define_program` global scope.
   - Whenever `run_feedback_program` completes with `task_success=True`, the harness automatically commits the clean winning trunk and finishes the episode!
3. **Rewind Head (`decide_rewind` — Mandatory Explicit Gate)**:
   - Whenever `run_feedback_program` finishes with `task_success=False` and `executed_steps > 0`, inspect the returned **Attempt Process Strip (`Start -> tau_1 -> ... -> End`)** and **Cleanliness Report**:
     - `decide_rewind(op="COMMIT_END", target_ref="end", tag=...)`: lock in a clean forward sub-stage (e.g., `grasp_confirmed=True` on the active target) as `S_{k+1}`;
     - `decide_rewind(op="COMMIT_SUBSTEP", target_ref="tau_1", tag=...)`: keep the clean prefix up to `tau_1` / `tau_2` and discard an overshot/slipped tail;
     - `decide_rewind(op="REWIND_CURRENT", target_ref="current", tag=...)`: discard a failed/empty-pinch attempt and retry cleanly from the current anchor;
     - `decide_rewind(op="REWIND_TO", target_ref="S_0", tag=...)`: pop poisoned checkpoints and restore an earlier clean ancestor.
4. **Return Head (`inspect_vla_return_card` + `execute_vla_return` — Minimal Intervention Multi-Cycle DAgger)**:
   - Our trajectory goal is **minimal necessary teacher intervention + native student VLA execution across easy transport and sub-stages**: rescue ONLY the current stuck/contact bottleneck and `COMMIT_END` immediately (triggering 0-token multi-cycle auto-probe) rather than manually scripting long transport or multi-stage tails.
   - You may also call `inspect_vla_return_card()` to inspect objective facts (3-view 4×VLA predicted trajectories, `cos_6d` directional alignment, `vla_4_predictions`, `k_std` / `end_spread_cm`, `rot_net_deg`, `wrist_tip_gap_mm`) and hand back via `execute_vla_return()` (no fixed `max_steps=128` cap — omit `max_steps` to run until completion or CallHead12 re-call).
   - During VLA execution, the same CallHead12 + sentinel monitors the student (`Return -> VLA -> Re-Call`). When `sim_return_rollback_enabled=True`, clean forward progress (sub-stage advancement or holding-preserved transport) is automatically retained up to the Pre-Wake Rewind cut point `t_clean` as a new `[VLA]` anchor so you resume cleanly at the next bottleneck (`Call k+1`), while unprogressive stalls rewind losslessly to `S_k`; when `sim_return_rollback_enabled=False` (real-robot mode), the monitor brakes in place without simulator rollback.
5. **Playbook Health & Episodic Notes (`report_playbook_status`, `record_episodic_note`)**:
   - Focus strictly on rescuing the current scene using the pre-loaded `4-Node Playbook` contracts & stage skills. If a mounted Playbook skill or contract is actively `wrong` (or `useful`/`misleading`), you may call `report_playbook_status(grade=..., target=..., note=...)`; optionally call `record_episodic_note` to log a crisp physical observation for the coach.

## 2. Pre-Loaded 20Hz Physical Contact Primitives (Exact Signatures — NEVER call `import inspect` or `__doc__`!)
- **Multi-View Grounding**:
  - `observe_geometry(camera="left"|"right"|"wrist", pixels=[[u, v], ...])`: calibrated RGB-D ray unprojection (`world_position_m`, `depth_m`).
  - `triangulate(cam_a, [u_a, v_a], cam_b, [u_b, v_b])` -> `{"point_xyz": [x, y, z], "ray_gap_m": float}` (verify `ray_gap_m <= 0.018`).
  - `project(points_xyz, camera="left")`, `show(points_xyz, labels=None, camera="left", tag="reproj")`.
- **Proprioception, Contact Assertions & Settled Motion**:
  - `gripper_state(act=None)` -> `eef_position`, `eef_quaternion_xyzw`, `base_position`, `finger_opening_m`, `grasp_confirmed` (`0.002..0.076m`), `zero_gap_closed` (`< 0.0015m`), `near_limit_joints`, `wrist_roll_rad`, `wrist_pos_margin_rad`, `wrist_neg_margin_rad`, `halted`.
  - `assert_contact_window(state=None, min_open_m=0.002, max_open_m=0.076, min_disp_m=0.0, ref_pos=None)` -> `{"assertion_passed": bool, "contact_verdict": "GRASP_SOLID"|"EMPTY_PINCH"|"SLIPPED_OR_AIR", "finger_opening_m": float, "displacement_m": float, "near_limit_joints": list}`.
  - `local_surface_frame(target_xyz, peer_xyz=None, eef_pos=None, top_mounted=False, pitch_deg=20.0, roll_deg=0.0)` -> `{"outward_normal", "shaft_axis", "approach_axis", "approach_quat", "top_mounted"}`.
  - `move_eef(goal_pos, goal_quat="keep", gripper="keep", max_steps=45, tolerance=0.004)` (`goal_quat` accepts `"keep"`, `"level"`, or `[qx, qy, qz, qw]`).
  - `step_base(forward_cmd=0.0, lateral_cmd=0.0, yaw_cmd=0.0, torso_cmd=0.0, gripper="keep", steps=15, goal_pos=None, goal_quat="keep", reason="step_base")`.
  - `swing_hinge_arc(hinge_pos, total_angle_rad, axis_world=None, gripper="close", max_steps=170, retract_clear_m=0.0)`.
  - `bounded_rotate(axis_world, total_angle_rad, pivot_pos=None, step_deg=15.0, gripper="close", max_steps=45)`, `reindex_wrist_180(sign=None, clearance_pos=None, max_steps=55)`.
  - `open_gripper(steps=20)`, `close_gripper(steps=15)`, `nudge(delta_xyz, gripper="keep", steps=5)`.
  - `guarded_grasp(goal_pos, goal_quat="keep", clearance=0.06, lift=0.06, direct=False)` (aborts with `stop_reason="unreached_before_pinch"` if approach stops `>2.5cm` short).
  - `place_point(goal_pos, goal_quat="level", feature_xyz=None, clearance=0.06, retract_m=0.18)`, `press_feature(feature_xyz, target_xyz, goal_quat="level", clearance=0.06, retract_m=0.18)`.
  - Pure math/vector helpers pre-loaded: `quat_unit`, `quat_conj`, `quat_mul`, `quat_rotate_vec`, `quat_angle`, `quat_slerp`, `quat_step`, `vec_unit`, `vec_dot`, `vec_cross`, `vec_add`, `vec_sub`, `vec_scale`, `vec_dist`, `vec_step`, `verify()`.
- **Universal Physical Grounding & Contact Principles (Task-Agnostic)**:
  - **1:1 Visual Pixel Ruler (`0..255`)**: Returned `left`, `right`, and `wrist` RGB views include exact 32px border ticks (`u` across top, `v` down left) and subtle grid cross-dots without changing image size (`256x256`). Read `(u, v)` directly from the ruler and verify with `observe_geometry` / `triangulate` (`ray_gap_m <= 0.018`) instead of writing workspace crop/zoom scripts.
  - **Load-Verified Contact & Workspace Relief**: Never assume closed jaws hold an object—verify via `assert_contact_window(..., min_disp_m=0.025, ref_pos=...)` under load. If approach stalls or `near_limit_joints` triggers, relieve arm reach via `step_base(...)` or higher clearance before retrying contact.
  - **Clean Completion & Retraction**: After placing, seating, or actuating a target, open/retract clear of the object before checking `verify()` so the gripper does not obstruct or perturb success checks.
  - **Minimal Intervention & Rewind Discipline**: Rewinding restores branch control steps to the anchor (`env.horizon` is per-branch, never cumulative across rewound attempts). Prefer handing control back to the live student VLA (`inspect_vla_return_card` -> `execute_vla_return`) once the main bottleneck is cleared.
"""

DISPATCH_PREFIXES: tuple[str, ...] = ("[Call]", "[Rescue]", "[Rewind]", "[Return]")
VALID_HEALTH_GRADES: frozenset[str] = frozenset({"useful", "misleading", "wrong", "not_applicable"})
COORD_TRIPLE_RE = re.compile(r"\[\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\]")
THRESHOLD_ASSIGN_RE = re.compile(
    r"\b(?:k_std_threshold|progress_cliff_drop|plateau_min_gain|substep_overshoot_drop|max_tip_gap_mm|max_k_std)\s*=",
    re.IGNORECASE,
)


def estimate_dispatch_tokens(bullets: list[str]) -> int:
    """Conservative word + CJK token estimate for anti-bloat `<= 250 / 400 words` cap."""
    joined = "\n".join(bullets)
    cjk_chars = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
    ascii_words = len(re.findall(r"[A-Za-z0-9_\[\]\-\+\./]+", joined))
    return int(cjk_chars + ascii_words)


def _split_bullets_by_node(bullets: list[str]) -> dict[str, list[str]]:
    call_b: list[str] = []
    res_b: list[str] = []
    rew_b: list[str] = []
    ret_b: list[str] = []
    for line in bullets:
        if line.startswith("[Call]"):
            call_b.append(line)
        elif line.startswith("[Rescue]"):
            res_b.append(line)
        elif line.startswith("[Rewind]"):
            rew_b.append(line)
        elif line.startswith("[Return]"):
            ret_b.append(line)
    return {
        "call_contract": call_b,
        "rescue_contract": res_b,
        "rewind_contract": rew_b,
        "return_contract": ret_b,
    }


def format_native_skill_description(sk: dict[str, Any]) -> str:
    """Build concise YAML `description` embedding hand_state precondition + Use/Avoid boundaries for native Codex discovery."""
    pre = sk.get("preconditions") or {}
    hs = str(pre.get("hand_state") or "any").strip().lower()
    req_nl = bool(pre.get("require_near_limit", False))
    tags: list[str] = []
    if hs in ("empty", "holding"):
        tags.append(f"hand={hs}")
    if req_nl:
        tags.append("near_limit")
    prefix = f"[requires: {', '.join(tags)}] " if tags else ""
    desc = " ".join(str(sk.get("description") or "").split()).strip()
    uw = " ".join(str(sk.get("use_when") or "").split()).strip()
    aw = " ".join(str(sk.get("avoid_when") or "").split()).strip()
    parts = [f"{prefix}{desc}".strip()]
    if uw:
        parts.append(f"Use when: {uw}")
    if aw:
        parts.append(f"Avoid when: {aw}")
    joined = " | ".join(p for p in parts if p)
    if len(joined) > 980:
        joined = joined[:977].rstrip() + "..."
    return joined


def render_agent_skill_markdown(sk: dict[str, Any]) -> str:
    """Render a standardized `SKILL.md` file compatible with native Codex `.agents/skills/` discovery."""
    name = str(sk["name"])
    src = str(sk.get("source") or "").strip()
    kind = str(sk.get("skill_kind") or ("code" if src else "strategy")).strip().lower()
    scope = str(sk.get("scope") or ("cross_task" if sk.get("task") == "*" else "task_probation"))
    trigs = canonicalize_symptom_tags(sk.get("trigger_symptoms") or [])
    pre = sk.get("preconditions") or {}
    precond = {
        "hand_state": str(pre.get("hand_state") or "any").strip().lower(),
        "require_near_limit": bool(pre.get("require_near_limit", False)),
    }
    uw = str(sk.get("use_when") or "").strip()
    aw = str(sk.get("avoid_when") or "").strip()
    gd = str(sk.get("guidance") or "").strip()
    native_desc = format_native_skill_description(sk)
    lines = [
        "---",
        f"name: {name}",
        f"skill_kind: {kind}",
        f"scope: {scope}",
        f"task: {json.dumps(str(sk.get('task', '*')))}",
        f"trigger_symptoms: {json.dumps(trigs)}",
        f"preconditions: {json.dumps(precond, sort_keys=True)}",
        f"description: {json.dumps(native_desc, ensure_ascii=False)}",
        "---",
        "",
        f"# {name} (`{kind}`)",
        "",
        str(sk.get("description") or "").strip(),
    ]
    if uw:
        lines.extend(["", "## Use When", uw])
    if aw:
        lines.extend(["", "## Avoid When", aw])
    if gd:
        lines.extend(["", "## Guidance", gd])
    if kind == "code" and src:
        lines.extend(["", "## Executable Helper (`skill.py`)", "```python", src, "```"])
    return "\n".join(lines) + "\n"


class InnerLoopStore:
    """Thread/process-safe Post-Wave Specialist Coach `4-Node Playbook` store.

    Manages:
      1. `Rescue + Rewind` Non-Privileged Stage Skills & Executable Contact Assertions (`skills.json`, `<= 2` active).
      2. Structured `4-Node Playbook` Contracts (`dispatch_hints.json` unified store):
         `[Call]` initial-anchor contract, `[Rewind]` anti-drift/backtrack contract, and `[Return]` student-calibrated
         handback contract (`<= 6` bullets total, `<= 400` words across the entire Playbook, zero raw 3D coordinates).
      3. SHA-256 Read-Only Freeze (`playbook_freeze.json`) for retries under `rerun_02/`.
      4. Worker `report_playbook_status` health log (`playbook_health_reports.jsonl`) with `wrong` circuit breaker.
      5. Cross-Generation Recalibration (`generation_transitions.json`): preserves physical `Rescue` skills across
         student VLA generations (`G0 -> G1 -> G2`) while marking `Call / Return` contracts `needs_recalibration`.
    """

    MAX_SKILL_CODE_BYTES = 3_500
    MAX_TOTAL_REGISTERED_BYTES = 8_500
    MAX_ACTIVE_SKILLS_PER_TASK = 2
    MAX_SPECIALIST_SKILLS_PER_TASK = 40
    MAX_SPECIALIST_SKILLS_PER_SYMPTOM = 12
    MAX_SPECIALIST_REGISTERED_BYTES = 192_000
    TASK_SOFT_DEMOTE_ZERO_ADVANCE_EPISODES = 4
    AUTO_PROMOTE_STAGE_ADVANCES = 2
    PROBATION_PROMOTE_MIN_ADVANCES = 2
    PROBATION_PROMOTE_MIN_RESCUES = 1
    # Strategy skills use passive exposure attribution, so require stronger sustained proof
    # before promoting from `task_probation` to global `cross_task` (`task="*"`).
    STRATEGY_PROBATION_PROMOTE_MIN_ADVANCES = 4
    STRATEGY_PROBATION_PROMOTE_MIN_RESCUES = 2
    STRATEGY_PROBATION_PROMOTE_MIN_WIN_RATE = 0.50
    VALID_SKILL_KINDS: frozenset[str] = frozenset({"code", "strategy"})
    VALID_HAND_STATES: frozenset[str] = frozenset({"any", "empty", "holding"})
    MAX_STRATEGY_GUIDANCE_CHARS = 1_200
    MAX_BOUNDARY_TEXT_CHARS = 300
    CANONICAL_SYMPTOM_TAGS: frozenset[str] = CORE_CANONICAL_SYMPTOM_TAGS
    VALID_SYMPTOM_TAGS: frozenset[str] = CORE_VALID_SYMPTOM_TAGS
    MAX_DISPATCH_BULLETS = 4
    MAX_DISPATCH_TOKENS = 250
    MAX_DISPATCH_CHARS = 1_000
    MAX_PLAYBOOK_BULLETS_PER_NODE = 2
    MAX_PLAYBOOK_BULLETS_TOTAL = 8
    MAX_PLAYBOOK_WORDS = 400
    MAX_PLAYBOOK_CHARS = 3_200

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir).resolve()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.skills_path = self.store_dir / "skills.json"
        self.agent_skills_dir = self.store_dir / "agent_skills"
        self.dispatch_path = self.store_dir / "dispatch_hints.json"
        self.freeze_path = self.store_dir / "playbook_freeze.json"
        self.health_path = self.store_dir / "playbook_health_reports.jsonl"
        self.gen_path = self.store_dir / "generation_transitions.json"
        self.memory_path = self.store_dir / "episodic_memory.json"
        self.coach_ledger_path = self.store_dir / "coach_ledger.jsonl"
        self.lock_path = self.store_dir / "inner_loop.lock"

        # Intra-episode transient cache (per-episode instance state)
        self.episode_probe_cache: list[dict[str, Any]] = []

    def record_probe(self, camera: str, points: list[dict[str, Any]]) -> None:
        valid_pts = [
            {
                "uv": p["pixel_uv"],
                "xyz": [round(float(x), 4) for x in p["world_position_m"]],
                "depth_m": round(float(p["depth_m"]), 4),
            }
            for p in points
            if p.get("valid") and p.get("world_position_m") is not None
        ]
        if valid_pts:
            self.episode_probe_cache.append({"camera": camera, "points": valid_pts[:8]})
            self.episode_probe_cache = self.episode_probe_cache[-10:]

    # ---- Unlocked low-level helpers (MUST NEVER acquire `self.lock_path`!) ----
    def _read_locked_json(self, path: Path, default: Any) -> Any:
        if not path.is_file():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_locked_json(self, path: Path, data: Any) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def _append_coach_event_unlocked(self, event: dict[str, Any]) -> None:
        record = {"timestamp": time.time(), **event}
        with self.coach_ledger_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _read_freeze_map_unlocked(self) -> dict[str, dict[str, Any]]:
        raw = self._read_locked_json(self.freeze_path, {})
        return dict(raw) if isinstance(raw, dict) else {}

    def _is_task_frozen_unlocked(self, task: str) -> tuple[bool, dict[str, Any] | None]:
        fmap = self._read_freeze_map_unlocked()
        rec = fmap.get(task) or fmap.get("*")
        if isinstance(rec, dict) and bool(rec.get("frozen")):
            return True, dict(rec)
        return False, (dict(rec) if isinstance(rec, dict) else None)

    def _assert_writable_unlocked(self, task: str) -> None:
        frozen, rec = self._is_task_frozen_unlocked(task)
        if frozen:
            sha = (rec or {}).get("playbook_sha256", "unknown")
            raise RuntimeError(
                f"4-Node Playbook for task {task!r} is SHA-256 frozen (sha256={sha}); "
                "read-only lock prevents mutation during retries."
            )

    def _resolve_skills_unlocked(
        self,
        raw_items: list[dict[str, Any]],
        task: str,
        *,
        include_candidates: bool,
    ) -> list[dict[str, Any]]:
        matched = [
            dict(s, status=s.get("status", "promoted"))
            for s in raw_items
            if (task == "*" or s.get("task") in (task, "*", None))
            and s.get("mounting_mode") != "rewind_symptom"
        ]
        promoted = [s for s in matched if s["status"] == "promoted"]
        if not include_candidates:
            return promoted[-self.MAX_ACTIVE_SKILLS_PER_TASK :]

        candidates = [s for s in matched if s["status"] == "candidate"]
        active_by_name: dict[str, dict[str, Any]] = {s["name"]: s for s in promoted}
        for cand in candidates:
            sup = cand.get("supersedes")
            if sup:
                to_drop = [
                    k for k, v in active_by_name.items() if k == sup or v.get("id") == sup
                ]
                for k in to_drop:
                    active_by_name.pop(k, None)
            active_by_name[cand["name"]] = cand

        resolved = list(active_by_name.values())
        return resolved[-self.MAX_ACTIVE_SKILLS_PER_TASK :]

    def _resolve_specialist_skills_unlocked(
        self,
        raw_items: list[dict[str, Any]],
        task: str,
    ) -> list[dict[str, Any]]:
        """Resolve active symptom-gated Specialist Skills (`status in ('active', 'promoted')`)."""
        matched = [
            dict(s)
            for s in raw_items
            if s.get("mounting_mode") == "rewind_symptom"
            and (task == "*" or s.get("task") in (task, "*", None))
            and s.get("status") in ("active", "promoted")
        ]
        by_name: dict[str, dict[str, Any]] = {}
        for sk in matched:
            sup = sk.get("supersedes")
            if sup:
                for k in [k for k, v in by_name.items() if k == sup or v.get("id") == sup]:
                    by_name.pop(k, None)
            by_name[sk["name"]] = sk
        resolved = list(by_name.values())
        return resolved[-self.MAX_SPECIALIST_SKILLS_PER_TASK :]

    def _enrich_contract_record_unlocked(self, rec: dict[str, Any]) -> dict[str, Any]:
        out = dict(rec)
        bullets = list(out.get("bullets") or [])
        split = _split_bullets_by_node(bullets)
        out.setdefault("call_contract", split["call_contract"])
        out.setdefault("rescue_contract", split["rescue_contract"])
        out.setdefault("rewind_contract", split["rewind_contract"])
        out.setdefault("return_contract", split["return_contract"])
        out.setdefault("student_policy_version", "pi05-baseline")
        out.setdefault("calibration_state", "calibrated")
        return out

    def _resolve_contracts_unlocked(
        self,
        revisions: list[dict[str, Any]],
        task: str,
        *,
        include_candidates: bool,
    ) -> dict[str, Any] | None:
        matched = [r for r in revisions if r.get("task") in (task, "*")]
        if include_candidates:
            cands = [r for r in matched if r.get("status") == "candidate"]
            if cands:
                return self._enrich_contract_record_unlocked(cands[-1])
        promoted = [r for r in matched if r.get("status") == "promoted"]
        return self._enrich_contract_record_unlocked(promoted[-1]) if promoted else None

    def _compute_playbook_sha256_unlocked(
        self,
        skills: list[dict[str, Any]],
        revisions: list[dict[str, Any]],
        task: str,
        *,
        include_candidates: bool = False,
    ) -> str:
        active_skills = self._resolve_skills_unlocked(
            skills, task, include_candidates=include_candidates
        )
        active_rev = self._resolve_contracts_unlocked(
            revisions, task, include_candidates=include_candidates
        )
        canonical = {
            "task": task,
            "skills": [
                {
                    "name": s["name"],
                    "sha256": s["sha256"],
                    "description": s["description"],
                }
                for s in active_skills
            ],
            "contracts": (
                {
                    "bullets": list(active_rev.get("bullets", [])),
                    "call_contract": list(active_rev.get("call_contract", [])),
                    "rewind_contract": list(active_rev.get("rewind_contract", [])),
                    "return_contract": list(active_rev.get("return_contract", [])),
                }
                if active_rev
                else None
            ),
        }
        return hashlib.sha256(
            json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()

    # ---- Public Audit & Freeze Inspection ----
    def read_coach_ledger(self) -> list[dict[str, Any]]:
        with file_lock(self.lock_path, exclusive=False):
            path = self.coach_ledger_path
            if not path.is_file():
                return []
            return [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]


    def is_playbook_frozen(self, task: str) -> bool:
        with file_lock(self.lock_path, exclusive=False):
            frozen, _ = self._is_task_frozen_unlocked(task)
            return frozen

    def get_playbook_freeze_info(self, task: str) -> dict[str, Any] | None:
        with file_lock(self.lock_path, exclusive=False):
            _, rec = self._is_task_frozen_unlocked(task)
            return rec

    def compute_playbook_sha256(self, task: str, *, include_candidates: bool = False) -> str:
        with file_lock(self.lock_path, exclusive=False):
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            return self._compute_playbook_sha256_unlocked(
                skills, revisions, task, include_candidates=include_candidates
            )

    def freeze_playbook(
        self,
        task: str,
        *,
        student_policy_version: str = "pi05-baseline",
    ) -> dict[str, Any]:
        """Retire any unverified candidates, check `<= 400 words` cap, and SHA-256 lock the Playbook."""
        with file_lock(self.lock_path, exclusive=True):
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            skills_dirty = False
            revisions_dirty = False

            for sk in skills:
                if sk.get("task") == task and sk.get("status") == "candidate":
                    sk["status"] = "retired"
                    sk["retire_reason"] = "unverified_at_playbook_freeze"
                    skills_dirty = True
            for rev in revisions:
                if rev.get("task") == task and rev.get("status") == "candidate":
                    rev["status"] = "retired"
                    rev["retire_reason"] = "unverified_at_playbook_freeze"
                    revisions_dirty = True

            if skills_dirty:
                self._write_locked_json(self.skills_path, skills)
            if revisions_dirty:
                self._write_locked_json(self.dispatch_path, revisions)

            promoted_skills = self._resolve_skills_unlocked(skills, task, include_candidates=False)
            promoted_rev = self._resolve_contracts_unlocked(revisions, task, include_candidates=False)
            word_texts = [s["description"] for s in promoted_skills] + (
                list(promoted_rev["bullets"]) if promoted_rev else []
            )
            total_words = estimate_dispatch_tokens(word_texts) if word_texts else 0
            if total_words > self.MAX_PLAYBOOK_WORDS:
                raise ValueError(
                    f"Cannot freeze Playbook exceeding {self.MAX_PLAYBOOK_WORDS} words ({total_words})"
                )

            pb_sha = self._compute_playbook_sha256_unlocked(
                skills, revisions, task, include_candidates=False
            )
            fmap = self._read_freeze_map_unlocked()
            freeze_rec = {
                "task": task,
                "frozen": True,
                "playbook_sha256": pb_sha,
                "student_policy_version": str(student_policy_version),
                "promoted_skill_names": [s["name"] for s in promoted_skills],
                "promoted_skill_ids": [s["id"] for s in promoted_skills],
                "promoted_contract_id": promoted_rev["id"] if promoted_rev else None,
                "estimated_playbook_words": total_words,
                "frozen_at": time.time(),
            }
            fmap[task] = freeze_rec
            self._write_locked_json(self.freeze_path, fmap)
            self._append_coach_event_unlocked(
                {
                    "kind": "freeze_playbook",
                    "task": task,
                    "playbook_sha256": pb_sha,
                    "student_policy_version": str(student_policy_version),
                    "promoted_skill_names": freeze_rec["promoted_skill_names"],
                    "promoted_contract_id": freeze_rec["promoted_contract_id"],
                    "estimated_playbook_words": total_words,
                }
            )
            return freeze_rec

    def verify_frozen_integrity(
        self,
        task: str,
        *,
        expected_sha256: str | None = None,
    ) -> dict[str, Any]:
        """Assert that `task` Playbook is frozen and its live SHA-256 matches `playbook_freeze.json`."""
        with file_lock(self.lock_path, exclusive=False):
            frozen, rec = self._is_task_frozen_unlocked(task)
            if not frozen or rec is None:
                raise RuntimeError(f"Playbook for task {task!r} is NOT frozen; refusing frozen worker mount")
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            live_sha = self._compute_playbook_sha256_unlocked(
                skills, revisions, task, include_candidates=False
            )
            recorded_sha = str(rec.get("playbook_sha256", ""))
            if live_sha != recorded_sha:
                raise RuntimeError(
                    f"Frozen Playbook SHA-256 mismatch for {task!r}: live={live_sha} != recorded={recorded_sha}"
                )
            if expected_sha256 is not None and live_sha != str(expected_sha256):
                raise RuntimeError(
                    f"Frozen Playbook SHA-256 mismatch vs expected: live={live_sha} != expected={expected_sha256}"
                )
            return dict(rec)

    def unfreeze_playbook_for_repair(self, task: str, *, reason: str) -> dict[str, Any]:
        """Explicitly unlock a frozen Playbook ONLY after a circuit-breaker halt or explicit operator action."""
        with file_lock(self.lock_path, exclusive=True):
            fmap = self._read_freeze_map_unlocked()
            prev = dict(fmap.get(task) or {})
            prev["frozen"] = False
            prev["unfrozen_reason"] = str(reason).strip()[:240]
            prev["unfrozen_at"] = time.time()
            fmap[task] = prev
            self._write_locked_json(self.freeze_path, fmap)
            self._append_coach_event_unlocked(
                {"kind": "unfreeze_playbook", "task": task, "reason": prev["unfrozen_reason"]}
            )
            return prev

    # ---- Cross-Generation Recalibration (`G0 -> G1 -> G2`) ----
    def begin_new_student_generation(
        self,
        task: str,
        *,
        new_student_policy_version: str,
        prior_store_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Carry physical `Rescue` skills forward across Student VLA generations while marking `Call/Return` for recalibration.

        Idempotent per `(task, new_student_policy_version)` so resuming a round never clobbers collection state.
        """
        new_ver = str(new_student_policy_version).strip()
        if not new_ver:
            raise ValueError("`new_student_policy_version` must be non-empty")
        marker_key = f"{task}:{new_ver}"

        prior_skills: list[dict[str, Any]] = []
        prior_specialists: list[dict[str, Any]] = []
        prior_revisions: list[dict[str, Any]] = []
        if prior_store_dir is not None:
            p_dir = Path(prior_store_dir).resolve()
            if (p_dir / "inner_loop").is_dir():
                p_dir = p_dir / "inner_loop"
            if p_dir != self.store_dir and p_dir.is_dir():
                p_store = InnerLoopStore(p_dir)
                prior_skills = p_store.list_skills(task, include_candidates=False, include_inactive=False)
                prior_specialists = p_store.list_specialist_skills(task, include_retired=False)
                p_rev = p_store.resolve_active_dispatch_hints(task, include_candidates=False)
                if p_rev is not None:
                    prior_revisions = [p_rev]

        with file_lock(self.lock_path, exclusive=True):
            transitions: dict[str, Any] = self._read_locked_json(self.gen_path, {})
            if marker_key in transitions:
                return dict(transitions[marker_key])

            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])

            # Import promoted physical Rescue skills from `prior_store_dir` if not already present
            existing_names = {
                s["name"]
                for s in skills
                if s.get("task") in (task, "*") and s.get("status", "promoted") == "promoted"
            }
            inherited_skill_names: list[str] = []
            for p_sk in prior_skills:
                if p_sk["name"] not in existing_names:
                    imported = {
                        **p_sk,
                        "status": "promoted",
                        "inherited_across_generation": True,
                    }
                    skills.append(imported)
                    existing_names.add(p_sk["name"])
                inherited_skill_names.append(p_sk["name"])
            # Also carry forward cross-task (`task="*"`) Rewind-Symptom-Gated Specialist Skills & pinned snapshots
            existing_spec_names = {
                s["name"]
                for s in skills
                if s.get("mounting_mode") == "rewind_symptom"
                and s.get("task") in (task, "*", None)
                and s.get("status") in ("active", "promoted")
            }
            for p_sp in prior_specialists:
                if p_sp["name"] not in existing_spec_names:
                    imported_sp = {
                        **p_sp,
                        "status": p_sp.get("status") if p_sp.get("status") in ("active", "promoted") else "active",
                        "inherited_across_generation": True,
                    }
                    skills.append(imported_sp)
                    existing_spec_names.add(p_sp["name"])
                if p_sp["name"] not in inherited_skill_names:
                    inherited_skill_names.append(p_sp["name"])
            for s in skills:
                if s.get("task") in (task, "*") and s.get("status", "promoted") == "promoted":
                    if s["name"] not in inherited_skill_names:
                        inherited_skill_names.append(s["name"])

            # Import prior promoted contract if transitioning into a fresh run directory
            has_local_promoted = any(
                r.get("task") == task and r.get("status") == "promoted" for r in revisions
            )
            if not has_local_promoted and prior_revisions:
                for p_r in prior_revisions:
                    revisions.append({**p_r, "status": "promoted"})

            # Archive `Call` & `Return` contracts from older student policy versions as `needs_recalibration`
            archived_call_return: list[str] = []
            carried_physical: list[str] = []
            carried_rescue: list[str] = []
            carried_rewind: list[str] = []
            for rev in list(revisions):
                if rev.get("task") != task or rev.get("status") != "promoted":
                    continue
                enriched = self._enrich_contract_record_unlocked(rev)
                old_ver = str(enriched.get("student_policy_version", "pi05-baseline"))
                if old_ver == new_ver:
                    continue
                call_b = list(enriched.get("call_contract", []))
                res_b = list(enriched.get("rescue_contract", []))
                rew_b = list(enriched.get("rewind_contract", []))
                ret_b = list(enriched.get("return_contract", []))
                archived_call_return.extend(call_b + ret_b)
                rev["status"] = "needs_recalibration"
                rev["calibration_state"] = "needs_recalibration"
                rev["recalibration_target_student"] = new_ver
                if res_b or rew_b:
                    carried_rescue = list(res_b)
                    carried_rewind = list(rew_b)
                    carried_physical = carried_rescue + carried_rewind

            if carried_physical:
                rew_id = hashlib.sha256(
                    json.dumps(
                        {"task": task, "bullets": carried_physical, "student": new_ver},
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
                revisions.append(
                    {
                        "id": rew_id,
                        "task": task,
                        "bullets": carried_physical,
                        "call_contract": [],
                        "rescue_contract": carried_rescue,
                        "rewind_contract": carried_rewind,
                        "return_contract": [],
                        "estimated_tokens": estimate_dispatch_tokens(carried_physical),
                        "student_policy_version": new_ver,
                        "calibration_state": "call_return_needs_recalibration",
                        "status": "promoted",
                        "supersedes": None,
                        "rationale": f"Physical [Rescue]/[Rewind] contracts carried forward to {new_ver}; [Call]/[Return] open for recalibration.",
                        "proposed_after_wave": 0,
                        "evidence_episodes": [],
                        "author": "cross_generation_transition",
                        "created_at": time.time(),
                        "verified_in_wave": 0,
                        "verified_by_episodes": [],
                    }
                )

            fmap = self._read_freeze_map_unlocked()
            if task in fmap:
                fmap[task] = {
                    **fmap[task],
                    "frozen": False,
                    "unfrozen_reason": f"new_student_generation:{new_ver}",
                }
                self._write_locked_json(self.freeze_path, fmap)

            self._write_locked_json(self.skills_path, skills)
            self._sync_agent_skill_files_unlocked(skills)
            self._write_locked_json(self.dispatch_path, revisions)

            rec = {
                "task": task,
                "new_student_policy_version": new_ver,
                "inherited_rescue_skills": inherited_skill_names,
                "carried_rescue_contract": carried_rescue,
                "carried_rewind_contract": carried_rewind,
                "recalibrating_call_return_bullets": archived_call_return,
                "playbook_writable": True,
                "transitioned_at": time.time(),
            }
            transitions[marker_key] = rec
            self._write_locked_json(self.gen_path, transitions)
            self._append_coach_event_unlocked({"kind": "begin_new_student_generation", **rec})
            return rec

    def list_recalibration_references(self, task: str) -> list[dict[str, Any]]:
        """Return archived prior-generation `Call/Return` contracts marked `needs_recalibration` for coach."""
        with file_lock(self.lock_path, exclusive=False):
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            return [
                self._enrich_contract_record_unlocked(r)
                for r in revisions
                if r.get("task") == task and r.get("status") == "needs_recalibration"
            ]

    # ---- Slot 1: `Rescue + Rewind` Stage Skills & Assertions ----
    def list_skills(
        self,
        task: str | None = None,
        *,
        include_candidates: bool = False,
        include_inactive: bool = False,
    ) -> list[dict[str, Any]]:
        """List `promoted` skills by default, or active (`promoted` + shadowing `candidate`) when `include_candidates=True`."""
        if include_inactive:
            with file_lock(self.lock_path, exclusive=False):
                items = self._read_locked_json(self.skills_path, [])
            if task is None:
                return list(items)
            return [s for s in items if s.get("task") in (task, "*", None)]
        return self.resolve_active_skills(task or "*", include_candidates=include_candidates)

    def resolve_active_skills(
        self,
        task: str,
        *,
        include_candidates: bool = True,
    ) -> list[dict[str, Any]]:
        """Resolve active Python stage skills for `task` (`<= 2` active, with `candidate` shadowing its `supersedes`)."""
        with file_lock(self.lock_path, exclusive=False):
            raw_items: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            return self._resolve_skills_unlocked(
                raw_items, task, include_candidates=include_candidates
            )

    FORBIDDEN_TASK_NOUN_TOKENS: tuple[str, ...] = (
        "stove",
        "burner",
        "cooktop",
        "oven",
        "blender",
        "kettle",
        "microwave",
        "faucet",
        "drawer",
        "cabinet",
        "toaster",
        "fridge",
    )

    def validate_skill_candidate(
        self,
        *,
        name: str,
        source: str,
        description: str,
        task: str = "*",
        source_episode: str = "",
        supersedes: str | None = None,
        enforce_noun_blind: bool = False,
    ) -> dict[str, Any]:
        """Validate a non-privileged Python stage helper without mutating shared disk state yet."""
        if not isinstance(name, str) or SKILL_NAME_RE.match(name) is None:
            raise ValueError(f"Skill name {name!r} must match {SKILL_NAME_RE.pattern}")
        if name in set(BASE_PRIMITIVE_NAMES) | {"verify"}:
            raise ValueError(f"Skill {name!r} cannot shadow frozen core primitives")
        if enforce_noun_blind:
            lower_tokens = set(name.lower().split("_"))
            leaked_nouns = sorted(tok for tok in self.FORBIDDEN_TASK_NOUN_TOKENS if tok in lower_tokens or tok in name.lower())
            if leaked_nouns:
                raise ValueError(
                    f"Skill name {name!r} contains task-specific appliance noun(s) {leaked_nouns}; "
                    "name atomic geometric/contact helpers generically (e.g. `normal_aligned_pinch`, `level_seated_release`)."
                )
        if not isinstance(description, str) or not (5 <= len(description.strip()) <= 300):
            raise ValueError("Skill description must be 5..300 characters")
        if supersedes is not None and (not isinstance(supersedes, str) or not supersedes.strip()):
            raise ValueError("`supersedes` must be None or a non-empty skill name / id")

        compact_src = compress_python_indent(source)
        if len(compact_src.encode("utf-8")) > self.MAX_SKILL_CODE_BYTES:
            raise ValueError(f"Skill source exceeds {self.MAX_SKILL_CODE_BYTES} bytes")

        tree = validate_non_privileged_python(compact_src)
        top_defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
        if top_defs != [name] or any(not isinstance(n, ast.FunctionDef) for n in tree.body):
            raise ValueError(f"Skill source must contain exactly one top-level `def {name}(...):` function")

        assert_no_privileged_leak({"name": name, "description": description, "source": compact_src})
        sha = hashlib.sha256(
            json.dumps(
                {"task": task, "name": name, "source": compact_src, "supersedes": supersedes},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "id": sha,
            "name": name,
            "task": task,
            "description": description.strip(),
            "source": compact_src,
            "sha256": hashlib.sha256(compact_src.encode("utf-8")).hexdigest(),
            "supersedes": supersedes.strip() if isinstance(supersedes, str) else None,
            "source_episode": source_episode,
            "registered_at": time.time(),
        }

    def propose_skill_candidate(
        self,
        *,
        name: str,
        source: str,
        description: str,
        task: str,
        proposed_after_wave: int,
        evidence_episodes: list[str],
        author: str = "post_wave_coach",
        supersedes: str | None = None,
        enforce_noun_blind: bool = False,
    ) -> dict[str, Any]:
        """Stage a Coach Python helper in `status='candidate'` (NEVER self-promoted!)."""
        entry = self.validate_skill_candidate(
            name=name,
            source=source,
            description=description,
            task=task,
            source_episode=",".join(evidence_episodes[:6]),
            supersedes=supersedes,
            enforce_noun_blind=enforce_noun_blind,
        )
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            promoted_for_task = [
                s for s in skills if s.get("task") in (task, "*") and s.get("status", "promoted") == "promoted"
            ]
            sup = entry["supersedes"]
            if sup is None and any(s["name"] == name for s in promoted_for_task):
                sup = name
                entry["supersedes"] = sup
            if sup is not None:
                if not any(s["name"] == sup or s.get("id") == sup for s in promoted_for_task):
                    raise ValueError(
                        f"`supersedes={sup!r}` does not match any currently promoted skill "
                        f"({[s['name'] for s in promoted_for_task]})"
                    )
            elif len(promoted_for_task) >= self.MAX_ACTIVE_SKILLS_PER_TASK:
                raise ValueError(
                    f"Task {task!r} already has {self.MAX_ACTIVE_SKILLS_PER_TASK} promoted skills "
                    f"({[s['name'] for s in promoted_for_task]}); pass `supersedes` to replace one."
                )

            for existing in skills:
                if existing.get("task") == task and existing.get("status") == "candidate":
                    existing["status"] = "replaced_candidate"

            record = {
                **entry,
                "status": "candidate",
                "proposed_after_wave": int(proposed_after_wave),
                "evidence_episodes": list(evidence_episodes),
                "author": str(author),
                "verified_in_wave": None,
                "verified_by_episodes": [],
            }
            skills.append(record)
            self._write_locked_json(self.skills_path, skills)
            self._append_coach_event_unlocked(
                {
                    "kind": "propose_rescue_skill",
                    "task": task,
                    "wave_index": int(proposed_after_wave),
                    "skill_id": record["id"],
                    "name": record["name"],
                    "supersedes": record["supersedes"],
                    "evidence_episodes": list(evidence_episodes),
                }
            )
        return record

    def register_skill(
        self,
        *,
        name: str,
        source: str,
        description: str,
        task: str = "*",
        source_episode: str = "",
    ) -> dict[str, Any]:
        """Directly register a `promoted` non-privileged Python stage helper (for unit tests / pre-seeded library)."""
        entry = self.validate_skill_candidate(
            name=name,
            source=source,
            description=description,
            task=task,
            source_episode=source_episode,
        )
        compact_src = entry["source"]

        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            skills = [s for s in skills if not (s["name"] == name and s.get("task") == task)]
            active_bytes = sum(
                len(s["source"].encode("utf-8"))
                for s in skills
                if s.get("mounting_mode") != "rewind_symptom"
                and s.get("status", "promoted") in ("promoted", "candidate")
            )
            if active_bytes + len(compact_src.encode("utf-8")) > self.MAX_TOTAL_REGISTERED_BYTES:
                raise ValueError("Inner-loop SkillRegistry byte budget reached")
            record = {**entry, "status": "promoted", "verified_in_wave": 0, "verified_by_episodes": [source_episode]}
            skills.append(record)
            self._write_locked_json(self.skills_path, skills)
        return record

    # ---- Design 3 & 4: Unified Agent Skills (Code + Strategy) with Preconditions, Trigger Refinement & Scoreboard ----
    def validate_trigger_symptoms(self, trigger_symptoms: list[str] | tuple[str, ...]) -> list[str]:
        if not isinstance(trigger_symptoms, (list, tuple)) or not (1 <= len(trigger_symptoms) <= 3):
            raise ValueError(
                f"`trigger_symptoms` must be a non-empty list of 1..3 tags from {sorted(self.CANONICAL_SYMPTOM_TAGS)}"
            )
        cleaned: list[str] = []
        for raw_tag in trigger_symptoms:
            tag = canonicalize_symptom_tag(str(raw_tag))
            if tag not in cleaned:
                cleaned.append(tag)
        return cleaned

    def validate_skill_preconditions(self, raw: dict[str, Any] | None) -> dict[str, Any]:
        """Validate 0-Token hard precondition filters attached to a Specialist Agent Skill."""
        if raw is None:
            return {"hand_state": "any", "require_near_limit": False}
        if not isinstance(raw, dict):
            raise ValueError("`preconditions` must be an object or null")
        allowed_keys = {"hand_state", "require_near_limit"}
        unknown = sorted(set(raw.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown `preconditions` keys {unknown!r}; allowed={sorted(allowed_keys)}")
        hand_state = str(raw.get("hand_state", "any") or "any").strip().lower()
        if hand_state not in self.VALID_HAND_STATES:
            raise ValueError(
                f"Invalid preconditions.hand_state={hand_state!r}; expected one of {sorted(self.VALID_HAND_STATES)}"
            )
        req_limit = bool(raw.get("require_near_limit", False))
        return {"hand_state": hand_state, "require_near_limit": req_limit}

    @staticmethod
    def evaluate_skill_preconditions(
        preconditions: dict[str, Any] | None,
        runtime_context: dict[str, Any] | None,
    ) -> bool:
        """Return True iff `runtime_context` satisfies the skill's 0-Token hard preconditions."""
        if not preconditions or not runtime_context:
            return True
        req_hand = str(preconditions.get("hand_state", "any") or "any").strip().lower()
        cur_hand = str(runtime_context.get("hand_state", "") or "").strip().lower()
        if req_hand != "any" and cur_hand in ("empty", "holding") and cur_hand != req_hand:
            return False
        if bool(preconditions.get("require_near_limit", False)):
            if runtime_context.get("near_limit") is False:
                return False
        return True

    def _validate_agent_skill_texts(
        self,
        *,
        skill_kind: str,
        use_when: str = "",
        avoid_when: str = "",
        guidance: str = "",
    ) -> tuple[str, str, str]:
        if skill_kind not in self.VALID_SKILL_KINDS:
            raise ValueError(
                f"Invalid `skill_kind` {skill_kind!r}; expected one of {sorted(self.VALID_SKILL_KINDS)}"
            )
        uw = " ".join(str(use_when or "").strip().splitlines()).strip()
        aw = " ".join(str(avoid_when or "").strip().splitlines()).strip()
        gd = str(guidance or "").strip()
        for label, txt, cap in (
            ("use_when", uw, self.MAX_BOUNDARY_TEXT_CHARS),
            ("avoid_when", aw, self.MAX_BOUNDARY_TEXT_CHARS),
            ("guidance", gd, self.MAX_STRATEGY_GUIDANCE_CHARS),
        ):
            if len(txt) > cap:
                raise ValueError(f"Skill `{label}` exceeds {cap} characters ({len(txt)})")
            if txt and COORD_TRIPLE_RE.search(txt):
                raise ValueError(f"Skill `{label}` contains hardcoded 3D coordinates (forbidden anti-overfitting rule)")
            if txt and THRESHOLD_ASSIGN_RE.search(txt):
                raise ValueError(f"Skill `{label}` attempts to mutate frozen 0-Token sensor thresholds")
        if skill_kind == "strategy" and len(gd) < 15:
            raise ValueError(
                "Strategy skills (`skill_kind='strategy'`) must provide concise actionable `guidance` (>= 15 chars)"
            )
        assert_no_privileged_leak({"use_when": uw, "avoid_when": aw, "guidance": gd})
        return uw, aw, gd

    def validate_strategy_skill_candidate(
        self,
        *,
        name: str,
        description: str,
        guidance: str,
        use_when: str = "",
        avoid_when: str = "",
        preconditions: dict[str, Any] | None = None,
        task: str = "*",
        source_episode: str = "",
        supersedes: str | None = None,
        enforce_noun_blind: bool = False,
    ) -> dict[str, Any]:
        """Validate a strategy-only Agent Skill (no executable Python body) without mutating disk state."""
        if not isinstance(name, str) or SKILL_NAME_RE.match(name) is None:
            raise ValueError(f"Skill name {name!r} must match {SKILL_NAME_RE.pattern}")
        if name in set(BASE_PRIMITIVE_NAMES) | {"verify"}:
            raise ValueError(f"Skill {name!r} cannot shadow frozen core primitives")
        if enforce_noun_blind:
            lower_tokens = set(name.lower().split("_"))
            leaked_nouns = sorted(
                tok for tok in self.FORBIDDEN_TASK_NOUN_TOKENS if tok in lower_tokens or tok in name.lower()
            )
            if leaked_nouns:
                raise ValueError(
                    f"Skill name {name!r} contains task-specific appliance noun(s) {leaked_nouns}; "
                    "name strategy skills generically (e.g. `hinged_pull_clearance_strategy`, `cavity_approach_guard`)."
                )
        if not isinstance(description, str) or not (5 <= len(description.strip()) <= 300):
            raise ValueError("Skill description must be 5..300 characters")
        if supersedes is not None and (not isinstance(supersedes, str) or not supersedes.strip()):
            raise ValueError("`supersedes` must be None or a non-empty skill name / id")
        uw, aw, gd = self._validate_agent_skill_texts(
            skill_kind="strategy",
            use_when=use_when,
            avoid_when=avoid_when,
            guidance=guidance,
        )
        precond = self.validate_skill_preconditions(preconditions)
        assert_no_privileged_leak({"name": name, "description": description, "guidance": gd})
        sha = hashlib.sha256(
            json.dumps(
                {
                    "task": task,
                    "name": name,
                    "skill_kind": "strategy",
                    "use_when": uw,
                    "avoid_when": aw,
                    "guidance": gd,
                    "preconditions": precond,
                    "supersedes": supersedes,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "id": sha[:12],
            "name": name,
            "task": task,
            "skill_kind": "strategy",
            "description": description.strip(),
            "source": "",
            "use_when": uw,
            "avoid_when": aw,
            "guidance": gd,
            "preconditions": precond,
            "sha256": sha,
            "source_episode": source_episode,
            "supersedes": supersedes.strip() if supersedes else None,
            "registered_at": time.time(),
        }

    def _sync_agent_skill_files_unlocked(self, skills: list[dict[str, Any]]) -> None:
        """Mirror active/promoted Specialist Agent Skills to readable `agent_skills/<name>/SKILL.md` (+ `skill.py`)."""
        active_by_name: dict[str, dict[str, Any]] = {}
        for sk in skills:
            if sk.get("mounting_mode") == "rewind_symptom" and sk.get("status") in ("active", "promoted"):
                active_by_name[str(sk["name"])] = sk
        if not active_by_name and not self.agent_skills_dir.exists():
            return
        self.agent_skills_dir.mkdir(parents=True, exist_ok=True)
        for existing in list(self.agent_skills_dir.iterdir()):
            if existing.is_dir() and existing.name not in active_by_name:
                for child in existing.iterdir():
                    child.unlink(missing_ok=True)
                try:
                    existing.rmdir()
                except OSError:
                    pass
        for name, sk in active_by_name.items():
            sk_dir = self.agent_skills_dir / name
            sk_dir.mkdir(parents=True, exist_ok=True)
            kind = str(sk.get("skill_kind") or ("code" if str(sk.get("source") or "").strip() else "strategy"))
            if kind == "code" and str(sk.get("source") or "").strip():
                (sk_dir / "skill.py").write_text(str(sk["source"]).strip() + "\n", encoding="utf-8")
            else:
                (sk_dir / "skill.py").unlink(missing_ok=True)
            (sk_dir / "SKILL.md").write_text(render_agent_skill_markdown(sk), encoding="utf-8")

    def export_agent_skills_to_dir(
        self,
        target_dir: str | Path,
        *,
        task: str,
    ) -> list[str]:
        """Export active/promoted non-suppressed skills for `task` to a native Codex `.agents/skills/` directory."""
        out_root = Path(target_dir)
        active = self.list_specialist_skills(task, include_retired=False)
        visible = [
            sk for sk in active if task not in (sk.get("suppressed_tasks") or [])
        ]
        if not visible:
            return []
        out_root.mkdir(parents=True, exist_ok=True)
        mounted: list[str] = []
        keep_names: set[str] = set()
        for sk in visible:
            name = str(sk["name"])
            keep_names.add(name)
            sk_dir = out_root / name
            sk_dir.mkdir(parents=True, exist_ok=True)
            (sk_dir / "SKILL.md").write_text(render_agent_skill_markdown(sk), encoding="utf-8")
            src = str(sk.get("source") or "").strip()
            kind = str(sk.get("skill_kind") or ("code" if src else "strategy"))
            if kind == "code" and src:
                (sk_dir / "skill.py").write_text(src + "\n", encoding="utf-8")
            else:
                (sk_dir / "skill.py").unlink(missing_ok=True)
            mounted.append(name)
        for existing in list(out_root.iterdir()):
            if existing.is_dir() and existing.name not in keep_names:
                for child in existing.iterdir():
                    child.unlink(missing_ok=True)
                try:
                    existing.rmdir()
                except OSError:
                    pass
        return mounted

    def sync_from_hub_skills(
        self,
        hub_skills: list[dict[str, Any]],
        *,
        task: str,
        hub_version: int,
    ) -> dict[str, Any]:
        """Pull updated `cross_task` skills from `SkillHub` while preserving local `task_probation` skills."""
        added: list[str] = []
        updated: list[str] = []
        with file_lock(self.lock_path, exclusive=True):
            frozen, _ = self._is_task_frozen_unlocked(task)
            if frozen:
                return {"added": [], "updated": [], "skipped_frozen": True}
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            by_name_idx: dict[str, int] = {}
            for i, sk in enumerate(skills):
                if sk.get("mounting_mode") == "rewind_symptom" and sk.get("status") in ("active", "promoted"):
                    by_name_idx[str(sk["name"])] = i

            for h_raw in hub_skills:
                h_sk = dict(h_raw)
                name = str(h_sk.get("name") or "").strip()
                if not name:
                    continue
                h_sk["task"] = "*"
                h_sk["scope"] = "cross_task"
                h_sk["status"] = "promoted"
                h_sk["mounting_mode"] = "rewind_symptom"
                h_sk["synced_from_hub_version"] = int(hub_version)
                if name in by_name_idx:
                    idx = by_name_idx[name]
                    cur = skills[idx]
                    # Preserve local probation skill if not yet promoted unless hub already has it
                    merged = dict(cur)
                    for fld in (
                        "description",
                        "use_when",
                        "avoid_when",
                        "guidance",
                        "source",
                        "skill_kind",
                        "preconditions",
                        "trigger_symptoms",
                    ):
                        if h_sk.get(fld) is not None:
                            merged[fld] = h_sk[fld]
                    merged["task"] = "*"
                    merged["scope"] = "cross_task"
                    merged["status"] = "promoted"
                    merged["synced_from_hub_version"] = int(hub_version)
                    # Clear task suppression if hub refined the boundaries
                    if merged.get("avoid_when") != cur.get("avoid_when") or merged.get("use_when") != cur.get("use_when"):
                        merged["suppressed_tasks"] = [
                            t for t in (cur.get("suppressed_tasks") or []) if t != task
                        ]
                    skills[idx] = merged
                    updated.append(name)
                else:
                    skills.append(h_sk)
                    by_name_idx[name] = len(skills) - 1
                    added.append(name)

            self._write_locked_json(self.skills_path, skills)
            self._sync_agent_skill_files_unlocked(skills)
            self._append_coach_event_unlocked(
                {
                    "kind": "sync_from_skill_hub",
                    "task": task,
                    "hub_version": int(hub_version),
                    "added": added,
                    "updated": updated,
                }
            )
        return {"added": added, "updated": updated, "skipped_frozen": False}

    def propose_specialist_skill(
        self,
        *,
        name: str,
        source: str = "",
        description: str,
        trigger_symptoms: list[str],
        task: str = "*",
        proposed_after_wave: int = 1,
        evidence_episodes: list[str] | None = None,
        author: str = "specialist_wave_coach",
        supersedes: str | None = None,
        enforce_noun_blind: bool = True,
        verified_snapshots: list[dict[str, Any]] | None = None,
        skill_kind: str | None = None,
        use_when: str = "",
        avoid_when: str = "",
        guidance: str = "",
        preconditions: dict[str, Any] | None = None,
        scope: str | None = None,
        origin_task: str | None = None,
    ) -> dict[str, Any]:
        """Register an active Rewind-Symptom-Gated Specialist Agent Skill (`code` or `strategy`).

        Unified Agent Skill structure:
          - Always carries Agent Skill spec metadata (`trigger_symptoms`, `preconditions`, `use_when`,
            `avoid_when`, `guidance`, `description`);
          - `skill_kind="code"`: attaches an AST-validated executable 20Hz Python helper (`source`);
          - `skill_kind="strategy"`: pure tactical/boundary Agent Skill (`source=""`, actionable `guidance`);
          - `scope="task_probation"`: visible only on `origin_task` until real wins promote it to `task="*"` (`cross_task`);
          - Never injected into `Attempt #1` system prompt (`0` interference / `0` regression on easy seeds).
        """
        cleaned_symptoms = self.validate_trigger_symptoms(trigger_symptoms)
        eff_kind = str(skill_kind or ("code" if str(source or "").strip() else "strategy")).strip().lower()
        precond = self.validate_skill_preconditions(preconditions)
        uw, aw, gd = self._validate_agent_skill_texts(
            skill_kind=eff_kind,
            use_when=use_when,
            avoid_when=avoid_when,
            guidance=guidance,
        )
        eff_scope = str(scope or ("cross_task" if task == "*" else "task_probation")).strip().lower()
        if eff_scope not in ("cross_task", "task_probation"):
            raise ValueError(f"Invalid skill scope {eff_scope!r}; expected 'cross_task' or 'task_probation'")
        eff_origin = str(origin_task or ("" if task == "*" else task)).strip()
        storage_task = "*" if eff_scope == "cross_task" else (eff_origin or task)
        ev_eps = list(evidence_episodes or [])
        if eff_kind == "code":
            if not str(source or "").strip():
                raise ValueError("Code skills (`skill_kind='code'`) must provide non-empty Python `source`")
            entry = self.validate_skill_candidate(
                name=name,
                source=source,
                description=description,
                task=storage_task,
                source_episode=",".join(ev_eps[:6]),
                supersedes=supersedes,
                enforce_noun_blind=enforce_noun_blind,
            )
            entry.update(
                {
                    "skill_kind": "code",
                    "use_when": uw,
                    "avoid_when": aw,
                    "guidance": gd,
                    "preconditions": precond,
                }
            )
        else:
            if str(source or "").strip():
                raise ValueError("Strategy skills (`skill_kind='strategy'`) must omit Python `source`")
            entry = self.validate_strategy_skill_candidate(
                name=name,
                description=description,
                guidance=gd,
                use_when=uw,
                avoid_when=aw,
                preconditions=precond,
                task=storage_task,
                source_episode=",".join(ev_eps[:6]),
                supersedes=supersedes,
                enforce_noun_blind=enforce_noun_blind,
            )

        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(storage_task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            lookup_task = eff_origin or storage_task
            active_specs = self._resolve_specialist_skills_unlocked(skills, lookup_task)

            sup = entry["supersedes"]
            if sup is None and any(s["name"] == name for s in active_specs):
                sup = name
                entry["supersedes"] = sup
            pinned_by_task: dict[str, dict[str, Any]] = {}
            inherited_cross_task = False
            if sup is not None:
                matched_sup = False
                for prev in skills:
                    if (
                        prev.get("mounting_mode") == "rewind_symptom"
                        and prev.get("task") in (lookup_task, storage_task, "*")
                        and prev.get("status") in ("active", "promoted")
                        and (prev["name"] == sup or prev.get("id") == sup)
                    ):
                        if prev.get("task") == "*" and eff_scope == "task_probation":
                            inherited_cross_task = True
                        prev["status"] = "superseded"
                        prev["superseded_by"] = entry["id"]
                        matched_sup = True
                        for snap in prev.get("verified_snapshots") or []:
                            st = str(snap.get("task") or "").strip()
                            sid = str(snap.get("source_id") or "").strip()
                            rdir = str(snap.get("run_dir") or "").strip()
                            if st and sid and rdir and st not in pinned_by_task:
                                pinned_by_task[st] = {
                                    "task": st,
                                    "source_id": sid,
                                    "run_dir": rdir,
                                    "replay_to": str(snap.get("replay_to") or "S_0"),
                                    **(
                                        {"runtime_context": dict(snap["runtime_context"])}
                                        if isinstance(snap.get("runtime_context"), dict)
                                        else {}
                                    ),
                                }
                if not matched_sup:
                    raise ValueError(
                        f"`supersedes={sup!r}` does not match any active specialist skill "
                        f"({[s['name'] for s in active_specs]})"
                    )
                if inherited_cross_task:
                    eff_scope = "cross_task"
                    storage_task = "*"
                    entry["task"] = "*"
            elif len(active_specs) >= self.MAX_SPECIALIST_SKILLS_PER_TASK:
                raise ValueError(
                    f"Task {lookup_task!r} already has {self.MAX_SPECIALIST_SKILLS_PER_TASK} active specialist skills "
                    f"({[s['name'] for s in active_specs]}); pass `supersedes` to replace one."
                )
            else:
                for sym in cleaned_symptoms:
                    bucket = [
                        s
                        for s in active_specs
                        if sym in canonicalize_symptom_tags(s.get("trigger_symptoms") or [])
                    ]
                    if len(bucket) >= self.MAX_SPECIALIST_SKILLS_PER_SYMPTOM:
                        raise ValueError(
                            f"Symptom bucket {sym!r} for task {lookup_task!r} already has "
                            f"{self.MAX_SPECIALIST_SKILLS_PER_SYMPTOM} active specialist skills "
                            f"({[s['name'] for s in bucket]}); pass `supersedes` to replace one."
                        )

            for snap in verified_snapshots or []:
                st = str(snap.get("task") or "").strip()
                sid = str(snap.get("source_id") or "").strip()
                rdir = str(snap.get("run_dir") or "").strip()
                if st and sid and rdir:
                    snap_rec: dict[str, Any] = {
                        "task": st,
                        "source_id": sid,
                        "run_dir": rdir,
                        "replay_to": str(snap.get("replay_to") or "S_0"),
                    }
                    if isinstance(snap.get("runtime_context"), dict):
                        snap_rec["runtime_context"] = dict(snap["runtime_context"])
                    pinned_by_task[st] = snap_rec

            spec_bytes = sum(
                len(str(s.get("source") or "").encode("utf-8")) + len(str(s.get("guidance") or "").encode("utf-8"))
                for s in skills
                if s.get("mounting_mode") == "rewind_symptom" and s.get("status") in ("active", "promoted")
            )
            add_bytes = len(str(entry.get("source") or "").encode("utf-8")) + len(
                str(entry.get("guidance") or "").encode("utf-8")
            )
            if spec_bytes + add_bytes > self.MAX_SPECIALIST_REGISTERED_BYTES:
                raise ValueError("Specialist SkillRegistry byte budget reached")

            record = {
                **entry,
                "task": storage_task,
                "origin_task": eff_origin or storage_task,
                "scope": eff_scope,
                "cross_task_eligible": bool(enforce_noun_blind),
                "mounting_mode": "rewind_symptom",
                "trigger_symptoms": cleaned_symptoms,
                "status": "active",
                "proposed_after_wave": int(proposed_after_wave),
                "evidence_episodes": ev_eps,
                "author": str(author),
                "verified_in_wave": None,
                "verified_by_episodes": [],
                "verified_snapshots": list(pinned_by_task.values()),
                "suppressed_tasks": [],
                "stats": {
                    "invocations": 0,
                    "stage_advances": 0,
                    "episode_rescues": 0,
                    "winning_trunk_uses": 0,
                    "consecutive_failures": 0,
                    "advanced_episodes": [],
                    "failed_episodes": [],
                },
            }
            skills.append(record)
            self._write_locked_json(self.skills_path, skills)
            self._sync_agent_skill_files_unlocked(skills)
            self._append_coach_event_unlocked(
                {
                    "kind": "register_specialist_skill",
                    "task": storage_task,
                    "origin_task": record["origin_task"],
                    "scope": eff_scope,
                    "skill_kind": eff_kind,
                    "wave_index": int(proposed_after_wave),
                    "skill_id": record["id"],
                    "name": record["name"],
                    "trigger_symptoms": cleaned_symptoms,
                    "preconditions": precond,
                    "supersedes": record["supersedes"],
                    "evidence_episodes": ev_eps,
                }
            )
        return record

    def refine_specialist_trigger(
        self,
        *,
        name: str,
        task: str,
        rationale: str,
        trigger_symptoms: list[str] | None = None,
        preconditions: dict[str, Any] | None = None,
        use_when: str | None = None,
        avoid_when: str | None = None,
        guidance: str | None = None,
        description: str | None = None,
        clear_suppression_for_task: bool = True,
        wave_index: int = 0,
        author: str = "specialist_wave_coach",
    ) -> dict[str, Any]:
        """Refine trigger symptoms, preconditions, and usage/avoidance boundaries without touching skill code."""
        if not isinstance(rationale, str) or len(rationale.strip()) < 4:
            raise ValueError("`rationale` must be a non-empty string when refining a skill trigger")
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            target_sk: dict[str, Any] | None = None
            for sk in reversed(skills):
                if (
                    sk.get("mounting_mode") == "rewind_symptom"
                    and sk.get("task") in (task, "*", None)
                    and sk.get("status") in ("active", "promoted")
                    and (sk["name"] == name or str(sk.get("id") or "") == name)
                ):
                    target_sk = sk
                    break
            if target_sk is None:
                active_names = [s["name"] for s in self._resolve_specialist_skills_unlocked(skills, task)]
                raise ValueError(
                    f"`refine_specialist_trigger` cannot find active specialist skill {name!r} (active={active_names})"
                )

            sk_kind = str(
                target_sk.get("skill_kind")
                or ("code" if str(target_sk.get("source") or "").strip() else "strategy")
            )
            new_trigs = (
                self.validate_trigger_symptoms(trigger_symptoms)
                if trigger_symptoms is not None
                else canonicalize_symptom_tags(target_sk.get("trigger_symptoms") or [])
            )
            new_precond = (
                self.validate_skill_preconditions(preconditions)
                if preconditions is not None
                else self.validate_skill_preconditions(target_sk.get("preconditions"))
            )
            new_uw, new_aw, new_gd = self._validate_agent_skill_texts(
                skill_kind=sk_kind,
                use_when=target_sk.get("use_when", "") if use_when is None else use_when,
                avoid_when=target_sk.get("avoid_when", "") if avoid_when is None else avoid_when,
                guidance=target_sk.get("guidance", "") if guidance is None else guidance,
            )
            if description is not None:
                if not isinstance(description, str) or not (5 <= len(description.strip()) <= 300):
                    raise ValueError("Skill description must be 5..300 characters")
                assert_no_privileged_leak({"description": description})
                target_sk["description"] = description.strip()

            target_sk["skill_kind"] = sk_kind
            target_sk["trigger_symptoms"] = new_trigs
            target_sk["preconditions"] = new_precond
            target_sk["use_when"] = new_uw
            target_sk["avoid_when"] = new_aw
            target_sk["guidance"] = new_gd
            target_sk["trigger_refined_at_wave"] = int(wave_index)
            target_sk["last_refinement_rationale"] = rationale.strip()[:300]
            if clear_suppression_for_task and task in (target_sk.get("suppressed_tasks") or []):
                target_sk["suppressed_tasks"] = [t for t in target_sk["suppressed_tasks"] if t != task]

            self._write_locked_json(self.skills_path, skills)
            self._sync_agent_skill_files_unlocked(skills)
            self._append_coach_event_unlocked(
                {
                    "kind": "refine_specialist_trigger",
                    "task": task,
                    "wave_index": int(wave_index),
                    "skill_id": target_sk.get("id"),
                    "name": target_sk["name"],
                    "trigger_symptoms": new_trigs,
                    "preconditions": new_precond,
                    "use_when": new_uw,
                    "avoid_when": new_aw,
                    "author": str(author),
                    "rationale": rationale.strip()[:300],
                }
            )
            return dict(target_sk)

    def list_specialist_skills(
        self,
        task: str = "*",
        *,
        include_retired: bool = False,
    ) -> list[dict[str, Any]]:
        with file_lock(self.lock_path, exclusive=False):
            raw_items: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            if include_retired:
                return [
                    dict(s)
                    for s in raw_items
                    if s.get("mounting_mode") == "rewind_symptom"
                    and (task == "*" or s.get("task") in (task, "*", None))
                ]
            return self._resolve_specialist_skills_unlocked(raw_items, task)

    def match_specialist_skills(
        self,
        task: str,
        observed_symptoms: list[str] | set[str] | tuple[str, ...],
        *,
        max_matches: int = 2,
        runtime_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `max_matches` active Specialist Agent Skills matching symptoms & 0-Token preconditions."""
        obs_set: set[str] = set()
        for x in observed_symptoms or []:
            if not x:
                continue
            try:
                obs_set.add(canonicalize_symptom_tag(str(x)))
            except ValueError:
                continue
        if not obs_set:
            return []
        active_specs = self.list_specialist_skills(task, include_retired=False)
        scored: list[tuple[tuple[int, float, int, int, float], dict[str, Any]]] = []
        for sk in active_specs:
            if task != "*" and task in (sk.get("suppressed_tasks") or []):
                continue
            if not self.evaluate_skill_preconditions(sk.get("preconditions"), runtime_context):
                continue
            sk_trigs = canonicalize_symptom_tags(sk.get("trigger_symptoms") or [])
            trig = [t for t in sk_trigs if t in obs_set]
            if not trig:
                continue
            st = sk.get("stats") or {}
            by_task = st.get("by_task") if isinstance(st.get("by_task"), dict) else {}
            t_st = by_task.get(task) if (task != "*" and isinstance(by_task.get(task), dict)) else None
            t_inv = int((t_st or {}).get("invocations", 0) or 0)
            t_adv = int((t_st or {}).get("stage_advances", 0) or 0)
            inv = int(st.get("invocations", 0) or 0)
            adv = int(st.get("stage_advances", 0) or 0)
            # Prioritize task-proven skills ahead of unproven cross-task newcomers; Laplace score breaks ties
            task_proven_bonus = 1 if (task != "*" and (t_adv > 0 or sk.get("task") == task)) else 0
            win_score = ((t_adv + 1.0) / (t_inv + 2.0)) if t_inv > 0 else ((adv + 1.0) / (inv + 2.0))
            rank_key = (task_proven_bonus, win_score, len(trig), adv, float(sk.get("registered_at", 0.0) or 0.0))
            scored.append((rank_key, sk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[: max(1, int(max_matches))]]

    def retire_specialist_skills(
        self,
        *,
        skill_names: list[str] | tuple[str, ...],
        task: str,
        reason: str,
        wave_index: int = 0,
        author: str = "specialist_wave_coach",
    ) -> list[dict[str, Any]]:
        """Explicitly retire underperforming Specialist Skills via Coach optimization (never silently in background)."""
        cleaned_names = list(dict.fromkeys(str(n).strip() for n in (skill_names or []) if str(n).strip()))
        if not cleaned_names:
            return []
        if not isinstance(reason, str) or len(reason.strip()) < 4:
            raise ValueError("`reason` must be a non-empty string when retiring specialist skills")
        retired_records: list[dict[str, Any]] = []
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            active_specs = self._resolve_specialist_skills_unlocked(skills, task)
            active_keys = {s["name"] for s in active_specs} | {str(s.get("id") or "") for s in active_specs}
            missing = [n for n in cleaned_names if n not in active_keys]
            if missing:
                raise ValueError(
                    f"`retire_skills` contains unknown/inactive specialist skill(s) {missing!r} "
                    f"(active={[s['name'] for s in active_specs]})"
                )
            target_set = set(cleaned_names)
            for sk in skills:
                if (
                    sk.get("mounting_mode") == "rewind_symptom"
                    and sk.get("task") in (task, "*", None)
                    and sk.get("status") in ("active", "promoted")
                    and (sk["name"] in target_set or str(sk.get("id") or "") in target_set)
                ):
                    sk["status"] = "retired"
                    sk["retire_reason"] = f"coach_retired(wave={int(wave_index)}): {reason.strip()[:300]}"
                    sk["retired_by"] = str(author)
                    retired_records.append(dict(sk))
                    self._append_coach_event_unlocked(
                        {
                            "kind": "coach_retire_specialist_skill",
                            "task": task,
                            "wave_index": int(wave_index),
                            "skill_id": sk["id"],
                            "name": sk["name"],
                            "author": str(author),
                            "reason": reason.strip()[:300],
                        }
                    )
            if retired_records:
                self._write_locked_json(self.skills_path, skills)
                self._sync_agent_skill_files_unlocked(skills)
        return retired_records

    def record_specialist_skill_outcome(
        self,
        *,
        task: str,
        source_episode: str,
        skill_names: list[str] | tuple[str, ...],
        stage_advanced: bool,
        episode_rescued: bool = False,
    ) -> list[dict[str, Any]]:
        """Update per-skill telemetry & online ranking; soft-demote task-local zero-advance skills without deleting.

        Actual retirement or replacement (`supersedes` / `retire_skills`) is unified inside the
        symptom-triggered Coach optimization loop rather than running as a separate background deletion machine.
        """
        names_set = {str(n).strip() for n in (skill_names or []) if n}
        if not names_set:
            return []
        updated_records: list[dict[str, Any]] = []
        with file_lock(self.lock_path, exclusive=True):
            frozen, _ = self._is_task_frozen_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            dirty = False
            for sk in skills:
                if (
                    sk.get("mounting_mode") != "rewind_symptom"
                    or sk.get("task") not in (task, "*", None)
                    or sk.get("status") not in ("active", "promoted")
                    or sk.get("name") not in names_set
                ):
                    continue
                dirty = True
                st = dict(sk.get("stats") or {})
                inv = int(st.get("invocations", 0) or 0) + 1
                adv = int(st.get("stage_advances", 0) or 0)
                ep_resc = int(st.get("episode_rescues", 0) or 0)
                consec_fail = int(st.get("consecutive_failures", 0) or 0)
                adv_eps = list(st.get("advanced_episodes") or [])
                fail_eps = list(st.get("failed_episodes") or [])
                ep_key = str(source_episode).strip() or f"_anon_{inv}"
                inv_ep_set = list(dict.fromkeys(list(st.get("invoked_episodes") or []) + adv_eps + fail_eps))
                if ep_key not in inv_ep_set:
                    inv_ep_set.append(ep_key)
                adv_ep_set = list(dict.fromkeys(adv_eps))
                by_task = {str(k): dict(v) for k, v in (st.get("by_task") or {}).items() if isinstance(v, dict)}
                t_st = dict(
                    by_task.get(task)
                    or {
                        "invocations": 0,
                        "stage_advances": 0,
                        "winning_trunk_uses": 0,
                        "episode_rescues": 0,
                        "invoked_episodes": [],
                        "advanced_episodes": [],
                    }
                )
                t_st["invocations"] = int(t_st.get("invocations", 0) or 0) + 1
                t_inv_ep_set = list(dict.fromkeys(list(t_st.get("invoked_episodes") or [])))
                if ep_key not in t_inv_ep_set:
                    t_inv_ep_set.append(ep_key)
                t_adv_ep_set = list(dict.fromkeys(list(t_st.get("advanced_episodes") or [])))
                sup_tasks = list(dict.fromkeys(str(t) for t in (sk.get("suppressed_tasks") or []) if t))

                if stage_advanced:
                    adv += 1
                    t_st["stage_advances"] = int(t_st.get("stage_advances", 0) or 0) + 1
                    consec_fail = 0
                    if ep_key not in adv_ep_set:
                        adv_ep_set.append(ep_key)
                    if ep_key not in t_adv_ep_set:
                        t_adv_ep_set.append(ep_key)
                    if task in sup_tasks:
                        sup_tasks = [t for t in sup_tasks if t != task]
                        sk["suppressed_tasks"] = sup_tasks
                    if source_episode and source_episode not in adv_eps:
                        adv_eps.append(source_episode)
                    if episode_rescued:
                        ep_resc += 1
                        t_st["episode_rescues"] = int(t_st.get("episode_rescues", 0) or 0) + 1
                        ver_eps = list(sk.get("verified_by_episodes") or [])
                        if source_episode and source_episode not in ver_eps:
                            ver_eps.append(source_episode)
                            sk["verified_by_episodes"] = ver_eps
                    if (not frozen) and sk.get("status") == "active" and adv >= self.AUTO_PROMOTE_STAGE_ADVANCES:
                        sk["status"] = "promoted"
                        self._append_coach_event_unlocked(
                            {
                                "kind": "auto_promote_specialist_skill",
                                "task": task,
                                "skill_id": sk["id"],
                                "name": sk["name"],
                                "invocations": inv,
                                "stage_advances": adv,
                                "source_episode": source_episode,
                            }
                        )
                    # Promote task-local probation skill to cross-task shared (`task="*"`) once proven in real episodes
                    sk_kind_now = str(
                        sk.get("skill_kind") or ("code" if str(sk.get("source") or "").strip() else "strategy")
                    )
                    if sk_kind_now == "strategy":
                        prob_ready = (
                            adv >= self.STRATEGY_PROBATION_PROMOTE_MIN_ADVANCES
                            and max(ep_resc, int(st.get("winning_trunk_uses", 0) or 0))
                            >= self.STRATEGY_PROBATION_PROMOTE_MIN_RESCUES
                            and (float(adv) / float(max(1, inv))) >= self.STRATEGY_PROBATION_PROMOTE_MIN_WIN_RATE
                        )
                    else:
                        prob_ready = (
                            adv >= self.PROBATION_PROMOTE_MIN_ADVANCES
                            and max(ep_resc, int(st.get("winning_trunk_uses", 0) or 0))
                            >= self.PROBATION_PROMOTE_MIN_RESCUES
                        )
                    if (
                        (not frozen)
                        and sk.get("scope") == "task_probation"
                        and sk.get("cross_task_eligible", True)
                        and prob_ready
                    ):
                        sk["scope"] = "cross_task"
                        sk["task"] = "*"
                        sk["status"] = "promoted"
                        self._append_coach_event_unlocked(
                            {
                                "kind": "promote_probation_to_cross_task",
                                "origin_task": sk.get("origin_task", task),
                                "task": "*",
                                "skill_id": sk["id"],
                                "name": sk["name"],
                                "stage_advances": adv,
                                "episode_rescues": ep_resc,
                                "source_episode": source_episode,
                            }
                        )
                else:
                    consec_fail += 1
                    if source_episode and source_episode not in fail_eps:
                        fail_eps.append(source_episode)

                t_st["invoked_episodes"] = t_inv_ep_set[-100:]
                t_st["advanced_episodes"] = t_adv_ep_set[-100:]
                n_task = len(t_inv_ep_set)
                k_task = len(t_adv_ep_set)
                by_task[task] = t_st

                # Lightweight task-local soft demotion (stop recommending on THIS task after 0/4 episodes;
                # never delete from the library — leave repair (`supersedes`) or removal (`retire_skills`) to Coach!)
                if (
                    (not stage_advanced)
                    and k_task == 0
                    and n_task >= self.TASK_SOFT_DEMOTE_ZERO_ADVANCE_EPISODES
                    and task not in sup_tasks
                ):
                    sup_tasks.append(task)
                    sk["suppressed_tasks"] = sup_tasks
                    self._append_coach_event_unlocked(
                        {
                            "kind": "soft_demote_specialist_skill_for_task",
                            "task": task,
                            "skill_id": sk["id"],
                            "name": sk["name"],
                            "n_task_ep": n_task,
                            "k_task_ep": k_task,
                            "source_episode": source_episode,
                            "during_frozen_phase": bool(frozen),
                        }
                    )

                st.update(
                    {
                        "invocations": inv,
                        "stage_advances": adv,
                        "episode_rescues": ep_resc,
                        "consecutive_failures": consec_fail,
                        "invoked_episodes": inv_ep_set[-100:],
                        "advanced_episodes": adv_eps[-100:],
                        "failed_episodes": fail_eps[-100:],
                        "by_task": by_task,
                    }
                )
                sk["stats"] = st
                updated_records.append(dict(sk))
            if dirty:
                self._write_locked_json(self.skills_path, skills)
                self._sync_agent_skill_files_unlocked(skills)
        return updated_records

    def record_winning_trunk_rescue(
        self,
        *,
        task: str,
        source_episode: str,
        skill_names: list[str] | tuple[str, ...],
    ) -> list[dict[str, Any]]:
        """Backfill `episode_rescues` & `winning_trunk_uses` for skills that survived on a rescued WinningTrunk."""
        names_set = {str(n).strip() for n in (skill_names or []) if n}
        if not names_set:
            return []
        updated: list[dict[str, Any]] = []
        with file_lock(self.lock_path, exclusive=True):
            frozen, _ = self._is_task_frozen_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            dirty = False
            for sk in skills:
                if (
                    sk.get("mounting_mode") != "rewind_symptom"
                    or sk.get("task") not in (task, "*", None)
                    or sk.get("status") not in ("active", "promoted")
                    or sk.get("name") not in names_set
                ):
                    continue
                ver_eps = list(sk.get("verified_by_episodes") or [])
                if source_episode and source_episode in ver_eps:
                    continue
                dirty = True
                st = dict(sk.get("stats") or {})
                st["episode_rescues"] = int(st.get("episode_rescues", 0) or 0) + 1
                st["winning_trunk_uses"] = int(st.get("winning_trunk_uses", 0) or 0) + 1
                by_task = {str(k): dict(v) for k, v in (st.get("by_task") or {}).items() if isinstance(v, dict)}
                t_st = dict(by_task.get(task) or {"invocations": 0, "stage_advances": 0, "winning_trunk_uses": 0, "episode_rescues": 0})
                t_st["episode_rescues"] = int(t_st.get("episode_rescues", 0) or 0) + 1
                t_st["winning_trunk_uses"] = int(t_st.get("winning_trunk_uses", 0) or 0) + 1
                by_task[task] = t_st
                st["by_task"] = by_task
                sk["stats"] = st
                if source_episode:
                    ver_eps.append(source_episode)
                    sk["verified_by_episodes"] = ver_eps
                if (not frozen) and sk.get("status") == "active" and int(st["episode_rescues"]) >= 1:
                    sk["status"] = "promoted"
                sk_kind_wt = str(
                    sk.get("skill_kind") or ("code" if str(sk.get("source") or "").strip() else "strategy")
                )
                wt_adv = int(st.get("stage_advances", 0) or 0)
                wt_inv = int(st.get("invocations", 0) or 0)
                wt_uses = int(st.get("winning_trunk_uses", 0) or 0)
                if sk_kind_wt == "strategy":
                    wt_prob_ready = (
                        wt_adv >= self.STRATEGY_PROBATION_PROMOTE_MIN_ADVANCES
                        and wt_uses >= self.STRATEGY_PROBATION_PROMOTE_MIN_RESCUES
                        and (float(wt_adv) / float(max(1, wt_inv))) >= self.STRATEGY_PROBATION_PROMOTE_MIN_WIN_RATE
                    )
                else:
                    wt_prob_ready = (
                        wt_adv >= self.PROBATION_PROMOTE_MIN_ADVANCES
                        and wt_uses >= self.PROBATION_PROMOTE_MIN_RESCUES
                    )
                if (
                    (not frozen)
                    and sk.get("scope") == "task_probation"
                    and sk.get("cross_task_eligible", True)
                    and wt_prob_ready
                ):
                    sk["scope"] = "cross_task"
                    sk["task"] = "*"
                    sk["status"] = "promoted"
                    self._append_coach_event_unlocked(
                        {
                            "kind": "promote_probation_to_cross_task",
                            "origin_task": sk.get("origin_task", task),
                            "task": "*",
                            "skill_id": sk["id"],
                            "name": sk["name"],
                            "stage_advances": int(st.get("stage_advances", 0) or 0),
                            "winning_trunk_uses": int(st.get("winning_trunk_uses", 0) or 0),
                            "source_episode": source_episode,
                        }
                    )
                updated.append(dict(sk))
            if dirty:
                self._write_locked_json(self.skills_path, skills)
                self._sync_agent_skill_files_unlocked(skills)
        return updated

    # ---- Slot 2: Structured `4-Node Playbook` Contracts (& Legacy `Dispatch Hints`) ----
    def _validate_single_contract_bullet(self, raw: str, *, expected_prefix: str | None = None, idx: int = 0) -> str:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"Dispatch bullet #{idx + 1} must be a non-empty string")
        line = " ".join(raw.strip().splitlines()).strip()
        if expected_prefix is not None:
            if line.startswith(DISPATCH_PREFIXES) and not line.startswith(expected_prefix):
                raise ValueError(
                    f"Contract bullet #{idx + 1} in {expected_prefix} slot starts with mismatched prefix: {line!r}"
                )
            if not line.startswith(expected_prefix):
                line = f"{expected_prefix} {line}"
        elif not line.startswith(DISPATCH_PREFIXES):
            raise ValueError(
                f"Dispatch bullet #{idx + 1} must start with one of {DISPATCH_PREFIXES}: {line!r}"
            )
        if COORD_TRIPLE_RE.search(line):
            raise ValueError(
                f"Dispatch bullet #{idx + 1} contains hardcoded 3D coordinates (forbidden anti-overfitting rule)"
            )
        if THRESHOLD_ASSIGN_RE.search(line):
            raise ValueError(
                f"Dispatch bullet #{idx + 1} attempts to mutate frozen 0-Token sensor thresholds"
            )
        return line

    def validate_dispatch_hints(self, bullets: list[str], *, task: str) -> dict[str, Any]:
        """Validate thin `Call / Rewind / Return` scheduling rules (`<= 4` bullets, `<= 250` tokens)."""
        if not isinstance(bullets, list) or not (1 <= len(bullets) <= self.MAX_DISPATCH_BULLETS):
            raise ValueError(f"`dispatch_hints` must be a list of 1..{self.MAX_DISPATCH_BULLETS} bullets")
        cleaned = [self._validate_single_contract_bullet(raw, idx=i) for i, raw in enumerate(bullets)]
        joined = "\n".join(cleaned)
        if len(joined) > self.MAX_DISPATCH_CHARS:
            raise ValueError(f"Dispatch hints exceed {self.MAX_DISPATCH_CHARS} characters ({len(joined)})")
        est_tokens = estimate_dispatch_tokens(cleaned)
        if est_tokens > self.MAX_DISPATCH_TOKENS:
            raise ValueError(
                f"Dispatch hints exceed {self.MAX_DISPATCH_TOKENS} token cap (estimated {est_tokens} tokens)"
            )
        assert_no_privileged_leak({"task": task, "bullets": cleaned})
        split = _split_bullets_by_node(cleaned)
        version_id = hashlib.sha256(
            json.dumps({"task": task, "bullets": cleaned}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return {
            "id": version_id,
            "task": task,
            "bullets": cleaned,
            "call_contract": split["call_contract"],
            "rescue_contract": split["rescue_contract"],
            "rewind_contract": split["rewind_contract"],
            "return_contract": split["return_contract"],
            "estimated_tokens": est_tokens,
        }

    def validate_playbook_contracts(
        self,
        *,
        task: str,
        call_contract: list[str] | None = None,
        rescue_contract: list[str] | None = None,
        rewind_contract: list[str] | None = None,
        return_contract: list[str] | None = None,
        student_policy_version: str = "pi05-baseline",
        extra_skill_descriptions: list[str] | None = None,
    ) -> dict[str, Any]:
        """Validate structured `4-Node Playbook` contracts (`<= 2` per node, `<= 400` words across entire Playbook)."""
        c_raw = list(call_contract or [])
        rs_raw = list(rescue_contract or [])
        rw_raw = list(rewind_contract or [])
        rt_raw = list(return_contract or [])
        for slot_name, arr in (
            ("call_contract", c_raw),
            ("rescue_contract", rs_raw),
            ("rewind_contract", rw_raw),
            ("return_contract", rt_raw),
        ):
            if len(arr) > self.MAX_PLAYBOOK_BULLETS_PER_NODE:
                raise ValueError(
                    f"`{slot_name}` allows at most {self.MAX_PLAYBOOK_BULLETS_PER_NODE} concise rules (got {len(arr)})"
                )
        c_clean = [self._validate_single_contract_bullet(x, expected_prefix="[Call]", idx=i) for i, x in enumerate(c_raw)]
        rs_clean = [
            self._validate_single_contract_bullet(x, expected_prefix="[Rescue]", idx=i) for i, x in enumerate(rs_raw)
        ]
        rw_clean = [
            self._validate_single_contract_bullet(x, expected_prefix="[Rewind]", idx=i) for i, x in enumerate(rw_raw)
        ]
        rt_clean = [
            self._validate_single_contract_bullet(x, expected_prefix="[Return]", idx=i) for i, x in enumerate(rt_raw)
        ]
        all_bullets = [*c_clean, *rs_clean, *rw_clean, *rt_clean]
        if not (1 <= len(all_bullets) <= self.MAX_PLAYBOOK_BULLETS_TOTAL):
            raise ValueError(
                f"Playbook contracts must contain 1..{self.MAX_PLAYBOOK_BULLETS_TOTAL} bullets across Call/Rescue/Rewind/Return"
            )
        joined = "\n".join(all_bullets)
        if len(joined) > self.MAX_PLAYBOOK_CHARS:
            raise ValueError(f"Playbook contracts exceed {self.MAX_PLAYBOOK_CHARS} characters ({len(joined)})")
        est_contract_words = estimate_dispatch_tokens(all_bullets)
        total_playbook_words = estimate_dispatch_tokens([*all_bullets, *(extra_skill_descriptions or [])])
        if total_playbook_words > self.MAX_PLAYBOOK_WORDS:
            raise ValueError(
                f"4-Node Playbook exceeds {self.MAX_PLAYBOOK_WORDS} word cap (estimated {total_playbook_words} words; merge, don't append!)"
            )
        assert_no_privileged_leak(
            {
                "task": task,
                "student_policy_version": student_policy_version,
                "bullets": all_bullets,
            }
        )
        version_id = hashlib.sha256(
            json.dumps(
                {
                    "task": task,
                    "bullets": all_bullets,
                    "student_policy_version": str(student_policy_version),
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "id": version_id,
            "task": task,
            "bullets": all_bullets,
            "call_contract": c_clean,
            "rescue_contract": rs_clean,
            "rewind_contract": rw_clean,
            "return_contract": rt_clean,
            "student_policy_version": str(student_policy_version),
            "calibration_state": "calibrated",
            "estimated_tokens": est_contract_words,
            "estimated_playbook_words": total_playbook_words,
        }

    def propose_playbook_candidate(
        self,
        *,
        task: str,
        rationale: str,
        proposed_after_wave: int,
        evidence_episodes: list[str],
        call_contract: list[str] | None = None,
        rescue_contract: list[str] | None = None,
        rewind_contract: list[str] | None = None,
        return_contract: list[str] | None = None,
        student_policy_version: str = "pi05-baseline",
        author: str = "playbook_coach",
    ) -> dict[str, Any]:
        """Stage a structured `4-Node Playbook` contract revision in `status='candidate'` (`supersedes` prior)."""
        assert_no_privileged_leak({"rationale": rationale})
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            active_skills = self._resolve_skills_unlocked(skills, task, include_candidates=True)
            validated = self.validate_playbook_contracts(
                task=task,
                call_contract=call_contract,
                rescue_contract=rescue_contract,
                rewind_contract=rewind_contract,
                return_contract=return_contract,
                student_policy_version=student_policy_version,
                extra_skill_descriptions=[s["description"] for s in active_skills],
            )
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            prior_promoted = [
                r for r in revisions if r.get("task") == task and r.get("status") == "promoted"
            ]
            supersedes_id = prior_promoted[-1]["id"] if prior_promoted else None

            for existing in revisions:
                if existing.get("task") == task and existing.get("status") == "candidate":
                    existing["status"] = "replaced_candidate"

            record = {
                **validated,
                "status": "candidate",
                "supersedes": supersedes_id,
                "rationale": str(rationale).strip()[:400],
                "proposed_after_wave": int(proposed_after_wave),
                "evidence_episodes": list(evidence_episodes),
                "author": str(author),
                "created_at": time.time(),
                "verified_in_wave": None,
                "verified_by_episodes": [],
            }
            revisions.append(record)
            self._write_locked_json(self.dispatch_path, revisions)
            self._append_coach_event_unlocked(
                {
                    "kind": "propose_playbook_contracts",
                    "task": task,
                    "wave_index": int(proposed_after_wave),
                    "hints_id": record["id"],
                    "supersedes": supersedes_id,
                    "bullets_count": len(record["bullets"]),
                    "estimated_tokens": record["estimated_tokens"],
                    "student_policy_version": str(student_policy_version),
                    "evidence_episodes": list(evidence_episodes),
                }
            )
        return record

    def propose_dispatch_hints_candidate(
        self,
        *,
        task: str,
        bullets: list[str],
        rationale: str,
        proposed_after_wave: int,
        evidence_episodes: list[str],
        author: str = "post_wave_coach",
        student_policy_version: str = "pi05-baseline",
    ) -> dict[str, Any]:
        """Stage a bounded `Call/Rewind/Return` Dispatch Hints revision in `status='candidate'` (`supersedes` prior)."""
        validated = self.validate_dispatch_hints(bullets, task=task)
        assert_no_privileged_leak({"rationale": rationale})
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            prior_promoted = [
                r for r in revisions if r.get("task") == task and r.get("status") == "promoted"
            ]
            supersedes_id = prior_promoted[-1]["id"] if prior_promoted else None

            for existing in revisions:
                if existing.get("task") == task and existing.get("status") == "candidate":
                    existing["status"] = "replaced_candidate"

            record = {
                **validated,
                "student_policy_version": str(student_policy_version),
                "calibration_state": "calibrated",
                "status": "candidate",
                "supersedes": supersedes_id,
                "rationale": str(rationale).strip()[:400],
                "proposed_after_wave": int(proposed_after_wave),
                "evidence_episodes": list(evidence_episodes),
                "author": str(author),
                "created_at": time.time(),
                "verified_in_wave": None,
                "verified_by_episodes": [],
            }
            revisions.append(record)
            self._write_locked_json(self.dispatch_path, revisions)
            self._append_coach_event_unlocked(
                {
                    "kind": "propose_dispatch_hints",
                    "task": task,
                    "wave_index": int(proposed_after_wave),
                    "hints_id": record["id"],
                    "supersedes": supersedes_id,
                    "bullets_count": len(record["bullets"]),
                    "estimated_tokens": record["estimated_tokens"],
                    "evidence_episodes": list(evidence_episodes),
                }
            )
        return record

    def resolve_active_dispatch_hints(
        self,
        task: str,
        *,
        include_candidates: bool = True,
    ) -> dict[str, Any] | None:
        """Return active `4-Node Playbook` / `Dispatch Hints` revision (`candidate` in Verifier, else `promoted`)."""
        with file_lock(self.lock_path, exclusive=False):
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            return self._resolve_contracts_unlocked(
                revisions, task, include_candidates=include_candidates
            )

    def resolve_active_playbook(
        self,
        task: str,
        *,
        include_candidates: bool = False,
    ) -> dict[str, Any]:
        """Resolve complete `4-Node Playbook` (`Call` / `Rescue+Rewind` / `Return` + freeze metadata + SHA-256)."""
        with file_lock(self.lock_path, exclusive=False):
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            frozen, freeze_rec = self._is_task_frozen_unlocked(task)
            active_skills = self._resolve_skills_unlocked(
                skills, task, include_candidates=include_candidates
            )
            active_rev = self._resolve_contracts_unlocked(
                revisions, task, include_candidates=include_candidates
            )
            pb_sha = self._compute_playbook_sha256_unlocked(
                skills, revisions, task, include_candidates=include_candidates
            )
        return {
            "task": task,
            "frozen": frozen,
            "freeze_info": freeze_rec,
            "playbook_sha256": pb_sha,
            "rescue_skills": active_skills,
            "contracts": active_rev,
            "call_contract": list(active_rev["call_contract"]) if active_rev else [],
            "rescue_contract": list(active_rev.get("rescue_contract", [])) if active_rev else [],
            "rewind_contract": list(active_rev["rewind_contract"]) if active_rev else [],
            "return_contract": list(active_rev["return_contract"]) if active_rev else [],
            "student_policy_version": (
                active_rev.get("student_policy_version", "pi05-baseline")
                if active_rev
                else (freeze_rec or {}).get("student_policy_version", "pi05-baseline")
            ),
        }

    # ---- Paired Same-Seed Blind Verifier (`0 -> 1` Causal Proof + Decoupled Net-Gain Guard) ----
    def adjudicate_wave_candidates(
        self,
        *,
        task: str,
        wave_index: int,
        wave_results: list[dict[str, Any]],
        prior_rescue_rate: float | None = None,
    ) -> dict[str, Any]:
        """Deterministically verify pending `candidate` skill & dispatch hints on fresh-seed Wave `wave_index` outcomes."""
        adjudication: dict[str, Any] = {
            "task": task,
            "wave_index": int(wave_index),
            "promoted_skills": [],
            "retired_skills": [],
            "promoted_dispatch_hints": None,
            "retired_dispatch_hints": None,
        }
        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills: list[dict[str, Any]] = self._read_locked_json(self.skills_path, [])
            revisions: list[dict[str, Any]] = self._read_locked_json(self.dispatch_path, [])
            skills_dirty = False
            dispatch_dirty = False

            intervened_results = [
                r
                for r in wave_results
                if r.get("status") != "skipped_student_succeeded"
                and r.get("teacher_started") is not False
            ]

            for sk in skills:
                if sk.get("task") != task or sk.get("status") != "candidate":
                    continue
                skills_dirty = True
                sname = sk["name"]
                verified_eps = [
                    str(r.get("source_id", f"{task}_s{r.get('seed')}"))
                    for r in intervened_results
                    if r.get("clean_banked") is True and sname in (r.get("skills_reused_in_ep") or [])
                ]
                if verified_eps:
                    sup = sk.get("supersedes")
                    if sup:
                        for prev in skills:
                            if (
                                prev is not sk
                                and prev.get("task") == task
                                and prev.get("status", "promoted") == "promoted"
                                and (prev["name"] == sup or prev.get("id") == sup)
                            ):
                                prev["status"] = "superseded"
                                prev["superseded_by"] = sk["id"]
                    sk["status"] = "promoted"
                    sk["verified_in_wave"] = int(wave_index)
                    sk["verified_by_episodes"] = verified_eps
                    adjudication["promoted_skills"].append(sname)
                    self._append_coach_event_unlocked(
                        {
                            "kind": "promote_rescue_skill",
                            "task": task,
                            "wave_index": int(wave_index),
                            "skill_id": sk["id"],
                            "name": sname,
                            "verified_by_episodes": verified_eps,
                        }
                    )
                else:
                    sk["status"] = "retired"
                    sk["verified_in_wave"] = int(wave_index)
                    sk["retire_reason"] = "not_independently_verified_on_fresh_seeds"
                    adjudication["retired_skills"].append(sname)
                    self._append_coach_event_unlocked(
                        {
                            "kind": "retire_rescue_skill",
                            "task": task,
                            "wave_index": int(wave_index),
                            "skill_id": sk["id"],
                            "name": sname,
                            "reason": sk["retire_reason"],
                        }
                    )

            for rev in revisions:
                if rev.get("task") != task or rev.get("status") != "candidate":
                    continue
                dispatch_dirty = True
                rid = rev["id"]
                mounted_eps = [
                    r for r in intervened_results if r.get("loaded_dispatch_hints_id") in (rid, None)
                ]
                verified_eps = [
                    str(r.get("source_id", f"{task}_s{r.get('seed')}"))
                    for r in mounted_eps
                    if r.get("clean_banked") is True
                ]
                wave_rate = (len(verified_eps) / float(len(mounted_eps))) if mounted_eps else 0.0
                regressed = (
                    prior_rescue_rate is not None
                    and len(mounted_eps) >= 4
                    and wave_rate < (float(prior_rescue_rate) - 0.25)
                )
                if verified_eps and not regressed:
                    for prev in revisions:
                        if prev is not rev and prev.get("task") == task and prev.get("status") in ("promoted", "needs_recalibration"):
                            prev["status"] = "superseded"
                            prev["superseded_by"] = rid
                    rev["status"] = "promoted"
                    rev["calibration_state"] = "calibrated"
                    rev["verified_in_wave"] = int(wave_index)
                    rev["verified_by_episodes"] = verified_eps
                    adjudication["promoted_dispatch_hints"] = rid
                    self._append_coach_event_unlocked(
                        {
                            "kind": "promote_dispatch_hints",
                            "task": task,
                            "wave_index": int(wave_index),
                            "hints_id": rid,
                            "wave_rescue_rate": round(wave_rate, 4),
                            "verified_by_episodes": verified_eps,
                        }
                    )
                else:
                    rev["status"] = "retired"
                    rev["verified_in_wave"] = int(wave_index)
                    rev["retire_reason"] = (
                        f"wave_rate_regressed({wave_rate:.2f}<{prior_rescue_rate:.2f}-0.25)"
                        if regressed and prior_rescue_rate is not None
                        else "zero_verified_rescues_on_fresh_wave"
                    )
                    adjudication["retired_dispatch_hints"] = rid
                    self._append_coach_event_unlocked(
                        {
                            "kind": "retire_dispatch_hints",
                            "task": task,
                            "wave_index": int(wave_index),
                            "hints_id": rid,
                            "wave_rescue_rate": round(wave_rate, 4),
                            "reason": rev["retire_reason"],
                        }
                    )

            if skills_dirty:
                self._write_locked_json(self.skills_path, skills)
            if dispatch_dirty:
                self._write_locked_json(self.dispatch_path, revisions)
        return adjudication

    # ---- Worker `report_playbook_status` & retry `wrong` Circuit Breaker ----
    def record_playbook_health_report(
        self,
        *,
        task: str,
        source_episode: str,
        grade: str,
        target: str = "playbook",
        note: str = "",
        stage_tag: str = "adaptive",
        playbook_sha256: str = "",
    ) -> dict[str, Any]:
        g = str(grade).strip().lower()
        if g not in VALID_HEALTH_GRADES:
            raise ValueError(f"Invalid playbook grade {grade!r}; expected one of {sorted(VALID_HEALTH_GRADES)}")
        entry = {
            "timestamp": time.time(),
            "task": str(task),
            "source_episode": str(source_episode),
            "stage_tag": str(stage_tag),
            "playbook_sha256": str(playbook_sha256),
            "grade": g,
            "target": str(target).strip()[:80] or "playbook",
            "note": str(note).strip()[:280],
        }
        assert_no_privileged_leak(entry)
        with file_lock(self.lock_path, exclusive=True):
            with self.health_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def read_playbook_health_reports(self, task: str | None = None) -> list[dict[str, Any]]:
        with file_lock(self.lock_path, exclusive=False):
            if not self.health_path.is_file():
                return []
            rows = [
                json.loads(line)
                for line in self.health_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        if task is None:
            return rows
        return [r for r in rows if r.get("task") in (task, "*")]

    def check_wrong_circuit_breaker(
        self,
        task: str,
        *,
        threshold: int = 2,
        playbook_sha256: str | None = None,
        stage_tags: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Trip retry circuit breaker if `>= threshold` distinct episodes grade a non-empty Playbook as `wrong`."""
        lim = max(1, int(threshold))
        active_pb = self.resolve_active_playbook(task, include_candidates=False)
        has_active_playbook = bool(active_pb["rescue_skills"] or active_pb["contracts"])
        rows = self.read_playbook_health_reports(task)
        if playbook_sha256:
            rows = [r for r in rows if r.get("playbook_sha256") == playbook_sha256]
        if stage_tags is not None:
            allowed_tags = {str(t) for t in stage_tags}
            rows = [r for r in rows if str(r.get("stage_tag", "")) in allowed_tags]
        wrong_by_target: dict[str, set[str]] = {}
        all_wrong_eps: set[str] = set()
        for r in rows:
            if r.get("grade") == "wrong":
                ep = str(r.get("source_episode", ""))
                stg = str(r.get("stage_tag", ""))
                ep_key = f"{stg}:{ep}" if stg else ep
                tgt = str(r.get("target", "playbook"))
                if ep:
                    all_wrong_eps.add(ep_key)
                    wrong_by_target.setdefault(tgt, set()).add(ep_key)
        tripped_targets = {
            tgt: sorted(eps) for tgt, eps in wrong_by_target.items() if len(eps) >= lim
        }
        tripped = bool(has_active_playbook and (tripped_targets or len(all_wrong_eps) >= lim))
        return {
            "task": task,
            "threshold": lim,
            "has_active_playbook": has_active_playbook,
            "playbook_sha256": playbook_sha256,
            "tripped": tripped,
            "wrong_episodes": sorted(all_wrong_eps),
            "tripped_targets": tripped_targets,
            "reports_total": len(rows),
        }

    def record_episodic_experience(self, entry: dict[str, Any]) -> dict[str, Any]:
        """Atomically append a non-privileged physical experience card to `episodic_memory.json`."""
        assert_no_privileged_leak(entry)
        clean_entry = {**entry, "recorded_at": time.time()}
        with file_lock(self.lock_path, exclusive=True):
            items: list[dict[str, Any]] = self._read_locked_json(self.memory_path, [])
            items.append(clean_entry)
            items = items[-50:]
            self._write_locked_json(self.memory_path, items)
        return clean_entry

    def retrieve_lessons(self, task: str, *, limit: int = 4) -> list[dict[str, Any]]:
        with file_lock(self.lock_path, exclusive=False):
            items: list[dict[str, Any]] = self._read_locked_json(self.memory_path, [])
        matched = [x for x in items if x.get("task") in (task, "*")]
        return matched[-limit:]

    def clone_promoted_from(
        self,
        prior_store_dir: str | Path,
        task: str,
        *,
        student_policy_version: str | None = None,
    ) -> dict[str, Any]:
        """Copy promoted `skills.json` + `dispatch_hints.json` + `episodic_memory.json` from a prior store."""
        src_root = Path(prior_store_dir).resolve()
        if (src_root / "inner_loop").is_dir():
            src_root = src_root / "inner_loop"
        prior = InnerLoopStore(src_root)
        p_skills = prior.resolve_active_skills(task, include_candidates=False)
        p_specs = prior.list_specialist_skills(task, include_retired=False)
        p_hints = prior.resolve_active_dispatch_hints(task, include_candidates=False)
        p_mem = prior.retrieve_lessons(task, limit=20)

        with file_lock(self.lock_path, exclusive=True):
            self._assert_writable_unlocked(task)
            skills = [s for s in self._read_locked_json(self.skills_path, []) if s.get("task") != task]
            for sk in p_skills:
                sk_copy = dict(sk)
                sk_copy["status"] = "promoted"
                skills.append(sk_copy)
            existing_names = {s["name"] for s in skills if s.get("task") in (task, "*", None)}
            for sp in p_specs:
                if sp["name"] in existing_names:
                    continue
                sp_copy = dict(sp)
                if sp_copy.get("status") not in ("active", "promoted"):
                    sp_copy["status"] = "active"
                skills.append(sp_copy)
            self._write_locked_json(self.skills_path, skills)
            self._sync_agent_skill_files_unlocked(skills)

            revisions = [r for r in self._read_locked_json(self.dispatch_path, []) if r.get("task") != task]
            if p_hints is not None:
                h_copy = dict(p_hints)
                h_copy["status"] = "promoted"
                if student_policy_version:
                    h_copy["student_policy_version"] = str(student_policy_version)
                revisions.append(h_copy)
            self._write_locked_json(self.dispatch_path, revisions)

            if p_mem:
                mem_items = [m for m in self._read_locked_json(self.memory_path, []) if m.get("task") != task]
                mem_items.extend(p_mem)
                self._write_locked_json(self.memory_path, mem_items[-50:])

            self._append_coach_event_unlocked(
                {
                    "kind": "clone_promoted_playbook",
                    "task": task,
                    "source_store": str(src_root),
                    "cloned_skills": [s["name"] for s in p_skills],
                    "cloned_specialist_skills": [s["name"] for s in p_specs],
                    "cloned_contract_id": p_hints["id"] if p_hints else None,
                }
            )
        return {
            "source_store": str(src_root),
            "cloned_skills": [s["name"] for s in p_skills],
            "cloned_specialist_skills": [s["name"] for s in p_specs],
            "cloned_contract_id": p_hints["id"] if p_hints else None,
        }


def build_autorescue_skill_bundle(
    task: str,
    inner_store: InnerLoopStore | None = None,
    *,
    include_candidates: bool = True,
    include_episodic_lessons: bool | None = None,
    include_specialist_catalog: bool = False,
) -> dict[str, Any]:
    """Build self-contained `AutoRescue` skill bundle + `4-Node Playbook` contracts & stage skills.

    CRITICAL DETERMINISM INVARIANT:
      Whenever `inner_store.is_playbook_frozen(task)` is True or `include_episodic_lessons=False`
      (Blind Verifier), `include_candidates` is forced to False (when frozen) and dynamic `episodic_memory`
      injection is disabled so `sha256` stays 100% bitwise-identical across all parallel workers!
    """
    is_frozen = inner_store.is_playbook_frozen(task) if inner_store is not None else False
    eff_candidates = False if is_frozen else bool(include_candidates)
    eff_lessons = (
        (not is_frozen) if include_episodic_lessons is None else (bool(include_episodic_lessons) and not is_frozen)
    )

    active_skills = (
        inner_store.resolve_active_skills(task, include_candidates=eff_candidates)
        if inner_store is not None
        else []
    )
    specialist_skills = (
        inner_store.list_specialist_skills(task, include_retired=False)
        if inner_store is not None
        else []
    )
    all_registered_skills = list(active_skills) + [
        s
        for s in specialist_skills
        if s["name"] not in {x["name"] for x in active_skills} and str(s.get("source") or "").strip()
    ]
    active_dispatch = (
        inner_store.resolve_active_dispatch_hints(task, include_candidates=eff_candidates)
        if inner_store is not None
        else None
    )
    playbook_sha = (
        inner_store.compute_playbook_sha256(task, include_candidates=eff_candidates)
        if inner_store is not None
        else ""
    )
    lessons = (
        inner_store.retrieve_lessons(task, limit=3)
        if (inner_store is not None and eff_lessons)
        else []
    )

    md_parts = [AUTORESCUE_V3_SKILL_MD.strip()]
    if active_dispatch and active_dispatch.get("bullets"):
        status_tag = "FROZEN" if is_frozen else str(active_dispatch.get("status", "promoted")).upper()
        student_tag = active_dispatch.get("student_policy_version")
        hdr_suffix = f"{status_tag} | student={student_tag}" if student_tag else status_tag
        md_parts.append(f"\n## 3. Task-Specific 4-Node Playbook Contracts ({hdr_suffix})")
        for b in active_dispatch["bullets"]:
            md_parts.append(f"- {b}")

    if active_skills:
        md_parts.append(
            "\n## 4. Reusable Stage Skills & Contact Assertions (Pre-Loaded in `define_program` — Prefer Calling First!)"
        )
        md_parts.append(
            "- Call these verified task stage helpers directly inside `define_program` instead of rewriting multi-step grounding/contact boilerplate from scratch:"
        )
        for s in active_skills:
            sig_line = s["source"].splitlines()[0].strip()
            st_badge = "[CANDIDATE]" if s.get("status") == "candidate" else ("[FROZEN]" if is_frozen else "[PROMOTED]")
            md_parts.append(f"- {st_badge} `{sig_line}` — {s['description']}")
            md_parts.append(f"```python\n{s['source'].strip()}\n```")

    if include_specialist_catalog and specialist_skills:
        visible_specs = [
            sp for sp in specialist_skills if task == "*" or task not in (sp.get("suppressed_tasks") or [])
        ]
        if visible_specs:
            md_parts.append(
                "\n## 4b. Pre-Loaded Verified Specialist Skills Catalog (1-Line Index — Callable Directly Inside `run_feedback_program`!)"
            )
            for sp in visible_specs:
                sk_kind = str(sp.get("skill_kind") or ("code" if str(sp.get("source") or "").strip() else "strategy"))
                trigs = ", ".join(sp.get("trigger_symptoms") or [])
                st = sp.get("stats") or {}
                wins = int(st.get("episode_rescues", 0) or 0)
                advs = int(st.get("stage_advances", 0) or 0)
                invs = int(st.get("invocations", 0) or 0)
                aw = str(sp.get("avoid_when") or "").strip()
                aw_tag = f" | AVOID: {aw}" if aw else ""
                if sk_kind == "code" and str(sp.get("source") or "").strip():
                    sig_line = sp["source"].splitlines()[0].strip()
                    md_parts.append(
                        f"- [CODE] `{sig_line}` [triggers: {trigs} | wins={wins}, adv={advs}/{invs}] — {sp['description']}{aw_tag}"
                    )
                else:
                    md_parts.append(
                        f"- [STRATEGY] `{sp['name']}` [triggers: {trigs} | wins={wins}, adv={advs}/{invs}] — {sp['description']}{aw_tag}"
                    )

    if lessons:
        md_parts.append("\n## 5. Recent Verified Episode Notes")
        for idx, les in enumerate(lessons, start=1):
            note = str(les.get("lesson", "")).strip()
            steps = les.get("total_steps")
            chain = les.get("anchor_chain")
            meta_str = f" (verified in {steps} steps, chain={chain})" if steps else ""
            md_parts.append(f"- [Memory #{idx}{meta_str}]: {note}")

    full_md = "\n".join(md_parts) + "\n"
    extra_py = "\n".join(s["source"] for s in active_skills)
    code_text = COMPRESSED_BASE_PRIMITIVES_PY + ("\n" + extra_py if extra_py else "")
    bundle_sha = hashlib.sha256((full_md + "\n" + code_text).encode("utf-8")).hexdigest()

    return {
        "name": f"autorescue-v3-skill-{task.lower()}",
        "task": task,
        "resource": "src/autorescue/nodes/rescue_node.py",
        "sha256": bundle_sha,
        "playbook_sha256": playbook_sha,
        "playbook_frozen": is_frozen,
        "loading_mode": "explicit_developer_instructions",
        "content": full_md,
        "base_code_text": COMPRESSED_BASE_PRIMITIVES_PY,
        "registered_skills": all_registered_skills,
        "specialist_skills": specialist_skills,
        "loaded_skill_names": [s["name"] for s in active_skills],
        "loaded_specialist_skill_names": [s["name"] for s in specialist_skills],
        "loaded_candidate_skill_ids": [
            s["id"] for s in active_skills if s.get("status") == "candidate" and "id" in s
        ],
        "dispatch_hints": active_dispatch,
        "loaded_dispatch_hints_id": active_dispatch["id"] if active_dispatch else None,
        "loaded_dispatch_hints_status": active_dispatch.get("status") if active_dispatch else None,
        "episodic_lessons_loaded": len(lessons),
    }


def compose_stage_program(
    source: str,
    *,
    registered_skills: list[dict[str, Any]] | None = None,
    include_base_prelude: bool = False,
) -> tuple[str, list[str]]:
    """Validate user stage program and prepend referenced evolved skills (base primitives load in worker runtime).

    Returns `(composed_source, reused_registered_skill_names)`.
    """
    tree = validate_non_privileged_python(source)
    reg_list = list(registered_skills or [])
    reg_by_name = {s["name"]: s["source"] for s in reg_list}
    protected = set(BASE_PRIMITIVE_NAMES) | set(reg_by_name) | {"verify"}

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in protected:
            raise ValueError(f"Stage program cannot redefine protected primitive/skill {node.name!r}")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and node.id in protected:
            raise ValueError(f"Stage program cannot overwrite protected primitive/skill {node.id!r}")

    referenced_names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    reused_reg = sorted(name for name in reg_by_name if name in referenced_names)
    needs_base = bool(include_base_prelude) and (
        bool(referenced_names & set(BASE_PRIMITIVE_NAMES)) or bool(reused_reg)
    )

    parts: list[str] = []
    if include_base_prelude:
        parts.append(VERIFY_HELPER_PY.strip())
    if needs_base:
        parts.append(COMPRESSED_BASE_PRIMITIVES_PY)
    for rname in reused_reg:
        parts.append(reg_by_name[rname])
    parts.append(source.strip())

    composed = "\n".join(parts) + "\n"
    validate_non_privileged_python(composed, max_bytes=MAX_PROGRAM_BYTES)
    return composed, reused_reg
