"""Node `d. Return Head` — Calibrated 6D `4×VLA` Projection Card & Return Readiness Evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SAMPLE_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 255, 110),    # Lime
    (0, 225, 255),    # Cyan
    (255, 230, 0),    # Yellow
    (255, 110, 190),  # Pink
)


@dataclass
class Trajectory6DStats:
    """Non-privileged 6D kinematic statistics of K=4 sampled VLA chunks."""

    vla_paths_world: np.ndarray        # (K, H+1, 3)
    vla_mean_path_world: np.ndarray    # (H+1, 3)
    teacher_seg_world: np.ndarray      # (2, 3)
    k_std: float
    cos_6d: float
    net_disp_cm: float
    end_spread_cm: float
    rot_net_deg: float
    rot_spread_deg: float
    rot_signed_roll_deg: float
    rot_dominant_axis: str
    grip_votes_close: int
    teacher_grip_close: bool
    vla_4_predictions: list[dict[str, Any]] = None  # type: ignore[assignment]


def project_world_points(
    pts_world: np.ndarray,
    intrinsic: np.ndarray,
    camera_to_world: np.ndarray,
    min_depth: float = 0.025,
) -> list[tuple[float, float] | None]:
    """Project `(N, 3)` world coordinates into `(u, v)` top-left pixel coordinates."""
    w2c = np.eye(4, dtype=np.float64)
    r_mat = np.asarray(camera_to_world[:3, :3], dtype=np.float64)
    t_vec = np.asarray(camera_to_world[:3, 3], dtype=np.float64)
    w2c[:3, :3] = r_mat.T
    w2c[:3, 3] = -r_mat.T @ t_vec
    out: list[tuple[float, float] | None] = []
    for p in np.asarray(pts_world, dtype=np.float64):
        pc = w2c[:3, :3] @ p[:3] + w2c[:3, 3]
        if pc[2] <= min_depth:
            out.append(None)
        else:
            u = float(intrinsic[0, 0] * pc[0] / pc[2] + intrinsic[0, 2])
            v = float(intrinsic[1, 1] * pc[1] / pc[2] + intrinsic[1, 2])
            out.append((u, v))
    return out


def compute_6d_vla_trajectory_stats(
    student_k: np.ndarray,
    teacher_mean_act: np.ndarray,
    p_eef: np.ndarray,
    r_base: np.ndarray,
    *,
    horizon: int = 16,
    pos_scale: float = 0.05,
    rot_scale: float = 0.50,
) -> Trajectory6DStats:
    """Integrate K=4 16-step 3D EEF paths + 3D wrist rotation vectors from public actions."""
    sk = np.asarray(student_k, dtype=np.float64)
    num_k = sk.shape[0]
    h_steps = min(int(horizon), sk.shape[1])
    p0 = np.asarray(p_eef, dtype=np.float64).reshape(3)
    rb = np.asarray(r_base, dtype=np.float64).reshape(3, 3)
    t_act = np.asarray(teacher_mean_act, dtype=np.float64)

    vla_paths = np.zeros((num_k, h_steps + 1, 3), dtype=np.float64)
    rot_sums_base = np.zeros((num_k, 3), dtype=np.float64)

    for k in range(num_k):
        cur = p0.copy()
        vla_paths[k, 0] = cur
        for h in range(h_steps):
            d_pos = np.clip(sk[k, h, :3], -1.0, 1.0) * pos_scale
            d_rot = np.clip(sk[k, h, 3:6], -1.0, 1.0) * rot_scale
            cur = cur + (rb @ d_pos)
            vla_paths[k, h + 1] = cur
            rot_sums_base[k] += d_rot

    mean_path = np.mean(vla_paths, axis=0)
    net_disp_cm = float(np.linalg.norm(mean_path[-1] - p0) * 100.0)
    end_spread_cm = float(
        np.mean(np.linalg.norm(vla_paths[:, -1, :] - mean_path[-1][None, :], axis=1)) * 100.0
    )

    chunk_6d = np.clip(sk[:, :h_steps, :6], -1.0, 1.0)
    k_std = float(np.mean(np.std(chunk_6d[:, :, :3], axis=0)))
    mean_vla_6d = np.mean(chunk_6d[:, :8, :6], axis=(0, 1))
    t_6d = np.clip(t_act[:6], -1.0, 1.0)
    denom = float(np.linalg.norm(mean_vla_6d) * np.linalg.norm(t_6d))
    cos_6d = float(np.dot(mean_vla_6d, t_6d) / denom) if denom > 1e-6 else 0.0

    rot_mean_base = np.mean(rot_sums_base, axis=0)
    rot_net_deg = float(np.degrees(np.linalg.norm(rot_mean_base)))
    rot_spread_deg = float(
        np.mean(np.degrees(np.linalg.norm(rot_sums_base - rot_mean_base[None, :], axis=1)))
    )
    axis_names = ("Roll-X", "Pitch-Y", "Yaw-Z")
    dom_idx = int(np.argmax(np.abs(rot_mean_base)))
    dom_deg = float(np.degrees(rot_mean_base[dom_idx]))
    rot_dominant_axis = f"{axis_names[dom_idx]}({dom_deg:+.1f}deg)"

    t_delta_w = rb @ (np.clip(t_act[:3], -1.0, 1.0) * pos_scale)
    teacher_seg = np.stack([p0, p0 + 10.0 * t_delta_w], axis=0)

    grip_votes_close = int(np.sum(np.mean(sk[:, : min(8, h_steps), 6], axis=1) >= 0.5))
    teacher_grip_close = bool(t_act[6] >= 0.5) if t_act.size > 6 else False

    vla_4_predictions: list[dict[str, Any]] = []
    for k in range(num_k):
        disp_cm = (vla_paths[k, -1] - p0) * 100.0
        rot_k_deg = float(np.degrees(np.linalg.norm(rot_sums_base[k])))
        grip_k_mean = float(np.mean(sk[k, : min(8, h_steps), 6]))
        vla_4_predictions.append(
            {
                "sample_index": k,
                "delta_xyz_cm": [round(float(disp_cm[0]), 2), round(float(disp_cm[1]), 2), round(float(disp_cm[2]), 2)],
                "net_disp_cm": round(float(np.linalg.norm(disp_cm)), 2),
                "rot_net_deg": round(rot_k_deg, 2),
                "grip_cmd_mean": round(grip_k_mean, 3),
                "grip_vote": "CLOSE" if grip_k_mean >= 0.5 else "OPEN",
            }
        )

    return Trajectory6DStats(
        vla_paths_world=vla_paths,
        vla_mean_path_world=mean_path,
        teacher_seg_world=teacher_seg,
        k_std=k_std,
        cos_6d=cos_6d,
        net_disp_cm=net_disp_cm,
        end_spread_cm=end_spread_cm,
        rot_net_deg=rot_net_deg,
        rot_spread_deg=rot_spread_deg,
        rot_signed_roll_deg=dom_deg,
        rot_dominant_axis=rot_dominant_axis,
        grip_votes_close=grip_votes_close,
        teacher_grip_close=teacher_grip_close,
        vla_4_predictions=vla_4_predictions,
    )


def compute_eef_wrist_cam_z_mm(
    p_eef_world: np.ndarray,
    camera_to_world: np.ndarray,
    default_mm: float = 85.0,
) -> float:
    """Compute exact non-privileged axial depth (mm) of EEF pinch site in wrist camera frame."""
    r_mat = np.asarray(camera_to_world[:3, :3], dtype=np.float64)
    t_vec = np.asarray(camera_to_world[:3, 3], dtype=np.float64)
    pc = r_mat.T @ (np.asarray(p_eef_world, dtype=np.float64).reshape(3) - t_vec)
    z_mm = float(pc[2] * 1000.0)
    if 35.0 <= z_mm <= 180.0:
        return round(z_mm, 1)
    return float(default_mm)


def extract_wrist_center_depth_mm(
    depth_m: np.ndarray | None,
    *,
    eef_cam_z_mm: float = 85.0,
) -> tuple[float | None, float | None]:
    """Measure raw calibrated center depth & fingertip axial clearance (`TipGap`, mm) without hardcoded verdicts."""
    if depth_m is None:
        return None, None
    dm = np.asarray(depth_m, dtype=np.float64)
    if dm.ndim == 3:
        dm = dm[:, :, 0]
    h, w = dm.shape[:2]
    u0, u1 = int(0.38 * w), int(0.62 * w)
    v0, v1 = int(0.68 * h), int(0.85 * h)
    patch = dm[v0:v1, u0:u1]
    valid = patch[np.isfinite(patch) & (patch > 0.015) & (patch < 1.20)]
    if valid.size == 0:
        return None, None
    depth_mm = float(np.percentile(valid, 25) * 1000.0)
    tip_gap_mm = float(depth_mm - float(eef_cam_z_mm))
    return round(depth_mm, 1), round(tip_gap_mm, 1)


def _draw_arrow_pil(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    color: tuple[int, int, int],
    width: int = 3,
    outline: tuple[int, int, int] = (15, 15, 15),
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 4.0:
        return
    draw.line([p0, p1], fill=outline, width=width + 2)
    draw.line([p0, p1], fill=color, width=width)
    ang = math.atan2(dy, dx)
    head_len = max(7.0, min(14.0, length * 0.28))
    for sign in (-1.0, 1.0):
        a = ang + math.pi + sign * 0.48
        hx = int(round(p1[0] + head_len * math.cos(a)))
        hy = int(round(p1[1] + head_len * math.sin(a)))
        draw.line([p1, (hx, hy)], fill=outline, width=width + 2)
        draw.line([p1, (hx, hy)], fill=color, width=width)


def _draw_wrist_6d_overlays(
    draw: ImageDraw.ImageDraw,
    panel_size: int,
    stats: Trajectory6DStats,
    depth_mm: float | None,
    tip_gap_mm: float | None,
) -> None:
    cx = panel_size // 2
    cy = int(panel_size * 0.76)
    d_col = (125, 211, 252)

    r_ret = 16
    draw.ellipse([cx - r_ret, cy - r_ret, cx + r_ret, cy + r_ret], outline=(15, 15, 15), width=3)
    draw.ellipse([cx - r_ret, cy - r_ret, cx + r_ret, cy + r_ret], outline=d_col, width=2)
    draw.line([(cx - r_ret - 6, cy), (cx - r_ret + 4, cy)], fill=d_col, width=2)
    draw.line([(cx + r_ret - 4, cy), (cx + r_ret + 6, cy)], fill=d_col, width=2)
    draw.line([(cx, cy - r_ret - 6), (cx, cy - r_ret + 4)], fill=d_col, width=2)
    draw.line([(cx, cy + r_ret - 4), (cx, cy + r_ret + 6)], fill=d_col, width=2)

    r_arc = 42
    bbox = [cx - r_arc, cy - r_arc, cx + r_arc, cy + r_arc]
    if stats.rot_net_deg >= 6.0:
        span = min(150.0, max(24.0, stats.rot_net_deg * 2.2))
        if stats.rot_signed_roll_deg >= 0:
            a0, a1 = -90.0, -90.0 + span
            end_ang = math.radians(a1)
            tan_ang = end_ang + math.pi / 2.0
        else:
            a0, a1 = -90.0 - span, -90.0
            end_ang = math.radians(a0)
            tan_ang = end_ang - math.pi / 2.0
        arc_col = (56, 189, 248)
        draw.arc(bbox, start=a0, end=a1, fill=(10, 15, 25), width=6)
        draw.arc(bbox, start=a0, end=a1, fill=arc_col, width=4)
        ex = int(round(cx + r_arc * math.cos(end_ang)))
        ey = int(round(cy + r_arc * math.sin(end_ang)))
        tx = int(round(ex + 9.0 * math.cos(tan_ang)))
        ty = int(round(ey + 9.0 * math.sin(tan_ang)))
        _draw_arrow_pil(draw, (ex, ey), (tx, ty), arc_col, width=3)
        rot_txt = f"WristRot: {stats.rot_net_deg:.1f}deg [{stats.rot_dominant_axis}]"
        rot_col = (125, 211, 252)
    else:
        rot_txt = f"WristRot: {stats.rot_net_deg:.1f}deg [{stats.rot_dominant_axis}]"
        rot_col = (203, 213, 225)

    draw.rectangle([6, 6, panel_size - 6, 48], fill=(15, 23, 42))
    depth_str = (
        f"SlotDepth: {depth_mm:.0f}mm (TipGap {tip_gap_mm:+.0f}mm)"
        if depth_mm is not None and tip_gap_mm is not None
        else "SlotDepth: N/A"
    )
    draw.text((12, 10), depth_str, fill=d_col)
    draw.text((12, 28), rot_txt, fill=rot_col)


def evaluate_return_readiness(meta: dict[str, Any]) -> dict[str, Any]:
    """Return objective 6D VLA prediction facts without hardcoded threshold verdicts (Teacher decides)."""
    return {
        "decision_mode": "pure_facts_teacher_decides",
        "cos_6d": meta.get("cos_6d"),
        "k_std": meta.get("k_std"),
        "end_spread_cm": meta.get("end_spread_cm"),
        "net_disp_cm": meta.get("net_disp_cm"),
        "rot_net_deg": meta.get("rot_net_deg"),
        "rot_spread_deg": meta.get("rot_spread_deg"),
        "rot_dominant_axis": meta.get("rot_dominant_axis"),
        "grip_votes_close": meta.get("grip_votes_close"),
        "wrist_tip_gap_mm": meta.get("wrist_tip_gap_mm"),
        "vla_4_predictions": meta.get("vla_4_predictions", []),
    }


def render_6d_handback_card(
    views_rgbd: list[tuple[str, dict[str, Any]]],
    stats: Trajectory6DStats,
    *,
    task_lang: str,
    anon_id: str = "CKPT",
    eef_speed_mps: float = 0.0,
    grip_open_mm: float = 0.0,
    progress_score: float | None = None,
    panel_size: int = 320,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render compact `<= 976px` 3-view 6D VLA trajectory projection card (`RGB uint8 array` + pure objective facts)."""
    panels: list[np.ndarray] = []
    wrist_depth_mm: float | None = None
    wrist_tip_gap_mm: float | None = None
    eef_cam_z_mm: float | None = None

    for cam_title, cam_obs in views_rgbd:
        rgb = np.asarray(cam_obs["rgb"], dtype=np.uint8)
        h0, w0 = rgb.shape[:2]
        sx, sy = panel_size / float(w0), panel_size / float(h0)
        k_mat = np.asarray(cam_obs["intrinsic"], dtype=np.float64)
        t_c2w = np.asarray(cam_obs["camera_to_world"], dtype=np.float64)

        pil_canvas = Image.fromarray(rgb).resize((panel_size, panel_size), Image.Resampling.BICUBIC)
        draw = ImageDraw.Draw(pil_canvas)

        def to_px(
            pt_uv: tuple[float, float] | None,
            _sx: float = sx,
            _sy: float = sy,
        ) -> tuple[int, int] | None:
            if pt_uv is None:
                return None
            u = int(round(pt_uv[0] * _sx))
            v = int(round(pt_uv[1] * _sy))
            if -200 <= u <= panel_size + 200 and -200 <= v <= panel_size + 200:
                return (int(np.clip(u, 2, panel_size - 3)), int(np.clip(v, 2, panel_size - 3)))
            return None

        t_uvs = [to_px(uv) for uv in project_world_points(stats.teacher_seg_world, k_mat, t_c2w)]
        if t_uvs[0] is not None and t_uvs[1] is not None:
            _draw_arrow_pil(draw, t_uvs[0], t_uvs[1], (255, 125, 0), width=2)

        for k in range(stats.vla_paths_world.shape[0]):
            uvs = [to_px(uv) for uv in project_world_points(stats.vla_paths_world[k], k_mat, t_c2w)]
            valid_pts: list[tuple[int, int]] = []
            for uv in uvs:
                if uv is None:
                    break
                valid_pts.append(uv)
            if len(valid_pts) >= 2:
                col = SAMPLE_COLORS_RGB[k % len(SAMPLE_COLORS_RGB)]
                draw.line(valid_pts, fill=(15, 15, 15), width=4)
                draw.line(valid_pts, fill=col, width=2)
                ex, ey = valid_pts[-1]
                draw.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=col)

        m_uvs = [to_px(uv) for uv in project_world_points(stats.vla_mean_path_world, k_mat, t_c2w)]
        m_valid = [uv for uv in m_uvs if uv is not None]
        if len(m_valid) >= 2:
            _draw_arrow_pil(draw, m_valid[0], m_valid[-1], (255, 255, 255), width=2, outline=(0, 90, 30))
        if m_uvs[0] is not None:
            cx0, cy0 = m_uvs[0]
            draw.ellipse([cx0 - 6, cy0 - 6, cx0 + 6, cy0 + 6], outline=(0, 0, 0), width=3)
            draw.ellipse([cx0 - 5, cy0 - 5, cx0 + 5, cy0 + 5], outline=(255, 255, 255), width=2)

        cam_name = str(cam_obs.get("camera", "")).lower()
        if "eye_in_hand" in cam_name or "wrist" in cam_title.lower():
            eef_cam_z_mm = compute_eef_wrist_cam_z_mm(stats.vla_mean_path_world[0], t_c2w)
            wrist_depth_mm, wrist_tip_gap_mm = extract_wrist_center_depth_mm(
                cam_obs.get("depth_m"),
                eef_cam_z_mm=eef_cam_z_mm,
            )
            _draw_wrist_6d_overlays(
                draw, panel_size, stats, wrist_depth_mm, wrist_tip_gap_mm
            )

        panel_full = Image.new("RGB", (panel_size, panel_size + 28), (28, 32, 42))
        panel_full.paste(pil_canvas, (0, 28))
        ImageDraw.Draw(panel_full).text((10, 7), cam_title, fill=(235, 240, 250))
        panels.append(np.asarray(panel_full, dtype=np.uint8))

    sep = np.full((panels[0].shape[0], 6, 3), 16, dtype=np.uint8)
    row = panels[0]
    for p in panels[1:]:
        row = np.hstack([row, sep, p])

    hdr_h = 84
    hdr_img = Image.new("RGB", (row.shape[1], hdr_h), (18, 22, 30))
    hdraw = ImageDraw.Draw(hdr_img)
    prog_txt = f" | Progress={progress_score:.2f}" if progress_score is not None else ""
    d_hdr = (
        f"{wrist_depth_mm:.0f}mm(TipGap{wrist_tip_gap_mm:+.0f}mm)"
        if wrist_depth_mm is not None and wrist_tip_gap_mm is not None
        else "N/A"
    )
    hdraw.text((12, 8), f"[{anon_id}] Task: {task_lang}{prog_txt}", fill=(255, 255, 255))
    hdraw.text(
        (12, 32),
        f"Proprio: EEF_speed={eef_speed_mps:.3f}m/s | Gripper_Open={grip_open_mm:.1f}mm | "
        f"WristSlotDepth={d_hdr} | Last_Grip={'CLOSE' if stats.teacher_grip_close else 'OPEN'}",
        fill=(186, 230, 253),
    )
    hdraw.text(
        (12, 56),
        f"6D 4xVLA (0.8s): cos_6d={stats.cos_6d:+.2f} | k_std={stats.k_std:.4f} (spread={stats.end_spread_cm:.1f}cm) | "
        f"NetMove={stats.net_disp_cm:.1f}cm | WristRot={stats.rot_net_deg:.1f}deg [{stats.rot_dominant_axis}] | "
        f"GripVotes={stats.grip_votes_close}/4 CLOSE",
        fill=(167, 243, 208),
    )

    card_rgb = np.vstack([np.asarray(hdr_img, dtype=np.uint8), row])
    meta = {
        "anon_id": anon_id,
        "cos_6d": round(stats.cos_6d, 4),
        "k_std": round(stats.k_std, 5),
        "net_disp_cm": round(stats.net_disp_cm, 2),
        "end_spread_cm": round(stats.end_spread_cm, 2),
        "rot_net_deg": round(stats.rot_net_deg, 2),
        "rot_spread_deg": round(stats.rot_spread_deg, 2),
        "rot_dominant_axis": stats.rot_dominant_axis,
        "grip_votes_close": stats.grip_votes_close,
        "grip_votes_open": int(4 - stats.grip_votes_close),
        "eef_cam_z_mm": eef_cam_z_mm,
        "wrist_center_depth_mm": wrist_depth_mm,
        "wrist_tip_gap_mm": wrist_tip_gap_mm,
        "vla_4_predictions": stats.vla_4_predictions or [],
    }
    return card_rgb, meta
