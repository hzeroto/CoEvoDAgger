"""Causal privileged measurements, independent of all stage decisions.

History is read in measure/preview and committed only by Tracker12.step.
See privileged12.md for units, missing values and placement target definitions.
"""

from collections import deque

import numpy as np

OBJECT_FEATURES = (
    "rel_v",
    "co_move",
    "tilt",
    "target_dist",
    "steps_since_held",
    "steps_since_touch",
)
DOOR_FEATURES = ("q_norm", "linear", "dq16", "steps_since_progress")
BUTTON_FEATURES = ("press_depth", "btn_touch", "steps_near", "press_depth_is_joint")
KNOB_FEATURES = ("dgap16", "steps_since_progress")
GLOBAL_FEATURES = ("eef_speed", "grip_open")
TEMPORAL_SUFFIXES = {
    "rel_v",
    "co_move",
    "steps_since_held",
    "steps_since_touch",
    "dq16",
    "dgap16",
    "steps_since_progress",
    "steps_near",
}
FEATURE_SUFFIXES = set(OBJECT_FEATURES + DOOR_FEATURES + BUTTON_FEATURES + KNOB_FEATURES)


def _vec(x, prefix):
    return np.array([x[prefix + a] for a in ("x", "y", "z")], float)


class History12:
    def __init__(self):
        self.frames = deque(maxlen=16)
        self.last_seen = {}
        self.best = {}
        self.near = {}

    def preview(self, x, ops, t):
        out = {}
        past = self.frames[0] if self.frames else x
        prev = self.frames[-1] if self.frames else x
        # Collection also reads measure() after committing the same state for
        # metadata. Do not reinterpret that as another physical control step.
        if (
            self.frames
            and "eef_speed" in prev
            and "sim_time" in x
            and x["sim_time"] == prev.get("sim_time")
        ):
            suffixes = {
                "obj_x",
                "obj_y",
                "obj_z",
                "held",
                "grip_touch",
                "q_norm",
                "gap",
                "button_dist",
                "knob_bound",
            }
            keys = [
                k
                for k in x
                if k in ("eef_x", "eef_y", "eef_z")
                or ("__" in k and k.split("__", 1)[1] in suffixes)
            ]
            if all(k in prev and x[k] == prev[k] for k in keys):
                return {
                    k: v
                    for k, v in prev.items()
                    if k == "eef_speed" or ("__" in k and k.split("__", 1)[1] in TEMPORAL_SUFFIXES)
                }
        for op in ops:
            p = f"{op.index}__"
            if op.is_object:
                for name, flag in [("held", "held"), ("touch", "grip_touch")]:
                    seen = t if x[p + flag] else self.last_seen.get(p + name)
                    out[p + "steps_since_" + name] = float("nan") if seen is None else t - seen
                if p + "obj_x" in x:
                    do = _vec(x, p + "obj_") - _vec(past, p + "obj_")
                    de = _vec(x, "eef_") - _vec(past, "eef_")
                    denom = np.linalg.norm(do) * np.linalg.norm(de)
                    out[p + "co_move"] = (
                        float(np.clip(np.dot(do, de) / denom, -1, 1)) if denom > 1e-12 else 0.0
                    )
                    dt = x["sim_time"] - prev["sim_time"]
                    rv = (_vec(x, p + "obj_") - _vec(prev, p + "obj_")) - (
                        _vec(x, "eef_") - _vec(prev, "eef_")
                    )
                    out[p + "rel_v"] = float(np.linalg.norm(rv) / dt) if dt > 0 else 0.0
            elif op.kind == "button":
                out[p + "steps_near"] = (
                    self.near.get(p, 0) + 1 if x[p + "button_dist"] < 0.04 else 0
                )
            else:
                key = "gap" if op.primitive == "ROTATE" else "q_norm"
                if p + key not in x:
                    continue  # old synthetic/archived measurements remain supported
                v = x[p + key]
                # A moving nearest-burner candidate has no per-knob history.
                past_value = past.get(p + key, v) if past.get(p + "knob_bound", True) else v
                out[p + ("dgap16" if key == "gap" else "dq16")] = v - past_value
                if not x.get(p + "knob_bound", True):
                    out[p + "dgap16"] = float("nan")
                    out[p + "steps_since_progress"] = float("nan")
                    continue
                score = -v if key == "gap" else v
                best, when = self.best.get(p, (-np.inf, t))
                out[p + "steps_since_progress"] = 0 if score > best else t - when
        if "eef_x" in x:
            dt = x["sim_time"] - prev["sim_time"]
            out["eef_speed"] = (
                float(np.linalg.norm(_vec(x, "eef_") - _vec(prev, "eef_")) / dt) if dt > 0 else 0.0
            )
        return out

    def commit(self, x, ops, t):
        for op in ops:
            p = f"{op.index}__"
            if op.is_object:
                for name, flag in [("held", "held"), ("touch", "grip_touch")]:
                    if x[p + flag]:
                        self.last_seen[p + name] = t
            elif op.kind == "button":
                self.near[p] = self.near.get(p, 0) + 1 if x[p + "button_dist"] < 0.04 else 0
            else:
                key = "gap" if op.primitive == "ROTATE" else "q_norm"
                if p + key in x and x.get(p + "knob_bound", True):
                    score = -x[p + key] if key == "gap" else x[p + key]
                    if score > self.best.get(p, (-np.inf, 0))[0]:
                        self.best[p] = (score, t)
        self.frames.append(dict(x))


def _region_distance(points, regions, tolerance=0.05):
    """Distance in translation space to all bbox points fitting an OU region.

    OU uses an unnormalized dot-product tolerance .05, reproduced exactly.
    Interior fixture axes are orthogonal. An impossible fit returns NaN.
    """
    distances = []
    for p0, px, py, pz in regions.values():
        axes = np.array([px - p0, py - p0, pz - p0])
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes / lengths[:, None]
        coords = (np.asarray(points) - p0) @ axes.T
        low = -tolerance / lengths - coords.min(axis=0)
        high = lengths + tolerance / lengths - coords.max(axis=0)
        if np.any(low > high):
            continue
        distances.append(np.linalg.norm(np.maximum(low, 0) + np.minimum(high, 0)))
    return float(min(distances)) if distances else float("nan")


def target_distance12(env, impl, p):
    from robocasa.models.fixtures import Counter

    from .primitives12 import _mj, _resolve

    cfg = impl.cfg
    kind = cfg["place_check"]
    args = cfg.get("place_args", {})
    _, d = _mj(env)
    if kind == "lid_on_blender":
        return float(
            max(
                0.0,
                np.linalg.norm(p - env.blender.get_lid_closed_pos(env))
                - env.blender._BLENDER_LID_POS_THRESH,
            )
        )
    if kind in ("pour_site", "under_dispenser"):
        fx = _resolve(env, args.get("fixture", "coffee_machine"))
        site = env.sim.model.site_name2id(fx.naming_prefix + "receptacle_place_site")
        delta = p - d.site_xpos[site]
        return float(
            np.hypot(max(0.0, np.linalg.norm(delta[:2]) - 0.04), max(0.0, abs(delta[2]) - 0.10))
        )
    if kind in ("fixture_inside", "inside_drawer"):
        fx = _resolve(env, args.get("fixture", "drawer"))
        quat = d.xquat[impl.obj_body][[1, 2, 3, 0]]
        points = env.objects[cfg["obj"]].get_bbox_points(trans=p, rot=quat)
        return _region_distance(points, fx.get_int_sites(relative=False))
    if kind == "in_receptacle":
        recep = args["receptacle"]
        center = d.xpos[env.obj_body_id[recep]]
        return float(
            max(
                0.0, np.linalg.norm(p[:2] - center[:2]) - env.objects[recep].horizontal_radius * 0.7
            )
        )
    if kind == "on_burner":
        from .primitives12 import burner_distances12

        return min(burner_distances12(env, cfg["obj"]).values(), default=float("nan"))
    if kind in ("counter_any", "on_counter", "container_in_microwave"):
        # These predicates are contact-based: distance from object collision
        # geometry to the same destination geometry, zero at contact.
        import mujoco

        if kind == "container_in_microwave":
            targets = env.objects["container"].contact_geoms
        else:
            fixtures = (
                [env.counter]
                if kind == "on_counter"
                else [f for f in env.fixtures.values() if isinstance(f, Counter)]
            )
            targets = [g for f in fixtures for g in f.contact_geoms]
        gids = [mujoco.mj_name2id(impl.m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in targets]
        return float(
            min(
                (
                    max(0.0, mujoco.mj_geomDistance(impl.m, d, int(a), int(b), 10.0, None))
                    for a in impl.obj_geoms
                    for b in gids
                    if b >= 0
                ),
                default=np.nan,
            )
        )
    raise ValueError(kind)


def init_geometry12(env, ops):
    import mujoco

    from .primitives12 import _grip_geoms, _mj, _resolve

    m, d = _mj(env)
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "gripper0_right_finger_joint1")
    meta = {"finger_adr": int(m.jnt_qposadr[jid]), "grip": _grip_geoms(m), "buttons": {}}
    for op in ops:
        if op.kind != "button":
            continue
        fx = _resolve(env, op.impl.fx_attr)
        # Some models have slide-jointed visual button bodies separate from
        # fixed start-button trigger geoms. Match their physical anchors locally.
        candidates = [
            j
            for j in range(m.njnt)
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE
            and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith(
                fx.naming_prefix
            )
            and "button" in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
        ]
        buttons = []
        for g in op.impl.button_geoms:
            j = (
                min(candidates, key=lambda j: np.linalg.norm(d.xanchor[j] - d.geom_xpos[g]))
                if candidates
                else None
            )
            if j is not None and np.linalg.norm(d.xanchor[j] - d.geom_xpos[g]) > 0.025:
                j = None
            axis = (
                int(np.argmin(m.geom_size[g])) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else 2
            )
            normal = d.geom_xmat[g].reshape(3, 3)[:, axis]
            sign = 1 if np.dot(normal, d.geom_xpos[g] - fx.pos) >= 0 else -1
            buttons.append(
                {
                    "geom": int(g),
                    "geom_name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)),
                    "joint_name": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                    if j is not None
                    else None,
                    "joint": j,
                    "q0": float(d.qpos[m.jnt_qposadr[j]]) if j is not None else None,
                    "axis": axis,
                    "sign": sign,
                    "half": float(m.geom_size[g, axis]),
                }
            )
        meta["buttons"][op.index] = buttons
        op.impl.feature_button_mapping = buttons
    return meta


def geometry12(env, ops, meta):
    from .primitives12 import _contact_pairs, _mj, _touch

    m, d = _mj(env)
    eef = d.site_xpos[env.robots[0].eef_site_id["right"]]
    out = dict(zip(("eef_x", "eef_y", "eef_z"), map(float, eef), strict=False))
    out.update(sim_time=float(d.time), grip_open=float(abs(d.qpos[meta["finger_adr"]])))
    pairs = None
    for op in ops:
        p = f"{op.index}__"
        impl = op.impl
        if op.is_object:
            pos = d.xpos[impl.obj_body]
            out.update({p + "obj_" + axis: float(v) for axis, v in zip("xyz", pos, strict=False)})
            out[p + "tilt"] = float(
                np.arccos(np.clip(d.xmat[impl.obj_body].reshape(3, 3)[2, 2], -1, 1))
            )
            out[p + "target_dist"] = target_distance12(env, impl, pos)
        elif op.kind == "button":
            buttons = meta["buttons"][op.index]
            b = min(buttons, key=lambda b: np.linalg.norm(eef - d.geom_xpos[b["geom"]]))
            j, g = b["joint"], b["geom"]
            if j is not None:
                depth = abs(float(d.qpos[m.jnt_qposadr[j]]) - b["q0"])
            else:
                normal = b["sign"] * d.geom_xmat[g].reshape(3, 3)[:, b["axis"]]
                depth = float(np.dot(eef - d.geom_xpos[g], normal) - b["half"])
            if pairs is None:
                pairs = _contact_pairs(d)
            out[p + "press_depth"] = depth
            out[p + "press_depth_is_joint"] = int(j is not None)
            out[p + "btn_touch"] = bool(_touch(pairs, meta["grip"], impl.button_geoms))
        elif op.primitive == "PULL" and hasattr(impl, "_open_m"):
            out[p + "q_norm"] = float(np.clip(env.drawer.get_door_state(env)["door"], 0, 1))
            out[p + "linear"] = 1
        elif op.primitive != "ROTATE":
            out[p + "q_norm"] = float(np.clip(impl._q(env), 0, 1))
            out[p + "linear"] = int(impl.linear)
    return out
