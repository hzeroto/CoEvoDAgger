"""Live multi-task stage tracker for callhead12 (Tracker12).

Semantics are ported from the offline multitask_stagegt/audit.py v2.1 algorithm
(Operation / make_operations / label_episode) onto live MuJoCo env state, and the
object primitives (GRASP/LIFT/PLACE) are the frozen v5 stagegt/primitives.py
StageTracker used directly (imported, not copied, not modified).

Design notes (read before relying on outputs):

* Inputs per control step are the CURRENT env state only: joint qpos via
  fixture.get_joint_state / Drawer.get_door_state, stove.get_knobs_state,
  fixture.get_state()["turned_on"] (Python-side latch maintained by
  env.update_state(), see stage_trace12.py), contact pairs from d.contact, and
  live handle/button geometry from d.geom_xpos / d.xanchor. History (door
  max-opening-so-far, engagement memory, debounce, local-completion counters)
  lives inside the tracker and uses only present and past.
* Object ops use the v5 real-time velocity (mujoco.mj_objectVelocity). audit.py
  v2.1 used a 20 Hz backward difference of archived positions instead. The v5
  velocity is the online-native measurement and is required because object ops
  call the frozen v5 StageTracker unchanged; the two velocities agree up to
  substep/integration detail and both feed only the rest_v release gate.
* [fix1] Operation instances of the CURRENT and EARLIER groups are stepped every
  control step (object StageTrackers included), not only the active one; LATER-group ops are not stepped
  (doors only record max opening via observe()). Original v1 text: ALL operation instances are stepped
  every control step (object StageTrackers included), not only the active one. v2.1 stepped only the active object and
  the mechanisms of the current group, leaving other objects' debounce /
  hysteresis history stale. Stepping every instance keeps each filter current,
  so a later binding switch never inherits a stale debounce state and per-op
  stage arrays (op_stage) are meaningful for every instance. The reported
  raw/stage/op_index/stage_index still describe only the ACTIVE operation, so
  the reported sequence is unchanged in meaning vs v2.1; the difference is
  confined to per-instance filter currency and to regression events being
  detected against the active binding exactly as before.
* Buttons never produce a fake GRASP: PRESS is a single primitive (approach,
  press, withdrawal are all PRESS). Local completion = turned_on AND gripper
  farther than 0.15 m from ALL start-button geoms, confirmed for 10 consecutive
  steps. The last operation instance of a task never completes locally; it ends
  with native env success (v2.1 rule).
* RestockBowls open-cabinet -> bowl-retrieval handoff keeps the v2.1 heuristic
  (opening progress + no door contact + sustained bowl-approach nearer than any
  handle, or direct bowl contact). It records access_route_handoff_candidate and
  full_open_certified (both leaves >=0.90); it is intent binding, NOT a geometric
  clearance proof. v1.5 separately certifies group 0 when either leaf is >=0.5
  for ten consecutive steps. A never-opened, closed leaf needs no closing action.
* StackBowlsInSink: local placed is "in the sink" only, so stacking the upper
  bowl into the lower bowl on the counter can never complete that bowl's PLACE.
  completed_object_lost only applies to an already completed op (in-sink), so
  carrying the stack cannot revoke anything. A route_alt_stack_first diagnostic
  event is emitted when a bowl reaches filtered PLACE while not placed (i.e.
  stacked/put down outside the sink) before any bowl op has completed; the
  route-level decomposition of stack-first is still not claimed as accepted.
* primitive_regression events are kept as candidates, never suppressed.
* First env_success frame: reported as DONE (stage_index = -2, done=True) and
  the tracker stops updating; the caller still archives that frame's full
  measurement (fix for the v2.1 missing-last-frame issue).

Tracker12 supports copy.deepcopy (mujoco model/data handles are shared by
reference, which is correct for a persistent env), plus state_dict /
load_state_dict convenience wrappers for collection-time prefix replay.
"""

from __future__ import annotations

import copy

import numpy as np

from .primitives import (
    CONFIRM,
    FINGER1,
    FINGER2,
    UNRESOLVED,
    StageFilter,
    StageTracker,
    _contact_pairs,
    _geom_ids,
    _mj,
    _partners,
    _touch,
    place_ok,
)
from .tasks import TASKS as V5_TASKS
from .tasks12 import MECH12, NEW4, OBJECT_CFG12, TASKS12, held_rule12, trace_version12

PRESS_FAR = MECH12["press_far"]
ENGAGE_MEMORY = MECH12["engage_memory"]
KNOB_ANCHOR_R = MECH12["knob_anchor_r"]
DOOR_SWITCH_MARGIN = 0.02  # m, fix1c: handle-distance margin for re-binding between doors

_V5_PLACE_KINDS = (
    "counter_any",
    "inside_drawer",
    "container_in_microwave",
    "under_dispenser",
    "on_counter",
)

_OBJ_PRIMS = ("GRASP", "LIFT", "PLACE")
BURNER_RADIUS = 0.15
BURNER_ON_MARGIN = 0.35


def _resolve(env, attr_path):
    obj = env
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _grip_geoms(m):
    import mujoco

    return np.array(
        [
            g
            for g in range(m.ngeom)
            if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or "").startswith(
                "gripper0_right"
            )
        ],
        dtype=int,
    )


def _geom_names(m):
    import mujoco

    return [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]


def burner_distances12(env, obj, knobs=None):
    """XY distances in meters to the sites that have a working knob."""
    stove = env.stove
    if knobs is None:
        knobs = stove.get_knobs_state(env=env)
    pos = env.sim.data.body_xpos[env.obj_body_id[env.objects[obj].name]][:2]
    return {
        loc: float(np.linalg.norm(env.sim.data.get_site_xpos(site.get("name"))[:2] - pos))
        for loc, site in stove.burner_sites.items()
        if site is not None and loc in knobs
    }


def place_ok12(env, cfg):
    """Task placement predicate = the task's RoboCasa success placement term
    WITHOUT the gripper-far term (same construction as v5 place_ok)."""
    kind = cfg["place_check"]
    if kind in _V5_PLACE_KINDS:
        return place_ok(env, kind)
    from robocasa.utils import object_utils as OU

    args = cfg.get("place_args", {})
    if kind == "lid_on_blender":  # CloseBlenderLid (Python-side fixture state)
        return bool(env.blender.get_state()["lid_on_blender"])
    if kind == "fixture_inside":  # HeatMug tray / RestockBowls cab / StackBowlsInSink
        return bool(OU.obj_inside_of(env, cfg["obj"], _resolve(env, args["fixture"])))
    if kind == "in_receptacle":  # SnackSorting bar in bowl; AdjustHeat veg in pan
        return bool(OU.check_obj_in_receptacle(env, cfg["obj"], args["receptacle"]))
    if kind == "on_burner":
        obj = cfg["obj"]
        return bool(OU.check_obj_fixture_contact(env, obj, env.stove)) and any(
            dist < BURNER_RADIUS for dist in burner_distances12(env, obj).values()
        )
    if kind == "pour_site":  # PrepareCoffee mug under the spout
        return bool(
            _resolve(env, args["fixture"]).check_receptacle_placement_for_pouring(env, cfg["obj"])
        )
    raise ValueError(kind)


class _DeepcopyMixin:
    """deepcopy that shares heavy simulator handles by reference."""

    _DEEP_COPY_SHARE = ("m",)

    def __deepcopy__(self, memo):
        cls = type(self)
        out = cls.__new__(cls)
        memo[id(self)] = out
        for k, v in self.__dict__.items():
            if k in self._DEEP_COPY_SHARE:
                setattr(out, k, v)
            else:
                setattr(out, k, copy.deepcopy(v, memo))
        return out


class ObjectTracker12(_DeepcopyMixin, StageTracker):
    """Frozen v5 StageTracker subclass (allowed extension points only):
    - init: object body may come from an auxiliary fixture (blender lid)
      instead of env.objects.
    - measure: the `placed` term may use a new RoboCasa predicate (place_ok12).
    - opt-in v6: qualify held by opening and gate initial LIFT on held-origin
      displacement; all default v5 stage paths remain inherited unchanged."""

    def __init__(self, cfg, held_rule=None):
        super().__init__(cfg)
        self.held_rule = held_rule12(held_rule)
        self._held_origin = None

    def observe(self, x):
        """Track held origin even while a later group's stage filter is idle."""
        if self.kind != "object" or self.held_rule != "v6":
            return
        held = bool(x["held"] and x["finger_q"] >= MECH12["held_min_open"])
        if not held:
            self._held_origin = None
        elif self._held_origin is None:
            self._held_origin = np.array([x[k] for k in ("obj_x", "obj_y", "obj_z")])

    def step(self, x):
        if self.kind != "object" or self.held_rule != "v6":
            return super().step(x)
        x = dict(x)
        x["held"] = bool(x["held"] and x["finger_q"] >= MECH12["held_min_open"])
        self.observe(x)
        p = np.array([x[k] for k in ("obj_x", "obj_y", "obj_z")])
        delta = p - self._held_origin if self._held_origin is not None else np.zeros(3)
        x["held_moved"] = bool(max(abs(delta[2]), np.linalg.norm(delta[:2])) >= MECH12["held_move"])
        return super().step(x)

    def _stage(self, x):
        if (
            self.kind == "object"
            and self.held_rule == "v6"
            and getattr(self, "last", 0) in (None, 0)
            and x["held"]
            and not x["held_moved"]
        ):
            # No direct PLACE bypass before a held object has moved. The usual
            # six-frame StageFilter still confirms entry; loss/release stays v5.
            return 0
        return super()._stage(x)

    def init(self, env):
        if not self.cfg.get("fixture_obj"):
            return super().init(env)
        import mujoco

        m, d = _mj(env)
        self.m = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.f1 = _geom_ids(m, FINGER1)
        self.f2 = _geom_ids(m, FINGER2)
        self.grip = _grip_geoms(m)
        fx = _resolve(env, self.cfg["fixture_obj"])
        self.obj_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{fx.name}_main")
        self.obj_geoms = self._body_subtree(m, self.obj_body)
        pairs = _contact_pairs(d)
        src = _partners(pairs, set(self.obj_geoms.tolist())) - set(self.grip.tolist())
        self.src_bodies = sorted({int(m.geom_bodyid[g]) for g in src})
        self.src_geoms = np.array(
            [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.src_bodies],
            dtype=int,
        )
        self.p0 = d.xpos[self.obj_body].copy()
        c0 = {
            "src_bodies": [
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.src_bodies
            ],
            "obj_pos0": self.p0.tolist(),
            "fixture_obj": self.cfg["fixture_obj"],
        }
        if not self.src_bodies:
            c0["warning"] = "object has no support contact at step 0"
        self.const = c0
        return c0

    @staticmethod
    def _body_subtree(m, body_id):
        from .primitives import _body_subtree_geoms

        return _body_subtree_geoms(m, body_id)

    def measure(self, env):
        if self.kind != "object" or self.cfg.get("place_check") in _V5_PLACE_KINDS:
            return super().measure(env)
        # v5 object measurement with a task-specific placement predicate
        # substituted for place_ok (the only changed line).
        import mujoco

        m, d = _mj(env)
        pairs = _contact_pairs(d)
        eef = d.site_xpos[self.eef_site]
        out = {"env_success": bool(env._check_success())}
        p = d.xpos[self.obj_body]
        out["placed"] = place_ok12(env, self.cfg)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj_body, vel, 0)
        og = self.obj_geoms
        held = _touch(pairs, self.f1, og) and _touch(pairs, self.f2, og)
        partners = _partners(pairs, set(og.tolist()))
        non_grip = partners - set(self.grip.tolist())
        out.update(
            held=bool(held),
            grip_touch=bool(_touch(pairs, self.grip, og)),
            on_src=bool(_touch(pairs, og, self.src_geoms)),
            resting=bool(len(non_grip) > 0),
            dz=float(p[2] - self.p0[2]),
            dxy=float(np.linalg.norm(p[:2] - self.p0[:2])),
            v_lin=float(np.linalg.norm(vel[3:])),
            eef_obj=float(np.linalg.norm(eef - p)),
            finger_q=float(
                np.mean(
                    np.abs(
                        d.qpos[
                            m.jnt_qposadr[
                                mujoco.mj_name2id(
                                    m,
                                    mujoco.mjtObj.mjOBJ_JOINT,
                                    "gripper0_right_finger_joint1",
                                )
                            ]
                        ]
                    )
                )
            ),
        )
        return out


class DoorOp12(_DeepcopyMixin):
    """Live SWING (hinge) / PULL (drawer close) op, ported from audit.py v2.1
    door operations: progress + 6-frame engagement memory + v5 StageFilter."""

    def __init__(self, spec):
        self.spec = dict(spec)
        self.key = spec["key"]
        self.linear = bool(spec.get("linear"))
        self.primitive = "PULL" if self.linear else "SWING"
        self.opening = bool(spec["opening"])

    def init(self, env):

        m, _ = _mj(env)
        self.m = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.grip = _grip_geoms(m)
        fx = _resolve(env, self.spec["fixture"])
        self.fx_name = fx.name
        self.fx_attr = self.spec["fixture"]
        self.joint = f"{fx.name}_{self.spec['joint']}"
        side = self.spec.get("side")
        names = _geom_names(m)
        self.fx_geoms = np.array(
            [
                g
                for g, n in enumerate(names)
                if n.startswith(fx.name + "_") and (side is None or side in n[len(fx.name) + 1 :])
            ],
            dtype=int,
        )
        self.handle_geoms = np.array(
            [
                g
                for g, n in enumerate(names)
                if n.startswith(fx.name + "_")
                and "handle" in n
                and (side is None or side in n[len(fx.name) + 1 :])
            ],
            dtype=int,
        )
        if self.spec.get("fridge_compartment"):
            import mujoco

            from .primitives import _body_subtree_geoms

            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, self.joint)
            self.fx_geoms = _body_subtree_geoms(m, m.jnt_bodyid[jid])
            handles = [g for g in self.fx_geoms if "handle" in names[g]]
            # Some fridge models have molded handles with unnamed geoms.
            self.handle_geoms = np.array(
                handles or [g for g in self.fx_geoms if m.geom_contype[g] or m.geom_conaffinity[g]],
                dtype=int,
            )
        self.q0 = self._q(env)
        self.qmax = self.q0
        self.filter = StageFilter()
        self.last = 0
        self.engagement_age = ENGAGE_MEMORY * 1000
        return {
            "fixture": self.fx_name,
            "joint": self.joint,
            "side": side,
            "linear": self.linear,
            "opening": self.opening,
            "q0": float(self.q0),
            "handle_geoms": len(self.handle_geoms),
        }

    def _q(self, env):
        fx = _resolve(env, self.fx_attr)
        if self.linear:
            return float(fx.get_door_state(env=env)["door"])
        return float(fx.get_joint_state(env, [self.joint])[self.joint])

    def _progress(self, q):
        if self.opening:
            return bool(q - self.q0 >= MECH12["open_progress"])
        return bool(self.qmax - q >= MECH12["open_progress"])

    def measure(self, env):
        _, d = _mj(env)
        pairs = _contact_pairs(d)
        eef = d.site_xpos[self.eef_site]
        q = self._q(env)
        touch = _touch(pairs, self.grip, self.fx_geoms)
        if len(self.handle_geoms):
            dist = float(np.min(np.linalg.norm(d.geom_xpos[self.handle_geoms] - eef, axis=1)))
        else:
            dist = float("inf")
        done = (
            q >= self.spec.get("open_done", MECH12["open_done"])
            if self.opening
            else q <= (MECH12["close_done_drawer"] if self.linear else MECH12["close_done_hinge"])
        )
        return {
            "q": float(q),
            "qmax": float(self.qmax),
            "progress": self._progress(q),
            "touch": bool(touch),
            "handle_dist": dist,
            "done": bool(done),
        }

    def observe(self, x):
        """History only (later-group op, not yet current): max opening so far."""
        self.qmax = max(self.qmax, float(x["q"]))

    def step(self, x):
        touch = x["touch"]
        self.engagement_age = 0 if touch else self.engagement_age + 1
        q = float(x["q"])
        self.qmax = max(self.qmax, q)
        progress = bool(x["progress"])  # computed by measure() (live FK + qmax)
        # v2.1: engagement evidence within the last ENGAGE_MEMORY frames, or
        # already inside the stage (letting go mid-stage is an in-stage retry).
        raw = int(bool(progress and (self.engagement_age < ENGAGE_MEMORY or self.last == 1)))
        filt = self.filter(raw)
        self.last = filt
        return raw, filt


class KnobOp12(_DeepcopyMixin):
    """Live ROTATE op toward the medium-heat interval (AdjustHeat), ported from
    audit.py v2.1 knob(): gap-to-target progress + touch/anchor engagement."""

    def __init__(self, spec):
        self.spec = dict(spec)
        self.key = spec["key"]
        self.primitive = "ROTATE"

    def init(self, env):
        import mujoco

        m, _ = _mj(env)
        self.m = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.grip = _grip_geoms(m)
        stove = _resolve(env, self.spec["fixture"])
        self.fx_attr = self.spec["fixture"]
        self.knob = str(getattr(env, self.spec.get("knob_attr", "knob")))
        jn = f"{stove.naming_prefix}knob_{self.knob}_joint"
        self.knob_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        names = _geom_names(m)
        prefix = f"{stove.naming_prefix}knob_{self.knob}"
        self.knob_geoms = np.array(
            [g for g, n in enumerate(names) if n.startswith(prefix)], dtype=int
        )
        ks = stove.get_knobs_state(env=env)
        self.k0 = float(ks[self.knob])
        self.gap0 = self._gap(self.k0)
        self.filter = StageFilter()
        self.last = 0
        self.engagement_age = ENGAGE_MEMORY * 1000
        return {
            "fixture": stove.name,
            "knob": self.knob,
            "knob0": self.k0,
            "gap0": float(self.gap0),
            "knob_geoms": len(self.knob_geoms),
        }

    @staticmethod
    def _gap(theta):
        """CIRCULAR distance of the knob angle to the medium interval [pi/4, 3pi/4]; 0 inside.
        v1.3 fix (AdjustHeat A8): Stove.get_knobs_state returns theta in [0, 2pi), so a knob at
        rest near 0 flips between 0.000 and 6.283; the old linear |theta| gap jumped 0.79 <-> 3.93 and produced
        spurious ROTATE entries/regressions. The done test (lo <= theta <= hi on [0, 2pi)) is unchanged/native."""
        two_pi = 2 * np.pi
        a = float(theta) % two_pi
        lo, hi = MECH12["knob_medium_lo"], MECH12["knob_medium_hi"]
        if lo <= a <= hi:
            return 0.0
        return float(min((lo - a) % two_pi, (a - hi) % two_pi))

    def measure(self, env):
        _, d = _mj(env)
        pairs = _contact_pairs(d)
        eef = d.site_xpos[self.eef_site]
        stove = _resolve(env, self.fx_attr)
        th = float(stove.get_knobs_state(env=env)[self.knob])
        gap = self._gap(th)
        anchor = d.xanchor[self.knob_jid]
        touch = _touch(pairs, self.grip, self.knob_geoms) or bool(
            np.linalg.norm(eef - anchor) < KNOB_ANCHOR_R
        )
        done = MECH12["knob_medium_lo"] <= abs(th) <= MECH12["knob_medium_hi"]
        return {
            "knob": th,
            "gap": gap,
            "d_gap": float(self.gap0 - gap),
            "touch": bool(touch),
            "eef_knob": float(np.linalg.norm(eef - anchor)),
            "done": bool(done),
        }

    def step(self, x):
        touch = x["touch"]
        self.engagement_age = 0 if touch else self.engagement_age + 1
        progress = float(x["d_gap"]) >= MECH12["knob_progress"]
        raw = int(bool(progress and (self.engagement_age < ENGAGE_MEMORY or self.last == 1)))
        filt = self.filter(raw)
        self.last = filt
        return raw, filt


class BurnerKnobOp12(KnobOp12):
    """An on-target knob whose position is fixed by the confirmed kettle PLACE."""

    def init(self, env):
        import mujoco

        self.m, _ = _mj(env)
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.grip = _grip_geoms(self.m)
        self.locs = tuple(burner_distances12(env, "obj"))
        if not self.locs:
            raise ValueError(f"no burner sites with knobs for {env.stove.name}")
        names = _geom_names(self.m)
        self.joints, self.geoms = {}, {}
        for loc in self.locs:
            prefix = f"{env.stove.naming_prefix}knob_{loc}"
            self.joints[loc] = mujoco.mj_name2id(
                self.m, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_joint"
            )
            self.geoms[loc] = np.array(
                [g for g, name in enumerate(names) if name.startswith(prefix)], dtype=int
            )
        self.knob = None
        self.gap0 = None
        self.filter = StageFilter()
        self.last = 0
        self.engagement_age = ENGAGE_MEMORY * 1000
        return {"fixture": env.stove.name, "burner_locations": list(self.locs)}

    def bind(self, x):
        self.knob = self.locs[x["burner_index"]]
        self.gap0 = x["gap"]

    def measure(self, env):
        _, d = _mj(env)
        knobs = env.stove.get_knobs_state(env=env)
        distances = burner_distances12(env, "obj", knobs)
        loc = self.knob if self.knob is not None else min(distances, key=distances.get)
        th = float(knobs[loc])
        # Knob state is normalized to [0, 2*pi). Distance to the on interval
        # is symmetric across the 0/2*pi wrap, with zero exactly on-target.
        gap = max(0.0, BURNER_ON_MARGIN - th, th - (2 * np.pi - BURNER_ON_MARGIN))
        eef_dist = float(np.linalg.norm(d.site_xpos[self.eef_site] - d.xanchor[self.joints[loc]]))
        touch = _touch(_contact_pairs(d), self.grip, self.geoms[loc]) or eef_dist < KNOB_ANCHOR_R
        return {
            "knob": th,
            "gap": gap,
            "d_gap": self.gap0 - gap if self.gap0 is not None else 0.0,
            "touch": bool(touch),
            "eef_knob": eef_dist,
            "done": gap == 0.0,
            "burner_index": self.locs.index(loc),
            "burner_dist": distances[loc],
            "knob_bound": self.knob is not None,
        }


class ButtonOp12(_DeepcopyMixin):
    """Live PRESS op (audit.py v2.1 button()): single primitive, no fake GRASP.
    done = turned_on AND gripper farther than PRESS_FAR from ALL start buttons."""

    def __init__(self, spec):
        self.spec = dict(spec)
        self.key = spec["key"]
        self.primitive = "PRESS"

    def init(self, env):
        m, _ = _mj(env)
        self.m = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        fx = _resolve(env, self.spec["fixture"])
        self.fx_attr = self.spec["fixture"]
        self.fx_name = fx.name
        names = _geom_names(m)
        self.button_geoms = np.array(
            [g for g, n in enumerate(names) if n.startswith(fx.name + "_") and "start_button" in n],
            dtype=int,
        )
        if len(self.button_geoms) == 0:
            raise ValueError(f"no start button geometry for {fx.name}")
        self.filter = StageFilter()
        self.last = 0
        return {
            "fixture": self.fx_name,
            "button_geoms": [names[g][len(fx.name) + 1 :] for g in self.button_geoms],
        }

    def measure(self, env):
        _, d = _mj(env)
        eef = d.site_xpos[self.eef_site]
        fx = _resolve(env, self.fx_attr)
        turned_on = bool(fx.get_state()["turned_on"])
        dists = np.linalg.norm(d.geom_xpos[self.button_geoms] - eef, axis=1)
        far = bool(np.all(dists > PRESS_FAR))
        return {
            "turned_on": turned_on,
            "far": far,
            "button_dist": float(np.min(dists)),
            "done": bool(turned_on and far),
        }

    def step(self, x):
        # approach, press and withdrawal share one PRESS primitive (v2.1).
        return 0, 0


class _Op(_DeepcopyMixin):
    """One operation instance with scheduler (mutable) state."""

    def __init__(self, index, key, group, primitive, kind, impl, instance=None):
        self.index = index
        self.key = key
        self.group = group
        self.primitive = primitive  # final primitive (PLACE/PULL/SWING/ROTATE/PRESS)
        self.kind = kind  # object | mechanism | button
        self.impl = impl
        self.instance = instance
        self.completed = False
        self.confirm = 0
        self.loss = 0
        self.visited = False
        self.raw = 0
        self.stage = 0

    @property
    def is_object(self):
        return self.kind == "object"

    def prims(self):
        if self.is_object:
            return _OBJ_PRIMS
        if self.kind == "button":
            return ("PRESS",)
        return ("GRASP", self.primitive)

    def name(self, stage):
        if stage < 0:
            return "UNRESOLVED"
        return self.prims()[stage]


class Tracker12(_DeepcopyMixin):
    """Live per-episode stage tracker for one callhead12 task. See module
    docstring for the semantics and the deliberate deltas vs audit.py v2.1."""

    def __init__(self, task: str, held_rule=None):
        if task not in TASKS12:
            raise ValueError(task)
        self.held_rule = held_rule12(held_rule, task=task)
        self.trace_version = trace_version12(self.held_rule, task=task)
        from .privileged12 import History12

        self.features = History12()
        self.task = task
        self.cfg = TASKS12[task]
        self.t = 0
        self.group = 0
        self.active = None
        self.done = False
        self.approach_count = 0
        self.all_events = []
        self._prev_reported = (None, None)
        self._alt_stack_flag = False
        self._sw_cand, self._sw_n = None, 0
        self._door_specs = []  # (group_idx, spec) expanded in init()
        self.route = []
        self.oplist = []
        self._groups = []
        self._route_lookup = {}
        self._build_static()

    # ---------------------------------------------------------- construction
    def _build_static(self):
        if "reuse_v5" in self.cfg:
            v5cfg = dict(V5_TASKS[self.cfg["reuse_v5"]])
            kind = {"object": "object", "pull": "mechanism", "rotate": "mechanism"}[v5cfg["kind"]]
            prim = {"object": "PLACE", "pull": "PULL", "rotate": "ROTATE"}[v5cfg["kind"]]
            impl = ObjectTracker12(v5cfg, held_rule=self.held_rule)
            instance = v5cfg.get("obj")  # pull/rotate instances resolved at init
            self.oplist = [_Op(0, self.cfg["reuse_v5"], 0, prim, kind, impl, instance)]
            self._groups = [[0]]
            self._finalize_route()
            return
        ops = []
        groups = []
        for g, group_spec in enumerate(self.cfg["groups"]):
            grp = []
            for spec in group_spec:
                if spec["kind"] == "doors":
                    self._door_specs.append((g, len(groups), dict(spec)))
                    grp.append(None)  # placeholder, expanded in init()
                    continue
                oi = len(ops)
                ops.append(self._make_op(oi, g, spec))
                grp.append(oi)
            groups.append(grp)
        self.oplist = ops
        self._groups = groups
        self._finalize_route()

    def _make_op(self, oi, g, spec):
        kind = spec["kind"]
        if kind == "object":
            cfg = dict(OBJECT_CFG12)
            cfg.update(
                place_check=spec["place_check"],
                place_args=spec.get("place_args", {}),
            )
            if "obj" in spec:
                cfg["obj"] = spec["obj"]
            if "fixture_obj" in spec:
                cfg["fixture_obj"] = spec["fixture_obj"]
            impl = ObjectTracker12(cfg, held_rule=self.held_rule)
            instance = spec.get("obj") or spec.get("fixture_obj")
            return _Op(oi, spec["key"], g, "PLACE", "object", impl, instance)
        if kind == "button":
            return _Op(oi, spec["key"], g, "PRESS", "button", ButtonOp12(spec))
        if kind == "knob":
            impl = BurnerKnobOp12(spec) if spec["target"] == "on" else KnobOp12(spec)
            return _Op(oi, spec["key"], g, "ROTATE", "mechanism", impl)
        if kind == "door":
            impl = DoorOp12(spec)
            return _Op(oi, spec["key"], g, impl.primitive, "mechanism", impl, spec["joint"])
        raise ValueError(kind)

    def _expand_doors(self, env):
        """Replace 'doors' group placeholders with one op per fixture door joint
        (mirrors audit.py v2.1 joint discovery from ledger semantic keys)."""
        for g, gi, spec in self._door_specs:
            fx = _resolve(env, spec["fixture"])
            joints = []
            if spec.get("fridge_compartment"):
                joints = [full[len(fx.name) + 1 :] for full in fx._fridge_door_joint_names]
            else:
                for full in fx.door_joint_names:
                    short = full[len(fx.name) + 1 :]
                    if any(s in short for s in ("doorhinge", "microjoint", "slidejoint")):
                        joints.append(short)
            if not joints:
                raise ValueError(f"no door joints for {fx.name}")
            new_ops = []
            for j in joints:
                side = "left" if "leftdoor" in j else "right" if "rightdoor" in j else None
                ospec = dict(
                    spec,
                    kind="door",
                    joint=j,
                    side=side,
                    key=f"{j}:{'open' if spec['opening'] else 'close'}",
                )
                new_ops.append(ospec)
            grp = []
            for ospec in new_ops:
                oi = len(self.oplist)
                self.oplist.append(self._make_op(oi, g, ospec))
                grp.append(oi)
            # replace placeholder(s) in the group
            base = [x for x in self._groups[gi] if x is not None]
            self._groups[gi] = base + grp
        if self.task in NEW4:
            # Expansion can append doors after a downstream button. Keep the
            # new tasks' operation indices in route order.
            self.oplist = [self.oplist[oi] for grp in self._groups for oi in grp]
            for oi, op in enumerate(self.oplist):
                op.index = oi
            self._groups = [
                [op.index for op in self.oplist if op.group == g] for g in range(len(self._groups))
            ]
        self._door_specs = []
        self._finalize_route()

    def _finalize_route(self):
        self.route = []
        self._route_lookup = {}
        groupidx = {}
        for g, grp in enumerate(self._groups):
            for oi in grp:
                if oi is None:
                    continue
                op = self.oplist[oi]
                groupidx[oi] = g
                for s, p in enumerate(op.prims()):
                    entry = {
                        "stage_index": len(self.route),
                        "stage_key": f"{g}:{p}",
                        "group": g,
                        "op_index": oi,
                        "op_key": op.key,
                        "primitive": p,
                    }
                    self.route.append(entry)
                    self._route_lookup[(oi, s)] = entry["stage_index"]
        self._groupidx = groupidx
        self._refresh_ops_meta()

    # ------------------------------------------------------------------ API
    def init(self, env) -> dict:
        """Call once at control step 0 with the episode's initial state set."""
        if self._door_specs:
            self._expand_doors(env)
        const = {"ops": []}
        for op in self.oplist:
            c = op.impl.init(env)
            if self.task == "CloseFridge":
                op.instance = c["joint"]
            elif op.instance is None and not isinstance(op.impl, BurnerKnobOp12):
                op.instance = c.get("joint") or c.get("knob") or c.get("fixture")
            if op.impl.__class__ is ObjectTracker12 and "reuse_v5" in self.cfg:
                # v5 pull/rotate instance names are known only with an env
                v5cfg = V5_TASKS[self.cfg["reuse_v5"]]
                if v5cfg["kind"] == "pull":
                    op.instance = c.get("fixture")
                elif v5cfg["kind"] == "rotate":
                    op.instance = c.get("knob")
            const["ops"].append({"op_index": op.index, "op_key": op.key, **c})
        from .privileged12 import init_geometry12

        self._feature_geometry = init_geometry12(env, self.oplist)
        self._refresh_ops_meta()
        return const

    def _refresh_ops_meta(self):
        self._ops_meta = [
            {
                "op_index": op.index,
                "op_key": op.key,
                "group": op.group,
                "primitive": op.primitive,
                "kind": op.kind,
                "instance": op.instance,
            }
            for op in self.oplist
        ]

    @property
    def ops(self):
        """Contract attribute: list of per-operation dicts. Complete after
        init(env) for tasks with auto-expanded door groups."""
        return getattr(self, "_ops_meta", [])

    def measure(self, env) -> dict:
        """Read-only measurement of the current env state. Flat dict, JSON
        serializable; per-op keys are prefixed '<op_index>__'."""
        from .privileged12 import geometry12

        out = {"env_success": bool(env._check_success())}
        extra = geometry12(env, self.oplist, self._feature_geometry)
        for op in self.oplist:
            x = op.impl.measure(env)
            if op.is_object:
                x = dict(x)
                x["done"] = bool(x["placed"] and not x["grip_touch"] and x["resting"])
                x.pop("env_success", None)
            else:
                x = dict(x)
                # v5-reuse mechanism ops (pull/rotate) have no local done; they
                # are single-op last operations and never use it (v2.1 rule).
                x.setdefault("done", False)
                x.pop("env_success", None)
            if op.is_object and self.held_rule == "v6":
                x["held"] = bool(x["held"] and x["finger_q"] >= MECH12["held_min_open"])
            if self.task == "KettleBoiling" and op.is_object:
                knob = self.oplist[1].impl
                if knob.knob is not None:
                    x["placed"] = bool(
                        x["placed"] and burner_distances12(env, "obj")[knob.knob] < BURNER_RADIUS
                    )
                    x["done"] = bool(x["placed"] and x["done"])
            if self.task == "SteamInMicrowave" and op.kind == "button":
                x["done"] = x["done"] and bool(env.microwave.is_closed(env=env))
            prefix = f"{op.index}__"
            for k, v in x.items():
                if isinstance(v, (np.bool_,)):
                    v = bool(v)
                elif isinstance(v, (np.integer,)):
                    v = int(v)
                elif isinstance(v, (np.floating,)):
                    v = float(v)
                out[prefix + k] = v
        out.update(extra)
        out.update(self.features.preview(out, self.oplist, self.t))
        return out

    def _sub(self, x, op):
        prefix = f"{op.index}__"
        plen = len(prefix)
        return {k[plen:]: v for k, v in x.items() if k.startswith(prefix)}

    def _check_new4_dependencies(self, x, events):
        lost = []
        for op in self.oplist:
            if not op.completed:
                continue
            xo = self._sub(x, op)
            # The vegetable may move with the bowl, and the kettle can be
            # touched again. Count loss of the relationship itself.
            preserved = xo["placed"] if op.is_object else xo["done"]
            op.loss = 0 if preserved else op.loss + 1
            if op.loss >= CONFIRM:
                op.completed = False
                op.confirm = op.loss = 0
                lost.append(op)
                events.append(
                    {
                        "t": self.t,
                        "kind": "completed_object_lost" if op.is_object else "completed_door_lost",
                        "operation": op.key,
                    }
                )
        if lost:
            earliest = min(lost, key=lambda op: op.group)
            if earliest.group <= self.group:
                self.group = earliest.group
                self.active = earliest.index

    def _pending_new4(self, x):
        while True:
            group_ops = [self.oplist[oi] for oi in self._groups[self.group]]
            pending = [op for op in group_ops if not op.completed]
            if self.task == "CloseFridge":
                pending = [
                    op
                    for op in pending
                    if op.impl.qmax > MECH12["close_done_hinge"] or not self._sub(x, op)["done"]
                ]
            if pending:
                return pending
            if self.group == len(self._groups) - 1:
                # Retain the active close until native success.
                active = next((op for op in group_ops if op.index == self.active), group_ops[-1])
                return [active]
            self.group += 1
            self.active = None

    def step(self, x: dict) -> dict:
        """Advance one control step. MUST be called in time order, exactly once
        per control step. See module docstring for semantics."""
        if self.held_rule == "v6":
            x = dict(x)
            for op in self.oplist:
                if op.is_object:
                    pre = f"{op.index}__"
                    x[pre + "held"] = bool(
                        x[pre + "held"] and x[pre + "finger_q"] >= MECH12["held_min_open"]
                    )
        self.features.commit(x, self.oplist, self.t)
        events = []
        if x["env_success"]:
            # First native success: DONE, keep the frame's measurements (caller
            # archives x), never fabricate further stages.
            self.done = True
            out = self._report(-1, -1, None, done=True, events=events)
            self._finish(events)
            return out
        if self.done:
            return self._report(-1, -1, None, done=True, events=events)

        is_new4 = self.task in NEW4
        if is_new4:
            self._check_new4_dependencies(x, events)

        # 1. completed object outcome lost (contact alone is NOT loss)
        for op in self.oplist:
            if not is_new4 and op.completed and op.is_object:
                xo = self._sub(x, op)
                preserved = xo["placed"] and xo["resting"] and not xo["held"]
                op.loss = 0 if preserved else op.loss + 1
                if op.loss >= CONFIRM:
                    op.completed = False
                    op.confirm = 0
                    self.group = min(self.group, self._groupidx[op.index])
                    self.active = op.index
                    events.append(
                        {
                            "t": self.t,
                            "kind": "completed_object_lost",
                            "operation": op.key,
                        }
                    )

        # Restock v1.5: either leaf certifies access after ten consecutive
        # measurements, including an unvisited leaf. Intent handoff below is
        # retained separately and does not fabricate completed operations.
        if self.task == "RestockBowls":
            opening = [self.oplist[oi] for oi in self._groups[0]]
            certified = any(op.completed for op in opening)
            if self.group <= 1:
                for op in opening:
                    if not op.completed:
                        q = self._sub(x, op)["q"]
                        op.confirm = op.confirm + 1 if q >= op.impl.spec["open_done"] else 0
                        op.completed = op.confirm >= CONFIRM
                if not certified and any(op.completed for op in opening):
                    events.append(
                        {
                            "t": self.t,
                            "kind": "open_group_completed",
                            "operations": [op.key for op in opening if op.completed],
                        }
                    )
            # An untouched leaf that has ALWAYS satisfied the closed predicate
            # needs no closing motion/contact. Confirm it while group 2 is
            # current; do not waive the <=0.005 predicate or native success.
            if self.group == 2:
                for oi in self._groups[2]:
                    op = self.oplist[oi]
                    q = self._sub(x, op)["q"]
                    if not op.completed and max(op.impl.qmax, q) <= MECH12["close_done_hinge"]:
                        op.idle_closed_confirm = getattr(op, "idle_closed_confirm", 0) + 1
                        if op.idle_closed_confirm >= CONFIRM:
                            op.completed = True
                            events.append(
                                {"t": self.t, "kind": "already_closed_door", "operation": op.key}
                            )

        # 2. RestockBowls access-route handoff heuristic (v2.1; intent binding,
        #    NOT a geometric clearance certificate)
        if self.task == "RestockBowls" and self.group == 0:
            g0 = [self.oplist[oi] for oi in self._groups[0]]
            g1 = [self.oplist[oi] for oi in self._groups[1]]
            xs = {op.index: self._sub(x, op) for op in g0 + g1}
            touched_objects = [op for op in g1 if xs[op.index]["grip_touch"]]
            has_opening_progress = any(xs[op.index]["progress"] for op in g0)
            closest = min(g1, key=lambda op: xs[op.index]["eef_obj"])
            bowl_distance = xs[closest.index]["eef_obj"]
            handle_distance = min(xs[op.index]["handle_dist"] for op in g0)
            approaching = (
                has_opening_progress
                and not any(xs[op.index]["touch"] for op in g0)
                and np.isfinite(handle_distance)
                and bowl_distance + 0.05 < handle_distance
            )
            self.approach_count = self.approach_count + 1 if approaching else 0
            if has_opening_progress and (touched_objects or self.approach_count >= 6):
                target = touched_objects[0] if touched_objects else closest
                events.append(
                    {
                        "t": self.t,
                        "kind": "access_route_handoff_candidate",
                        "operation": target.key,
                        "evidence": "object_contact"
                        if touched_objects
                        else "sustained_object_approach",
                        "full_open_certified": bool(
                            all(xs[op.index]["q"] >= MECH12["open_done"] for op in g0)
                        ),
                    }
                )
                self.group = 1
                self.active = target.index

        if self.task == "RestockBowls" and self.group == 0:
            if any(self.oplist[oi].completed for oi in self._groups[0]):
                self.group = 1
                self.active = None

        # 3. current group / pending set
        pending = (
            self._pending_new4(x)
            if is_new4
            else [
                self.oplist[oi] for oi in self._groups[self.group] if not self.oplist[oi].completed
            ]
        )
        if not is_new4 and not pending:
            if self.group < len(self._groups) - 1:
                self.group += 1
                pending = [self.oplist[oi] for oi in self._groups[self.group]]
                self.active = None
            else:
                # The final operation includes withdrawal and the remaining
                # native success conditions; never invent a terminal success.
                last = self._groups[self.group][-1]
                pending = [
                    self.oplist[self.active] if self.active is not None else self.oplist[last]
                ]

        # 4. bind the active operation (v2.1: contacts/grasp first, then distance)
        xs = {op.index: self._sub(x, op) for op in pending}

        def touched(op):
            xo = xs[op.index]
            return bool(xo.get("grip_touch" if op.is_object else "touch", False))

        def dist(op):
            xo = xs[op.index]
            if op.is_object:
                return xo.get("eef_obj", float("inf"))
            if op.kind == "button":
                return xo.get("button_dist", float("inf"))
            return xo.get("handle_dist", xo.get("eef_knob", float("inf")))

        if self.active not in [op.index for op in pending]:
            t_ops = [op for op in pending if op.kind != "button" and touched(op)]
            if all(op.kind == "mechanism" for op in pending) and len(pending) > 1:
                # fix1c (Claude, OC A8 on the full trace): doors bind by nearest HANDLE; adjacent leaves of a
                # double door are touched incidentally, contact alone does not identify the door.
                new_active = min(pending, key=dist)
            elif t_ops:
                new_active = t_ops[0]
            elif all(op.is_object for op in pending):
                new_active = min(pending, key=dist)
            else:
                new_active = min(pending, key=dist)
            if self.active != new_active.index:
                events.append(self._switch_event(new_active))
            self.active = new_active.index
        active = self.oplist[self.active]

        if all(op.is_object for op in pending):
            held = [op for op in pending if xs[op.index]["held"]]
            if held and not xs[active.index]["held"]:
                if active.index != held[0].index:
                    events.append(self._switch_event(held[0]))
                active = held[0]
                self.active = active.index
            elif not held and getattr(active.impl, "last", 0) in (None, 0):
                touching = [op for op in pending if xs[op.index]["grip_touch"]]
                if touching and touching[0].index != active.index:
                    events.append(self._switch_event(touching[0]))
                    active = touching[0]
                    self.active = active.index
        # independent doors may interleave even after SWING has begun
        # fix1c (OC A8 on the full trace, 18% binding errors with touch-first switching):
        # the candidate door is the one with the NEAREST HANDLE (contact only breaks near-ties: adjacent
        # leaves of a double door are touched incidentally), and any switch needs the same candidate for
        # ENGAGE_MEMORY consecutive frames. Completion hand-over (active completed) stays immediate.
        if active.kind == "mechanism" and active.primitive != "PRESS":
            mech = [op for op in pending if op.kind == "mechanism"]
            cand = None
            if dist(active) != float("inf") and len(mech) > 1:
                nearest = min(mech, key=dist)
                if nearest.index != active.index:
                    if dist(nearest) + DOOR_SWITCH_MARGIN < dist(active):
                        cand = nearest
                    elif (
                        abs(dist(nearest) - dist(active)) <= DOOR_SWITCH_MARGIN
                        and touched(nearest)
                        and not touched(active)
                    ):
                        cand = nearest
            if cand is not None:
                self._sw_n = self._sw_n + 1 if getattr(self, "_sw_cand", None) == cand.index else 1
                self._sw_cand = cand.index
                if self._sw_n >= ENGAGE_MEMORY:
                    events.append(self._switch_event(cand))
                    active = cand
                    self.active = active.index
                    self._sw_cand, self._sw_n = None, 0
            else:
                self._sw_cand, self._sw_n = None, 0
        active.visited = True

        # 5. step ALL operation instances every control step (see docstring)
        # Claude fix1 (2026-11-24, A8 SnackSorting): ops of LATER groups are not stepped (v2.1 stepped only the
        # current group's mechanisms). Stepping them latched e.g. the drawer-close PULL during the bar pick
        # (gripper brushing the drawer + drawer settling >= 0.02). Later-group doors only keep their history
        # (max opening so far) via observe(); their filters start fresh when their group becomes current.
        for op in self.oplist:
            if is_new4 and op.completed:
                continue
            if self._groupidx[op.index] <= self.group:
                op.raw, op.stage = op.impl.step(self._sub(x, op))
            elif hasattr(op.impl, "observe"):
                op.impl.observe(self._sub(x, op))

        # diagnostic: StackBowlsInSink stack-first alternative route
        if self.task == "StackBowlsInSink" and not self._alt_stack_flag:
            if not any(op.completed for op in self.oplist):
                for op in self.oplist:
                    if op.is_object and op.stage == 2 and not self._sub(x, op)["placed"]:
                        self._alt_stack_flag = True
                        events.append(
                            {
                                "t": self.t,
                                "kind": "route_alt_stack_first",
                                "operation": op.key,
                            }
                        )
                        break

        raw, stage = active.raw, active.stage
        prev_op, prev_stage = self._prev_reported
        if is_new4:
            prev_op, prev_stage = active.index, getattr(active, "last_active_stage", None)
        if (
            prev_op == active.index
            and prev_stage is not None
            and stage >= 0
            and prev_stage >= 0
            and stage < prev_stage
            and (not is_new4 or raw >= 0 and not active.completed)
        ):
            events.append(
                {
                    "t": self.t,
                    "kind": "primitive_regression",
                    "operation": active.key,
                    "from_stage": prev_stage,
                    "to_stage": stage,
                }
            )
        if is_new4 and raw >= 0 and stage >= 0:
            active.last_active_stage = stage
        elif not is_new4:
            self._prev_reported = (active.index, stage)

        # 6. confirmations: visited inactive mechanisms may settle after release
        for op in (self.oplist[oi] for oi in self._groups[self.group]):
            if self.task == "RestockBowls" and (
                op.group == 0
                or (
                    op.group == 2
                    and max(op.impl.qmax, self._sub(x, op)["q"]) <= MECH12["close_done_hinge"]
                )
            ):
                continue  # counted above, independent of active binding
            if (
                op.index != active.index
                and op.kind in ("mechanism", "button")
                and op.visited
                and not op.completed
            ):
                op.confirm = op.confirm + 1 if self._sub(x, op)["done"] else 0
                if op.confirm >= CONFIRM:
                    op.completed = True
        is_last = (
            self.group == len(self._groups) - 1 and len(pending) == 1 and self.task != "CloseFridge"
        )
        restock_counted = self.task == "RestockBowls" and (
            active.group == 0
            or (
                active.group == 2
                and max(active.impl.qmax, xs[active.index]["q"]) <= MECH12["close_done_hinge"]
            )
        )
        if is_new4:
            if not (is_last or active.completed or raw < 0):
                active.confirm = active.confirm + 1 if xs[active.index]["done"] else 0
                if active.confirm >= CONFIRM:
                    active.completed = True
                    if self.task == "KettleBoiling" and active.group == 0:
                        knob = self.oplist[1]
                        if knob.impl.knob is None:
                            knob.impl.bind(self._sub(x, knob))
                            knob.instance = knob.impl.knob
                            self._refresh_ops_meta()
                            events.append(
                                {
                                    "t": self.t,
                                    "kind": "burner_bound",
                                    "operation": knob.key,
                                    "instance": knob.instance,
                                }
                            )
                    if self.task != "CloseFridge":
                        self.active = None
        elif not is_last and not restock_counted:
            active.confirm = active.confirm + 1 if xs[active.index]["done"] else 0
            if active.confirm >= CONFIRM:
                active.completed = True
                self.active = None

        out = self._report(raw, stage, active, done=False, events=events)
        self._finish(events)
        return out

    # --------------------------------------------------------------- helpers
    def _switch_event(self, new_active):
        return {
            "t": self.t,
            "kind": "operation_switch",
            "from": self.active,
            "to": new_active.index,
            "operation": new_active.key,
        }

    def _report(self, raw, stage, active, done, events):
        if done:
            return {
                "raw": -1,
                "stage": -1,
                "op_index": -1,
                "op_key": "",
                "primitive": "DONE",
                "stage_index": -2,
                "op_stage": [op.stage for op in self.oplist],
                "op_completed": [op.completed for op in self.oplist],
                "events": events,
                "done": True,
            }
        return {
            "raw": raw,
            "stage": stage,
            "op_index": active.index,
            "op_key": active.key,
            "primitive": active.name(stage),
            "stage_index": self._route_lookup.get((active.index, stage), UNRESOLVED),
            "op_stage": [op.stage for op in self.oplist],
            "op_completed": [op.completed for op in self.oplist],
            "events": events,
            "done": False,
        }

    def _finish(self, events):
        self.all_events.extend(events)
        self.t += 1

    # ------------------------------------------------------ state snapshot
    def state_dict(self) -> dict:
        """Deep snapshot of tracker state (mujoco handles shared by reference).
        Re-bind to an env with init(env) before/after load_state_dict."""
        return {
            k: (v if k in self._DEEP_COPY_SHARE else copy.deepcopy(v))
            for k, v in self.__dict__.items()
        }

    def load_state_dict(self, d):
        for k, v in d.items():
            if k in self._DEEP_COPY_SHARE and k in self.__dict__:
                continue  # keep the current env binding
            self.__dict__[k] = copy.deepcopy(v)
