"""Semantic-primitive stage predicates for call-head stage GT (see ../PLAN-stage-gt.md §2).

Primitives: GRASP, LIFT, PLACE (object tasks); PULL (linear mechanism), ROTATE (knob).
A task is a short sequence of primitives (tasks.py). For the CURRENT simulator state:

  stage(t) = last stage s in the sequence whose entry predicate E_s(t) holds (E_first == True)
  stage s is DONE when stage_index >= s+1 holds for CONFIRM consecutive steps, or env success.

Everything is computed from the current MuJoCo state plus per-episode constants taken at
control step 0 (initial object pose, initial source supports, initial drawer/knob value).
No future frames are ever read. The same `StageTracker` is used offline (stage_trace.py)
and in the continuation loop of the stage-label collector.

Measured quantities are returned as a flat dict of floats/bools so they can be archived.
Threshold values live in tasks.py (frozen per TRACE_VERSION).

Contact timing note (2026-11-11): after env.step() MuJoCo's d.contact belongs to the start of the last
physics substep, while an offline mj_setState+mj_forward recomputes contacts at the final state. Contact-
based checks (incl. RoboCasa _check_success) can therefore differ by one substep between live and offline
(verified: ppcd ep 054c9bca step 330, live success=True, forward=False on the same state). Offline traces
are statistics only; the stage of a sampled point is re-measured live after the prefix-replay restore.
"""

from __future__ import annotations

import numpy as np

CONFIRM = 10  # consecutive steps for a stage completion (0.5 s at 20 Hz)
UNRESOLVED = -1  # stage index for states that cannot be classified (not sampled)

FINGER1 = ("gripper0_right_finger1_collision", "gripper0_right_finger1_pad_collision")
FINGER2 = ("gripper0_right_finger2_collision", "gripper0_right_finger2_pad_collision")


def _mj(env):
    m = getattr(env.sim.model, "_model", env.sim.model)
    d = getattr(env.sim.data, "_data", env.sim.data)
    return m, d


def _geom_ids(m, names):
    import mujoco

    out = []
    for n in names:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        if i >= 0:
            out.append(i)
    return np.array(sorted(set(out)), dtype=int)


def _body_subtree_geoms(m, body_id):
    """All geoms of body_id and its descendants."""
    bodies = {body_id}
    changed = True
    while changed:
        changed = False
        for b in range(m.nbody):
            if b not in bodies and m.body_parentid[b] in bodies and b != 0:
                bodies.add(b)
                changed = True
    return np.array([g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies], dtype=int)


def _contact_pairs(d):
    n = d.ncon
    if n == 0:
        return np.zeros((0, 2), dtype=int)
    c = d.contact
    return np.stack([np.asarray(c.geom1[:n]), np.asarray(c.geom2[:n])], axis=1)


def _touch(pairs, a, b):
    """Any contact between geom-id sets a and b."""
    if len(pairs) == 0 or len(a) == 0 or len(b) == 0:
        return False
    ia, ib = np.isin(pairs[:, 0], a), np.isin(pairs[:, 1], b)
    ja, jb = np.isin(pairs[:, 1], a), np.isin(pairs[:, 0], b)
    return bool(np.any(ia & ib) or np.any(ja & jb))


def _partners(pairs, a):
    """Geom ids touching geom-id set a (excluding a itself)."""
    if len(pairs) == 0:
        return set()
    out = set()
    for g1, g2 in pairs:
        if g1 in a and g2 not in a:
            out.add(int(g2))
        elif g2 in a and g1 not in a:
            out.add(int(g1))
    return out


class StageTracker:
    """Per-episode stage classifier. Call `init(env)` with the env at control step 0 of the
    episode (state already set), then `measure(env)` / `stage(meas)` for any later state."""

    def __init__(self, task_cfg: dict):
        self.cfg = task_cfg
        self.seq = list(task_cfg["sequence"])
        self.kind = task_cfg["kind"]

    # ------------------------------------------------------------------ init
    def init(self, env):
        import mujoco

        m, d = _mj(env)
        self.m = m
        self.eef_site = env.robots[0].eef_site_id["right"]
        self.f1 = _geom_ids(m, FINGER1)
        self.f2 = _geom_ids(m, FINGER2)
        self.grip = np.array(
            [
                g
                for g in range(m.ngeom)
                if (
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
                ).startswith("gripper0_right")
            ],
            dtype=int,
        )
        c0 = {}
        if self.kind == "object":
            obj = env.objects[self.cfg["obj"]]
            self.obj_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, obj.root_body)
            self.obj_geoms = _body_subtree_geoms(m, self.obj_body)
            pairs = _contact_pairs(d)
            src = _partners(pairs, set(self.obj_geoms.tolist())) - set(self.grip.tolist())
            # source supports = BODIES the object rests on at step 0 (drawer bottom, counter, container, machine)
            self.src_bodies = sorted({int(m.geom_bodyid[g]) for g in src})
            self.src_geoms = np.array(
                [g for g in range(m.ngeom) if m.geom_bodyid[g] in self.src_bodies], dtype=int
            )
            self.p0 = d.xpos[self.obj_body].copy()
            c0 = {
                "src_bodies": [
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in self.src_bodies
                ],
                "obj_pos0": self.p0.tolist(),
            }
            if not self.src_bodies:
                c0["warning"] = "object has no support contact at step 0"
        elif self.kind == "pull":
            fx = env.drawer
            self.fx_name = fx.name
            self.slide_q = m.jnt_qposadr[
                mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{fx.name}_slidejoint")
            ]
            self.handle = np.array(
                [
                    g
                    for g in range(m.ngeom)
                    if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                        f"{fx.name}_door_handle"
                    )
                ],
                dtype=int,
            )
            self.fx_geoms = np.array(
                [
                    g
                    for g in range(m.ngeom)
                    if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(fx.name)
                ],
                dtype=int,
            )
            self.open0 = self._open_m(d)
            c0 = {"fixture": fx.name, "open0_m": self.open0, "handle_geoms": int(len(self.handle))}
        elif self.kind == "rotate":
            self.knob = env.knob
            self.stove = env.stove
            jn = f"{self.stove.naming_prefix}knob_{self.knob}_joint"
            self.knob_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            self.knob_geoms = np.array(
                [
                    g
                    for g in range(m.ngeom)
                    if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                        f"{self.stove.naming_prefix}knob_{self.knob}"
                    )
                ],
                dtype=int,
            )
            ks = self.stove.get_knobs_state(env=env)
            self.k0 = {k: float(v) for k, v in ks.items()}
            self.gap0 = self._gap(self.k0[self.knob])
            c0 = {
                "knob": self.knob,
                "knob0": self.k0[self.knob],
                "gap0": self.gap0,
                "knob_geoms": int(len(self.knob_geoms)),
            }
        else:
            raise ValueError(self.kind)
        self.const = c0
        return c0

    # --------------------------------------------------------------- helpers
    def _open_m(self, d):
        return float(-d.qpos[self.slide_q])  # RoboCasa Drawer.get_door_state uses sign = -1

    @staticmethod
    def _gap(theta):
        """Angular distance of |theta| to the OFF region (|θ| < 0.35 or |θ| > 2π-0.35); 0 when off."""
        a = abs(float(theta)) % (2 * np.pi)
        lo, hi = 0.35, 2 * np.pi - 0.35
        if a < lo or a > hi:
            return 0.0
        return float(min(a - lo, hi - a))

    # --------------------------------------------------------------- measure
    def measure(self, env) -> dict:
        import mujoco

        m, d = _mj(env)
        pairs = _contact_pairs(d)
        eef = d.site_xpos[self.eef_site]
        out = {"env_success": bool(env._check_success())}
        if self.kind == "object":
            p = d.xpos[self.obj_body]
            out["placed"] = place_ok(
                env, self.cfg["place_check"]
            )  # raw RoboCasa placement predicate
            vel = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj_body, vel, 0)
            og = self.obj_geoms
            held = _touch(pairs, self.f1, og) and _touch(pairs, self.f2, og)
            partners = _partners(pairs, set(og.tolist()))
            non_grip = partners - set(self.grip.tolist())
            on_src = _touch(pairs, og, self.src_geoms)
            out.update(
                held=held,
                grip_touch=_touch(pairs, self.grip, og),
                on_src=on_src,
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
                                        m, mujoco.mjtObj.mjOBJ_JOINT, "gripper0_right_finger_joint1"
                                    )
                                ]
                            ]
                        )
                    )
                ),
            )
        elif self.kind == "pull":
            op = self._open_m(d)
            hp = d.geom_xpos[self.handle].mean(0) if len(self.handle) else d.xpos[0]
            out.update(
                open_m=op,
                d_open=float(op - self.open0),
                door_state=float(min(env.drawer.get_door_state(env=env).values())),
                handle_touch=_touch(pairs, self.grip, self.handle),
                fx_touch=_touch(pairs, self.grip, self.fx_geoms),
                eef_handle=float(np.linalg.norm(eef - hp)),
            )
        elif self.kind == "rotate":
            ks = self.stove.get_knobs_state(env=env)
            th = float(ks[self.knob])
            anchor = d.xanchor[self.knob_jid]
            others = {
                k: abs(float(v) - self.k0[k])
                for k, v in ks.items()
                if k != self.knob and k in self.k0
            }
            out.update(
                knob=th,
                gap=self._gap(th),
                d_gap=float(self.gap0 - self._gap(th)),
                knob_touch=_touch(pairs, self.grip, self.knob_geoms),
                eef_knob=float(np.linalg.norm(eef - anchor)),
                other_knob_dmax=float(max(others.values()) if others else 0.0),
            )
        return out

    # ----------------------------------------------------------- predicates
    def entry(self, prim: str, x: dict) -> bool | None:
        """Entry predicate E_prim on measurement x. None = state not classifiable for this prim."""
        c = self.cfg
        if prim == "GRASP":
            return True
        if prim == "LIFT":
            return bool(x["held"])
        if prim == "PLACE":
            # v1: |dz| (lowering into a drawer must not count as "back at the source"); a released object
            # counts only if it is really placed (task placement predicate) or really displaced off the
            # source -- contact jitter on the source support alone no longer opens PLACE.
            away = abs(x["dz"]) >= c["lift_dz"] or x["dxy"] >= c["away_xy"]
            placed = bool(x["placed"]) and c.get("place_dz_min", -9) <= x["dz"] <= c.get(
                "place_dz_max", 9
            )
            if "LIFT" in self.seq:
                # v2: an object already at the destination counts as carried even if it brushes the source
                # support or is still close to its start (PPCD: lowering past the counter frame into the drawer)
                carried = x["held"] and (placed or (not x["on_src"] and away))
            else:  # merged "PLACE (incl. lift)": the stage starts at the grasp
                carried = bool(x["held"])
            # a placed object counts even while still settling (dropped into the drawer); otherwise it must
            # rest, be slow, be off the source, really displaced, and touched by no gripper geom at all (v2:
            # a single finger still on the mug is not a release -- CSM 98b76ef1 t499)
            # v4: displacement at half thresholds (csm 3a0f50cc: released on the machine base, dxy=0.16)
            near = abs(x["dz"]) < c["lift_dz"] / 2 and x["dxy"] < c["away_xy"] / 2
            # a finger may still touch it if it was being carried (stage >= LIFT): putting it down off the source
            # (csm 3a0f50cc t301); straight from GRASP a touching finger is not a release (csm 98b76ef1 t499)
            carrying = (
                "LIFT" in self.seq
                and getattr(self, "last", 0) is not None
                and getattr(self, "last", 0) >= 1
            )
            # speed limit kept: a mug slipping out of the fingers past the machine is a drop, not a put-down
            # (csm b47108da t160, Claude's v4 check); a supported object sliding fast stays UNRESOLVED, which is
            # neutral for labels (accepted cosmetic A8 case ppcm fb295790)
            released = (not x["held"]) and (
                placed
                or (
                    x["resting"]
                    and not x["on_src"]
                    and not near
                    and x["v_lin"] < c["rest_v"]
                    and (carrying or not x["grip_touch"])
                )
            )
            return bool(carried or released)
        # v5: for mechanisms a regression means LOSS OF PROGRESS. Engagement is needed to ENTER the stage; once
        # in it, letting go and re-grasping the handle/knob is an in-stage retry -- the stage is left (back to
        # GRASP) only when the mechanism itself goes back below the progress threshold.
        stay = getattr(self, "last", None) == self.seq.index(prim) if prim in self.seq else False
        if prim == "PULL":
            engaged = x["handle_touch"] or x["fx_touch"] or x["eef_handle"] < c["engage_r"]
            return bool((engaged or stay) and x["d_open"] >= c["open_progress"])
        if prim == "ROTATE":
            engaged = x["knob_touch"] or x["eef_knob"] < c["engage_r"]
            return bool((engaged or stay) and x["d_gap"] >= c["rot_progress"])
        raise ValueError(prim)

    def seed_stage(self, s: int):
        """Set the history (hysteresis + debounce) to stage s (online: the stage of the restored point)."""
        self.last = s
        self.filt = StageFilter()
        self.filt.cur = s

    def stage(self, x: dict) -> int:
        """Filtered (debounced) stage. Must be called in time order, one tracker per episode/continuation."""
        return self.step(x)[1]

    def step(self, x: dict) -> tuple[int, int]:
        """(raw, filtered) stage. v3: the PLACE hysteresis uses the last FILTERED stage, so a single raw
        dip (e.g. placed flickers for one step) cannot drop the hysteresis (ppcd 7d164d47 t233/t250)."""
        if not hasattr(self, "filt"):
            self.filt = StageFilter()
        raw = self._stage(x)
        f = self.filt(raw)
        if f >= 0:
            self.last = f
        return raw, f

    def _stage(self, x: dict) -> int:
        c = self.cfg
        near = (
            self.kind == "object"
            and abs(x["dz"]) < c["lift_dz"] / 2
            and x["dxy"] < c["away_xy"] / 2
        )
        if (
            self.kind == "object"
            and "LIFT" in self.seq
            and getattr(self, "last", None) == len(self.seq) - 1
            and x["held"]
            and (not x["on_src"] or x["placed"] or not near)
        ):
            # v2 hysteresis: once carried away (PLACE), a still-held object stays in PLACE while it is off the
            # source or over the destination (raw placement predicate, no height gate). Without it, lowering
            # into the drawer crosses the start height (|dz| < lift_dz, gate not yet met) -> fake PLACE->LIFT
            # (ppcd: 861 of them in 1206 successful episodes under v2-without-hysteresis).
            # v3: also while still away from the start (half the entry thresholds): brushing the source while
            # carrying it out is not "back at the source" (ppdc 89066c2b t533, b1f422f4 t311).
            return len(self.seq) - 1
        if (
            self.kind == "object"
            and getattr(self, "last", None) == len(self.seq) - 1
            and not x["held"]
            and x["resting"]
            and x["placed"]
            and (x["v_lin"] >= c["rest_v"] or not near)
        ):
            # v4: only a SUPPORTED object (resting) -- one hanging under the open gripper is UNRESOLVED (ppcd 0093dd3b)
            # ... and a just-released object still settling over the destination stays in PLACE (ppcd: let go
            # above the drawer, brushes the frame on the way down before the height gate is met). v3: or released
            # away from the start (ppcd 007beb63 t354: resting at dz=-3.8cm, dxy=0.34); dropping it back next to
            # the start (0093dd3b: dz=+2cm, dxy=4cm) still regresses to GRASP.
            return len(self.seq) - 1
        if self.kind == "object":
            if not x["held"] and not x["resting"]:
                return UNRESOLVED  # falling / flying / pinched by one finger
        s = 0
        for i, p in enumerate(self.seq):
            if i == 0:
                continue
            if self.entry(p, x):
                s = i
        if self.kind == "object" and s == 0 and not x["held"] and not x["on_src"]:
            c = self.cfg
            if abs(x["dz"]) >= c["lift_dz"] or x["dxy"] >= c["away_xy"]:
                return UNRESOLVED  # off the source, not held, not a valid release (gripper still touching)
        return s


def place_ok(env, kind: str) -> bool:
    """Task placement predicate = RoboCasa _check_success WITHOUT the gripper-far term."""
    from robocasa.utils import object_utils as OU

    if kind == "counter_any":  # PickPlaceDrawerToCounter
        return bool(OU.check_obj_any_counter_contact(env, "obj"))
    if kind == "inside_drawer":  # PickPlaceCounterToDrawer. RoboCasa's "no counter contact" term is
        # replaced by the height gate place_dz_max (tasks.py): obj_inside_of is also True on the counter top
        # right above the drawer, and the counter-contact term flickers when the object rests on the frame.
        return bool(OU.obj_inside_of(env, "obj", env.drawer))
    if kind == "container_in_microwave":  # PickPlaceCounterToMicrowave
        return bool(
            env.check_contact(env.objects["obj"], env.objects["container"])
            and env.check_contact(env.objects["container"], env.microwave)
        )
    if kind == "under_dispenser":  # CoffeeSetupMug
        return bool(env.coffee_machine.check_receptacle_placement_for_pouring(env, "obj"))
    if kind == "on_counter":  # CoffeeServeMug
        return bool(OU.check_obj_fixture_contact(env, "obj", env.counter))
    raise ValueError(kind)


class StageFilter:
    """Debounce: UNRESOLVED keeps the last stable stage for at most MAX_UNRES steps (then UNRESOLVED);
    a change is accepted only after it has persisted HOLD consecutive steps. Causal; offline and online.
    v3: HOLD 3->6 (3-5 step held flicker, ppcd e4df9af6 / csm 3a0f50cc); MAX_UNRES=16 (csm ec77390f: a mug
    hanging from one finger for 51 steps was reported as PLACE)."""

    HOLD = 6
    MAX_UNRES = 16

    def __init__(self, hold: int | None = None):
        self.hold = self.HOLD if hold is None else hold
        self.cur, self.cand, self.n, self.unres = None, None, 0, 0

    def __call__(self, s: int) -> int:
        if s == UNRESOLVED:
            self.cand, self.n = None, 0
            self.unres += 1
            if self.unres > self.MAX_UNRES:
                self.cur = None  # v4: forget the old stage; the next resolved stage is taken as-is (csm ec77390f t438)
            return UNRESOLVED if self.cur is None else self.cur
        self.unres = 0
        if self.cur is None:
            self.cur = s
            return s
        if s == self.cur:
            self.cand, self.n = None, 0
            return s
        if s == self.cand:
            self.n += 1
        else:
            self.cand, self.n = s, 1
        if self.n >= self.hold:
            self.cur, self.cand, self.n = s, None, 0
        return self.cur


class StageClock:
    """Online stage-completion check for a continuation that starts in stage `s0`."""

    def __init__(self, tracker: StageTracker, s0: int, confirm: int = CONFIRM):
        self.tr, self.s0, self.need, self.run = tracker, s0, confirm, 0
        tracker.seed_stage(s0)
        self.max_stage, self.regressions, self.prev = s0, 0, s0

    def update(self, x: dict) -> bool:
        if x["env_success"]:
            return True
        s = self.tr.stage(x)  # filtered, same as the offline trace statistics
        if s == UNRESOLVED:  # neutral: neither confirms nor breaks the confirmation run
            return False
        if s >= 0:
            if s < self.prev:
                self.regressions += 1
            self.prev = s
            self.max_stage = max(self.max_stage, s)
        self.run = self.run + 1 if s > self.s0 else 0
        return self.run >= self.need and self.s0 < len(self.tr.seq) - 1
