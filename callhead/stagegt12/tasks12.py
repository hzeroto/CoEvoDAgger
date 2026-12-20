"""Task table for the callhead12 live multi-task stage tracker (Tracker12).

TRACE_VERSION is new: stagegt12-trace-v1. PPDC/CSM/TOS are NOT redefined here --
they reference the frozen v5 config in stagegt/tasks.py verbatim ({"reuse_v5": ...}).

The other 9 tasks are defined as operation groups (see primitives12.py):
  - object ops reuse the frozen v5 StageTracker with shared object thresholds
    (lift_dz 0.10, away_xy 0.20, rest_v 0.10); only the task placement predicate differs per task.
  - mechanism ops (SWING / PULL-close / ROTATE) and button ops (PRESS) use MECH12 below.

Group specs with kind "doors" are expanded into one op per fixture door joint
at Tracker12.init(env) time (SingleCabinet has 1 door, HingeCabinet 2).
"""

import os


def held_rule12(rule=None):
    rule = os.environ.get("CALLHEAD12_HELD", "v5") if rule is None else rule
    if rule not in ("v5", "v6"):
        raise ValueError(f"unknown held rule: {rule!r}")
    return rule


def trace_version12(rule=None, task=None):
    if task == "RestockBowls":
        return "stagegt12-trace-v1.5-restock"
    return "stagegt12-trace-v1.4" if held_rule12(rule) == "v6" else "stagegt12-trace-v1.3"


TRACE_VERSION = trace_version12()
# ROTATE progress uses the circular gap to [pi/4, 3pi/4] (knob angle
#   from get_knobs_state is in [0, 2pi) and flips 0 <-> 6.283 at rest). Affects AdjustHeat only.
# Door re-binding uses nearest handle (margin 0.02 m, contact only
#   breaks near-ties), always 6 consecutive frames. Affects multi-door groups only (OC, RestockBowls).
# Door side filter uses the geom-name suffix (fixture names
#   like cab_1_right_group contain "right"); later-group ops are not stepped (doors keep max opening only).
#   Door-binding switch hysteresis requires 6 consecutive frames before switching doors.

# Shared object-primitive thresholds.
OBJECT_CFG12 = {
    "kind": "object",
    "sequence": ("GRASP", "LIFT", "PLACE"),
    "lift_dz": 0.10,
    "away_xy": 0.20,
    "rest_v": 0.10,
}

# Mechanism / button thresholds.
MECH12 = {
    "held_min_open": 0.0015,      # HELD_MIN_OPEN, m: minimum finger joint opening (v6 only)
    "held_move": 0.01,            # HELD_MOVE, m: |dz| or true XY displacement since continuous held onset (v6 only)
    "open_progress": 0.02,        # SWING/PULL entry progress (normalized opening units)
    "open_done": 0.90,            # hinge door "fully open" (BOUNDARIES: >= 0.90)
    "close_done_hinge": 0.005,    # closing done for hinge doors (incl. microwave)
    "close_done_drawer": 0.05,    # closing done for drawers (get_door_state units)
    "engage_memory": 6,           # frames of engagement evidence memory
    "press_far": 0.15,            # withdrawal distance from ALL start buttons (m)
    "knob_progress": 0.10,        # rad: gap-to-target reduction since episode start
    "knob_anchor_r": 0.10,        # m: eef near knob joint anchor counts as engagement
    "knob_medium_lo": 1.5707963267948966 / 2,   # pi/4
    "knob_medium_hi": 3 * 1.5707963267948966 / 2,  # 3 pi/4
    "confirm": 10,                # local completion confirmation steps
}


def _obj(key, obj, place_check, **place_args):
    spec = {"key": key, "kind": "object", "place_check": place_check}
    if obj is not None:
        spec["obj"] = obj
    if place_args:
        spec["place_args"] = place_args
    return spec


TASKS12 = {
    # --- frozen v5 reuse (not redefined, see stagegt/tasks.py TASKS) ---
    "PickPlaceDrawerToCounter": {"reuse_v5": "PickPlaceDrawerToCounter"},
    "CoffeeSetupMug": {"reuse_v5": "CoffeeSetupMug"},
    "TurnOffStove": {"reuse_v5": "TurnOffStove"},
    # --- 9 new tasks ---
    "CloseBlenderLid": {
        "H": 900,
        "groups": [
            [_obj("lid", None, "lid_on_blender", fixture="blender")
             | {"fixture_obj": "blender.blender_lid"}],
        ],
    },
    "TurnOnMicrowave": {
        "H": 450,
        "groups": [
            [{"key": "microwave:start", "kind": "button", "fixture": "microwave"}],
        ],
    },
    "OpenCabinet": {
        "H": 1050,
        "groups": [
            [{"kind": "doors", "fixture": "fxtr", "opening": True}],
        ],
    },
    "HeatMug": {
        "H": 1800,
        "groups": [
            [_obj("mug", "obj", "fixture_inside", fixture="microwave")],
            [{"kind": "doors", "fixture": "microwave", "opening": False}],
        ],
    },
    "PrepareCoffee": {
        "H": 1800,
        "groups": [
            [_obj("mug", "obj", "pour_site", fixture="coffee_machine")],
            [{"key": "coffee:start", "kind": "button", "fixture": "coffee_machine"}],
        ],
    },
    "SnackSorting": {
        "H": 1950,
        "groups": [
            [_obj("bar", "bar", "in_receptacle", receptacle="bowl")],
            [{"kind": "doors", "fixture": "drawer", "opening": False, "linear": True}],
        ],
    },
    "StackBowlsInSink": {
        "H": 1350,
        "groups": [
            [_obj("receptacle1", "receptacle1", "fixture_inside", fixture="sink"),
             _obj("receptacle2", "receptacle2", "fixture_inside", fixture="sink")],
        ],
    },
    "AdjustHeat": {
        "H": 2250,
        "groups": [
            [_obj("veg1", "veg1", "in_receptacle", receptacle="pan"),
             _obj("veg2", "veg2", "in_receptacle", receptacle="pan")],
            [{"key": "stove:knob", "kind": "knob", "fixture": "stove",
              "knob_attr": "knob", "target": "medium"}],
        ],
    },
    "RestockBowls": {
        "H": 3600,
        "groups": [
            [{"kind": "doors", "fixture": "cab", "opening": True, "open_done": 0.5}],
            [_obj("obj1", "obj1", "fixture_inside", fixture="cab"),
             _obj("obj2", "obj2", "fixture_inside", fixture="cab")],
            [{"kind": "doors", "fixture": "cab", "opening": False}],
        ],
    },
}

SHORT = {
    "PickPlaceDrawerToCounter": "ppdc",
    "CoffeeSetupMug": "csm",
    "TurnOffStove": "tos",
    "CloseBlenderLid": "cbl",
    "TurnOnMicrowave": "tom",
    "OpenCabinet": "oc",
    "HeatMug": "heatmug",
    "PrepareCoffee": "prepcoffee",
    "SnackSorting": "snack",
    "StackBowlsInSink": "sbs",
    "AdjustHeat": "adjheat",
    "RestockBowls": "restock",
}
