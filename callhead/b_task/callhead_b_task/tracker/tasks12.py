"""Task table for the callhead12 live multi-task stage tracker (Tracker12).

TRACE_VERSION is new: stagegt12-trace-v1. PPDC/CSM/TOS are NOT redefined here --
they reference the frozen v5 config in stagegt/tasks.py verbatim ({"reuse_v5": ...}).

The other 9 tasks are defined as operation groups (see primitives12.py):
  - object ops reuse the frozen v5 StageTracker with the shared candidate
    thresholds of multitask_stagegt v2.1 OBJECT_CFG (lift_dz 0.10, away_xy 0.20,
    rest_v 0.10); only the task placement predicate differs per task.
  - mechanism ops (SWING / PULL-close / ROTATE) and button ops (PRESS) use the
    v2.1 candidate thresholds (MECH12 below). None of these values are frozen;
    any change needs evidence in the result file and a new TRACE_VERSION.

Group specs with kind "doors" are expanded into one op per fixture door joint
at Tracker12.init(env) time (SingleCabinet has 1 door, HingeCabinet 2), mirroring
how audit.py v2.1 discovered door joints from the ledger semantic keys.
"""

import os

NEW4 = ("PickPlaceCounterToCabinet", "CloseFridge", "KettleBoiling", "SteamInMicrowave")
NEW4_TRACE_VERSION = "stagegt12-trace-v1.6-new4"


def held_rule12(rule=None, task=None):
    if task in NEW4:
        return "v6"
    rule = os.environ.get("CALLHEAD12_HELD", "v5") if rule is None else rule
    if rule not in ("v5", "v6"):
        raise ValueError(f"unknown held rule: {rule!r}")
    return rule


def trace_version12(rule=None, task=None):
    # v1.6 and its scheduling rules apply only to NEW4. Keep the original
    # twelve tasks' paths, output schema, thresholds and defaults byte stable.
    if task in NEW4:
        return NEW4_TRACE_VERSION
    if task == "RestockBowls":
        return "stagegt12-trace-v1.5-restock"
    return "stagegt12-trace-v1.4" if held_rule12(rule) == "v6" else "stagegt12-trace-v1.3"


TRACE_VERSION = trace_version12()
# v1.3 (AdjustHeat A8): ROTATE progress uses the CIRCULAR gap to [pi/4, 3pi/4] (knob angle
#   from get_knobs_state is in [0, 2pi) and flips 0 <-> 6.283 at rest). Affects AdjustHeat only.
# (v1.3 fix1d "moving door outranks handle distance" was tried and REJECTED 2026-11-24 21:05Z: no gain on the
#  flagged OC seam-push rows, more switches; code kept at logs/primitives12.py.v1.3-fix1d-rejected)
# v1.2 (Claude fix1c, OC A8 on full trace): door re-binding by nearest handle (margin 0.02 m, contact only
#   breaks near-ties), always 6 consecutive frames. Affects multi-door groups only (OC, RestockBowls);
#   CBL/TOM/PrepCoffee/HeatMug/SBS/Snack/AdjustHeat outputs identical to v1.1.
# v1.1 (fix1, from the smoke A8 review): door side filter on the geom-name suffix (fixture names
#   like cab_1_right_group contain "right"); later-group ops are not stepped (doors keep max opening only).
#   + door-binding switch hysteresis: while the active door was engaged in the last 6 frames, switching needs the
#   same candidate 6 consecutive frames. Outputs are identical to v1 for single-group tasks and button-only later groups (CBL, TOM, PrepareCoffee).

# Shared object-primitive candidate thresholds, identical to
# multitask_stagegt/audit.py OBJECT_CFG (v2.1).
OBJECT_CFG12 = {
    "kind": "object",
    "sequence": ("GRASP", "LIFT", "PLACE"),
    "lift_dz": 0.10,
    "away_xy": 0.20,
    "rest_v": 0.10,
}

# Mechanism / button candidate thresholds, identical to audit.py v2.1 usage.
MECH12 = {
    "held_min_open": 0.0015,  # HELD_MIN_OPEN, m: minimum finger joint opening (v6 only)
    "held_move": 0.01,  # HELD_MOVE, m: |dz| or true XY displacement since continuous held onset (v6 only)
    "open_progress": 0.02,  # SWING/PULL entry progress (normalized opening units)
    "open_done": 0.90,  # hinge door "fully open" (BOUNDARIES: >= 0.90)
    "close_done_hinge": 0.005,  # closing done for hinge doors (incl. microwave)
    "close_done_drawer": 0.05,  # closing done for drawers (get_door_state units)
    "engage_memory": 6,  # frames of engagement evidence memory
    "press_far": 0.15,  # withdrawal distance from ALL start buttons (m)
    "knob_progress": 0.10,  # rad: gap-to-target reduction since episode start
    "knob_anchor_r": 0.10,  # m: eef near knob joint anchor counts as engagement
    "knob_medium_lo": 1.5707963267948966 / 2,  # pi/4
    "knob_medium_hi": 3 * 1.5707963267948966 / 2,  # 3 pi/4
    "confirm": 10,  # local completion confirmation steps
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
            [
                _obj("lid", None, "lid_on_blender", fixture="blender")
                | {"fixture_obj": "blender.blender_lid"}
            ],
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
            [
                _obj("receptacle1", "receptacle1", "fixture_inside", fixture="sink"),
                _obj("receptacle2", "receptacle2", "fixture_inside", fixture="sink"),
            ],
        ],
    },
    "AdjustHeat": {
        "H": 2250,
        "groups": [
            [
                _obj("veg1", "veg1", "in_receptacle", receptacle="pan"),
                _obj("veg2", "veg2", "in_receptacle", receptacle="pan"),
            ],
            [
                {
                    "key": "stove:knob",
                    "kind": "knob",
                    "fixture": "stove",
                    "knob_attr": "knob",
                    "target": "medium",
                }
            ],
        ],
    },
    "RestockBowls": {
        "H": 3600,
        "groups": [
            [{"kind": "doors", "fixture": "cab", "opening": True, "open_done": 0.5}],
            [
                _obj("obj1", "obj1", "fixture_inside", fixture="cab"),
                _obj("obj2", "obj2", "fixture_inside", fixture="cab"),
            ],
            [{"kind": "doors", "fixture": "cab", "opening": False}],
        ],
    },
    "PickPlaceCounterToCabinet": {
        "H": 750,
        "groups": [[_obj("obj", "obj", "fixture_inside", fixture="cab")]],
    },
    "CloseFridge": {
        "H": 900,
        "groups": [
            [{"kind": "doors", "fixture": "fxtr", "opening": False, "fridge_compartment": True}]
        ],
    },
    "KettleBoiling": {
        "H": 1500,
        "groups": [
            [_obj("obj", "obj", "on_burner")],
            [{"key": "stove:knob", "kind": "knob", "fixture": "stove", "target": "on"}],
        ],
    },
    "SteamInMicrowave": {
        "H": 2100,
        "groups": [
            [_obj("vegetable", "vegetable", "in_receptacle", receptacle="bowl")],
            [_obj("bowl", "bowl", "fixture_inside", fixture="microwave")],
            [{"kind": "doors", "fixture": "microwave", "opening": False}],
            [{"key": "microwave:start", "kind": "button", "fixture": "microwave"}],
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
    "PickPlaceCounterToCabinet": "ppctc",
    "CloseFridge": "cfridge",
    "KettleBoiling": "kettle",
    "SteamInMicrowave": "steam",
}
