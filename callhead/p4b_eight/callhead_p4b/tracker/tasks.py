"""Task -> primitive-sequence configs for stage GT. Thresholds are INITIAL values (PLAN-stage-gt.md §2.4);
freeze them after the classification acceptance (§4.2) and bump TRACE_VERSION on any change."""

TRACE_VERSION = "stagegt-trace-v5"
# v0 (2026-11-10): initial thresholds; Kimi audit in callhead-stagegt-20261110/reports.
# v1 (2026-11-11): PLACE entry uses |dz| + task placement predicate; StageFilter debounce (HOLD=3);
#   thresholds = Kimi recommended tags (proposed, NOT frozen until the v1 re-audit passes);
#   PPCM and CoffeeServeMug merged to GRASP -> PLACE(incl. lift).
#   place_dz_min/max = height gate on the placement predicate (sweepable with --set).
# v2 (2026-11-17, after Kimi task 02 audit, reports/v1): carried = held & (placed | (~on_src & away));
#   released fallback also requires no gripper contact. Thresholds = task-02 recommended values.
#   Measurements unchanged vs v1 -> restage only (no re-simulation).
# v3 (2026-11-17, after Codex task-03 A8): hysteresis on the FILTERED stage + "still away" (half thresholds);
#   StageFilter HOLD 6, UNRESOLVED inherited <= 16 steps.
# v4 (2026-11-17, after Codex task-04): filter forgets the old stage after the UNRESOLVED limit; release
#   hysteresis needs support (resting); released fallback = resting off-source, displaced (half thresholds),
#   slow, no gripper contact unless it was being carried (put-down).
# v5 (2026-11-17, user decision): mechanisms regress only on loss of progress (drawer/knob back below the
#   progress threshold); releasing the handle/knob inside PULL/ROTATE is an in-stage retry.
#   THRESHOLDS FROZEN by the user 2026-11-17 (values below). Any change -> new TRACE_VERSION + full relabel.

_OBJ = dict(kind="object", obj="obj", sequence=("GRASP", "LIFT", "PLACE"))
_OBJ2 = dict(kind="object", obj="obj", sequence=("GRASP", "PLACE"))

TASKS = {
    "OpenDrawer": dict(
        kind="pull", sequence=("GRASP", "PULL"), H=750, open_progress=0.01, engage_r=0.12
    ),  # v0 tag open01-eng12
    "TurnOffStove": dict(
        kind="rotate", sequence=("GRASP", "ROTATE"), H=750, rot_progress=0.10, engage_r=0.10
    ),  # rot10-eng10 (semantic choice)
    "PickPlaceDrawerToCounter": {
        **_OBJ,
        "H": 750,
        "place_check": "counter_any",
        "place_dz_min": 0.03,
        "lift_dz": 0.15,
        "away_xy": 0.30,
        "rest_v": 0.10,
    },  # lift15-away30-rest10
    "PickPlaceCounterToDrawer": {
        **_OBJ,
        "H": 750,
        "place_check": "inside_drawer",
        "place_dz_max": -0.05,
        "lift_dz": 0.10,
        "away_xy": 0.30,
        "rest_v": 0.05,
    },  # v2: lift10-away30-pdzmax05 (LIFT A6 .22)
    "PickPlaceCounterToMicrowave": {
        **_OBJ2,
        "H": 1000,
        "place_check": "container_in_microwave",
        "lift_dz": 0.15,
        "away_xy": 0.20,
        "rest_v": 0.05,
    },
    "CoffeeSetupMug": {
        **_OBJ,
        "H": 600,
        "place_check": "under_dispenser",
        "lift_dz": 0.15,
        "away_xy": 0.20,
        "rest_v": 0.10,
    },  # lift15-away20-rest10
    "CoffeeServeMug": {
        **_OBJ2,
        "H": 450,
        "place_check": "on_counter",
        "lift_dz": 0.06,
        "away_xy": 0.20,
        "rest_v": 0.10,
    },
}
