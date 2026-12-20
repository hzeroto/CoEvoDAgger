"""Primitive sequences and thresholds for live stage tracking."""

TRACE_VERSION = "stagegt-trace-v5"

_OBJ = dict(kind="object", obj="obj", sequence=("GRASP", "LIFT", "PLACE"))
_OBJ2 = dict(kind="object", obj="obj", sequence=("GRASP", "PLACE"))

TASKS = {
    "OpenDrawer": dict(kind="pull", sequence=("GRASP", "PULL"), H=750,
                       open_progress=0.01, engage_r=0.12),                      # v0 tag open01-eng12
    "TurnOffStove": dict(kind="rotate", sequence=("GRASP", "ROTATE"), H=750,
                         rot_progress=0.10, engage_r=0.10),                     # rot10-eng10 (semantic choice)
    "PickPlaceDrawerToCounter": {**_OBJ, "H": 750, "place_check": "counter_any", "place_dz_min": 0.03,
                                 "lift_dz": 0.15, "away_xy": 0.30, "rest_v": 0.10},   # lift15-away30-rest10
    "PickPlaceCounterToDrawer": {**_OBJ, "H": 750, "place_check": "inside_drawer", "place_dz_max": -0.05,
                                 "lift_dz": 0.10, "away_xy": 0.30, "rest_v": 0.05},   # v2: lift10-away30-pdzmax05 (LIFT A6 .22)
    "PickPlaceCounterToMicrowave": {**_OBJ2, "H": 1000, "place_check": "container_in_microwave",
                                    "lift_dz": 0.15, "away_xy": 0.20, "rest_v": 0.05},
    "CoffeeSetupMug": {**_OBJ, "H": 600, "place_check": "under_dispenser",
                       "lift_dz": 0.15, "away_xy": 0.20, "rest_v": 0.10},       # lift15-away20-rest10
    "CoffeeServeMug": {**_OBJ2, "H": 450, "place_check": "on_counter",
                       "lift_dz": 0.06, "away_xy": 0.20, "rest_v": 0.10},
}

SHORT = {"OpenDrawer": "od", "TurnOffStove": "tos", "PickPlaceDrawerToCounter": "ppdc",
         "PickPlaceCounterToDrawer": "ppcd", "PickPlaceCounterToMicrowave": "ppcm",
         "CoffeeSetupMug": "csm", "CoffeeServeMug": "cserve"}
