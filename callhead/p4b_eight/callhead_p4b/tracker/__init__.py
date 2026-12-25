from .primitives12 import Tracker12 as _Tracker12


class Tracker12(_Tracker12):
    """Use the v1.3 held-v5 stage semantics frozen for the Arm21 cohort."""

    def __init__(self, task, held_rule="v5"):
        if held_rule != "v5":
            raise ValueError("The Arm21 ensemble was trained with held_rule=v5")
        super().__init__(task, held_rule="v5")


__all__ = ["Tracker12"]
