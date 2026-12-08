"""Frozen mechanism comparison policies."""

from functools import partial

import run_scale_quota_20261126 as study

OUT = study.R / "experiments" / "skimcue_mechanism_panel_20261126"
CONDITIONS = ("N8_B1024", "N8_B1800", "N16_B1024")
ARMS = ("skimcue", "ask_type", "execution_delay_control", "separated", "periodic")


def run_group(seed, case, stage):
    from pinn import joint_scale_sim as engine
    from pinn.skimcue_mechanism_controls import ask_type_scores, execution_delay_control
    from pinn.skimcue_tight_quota_20261126 import score_tight

    offset = (seed + CONDITIONS.index(case["name"])) % len(ARMS)
    order = ARMS[offset:] + ARMS[:offset]
    scores = {
        "skimcue": score_tight,
        "ask_type": ask_type_scores,
        "execution_delay_control": execution_delay_control,
        "separated": partial(ask_type_scores, separated=True),
    }
    original = engine.score
    records = {}
    for arm in order:
        folder = OUT / stage / case["name"] / str(seed) / arm
        folder.mkdir(parents=True, exist_ok=False)
        try:
            engine.score = scores.get(arm, original)
            mode = "periodic" if arm == "periodic" else "joint"
            records[arm] = study.run_arm(seed, case, mode, folder)
        finally:
            engine.score = original
    return {"seed": seed, "case": case, "records": records}
