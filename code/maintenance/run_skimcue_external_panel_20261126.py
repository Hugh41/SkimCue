"""Frozen external comparison policies and numerical warmup."""

import run_skimcue_two_conditions_20261126 as cohort
import run_skimcue_tight_quota_20261126 as recipe
import run_scale_quota_20261126 as study
import numpy as np

OUT = study.R / "experiments" / "skimcue_external_panel_20261126"
CONDITIONS = ("N8_B1024", "N8_B1800")
ARMS = ("candidate", "pomcp256", "cao", "qmdp", "age")


def run_panel(seed, case, stage):
    from pinn import direct_planning_sim as direct, joint_scale_sim as engine
    from pinn.direct_planning_cached_20261124 import qmdp
    from pinn.skimcue_score_cache_20261126 import score_cached

    offset = (seed + CONDITIONS.index(case["name"])) % len(ARMS)
    order = ARMS[offset:] + ARMS[:offset]
    records = {}
    recipe.OUT = OUT / case["name"]
    for arm in order:
        if arm in ("candidate", "pomcp256", "cao"):
            recipe.ARMS = [arm]
            records[arm] = recipe.run(seed, case, stage)["records"][arm]
            continue
        folder = recipe.OUT / stage / "raw" / str(seed) / arm
        folder.mkdir(parents=True, exist_ok=False)
        prior = engine.Gateway, engine.score, direct.qmdp
        try:
            if arm == "qmdp":
                engine.Gateway = direct.PlanningGateway
                direct.qmdp = qmdp
            else:
                engine.score = score_cached
            records[arm] = study.run_arm(seed, case, arm, folder)
        finally:
            engine.Gateway, engine.score, direct.qmdp = prior
    return {"seed": seed, "case": case, "records": records}


def warm(cases):
    from pinn.direct_planning_cached_20261124 import qmdp

    cohort.warmup(cases)
    f, p, c = np.ones((16,16)), np.ones((8,3)), np.ones(8)
    a = np.array([[0.,1.,2.,2.,0.,1.],[-1.,-1.,0.,0.,0.,1.]])
    d = np.array([[.4,.2,.1],[1.,1.,.2]])
    qmdp(f,p,c,p[:,:2].copy(),c,f*.04,a,d,6.,60.,.1)
