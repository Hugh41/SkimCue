"""Numerical warmup shared by the registered comparisons."""

import numpy as np


def warmup(cases):
    from pinn.joint_event_kernel import warmup as warmup_kernel
    from pinn.skimcue_score_cache_20261126 import score_cached
    from pinn.skimcue_tight_quota_20261126 import score_tight
    from pinn.direct_planning_cached_20261124 import pomcp

    actions = np.array([[0., 1., 2., 2., 0., 1.], [-1., -1., 0., 0., 0., 1.]])
    delay = np.array([[.4, .2, .1], [1., 1., .2]])
    for n in sorted({case["N"] for case in cases}):
        warmup_kernel(n)
        field, pose, capacity = np.ones((16, 16)), np.ones((n, 3)), np.ones(n)
        args = (field, pose, capacity, pose[:, :2].copy(), capacity, field*.04,
                actions, delay, 6., 60., .1)
        score_cached(*args, True)
        score_tight(*args, True)
        pomcp(*args, 256, .01, 10)
