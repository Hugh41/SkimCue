"""Stop propulsion when the held command expires."""

import numpy as np

from run_wire_closed_loop import TimedGait


class WatchdogGait(TimedGait):
    """Invalidate before integration, including a currently running gait slot.

    Only propulsive commands are zeroed. Contact pushes still use original
    physics; this is no positional clamp or real motor-braking certification.
    """
    def step(self, v_des, valid):
        valid = np.asarray(valid, dtype=bool)
        v_des = np.array(v_des, copy=True)
        invalid = ~valid
        v_des[invalid] = 0.; self._prim[invalid] = 0; self._acc[invalid] = 0.
        self.cmd[invalid] = 0.; self.applied[invalid] = 0.
        result = super().step(v_des)
        assert np.all(self.applied[invalid] == 0.)
        return result
