"""Time physical motion and contact integration separately."""

import time

import robot_model as tm


class TimedGait(tm.RobotSwarm):
    """Separate controller scheduling from physical integration/contact work."""
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw); self.physical_cpu = 0.
    def _integrate(self):
        clock = time.process_time(); super()._integrate(); self.physical_cpu += time.process_time()-clock
    def _resolve_contacts(self):
        clock = time.process_time(); super()._resolve_contacts(); self.physical_cpu += time.process_time()-clock
