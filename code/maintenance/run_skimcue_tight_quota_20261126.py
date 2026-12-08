"""Frozen SkimCue, cached planner, and scheduling adapters."""

import run_scale_quota_20261126 as study

OUT = study.R / "experiments" / "skimcue_tight_quota_20261126"
ARMS = ["candidate", "original", "pomcp128", "pomcp256", "cao"]


def run(seed,case,stage):
    import numpy as np
    from pinn import joint_scale_sim as engine, direct_planning_sim as direct
    from pinn.direct_planning_cached_20261124 import pomcp as cached_pomcp
    from pinn.cao_cleanup_20261126 import build_table, poll_choice
    from pinn.skimcue_score_cache_20261126 import score_cached
    from pinn.skimcue_tight_quota_20261126 import score_tight

    original_gateway,original_score=engine.Gateway,engine.score
    table=build_table(case['loss'])

    class CaoGateway(original_gateway):
        def choose(self,t,service,T):
            # Use the same downstream scorer with its bank restricted to controls.
            from time import process_time,perf_counter
            before,wall=process_time(),perf_counter()
            original=engine.score
            def command_scores(*args):
                values=score_cached(*args)
                values[args[6][:,0]>=0]=np.inf
                return values
            try:
                engine.score=command_scores
                action=super().choose(t,service,T)
            finally:
                engine.score=original
            agent,note=poll_choice(table,self,service,t,T)
            if agent>=0:
                action=np.array([agent,-1,0.,0.,0.,1.])
            self.query[-1].update(at=t,action=action.tolist(),cao=note,
                                  cpu=process_time()-before,wall=perf_counter()-wall)
            return action

    results={}
    for arm in (ARMS if seed%2==0 else ARMS[::-1]):
        folder=OUT/stage/'raw'/str(seed)/arm
        folder.mkdir(parents=True,exist_ok=False)
        old=direct.pomcp
        try:
            actual='joint'
            if arm=='candidate':
                engine.score=score_tight
            elif arm=='original':
                engine.score=score_cached
            elif arm=='cao':
                engine.Gateway=CaoGateway
            else:
                engine.Gateway=direct.PlanningGateway
                direct.pomcp=cached_pomcp
                direct.PlanningGateway.configuration=dict(simulations=int(arm[5:]),exploration=.01)
                actual='pomcp'
            results[arm]=study.run_arm(seed,case,actual,folder)
        finally:
            engine.Gateway,engine.score,direct.pomcp=original_gateway,original_score,old
    return dict(seed=seed,case=case,records=results)
