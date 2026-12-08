"""New namespace: original physical simulator unchanged, gateway swapped explicitly."""
import time
import numpy as np
from . import joint_event_sim as base
from .direct_planning_kernel import pomcp,qmdp,warmup_direct
OriginalGateway=base.Gateway

class PlanningGateway(OriginalGateway):
    configuration={'simulations':128,'exploration':.01}
    def __init__(self,N,L,loss,mode):
        super().__init__(N,L,loss,'joint');self.comparator=mode
    def choose(self,t,service,T):
        if self.comparator=='joint':return super().choose(t,service,T)
        clock=time.process_time();wall=time.perf_counter();self.assimilate(t)
        f=self.field.copy();var=self.variance.copy();targets,gains=base.greedy(f,self.pose,self.capacity,self.goal,self.L)
        urgency=np.maximum(0,3-(self.expiry-t))*np.minimum(self.capacity/.12,1.);urgency[self.capacity<1e-6]=0.;j=int(np.argmax(urgency));k=int(np.argmax(gains))
        eligible=[int(i) for i in np.argsort(-self.age,kind='stable') if t-self.last_poll[i]>max(1.,self.loss*3) and t>=self.poll_pending_until[i]]
        def priority(i):
            cell=np.clip((self.pose[i,:2]/self.L*16).astype(int),0,15)
            return (T-t)*min(self.capacity[i],.48)*np.sqrt(var[cell[0],cell[1]])+.02*self.age[i]*int(self.ack[i]<self.epoch[i])
        eligible=sorted(eligible,key=lambda i:-priority(i));i=eligible[0] if eligible else -1;i2=eligible[1] if len(eligible)>1 else i
        renew=int(self.ack[j]>=self.epoch[j] and self.epoch[j]>0);tg=self.goal[j] if renew else targets[j]
        bank=[[-1,-1,0,0,0],[i,-1,0,0,0],[-1,j,*tg,renew],[-1,k,*targets[k],0],[i,j,*tg,renew],[i,k,*targets[k],0],[i2,k,*targets[k],0]]
        actions=np.array([a+[tau] for a in bank for tau in [.5,1.,2.]],float)
        delays=np.array([service.peek(t,int(a[0]),int(a[1]),bool(a[4]),a[5]) for a in actions])
        args=(f,self.pose,self.capacity,self.goal,np.maximum(self.expiry-t,0.),var,actions,delays,self.L,T-t,self.loss)
        visits=None
        if self.comparator=='qmdp':best,values=qmdp(*args)
        elif self.comparator=='pomcp':best,values,visits=pomcp(*args,self.configuration['simulations'],self.configuration['exploration'],int(round(t*1000))+self.N*211)
        else:raise ValueError(self.comparator)
        selected=actions[best].copy();self.query.append(dict(at=t,cpu=time.process_time()-clock,wall=time.perf_counter()-wall,action=selected.tolist(),candidate_count=len(actions),scores=[float(v) if np.isfinite(v) else None for v in values],max_arrival=self.last_consumed_arrival,model_samples=self.configuration['simulations'] if visits is not None else 0,root_visits=None if visits is None else visits.tolist()))
        return selected

def simulate(seed,case,mode,configuration=None):
    start=time.process_time();warmup_direct(case['N']);warmup=time.process_time()-start
    PlanningGateway.configuration=configuration or {'simulations':128,'exploration':.01}
    old=base.Gateway
    try:
        base.Gateway=PlanningGateway;md,arrays=base.simulate(seed,case,mode)
    finally:base.Gateway=old
    md['direct_planning']=dict(method=mode,configuration=PlanningGateway.configuration,extra_setup_cpu=warmup,scope='POMCP/QMDP adapters: shared public reduced model, finite root bank, two-stage horizon, scalar-bin observation tree, same physical engine. Not Zhao/Cao reproductions or all-SOTA benchmark.')
    sums={}
    for q in md['queries']:
        n=int(np.floor(q['at']+1e-9));sums[n]=sums.get(n,0.)+q['cpu']*1000
    md['metrics']['max_query_cpu_fixed_second_ms']=max(sums.values(),default=0.)
    md['qualified']=md['qualified'] and md['metrics']['max_query_cpu_fixed_second_ms']<=20.
    return md,arrays
