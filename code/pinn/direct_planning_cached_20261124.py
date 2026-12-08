"""Task adapters for POMCP (root sampling/UCT) and optimistic QMDP.

Both use the same reduced public FV predictor as OD-CECD. POMCP has a
2-decision horizon, discretized scalar observations and four leaf controls.
QMDP assumes the MODEL latent state is observed at the second decision.
No function accepts an evaluation plant state or real future delivery event.
"""
import numpy as np
from numba import njit
from .joint_event_kernel import propagate,greedy,value_at

@njit(cache=True)
def leaf_bank(f,p,c,held,expiry,L,report):
    targets,gains=greedy(f,p,c,held,L)
    urgent=np.argmax(np.maximum(0.,2-expiry)*np.minimum(c/.12,1.))
    best=np.argmax(gains)
    ids=np.array([-1,urgent,report if report>=0 else urgent,best])
    goals=np.zeros((4,2))
    for k in range(1,4):goals[k]=targets[ids[k]]
    return ids,goals

@njit(cache=True)
def finish(f,p,c,held,expiry,L,duration,remaining,agent,target,delay,applied):
    goal=held.copy();valid=expiry.copy();lead=0.;cost=0.
    if agent>=0 and delay<min(3.,duration):
        cost=.0003*57.
        if applied:goal[agent]=target;valid[agent]=3.;lead=min(duration,delay)
    a,ff,pp,cc=propagate(f,p,c,held,expiry,L,lead)
    b,ff,_,_=propagate(ff,pp,cc,goal,np.maximum(valid-lead,0.),L,duration-lead)
    return a+b+ff.sum()*(L/f.shape[0])**2*max(0.,remaining-duration)+cost

@njit(cache=True)
def prefixes(field,p,c,held,expiry,variance,action,delay,L,remaining,loss):
    H=min(4.,remaining);tau=min(H,action[5]);r=int(action[0]);j=int(action[1]);n=field.shape[0]
    public_goal=held.copy();public_expiry=expiry.copy()
    if j>=0 and delay[1]<min(3.,tau):public_goal[j]=(1-loss)*action[2:4]+loss*held[j]
    _,pf,pp,pc=propagate(field,p,c,public_goal,public_expiry,L,tau)
    fs=np.zeros((4,n,n));ps=np.zeros((4,len(p),3));cs=np.zeros((4,len(p)));gs=np.zeros((4,len(p),2));es=np.zeros((4,len(p)));burdens=np.zeros(4);probs=np.zeros(4)
    for sign_id in range(2):
        latent=field.copy();sign=2.*sign_id-1.
        for x in range(n):
            for y in range(n):latent[x,y]=max(0.,latent[x,y]+sign*.25*np.sqrt(variance[x,y])*np.sin((x+.5)*np.pi/n)*np.sin(2*(y+.5)*np.pi/n))
        for applied in range(2):
            ix=sign_id*2+applied;prob=(1-loss if applied else loss) if j>=0 else (1. if applied==0 else 0.);probs[ix]=.5*prob
            goal=held.copy();valid=expiry.copy()
            if j>=0 and applied and delay[1]<min(3.,tau):goal[j]=action[2:4];valid[j]=3.
            lead=min(tau,delay[1]) if j>=0 and applied else 0.
            a,ff,qq,cc=propagate(latent,p,c,held,expiry,L,lead)
            b,ff,qq,cc=propagate(ff,qq,cc,goal,np.maximum(valid-lead,0.),L,tau-lead)
            fs[ix]=ff;ps[ix]=qq;cs[ix]=cc;gs[ix]=goal;es[ix]=np.maximum(valid-tau,0.);burdens[ix]=a+b
    # Observation nodes depend only on an arrived scalar bin; no unreported
    # command-application flag or latent field is exposed to leaf actions.
    leaf_ids=np.zeros((3,4),np.int64);leaf_goals=np.zeros((3,4,2))
    can_report=r>=0 and delay[0]<=tau
    for obs in range(3):
        # Only no-arrival can be selected when report delivery precedes no leaf.
        # Unreachable observation-node arrays may differ; visited values/actions
        # and every RNG draw must remain unchanged.
        if obs>0 and not can_report:
            leaf_ids[obs]=leaf_ids[0];leaf_goals[obs]=leaf_goals[0]
            continue
        post=pf.copy()
        if obs>0 and r>=0:
            sign=-1. if obs==1 else 1.;x=p[r,0];y=p[r,1]
            cellx=min(n-1,max(0,int(x/L*n)));celly=min(n-1,max(0,int(y/L*n)))
            innovation=sign*.25*np.sqrt(variance[cellx,celly])*np.sin((cellx+.5)*np.pi/n)*np.sin(2*(celly+.5)*np.pi/n)
            # Labels encode the latent perturbation sign. If the report cannot
            # distinguish those signs, both scenarios must share one node.
            for a in range(n):
                for b in range(n):post[a,b]=max(0.,post[a,b]+.6*innovation*np.exp(-(((a+.5)*L/n-x)**2+((b+.5)*L/n-y)**2)/(2*.6**2)))
        ids,goals=leaf_bank(post,pp,pc,public_goal,np.maximum(public_expiry-tau,0.),L,r if obs>0 else -1)
        leaf_ids[obs]=ids;leaf_goals[obs]=goals
    can_report=r>=0 and delay[0]<=tau
    # If scalar perturbation is exactly zero, receipt reveals no sign.
    distinguish=False
    if can_report:
        x=p[r,0];y=p[r,1];perturbed=field.copy()
        for a in range(n):
            for b in range(n):perturbed[a,b]+=.25*np.sqrt(variance[a,b])*np.sin((a+.5)*np.pi/n)*np.sin(2*(b+.5)*np.pi/n)
        distinguish=abs(value_at(perturbed,x,y,L)-value_at(field,x,y,L))>1e-10
    rootcost=.0003*((41.+(1-loss)*81. if r>=0 else 0.)+(41. if action[4] else 57.)*(j>=0))
    return fs,ps,cs,gs,es,burdens,probs,leaf_ids,leaf_goals,can_report,distinguish,rootcost

@njit(cache=True)
def qmdp(field,p,c,held,expiry,var,actions,delays,L,remaining,loss):
    values=np.full(len(actions),np.inf);H=min(4.,remaining)
    for m in range(len(actions)):
        action=actions[m];r=int(action[0]);j=int(action[1]);tau=min(H,action[5]);d=delays[m]
        if (r>=0 and d[0]>remaining) or (j>=0 and d[1]>=min(3.,remaining)):continue
        fs,ps,cs,gs,es,a,probs,_,_,_,_,cost=prefixes(field,p,c,held,expiry,var,action,d,L,remaining,loss)
        total=cost
        for ix in range(4):
            if probs[ix]==0:continue
            # Canonical QMDP optimism: fully observed MODEL state next step.
            ids,goals=leaf_bank(fs[ix],ps[ix],cs[ix],gs[ix],es[ix],L,r)
            best=np.inf
            for k in range(4):
                value=0.
                for applied in range(2):
                    prob=(1-loss if applied else loss) if ids[k]>=0 else (1. if applied==0 else 0.)
                    value+=prob*finish(fs[ix],ps[ix],cs[ix],gs[ix],es[ix],L,H-tau,remaining-tau,ids[k],goals[k],d[2],applied)
                best=min(best,value)
            total+=probs[ix]*(a[ix]+best)
        values[m]=total
    return int(np.argmin(values)),values

@njit(cache=True)
def pomcp(field,p,c,held,expiry,var,actions,delays,L,remaining,loss,simulations,exploration,random_seed):
    np.random.seed(random_seed);M=len(actions);H=min(4.,remaining);norm=max(1.,field.sum()*(L/field.shape[0])**2*remaining)
    # All roots share the same public prior and the same finite action bank.
    valid=np.ones(M,np.bool_);root_count=np.zeros(M);root_mean=np.zeros(M);child_count=np.zeros((M,3,4));child_mean=np.zeros((M,3,4))
    # Cached prefix outcomes are generated solely from the public model.
    n=field.shape[0];N=len(p);allf=np.zeros((M,4,n,n));allp=np.zeros((M,4,N,3));allc=np.zeros((M,4,N));allg=np.zeros((M,4,N,2));alle=np.zeros((M,4,N));aa=np.zeros((M,4));prob=np.zeros((M,4));ids=np.zeros((M,3,4),np.int64);goals=np.zeros((M,3,4,2));reports=np.zeros(M,np.bool_);different=np.zeros(M,np.bool_);cost=np.zeros(M)
    for m in range(M):
        r=int(actions[m,0]);j=int(actions[m,1]);d=delays[m]
        if (r>=0 and d[0]>remaining) or (j>=0 and d[1]>=min(3.,remaining)):valid[m]=False;continue
        f1,p1,c1,g1,e1,b1,w1,i1,t1,can,diff,price=prefixes(field,p,c,held,expiry,var,actions[m],d,L,remaining,loss)
        allf[m]=f1;allp[m]=p1;allc[m]=c1;allg[m]=g1;alle[m]=e1;aa[m]=b1;prob[m]=w1;ids[m]=i1;goals[m]=t1;reports[m]=can;different[m]=diff;cost[m]=price
    for sim in range(simulations):
        m=-1;best=-np.inf
        for k in range(M):
            if not valid[k]:continue
            ucb=1e100-k if root_count[k]==0 else -root_mean[k]/norm+exploration*np.sqrt(np.log(sim+1.)/root_count[k])
            if ucb>best:best=ucb;m=k
        if m<0:break
        draw=np.random.random();cum=0.;ix=3
        for k in range(4):
            cum+=prob[m,k]
            if draw<cum:ix=k;break
        got=reports[m] and np.random.random()<(1-loss)**2
        obs=(1+ix//2 if different[m] else 1) if got else 0
        count=child_count[m,obs].sum();kbest=0;best=-np.inf
        for k in range(4):
            ucb=1e100-k if child_count[m,obs,k]==0 else -child_mean[m,obs,k]/norm+exploration*np.sqrt(np.log(count+1.)/child_count[m,obs,k])
            if ucb>best:best=ucb;kbest=k
        tau=min(H,actions[m,5]);applied=np.random.random()>=loss
        future=finish(allf[m,ix],allp[m,ix],allc[m,ix],allg[m,ix],alle[m,ix],L,H-tau,remaining-tau,ids[m,obs,kbest],goals[m,obs,kbest],delays[m,2],applied)
        value=aa[m,ix]+future+cost[m]
        root_count[m]+=1;root_mean[m]+=(value-root_mean[m])/root_count[m]
        child_count[m,obs,kbest]+=1;child_mean[m,obs,kbest]+=(future-child_mean[m,obs,kbest])/child_count[m,obs,kbest]
    values=np.full(M,np.inf)
    for m in range(M):
        if root_count[m]>0:values[m]=root_mean[m]
    return int(np.argmin(values)),values,root_count

def warmup_direct(N):
    f=np.ones((16,16));p=np.zeros((N,3));p[:,:2]=1.;a=np.array([[-1.,-1.,0.,0.,0.,1.],[0.,0.,1.5,1.5,0.,1.]])
    args=(f,p,np.ones(N)*2,p[:,:2].copy(),np.ones(N),f*.04,a,np.ones((2,3))*.1,3.,20.,.1)
    qmdp(*args);pomcp(*args,32,.01,17)
