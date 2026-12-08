"""Local query cache for the original numerical decision rule."""
import numpy as np
from numba import njit
from .joint_event_kernel import propagate, target_one, value_at


@njit(cache=True)
def score_cached(field,poses,cap,held,expires,variance,actions,delays,L,remaining,loss,recourse):
    # actions columns: report robot, command robot, target x/y, renewal, next query interval.
    M=len(actions);scores=np.zeros(M);n=field.shape[0];H=min(4.,remaining)
    # Both perturbations depend only on this query, not on the candidate.
    latent_fields=np.empty((2,n,n))
    for sign_index,sign in enumerate((-1.,1.)):
        for x in range(n):
            for y in range(n):
                latent_fields[sign_index,x,y]=max(0.,field[x,y]+sign*.25*np.sqrt(variance[x,y])*np.sin((x+.5)*np.pi/n)*np.sin(2*(y+.5)*np.pi/n))
    for m in range(M):
        r=int(actions[m,0]);j=int(actions[m,1]);tau=min(H,actions[m,5])
        if (r>=0 and delays[m,0]>remaining) or (j>=0 and delays[m,1]>=min(3.,remaining)):
            scores[m]=np.inf;continue
        cost=(41.+(1-loss)*81. if r>=0 else 0.)+(41. if actions[m,4] else 57.)*(j>=0);total=0.
        public_goal=held.copy()
        if j>=0 and delays[m,1]<min(3.,tau):public_goal[j]=(1-loss)*actions[m,2:4]+loss*held[j]
        _,public_field,public_pose,public_cap=propagate(field,poses,cap,public_goal,expires,L,tau)
        # No arrival uses one public recourse across signs. An arrived
        # report uses its sign-specific update. Neither uses hidden application.
        known=np.zeros(3,dtype=np.bool_)
        recipient=np.zeros(3,dtype=np.int64)
        cached_gain=np.zeros(3)
        cached_target=np.zeros((3,2))
        for sign_index in range(2):
            latent=latent_fields[sign_index]
            for applied in [0,1]:
                pc=(1-loss if applied else loss) if j>=0 else (1. if applied==0 else 0.)
                if pc==0:continue
                goal=held.copy();valid=expires.copy()
                if j>=0 and applied and delays[m,1]<min(3.,tau):goal[j,0]=actions[m,2];goal[j,1]=actions[m,3];valid[j]=3.
                # Delays reduce available command life; forecast postpones motion until service.
                lead=min(tau,delays[m,1]) if j>=0 and applied else 0.
                a,ff,pp,cc=propagate(latent,poses,cap,held,expires,L,lead)
                a2,ff,pp,cc=propagate(ff,pp,cc,goal,np.maximum(valid-lead,0.),L,tau-lead);a+=a2
                hold_ready=False
                hold_burden=0.
                hold_final_sum=0.
                for got in [0,1]:
                    pr=((1-loss)**2 if got else 1-(1-loss)**2) if r>=0 and delays[m,0]<=tau else (1. if got==0 else 0.)
                    if pr==0:continue
                    future_goal=goal.copy();future_valid=np.maximum(valid-tau,0.);future_cost=0.
                    if recourse and H>tau+1e-9 and delays[m,2]<min(3.,H-tau):
                        slot=sign_index+1 if got else 0
                        if not known[slot]:
                            post=public_field.copy()
                            if got:
                                innovation=value_at(latent,poses[r,0],poses[r,1],L)-value_at(field,poses[r,0],poses[r,1],L)
                                for x in range(n):
                                    for y in range(n):post[x,y]=max(0.,post[x,y]+.6*innovation*np.exp(-(((x+.5)*L/n-poses[r,0])**2+((y+.5)*L/n-poses[r,1])**2)/(2*.6**2)))
                            k=r if got else int(np.argmax(np.maximum(0.,2-expires+tau)*np.minimum(public_cap/.12,1.)))
                            target,gain=target_one(post,public_pose,public_cap,public_goal,L,k)
                            recipient[slot]=k;cached_gain[slot]=gain;cached_target[slot]=target
                            known[slot]=True
                        if cached_gain[slot]*(remaining-tau)>.0003*57.:
                            k=recipient[slot];future_goal[k]=cached_target[slot];future_valid[k]=3.;future_cost=57.
                    for future_applied in [0,1]:
                        pf=(1-loss if future_applied else loss) if future_cost else (1. if future_applied==0 else 0.)
                        if pf==0:continue
                        if not future_applied and hold_ready:
                            b=hold_burden
                            terminal_sum=hold_final_sum
                        else:
                            fg=future_goal if future_applied else goal;fv=future_valid if future_applied else np.maximum(valid-tau,0.)
                            lead2=min(H-tau,delays[m,2]) if future_cost and future_applied else 0.
                            b,f2,p2,c2=propagate(ff,pp,cc,goal,np.maximum(valid-tau,0.),L,lead2)
                            b2,final,_,_=propagate(f2,p2,c2,fg,np.maximum(fv-lead2,0.),L,H-tau-lead2);b+=b2
                            terminal_sum=final.sum()
                            if not future_applied:
                                hold_ready=True
                                hold_burden=b
                                hold_final_sum=terminal_sum
                        # Preserve the original scenario weights and reduction order.
                        total+=.5*pc*pr*pf*(a+b+terminal_sum*(L/n)**2*max(0.,remaining-H)+.0003*future_cost)
        scores[m]=total+.0003*cost
    return scores
