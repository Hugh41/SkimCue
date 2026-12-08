"""Reduced two-stage preposterior task scorer. Forecasts never read plant truth."""
import numpy as np
from numba import njit

@njit(cache=True)
def value_at(f,x,y,L):
    n=f.shape[0];a=min(n-1.,max(0.,x*n/L-.5));b=min(n-1.,max(0.,y*n/L-.5));i=int(a);j=int(b);ii=min(i+1,n-1);jj=min(j+1,n-1);u=a-i;v=b-j
    return f[i,j]*(1-u)*(1-v)+f[ii,j]*u*(1-v)+f[i,jj]*(1-u)*v+f[ii,jj]*u*v

@njit(cache=True)
def target_one(f,poses,cap,goals,L,i):
    old=min(.12,.12*value_at(f,goals[i,0],goals[i,1],L))*np.exp(-np.hypot(goals[i,0]-poses[i,0],goals[i,1]-poses[i,1])/(.259*6.));best=old;target=goals[i].copy()
    if cap[i]<=1e-9:return target,0.
    for choice in range(45):
        if choice<36:x=L*(choice//6+1)/7;y=L*(choice%6+1)/7
        else:
            k=choice-36;x=min(L-.25,max(.25,poses[i,0]+(k//3-1)*.5));y=min(L-.25,max(.25,poses[i,1]+(k%3-1)*.5))
        dist=np.hypot(x-poses[i,0],y-poses[i,1]);angle=abs((np.arctan2(y-poses[i,1],x-poses[i,0])-poses[i,2]+np.pi)%(2*np.pi)-np.pi) if dist>=.08 else 0.;v=min(.12,.12*value_at(f,x,y,L))*np.exp(-(dist/.259+angle/.4398229715)/6.)
        for j in range(len(poses)):
            if j!=i:v*=1-.35*np.exp(-((x-goals[j,0])**2+(y-goals[j,1])**2)/.5**2)
        if v>best:best=v;target[0]=x;target[1]=y
    return target,best-old

@njit(cache=True)
def greedy(f,poses,cap,goals,L):
    out=goals.copy();gain=np.zeros(len(poses))
    for i in range(len(poses)):out[i],gain[i]=target_one(f,poses,cap,goals,L,i)
    return out,gain

@njit(cache=True)
def propagate(f0,poses0,cap0,goals0,expires,L,duration):
    f=f0.copy();poses=poses0.copy();cap=cap0.copy();n=f.shape[0];h=L/n
    if duration<=1e-12:return 0.,f,poses,cap
    steps=max(1,int(np.ceil(duration/min(.5,.9*h*h/(4*.02)))));dt=duration/steps;burden=0.
    for step in range(steps):
        previous=f.sum()*h*h;t=step*dt
        for i in range(len(poses)):
            dx=goals0[i,0]-poses[i,0];dy=goals0[i,1]-poses[i,1];dist=np.hypot(dx,dy)
            if t<expires[i] and dist>.04:
                angle=(np.arctan2(dy,dx)-poses[i,2]+np.pi)%(2*np.pi)-np.pi;w=min(.4398229715,max(-.4398229715,angle/dt));speed=.259-abs(w)/.4398229715*(.259-.112);poses[i,2]+=w*dt;poses[i,0]=min(L-.25,max(.25,poses[i,0]+speed*np.cos(poses[i,2])*dt));poses[i,1]=min(L-.25,max(.25,poses[i,1]+speed*np.sin(poses[i,2])*dt))
        # Conservative no-flux diffusion, followed by capacity/rate-limited point collection.
        out=f.copy()
        for i in range(n-1):
            for j in range(n):
                flux=.02*dt/h**2*(f[i,j]-f[i+1,j]);out[i,j]-=flux;out[i+1,j]+=flux
        for i in range(n):
            for j in range(n-1):
                flux=.02*dt/h**2*(f[i,j]-f[i,j+1]);out[i,j]-=flux;out[i,j+1]+=flux
        f=out
        for i in range(len(poses)):
            a=min(n-1,max(0,int(poses[i,0]/h)));b=min(n-1,max(0,int(poses[i,1]/h)));removed=min(cap[i],.12*dt,.12*max(f[a,b],0.)*dt,max(f[a,b],0.)*h*h);cap[i]-=removed;f[a,b]-=removed/h**2
        burden+=.5*(previous+f.sum()*h*h)*dt
    return burden,f,poses,cap

@njit(cache=True)
def score(field,poses,cap,held,expires,variance,actions,delays,L,remaining,loss,recourse):
    # actions columns: report robot, command robot, target x/y, renewal, next query interval.
    M=len(actions);scores=np.zeros(M);n=field.shape[0];H=min(4.,remaining)
    for m in range(M):
        r=int(actions[m,0]);j=int(actions[m,1]);tau=min(H,actions[m,5])
        if (r>=0 and delays[m,0]>remaining) or (j>=0 and delays[m,1]>=min(3.,remaining)):
            scores[m]=np.inf;continue
        cost=(41.+(1-loss)*81. if r>=0 else 0.)+(41. if actions[m,4] else 57.)*(j>=0);total=0.
        public_goal=held.copy()
        if j>=0 and delays[m,1]<min(3.,tau):public_goal[j]=(1-loss)*actions[m,2:4]+loss*held[j]
        _,public_field,public_pose,public_cap=propagate(field,poses,cap,public_goal,expires,L,tau)
        for sign in [-1.,1.]:
            latent=field.copy()
            for x in range(n):
                for y in range(n):latent[x,y]=max(0.,latent[x,y]+sign*.25*np.sqrt(variance[x,y])*np.sin((x+.5)*np.pi/n)*np.sin(2*(y+.5)*np.pi/n))
            for applied in [0,1]:
                pc=(1-loss if applied else loss) if j>=0 else (1. if applied==0 else 0.)
                if pc==0:continue
                goal=held.copy();valid=expires.copy()
                if j>=0 and applied and delays[m,1]<min(3.,tau):goal[j,0]=actions[m,2];goal[j,1]=actions[m,3];valid[j]=3.
                # Delays reduce available command life; forecast postpones motion until service.
                lead=min(tau,delays[m,1]) if j>=0 and applied else 0.
                a,ff,pp,cc=propagate(latent,poses,cap,held,expires,L,lead)
                a2,ff,pp,cc=propagate(ff,pp,cc,goal,np.maximum(valid-lead,0.),L,tau-lead);a+=a2
                for got in [0,1]:
                    pr=((1-loss)**2 if got else 1-(1-loss)**2) if r>=0 and delays[m,0]<=tau else (1. if got==0 else 0.)
                    if pr==0:continue
                    # The future policy sees only the simulated arrived scalar report, not latent field.
                    post=public_field.copy()
                    if got:
                        innovation=value_at(latent,poses[r,0],poses[r,1],L)-value_at(field,poses[r,0],poses[r,1],L)
                        for x in range(n):
                            for y in range(n):post[x,y]=max(0.,post[x,y]+.6*innovation*np.exp(-(((x+.5)*L/n-poses[r,0])**2+((y+.5)*L/n-poses[r,1])**2)/(2*.6**2)))
                    future_goal=goal.copy();future_valid=np.maximum(valid-tau,0.);future_cost=0.
                    if recourse and H>tau+1e-9 and delays[m,2]<min(3.,H-tau):
                        k=r if got else int(np.argmax(np.maximum(0.,2-expires+tau)*np.minimum(public_cap/.12,1.)));target,gain=target_one(post,public_pose,public_cap,public_goal,L,k)
                        # A future control change is selected from posterior information alone.
                        if gain*(remaining-tau)>.0003*57.:
                            future_goal[k]=target;future_valid[k]=3.;future_cost=57.
                    for future_applied in [0,1]:
                        pf=(1-loss if future_applied else loss) if future_cost else (1. if future_applied==0 else 0.)
                        if pf==0:continue
                        fg=future_goal if future_applied else goal;fv=future_valid if future_applied else np.maximum(valid-tau,0.)
                        lead2=min(H-tau,delays[m,2]) if future_cost and future_applied else 0.
                        b,f2,p2,c2=propagate(ff,pp,cc,goal,np.maximum(valid-tau,0.),L,lead2)
                        b2,final,_,_=propagate(f2,p2,c2,fg,np.maximum(fv-lead2,0.),L,H-tau-lead2);b+=b2
                        total+=.5*pc*pr*pf*(a+b+final.sum()*(L/n)**2*max(0.,remaining-H)+.0003*future_cost)
        scores[m]=total+.0003*cost
    return scores

def warmup(N):
    f=np.ones((16,16));p=np.zeros((N,3));p[:,:2]=1.;greedy(f,p,np.ones(N)*2,p[:,:2].copy(),3.);score(f,p,np.ones(N)*2,p[:,:2].copy(),np.zeros(N),np.ones_like(f)*.1,np.array([[-1.,-1.,0.,0.,0.,1.]]),np.zeros((1,3)),3.,20.,.1,True)
