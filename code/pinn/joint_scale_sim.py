"""Scalable exploratory testbed; averaged-gait/FV and an explicit new packet profile.

This is not a bitwise extension of the frozen four-robot confirmation engine.
All policies share this engine, estimator, codec, resources and latent environment.
"""
from pathlib import Path
import sys,time,heapq,struct,hashlib
from types import SimpleNamespace
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'code/scripts'))
from mass_cleanup import MassPlant,MassConfig
from run_unified_v31 import WatchdogGait
from .joint_event_kernel import greedy,score,warmup

CODECS={'grant':struct.Struct('!BHHd'),'report':struct.Struct('!BHHdddddd'),'full':struct.Struct('!BHHddd'),'renew':struct.Struct('!BHHd')}
KINDS={'grant':1,'report':2,'full':3,'renew':4};IP=28

def blob(kind,i,epoch,t,values=()):return CODECS[kind].pack(KINDS[kind],i,epoch,t,*values)

class ScaledPlant(MassPlant):
    def __init__(self,n,L):
        self.n=n;self.L=L;self.cfg=MassConfig(grid=n,observer_grid=16);self.ds=L/n;axis=(np.arange(n)+.5)*self.ds;self.X,self.Y=np.meshgrid(axis,axis,indexing='ij')
    def initial(self):return 1.5*np.sin(np.pi*self.X/self.L)*np.sin(np.pi*self.Y/self.L)

def positions(N,L):
    side=int(np.ceil(np.sqrt(N)));a=np.linspace(.5,L-.5,side);p=np.array([(x,y,np.arctan2(L/2-y,L/2-x)) for x in a for y in a])[:N];return p

class Service:
    def __init__(self,B,T,delay):self.B=B;self.T=T;self.delay=delay;self.used={};self.end=0.;self.events=[];self.counter=0;self.trace=[];self.budget_deferrals=0;self.horizon_rejections=0
    def reserve(self,kind,i,epoch,earliest,gen,goal=None):
        bits=(CODECS[kind].size+IP)*8;t=np.ceil((max(self.end,earliest)-1e-10)/.05)*.05
        while True:
            n=int(np.floor(t+1e-9));t=max(t,float(n));end=t+bits/32000
            if self.used.get(n,0)+bits<=self.B and end<=n+1+1e-10:break
            self.budget_deferrals+=1;t=float(n+1)
        if t>=self.T or end>self.T or (kind in ('full','renew') and end+self.delay>=gen+3):
            self.horizon_rejections+=1;return None
        self.used[n]=self.used.get(n,0)+bits;self.end=end;row=dict(kind=kind,agent=int(i),epoch=int(epoch),start=t,end=end,arrival=np.ceil((end+self.delay-1e-10)/.05)*.05,generated=gen,bits=bits,goal=None if goal is None else np.asarray(goal).tolist(),emitted=False,delivered=False);return row
    def schedule(self,row,event):
        if row is None:return
        self.counter+=1;heapq.heappush(self.events,(row['start'],self.counter,event,row))
    def public(self):
        copy=Service(self.B,self.T,self.delay);copy.used=self.used.copy();copy.end=self.end;return copy
    def peek(self,t,report,command,renew,tau):
        # Header-only pessimistic reservation includes possible future payload; no private data.
        clone=Service(self.B,self.T,self.delay);clone.used=self.used.copy();clone.end=self.end;rd=cd=self.T+1
        if report>=0:
            a=clone.reserve('grant',report,0,t+.05,t)
            if a is not None:
                b=clone.reserve('report',report,0,a['arrival'],a['arrival']);rd=self.T+1 if b is None else b['arrival']-t
        if command>=0:
            a=clone.reserve('renew' if renew else 'full',command,1,t+.05,t);cd=self.T+1 if a is None else a['arrival']-t
        future=clone.reserve('full',0,1,t+tau+.05,t+tau);fd=self.T+1 if future is None else future['arrival']-(t+tau)
        return np.array([rd,cd,fd])

class Gateway:
    def __init__(self,N,L,loss,mode):
        self.N=N;self.L=L;self.loss=loss;self.mode=mode;self.plant=ScaledPlant(16,L);self.field=self.plant.initial();self.pose=positions(N,L);self.capacity=np.ones(N)*2;self.goal=self.pose[:,:2].copy();self.oldgoal=self.goal.copy();self.expiry=np.zeros(N);self.epoch=np.zeros(N,int);self.ack=np.zeros(N,int);self.age=np.zeros(N);self.arrived=[];self.history=[(0.,self.field.copy())];self.t=0.;self.variance=np.ones((16,16))*.04;self.last_consumed_arrival=-1.;self.version=0;self.last_poll=np.full(N,-100.);self.poll_pending_until=np.zeros(N);self.query=[]
    def assimilate(self,t):
        # All propagation and assimilation occurs inside the measured query.
        while self.t<t-1e-9:
            dt=min(.25,t-self.t);valid=self.t<self.expiry;d=self.goal-self.pose[:,:2];dist=np.linalg.norm(d,axis=1);step=np.minimum(dist,.259*dt)*valid;self.pose[:,:2]+=d/np.maximum(dist[:,None],1e-12)*step[:,None];self.field,_,_,self.capacity=self.plant.step(self.field,self.pose,self.capacity,dt);self.t+=dt
        self.variance+=.012*(t-self.history[-1][0]);self.age+=t-self.history[-1][0]
        for packet in self.arrived:
            assert packet['arrival']<=t+1e-9;self.last_consumed_arrival=max(self.last_consumed_arrival,packet['arrival']);kind,i,epoch,gen,x,y,yaw,z,cap=CODECS['report'].unpack(packet['payload']);assert kind==2
            past=max([h for h in self.history if h[0]<=gen+1e-9] or self.history[:1],key=lambda h:h[0])[1];mask=self.plant.masks([[x,y,yaw]])[0];pred=float(np.sum(mask*past)*self.plant.ds**2);k=np.exp(-((self.plant.X-x)**2+(self.plant.Y-y)**2)/(2*.6**2));den=float(np.sum(mask*k)*self.plant.ds**2);gain=.6*np.exp(-(t-gen)/3);self.field=np.maximum(0,self.field+gain*(z-pred)*k/max(den,1e-12));self.variance*=1-.5*k;self.pose[i]=[x,y,yaw];self.capacity[i]=cap;self.age[i]=t-gen;self.ack[i]=max(self.ack[i],epoch);self.poll_pending_until[i]=min(self.poll_pending_until[i],t)
        self.arrived.clear();self.history.append((t,self.field.copy()));self.history=[h for h in self.history if h[0]>=t-6]
    def choose(self,t,service,T):
        clock=time.process_time();wall=time.perf_counter();self.assimilate(t);coarse=self.field.copy();var=self.variance.copy();targets,gains=greedy(coarse,self.pose,self.capacity,self.goal,self.L);urgency=np.maximum(0,3-(self.expiry-t))*np.minimum(self.capacity/.12,1.);urgency[self.capacity<1e-6]=0.;j=int(np.argmax(urgency));k=int(np.argmax(gains));poll_order=np.argsort(-self.age,kind='stable');eligible=[int(i) for i in poll_order if t-self.last_poll[i]>max(1.,self.loss*3) and t>=self.poll_pending_until[i]]

        if self.mode in ('joint','separated'):
            def priority(i):
                cell=np.clip((self.pose[i,:2]/self.L*16).astype(int),0,15);return (T-t)*min(self.capacity[i],.48)*np.sqrt(var[cell[0],cell[1]])+.02*self.age[i]*int(self.ack[i]<self.epoch[i])
            eligible=sorted(eligible,key=lambda i:-priority(i))
        i=eligible[0] if eligible else -1;i2=eligible[1] if len(eligible)>1 else i
        renew=int(self.ack[j]>=self.epoch[j] and self.epoch[j]>0);tg=self.goal[j] if renew else targets[j]
        if self.mode=='periodic':
            j=int(round(t/.5)%self.N);i=j if t>=self.poll_pending_until[j] else -1;tg=targets[j];renew=int(np.array_equal(tg,self.goal[j]) and self.ack[j]>=self.epoch[j] and self.epoch[j]>0);actions=np.array([[i,j,*tg,renew,.5]],float)
        elif self.mode=='age':
            tg=targets[j];renew=int(np.array_equal(tg,self.goal[j]) and self.ack[j]>=self.epoch[j] and self.epoch[j]>0);actions=np.array([[i,j,*tg,renew,.5]],float)
        else:
            base=[[-1,-1,0,0,0], [i,-1,0,0,0],[-1,j,*tg,renew],[-1,k,*targets[k],0],[i,j,*tg,renew],[i,k,*targets[k],0],[i2,k,*targets[k],0]]
            actions=np.array([a+[tau] for a in base for tau in [.5,1.,2.]],float)
        delays=np.array([service.peek(t,int(a[0]),int(a[1]),bool(a[4]),a[5]) for a in actions]);values=score(coarse,self.pose,self.capacity,self.goal,np.maximum(self.expiry-t,0),var,actions,delays,self.L,T-t,self.loss,self.mode=='joint')
        if self.mode=='separated':
            # Independent uncertainty/age reporting is attached after command-only optimization.
            for n,a in enumerate(actions):
                if a[0]>=0:values[n]=np.inf
            best=int(np.argmin(values));selected=actions[best].copy();selected[0]=i
        else:best=int(np.argmin(values));selected=actions[best].copy()
        cpu=time.process_time()-clock;elapsed=time.perf_counter()-wall
        self.query.append(dict(at=t,cpu=cpu,wall=elapsed,action=selected.tolist(),candidate_count=len(actions),scores=[float(v) if np.isfinite(v) else None for v in values],max_arrival=self.last_consumed_arrival));return selected

def simulate(seed,case,mode):
    N=case['N'];L=case['L'];T=case['T'];dt=.05;started=time.process_time();warmup(N);plant=ScaledPlant(int(round(L/.125)),L);field=plant.initial();gateway=Gateway(N,L,case['loss'],mode);service=Service(case['B'],T,.04);swarm=WatchdogGait(positions(N,L),L,dt,.25,mode='avg',min_sep=.5);cap=np.ones(N)*2;collected=np.zeros(N);held=swarm.state[:,:2].copy();expiry=np.zeros(N);local_epoch=np.zeros(N,int);local_query=np.full(N,-1.);rng=np.random.default_rng(np.random.SeedSequence([seed,0x5A71]));centers=rng.uniform(.5,L-.5,(case.get('source_count',max(1,N//4)),2));source=np.zeros_like(field)
    for c in centers:source+=.35*np.exp(-((plant.X-c[0])**2+(plant.Y-c[1])**2)/(2*.25**2))
    setup=time.process_time()-started;mass=[];trajectories=[];capacities=[];velocities=[];valids=[];balances=[];packet_trace=[];events=[];sequence=0;nextq=0.;input_mass=0.;initial=plant.mass(field);expired_motion=0;bootstrap_bytes=0
    # Actual paid initialization packets of the common known initial state.
    # Physical task time starts after preparation; no source/collection is run during preparation.
    boot=Service(case['B'],200.,.04);startup=[];startup_ok=True
    for i in range(N):
        done=False
        for attempt in range(10):
            at=boot.end+.04;draw=np.random.default_rng(np.random.SeedSequence([seed,i,attempt,0xB007])).random(2)
            grant=boot.reserve('grant',i,0,at,at);grant['payload']=blob('grant',i,0,at);grant['emitted']=True;grant['delivered']=bool(draw[0]>=.1);startup.append(grant)
            if grant['delivered']:
                report=boot.reserve('report',i,0,grant['arrival'],grant['arrival']);z=float(np.sum(plant.masks([swarm.state[i]])[0]*field)*plant.ds**2);report['payload']=blob('report',i,0,grant['arrival'],(*swarm.state[i],z,cap[i]));report['emitted']=True;report['delivered']=bool(draw[1]>=.1);startup.append(report)
                if report['delivered']:done=True;break
        startup_ok &= done
    bootstrap_bytes=sum(p['bits']/8 for p in startup)
    assert startup_ok
    setup=time.process_time()-started

    def success(row):
        interrupted=case.get('outage',False) and .35*T<=row['start']<.50*T
        draw=np.random.default_rng(np.random.SeedSequence([seed,round(row['start']*1000),row['agent'],KINDS[row['kind']],row['epoch']])).random();return not interrupted and draw>=case['loss']
    for tick in range(int(round(T/dt))+1):
        t=tick*dt;mass.append(plant.mass(field));trajectories.append(swarm.state.copy());capacities.append(cap.copy());balances.append(mass[-1]+collected.sum()-initial-input_mass)
        if tick==round(T/dt):break
        while service.events and service.events[0][0]<=t+1e-9:
            at,seq,event,row=heapq.heappop(service.events)
            if event=='emit':
                row['emitted']=True;row['delivered']=success(row);packet_trace.append(row)
                if row['delivered']:
                    service.counter+=1;heapq.heappush(service.events,(row['arrival'],service.counter,'arrive',row))
            elif row['kind']=='grant':
                i=row['agent'];mask=plant.masks([swarm.state[i]])[0];z=float(np.sum(mask*field)*plant.ds**2);noise=np.random.default_rng(np.random.SeedSequence([seed,round(at*1000),i,0xB11])).normal(0,.015);report=row['report_reservation'];report['payload']=blob('report',i,int(local_epoch[i]),at,(*swarm.state[i],max(0,z+noise),cap[i]));service.schedule(report,'emit')
            elif row['kind']=='report':gateway.arrived.append(row)
            else:
                i=row['agent'];values=CODECS[row['kind']].unpack(row['payload']);epoch=values[2];gen=values[3]
                if t>=gen+3.-1e-9:continue
                if row['kind']=='full' and (epoch>local_epoch[i] or epoch==local_epoch[i] and gen>=local_query[i] and np.array_equal(values[4:6],held[i])):local_epoch[i]=epoch;local_query[i]=gen;held[i]=values[4:6];expiry[i]=gen+3.
                elif row['kind']=='renew' and epoch==local_epoch[i] and gen>=local_query[i]:local_query[i]=gen;expiry[i]=gen+3.
        if t>=nextq-1e-9:
            qc=time.process_time();qw=time.perf_counter();a=gateway.choose(t,service.public(),T);r=int(a[0]);j=int(a[1]);nextq=t+a[5]
            if r>=0:
                grant=service.reserve('grant',r,0,t+.05,t)
                if grant is not None:
                    report=service.reserve('report',r,0,grant['arrival'],grant['arrival'])
                    if report is not None:grant['report_reservation']=report;grant['payload']=blob('grant',r,0,t);service.schedule(grant,'emit');gateway.last_poll[r]=t;gateway.poll_pending_until[r]=report['arrival']+.5
            if j>=0:
                isrenew=bool(a[4]);same=np.array_equal(a[2:4],gateway.goal[j]);gateway.version+=1;epoch=int(gateway.epoch[j]) if (isrenew or same and gateway.epoch[j]>0) else gateway.version;kind='renew' if isrenew else 'full';row=service.reserve(kind,j,epoch,t+.05,t,a[2:4])
                if row is not None:
                    row['payload']=blob(kind,j,epoch,t,() if isrenew else a[2:4]);service.schedule(row,'emit');gateway.oldgoal[j]=gateway.goal[j].copy();gateway.goal[j]=a[2:4];gateway.expiry[j]=t+3.;gateway.epoch[j]=epoch
            gateway.query[-1]['cpu']=time.process_time()-qc;gateway.query[-1]['wall']=time.perf_counter()-qw
        delta=held-swarm.state[:,:2];distance=np.linalg.norm(delta,axis=1);valid=t<expiry;v=delta/np.maximum(distance[:,None],1e-12)*.259*np.minimum(1,distance[:,None]/.12);v[~valid]=0.;velocities.append(v.copy());valids.append(valid.copy());swarm.step(v,valid);expired_motion+=int(np.any(swarm.applied[~valid]!=0.))
        on=case.get('dynamic',True) and .2*T<=t<.75*T;src=source if on else None;velocity=(.03*np.sin(t/10),.02*np.cos(t/13)) if case.get('dynamic',True) else (0.,0.);field,_,removed,cap=plant.step(field,swarm.state,cap,dt,src,velocity);collected+=removed
        if src is not None:input_mass+=dt*plant.mass(src)
    windows={};wire_bytes=0;packets=[]
    for row in packet_trace:
        packet={k:v for k,v in row.items() if k not in ['report_reservation','payload']};packet['hex']=row['payload'].hex();assert row['bits']==8*(len(row['payload'])+28);n=int(np.floor(row['start']+1e-9));windows[n]=windows.get(n,0)+row['bits'];wire_bytes+=row['bits']/8;packets.append(packet)
    assert max(windows.values(),default=0)<=case['B'];assert min(field.ravel())>=-1e-10;assert max(abs(x) for x in balances)<1e-8;assert expired_motion==0
    trap=getattr(np,'trapezoid',np.trapz);A=float(trap(mass,dx=dt));metadata=dict(seed=seed,case=case,mode=mode,schema='joint-event-scalable-exploratory-v1',scope='Separate averaged-gait scaled FV testbed and new16-bit-agent wire profile; not original four-robot confirmation engine or field deployment.',metrics=dict(J=A+.0003*wire_bytes,A=A,terminal_mass=mass[-1],task_IP_bytes=wire_bytes,bootstrap_IP_bytes=bootstrap_bytes,charged_second_bits=windows,budget_deferrals=service.budget_deferrals,horizon_or_expiry_rejections=service.horizon_rejections,max_quota_fraction=max(windows.values(),default=0)/case['B'],mean_quota_fraction=sum(windows.values())/(int(T)*case['B']),mass_balance_max=max(abs(x) for x in balances),expired_nonzero_motion=expired_motion,setup_cpu=setup,queries=len(gateway.query),max_query_cpu_ms=max(x['cpu'] for x in gateway.query)*1000,max_query_wall_ms=max(x['wall'] for x in gateway.query)*1000),queries=gateway.query,packets=packets,startup_success=startup_ok,startup=[{**{k:v for k,v in p.items() if k!='payload'},'hex':p['payload'].hex()} for p in startup])
    metadata['qualified']=metadata['metrics']['max_query_cpu_ms']<=10 and metadata['metrics']['max_query_wall_ms']<=50
    return metadata,dict(masses=np.array(mass),trajs=np.array(trajectories),capacities=np.array(capacities),velocities=np.array(velocities),valid=np.array(valids),balances=np.array(balances),final_field=field)
