"""Run the coastal demonstration from live native vessel poses."""

import csv
import heapq
import json
import math
import os
from pathlib import Path
import sys

from controller import Supervisor
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from navigation import course_to_targets, hull_clearance, differential_request

ROOT = Path(__file__).resolve().parents[2]
REPO = Path(os.environ.get("SKIMCUE_REPO", ROOT.parent))
sys.path.insert(0, str(REPO / "code"))
from pinn import joint_scale_sim as engine
from pinn.skimcue_mechanism_controls import ask_type_scores
from pinn.skimcue_tight_quota_20261126 import score_tight

PHYSICS_MS = 10
PLANT_MS = 50
LIFETIME = 3.0
HORIZON = 60
EXTENT = 6
COUNT = 8
QUOTA = 1024
LOSS = .1
CAPTURE_TIMES = (0, 15, 30, 45, 60)
RNG_DOMAIN = 0x5A71


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def vessel_states(vessels):
    orientations = [np.array(vessel.getOrientation()).reshape(3, 3) for vessel in vessels]
    positions = np.array([vessel.getPosition() for vessel in vessels])
    headings = np.array([math.atan2(o[1, 0], o[0, 0]) for o in orientations])
    return positions, headings, orientations


def update_actuators(vessels, state, targets, active, speeds, current, *, validity=None):
    positions, heading, orientations = state
    thrust_by_vessel=[]
    velocities=np.asarray([vessel.getVelocity() for vessel in vessels])
    course, surge, distance, clearance = course_to_targets(positions[:, :2], velocities[:, :2], targets, heading, EXTENT)
    for i, (vessel, rot) in enumerate(zip(vessels, orientations)):
        velocity = velocities[i]
        body = rot.T @ (np.array(velocity[:3]) - [*current, 0])
        drag = -(np.array([3.1, 9.4]) * body[:2] + np.array([13.5, 28.0]) * abs(body[:2]) * body[:2])
        vessel.addForce([*map(float, drag), 0], True)
        yaw_speed = float(velocity[5])
        vessel.addTorque([0, 0, -(1.05 + .35 * abs(yaw_speed)) * yaw_speed], False)

        surge_speed = float(np.dot(rot[:2,0], velocity[:2]))
        demand, turning = differential_request(course[i], heading[i], velocity[:2],
                                               surge_speed, yaw_speed, surge[i], distance[i],
                                               validity[i] if validity is not None else math.inf)
        desired = np.sign(demand)*np.sqrt(abs(demand)/.006) if active[i] else np.zeros(2)
        speeds[i] += -math.expm1(-PHYSICS_MS / 1000 / .18) * (desired - speeds[i])
        thrust = .006 * speeds[i] * abs(speeds[i]) if active[i] else np.zeros(2)
        # Limit residual surge while spinning or yielding. Drop reverse thrust
        # as the forward motion stops so braking cannot establish sternway.
        common = thrust.mean()
        if common > 0 and (turning or clearance[i] < 1.55):
            thrust -= common
        elif common < 0 and surge_speed < .026:
            thrust -= common
        thrust_by_vessel.append(thrust.tolist())
        for side, force in zip((.132, -.132), thrust):
            vessel.addForceWithOffset([float(force), 0, 0], [-.31, side, -.036], True)
    return np.array(thrust_by_vessel)


class Mission:
    def __init__(self, supervisor, method, index, *, vessels=None, horizon=HORIZON, quota=QUOTA):
        self.sim = supervisor
        self.index = index
        self.method = method
        engine.score = score_tight if method == "skimcue" else ask_type_scores
        self.vessels = vessels if vessels is not None else [
            supervisor.getFromDef(f"VESSEL_{i}") for i in range(COUNT)]
        count = len(self.vessels)
        self.horizon, self.quota = horizon, quota
        engine.warmup(count)
        self.plant = engine.ScaledPlant(48, EXTENT)
        self.field = self.plant.initial()
        position, heading, _ = vessel_states(self.vessels)
        self.held = position[:, :2].copy()
        self.expiry = np.zeros(count)
        self.versions = np.zeros(count, dtype=int)
        self.last_update = np.full(count, -1.)
        self.cap = np.full(count, 2.)
        self.speeds = np.zeros((count, 2))
        self.gateway = engine.Gateway(count, EXTENT, LOSS, "joint")
        self.gateway.pose[:] = np.column_stack((position[:, :2], heading))
        self.wire = engine.Service(quota, horizon, .04)
        rng = np.random.default_rng(np.random.SeedSequence([index, RNG_DOMAIN]))
        self.centers = rng.uniform(.5, EXTENT-.5, (2, 2))
        self.source = sum(.35 * np.exp(-((self.plant.X-x)**2 + (self.plant.Y-y)**2) / (2*.25**2))
                          for x, y in self.centers)
        self.next_query = 0.
        self.queries = []
        self.events = []
        self.packets = []
        self.rows = []
        self.motion = []
        self.heading_log = []
        self.initial = self.plant.mass(self.field)
        self.injected = 0.
        self.closest = float("inf")
        self.overlap_steps = 0

    def event_rng(self, at, *identity):
        return np.random.default_rng(np.random.SeedSequence([self.index, round(at*1000), *identity]))

    def receive_report(self, packet):
        self.gateway.arrived.append(packet)

    def active_source(self, start):
        return self.source if 12<=start<45-1e-9 else None

    def handle_arrivals(self, t, footprints):
        while self.wire.events and self.wire.events[0][0] <= t+1e-9:
            at, _, event, packet = heapq.heappop(self.wire.events)
            i, kind = packet["agent"], packet["kind"]
            if event == "emit":
                draw = self.event_rng(at, i, engine.KINDS[kind], packet["epoch"]).random()
                delivered = bool(draw >= LOSS)
                self.packets.append(dict(kind=kind, agent=i, generated=packet["generated"],
                    emission=at, serialization_end=packet["end"], arrival=packet["arrival"] if delivered else None,
                    bytes=packet["bits"]//8, status="delivered" if delivered else "erased"))
                if packet.get("diagnostic"):
                    self.packets[-1].update(diagnostic=True, payload=packet["payload"].hex())
                self.events.append(dict(time=at, kind=kind, state="emitted" if delivered else "erased", agent=i))
                if delivered:
                    self.wire.counter += 1
                    heapq.heappush(self.wire.events, (packet["arrival"],self.wire.counter,"arrive",packet))
                continue
            self.events.append(dict(time=at, kind=kind, state="arrived", agent=i))
            if kind == "grant":
                report = packet["report_reservation"]
                z = self.plant.mass(self.plant.masks(footprints[i:i+1])[0]*self.field)
                noise = self.event_rng(at,i,0xB11).normal(0,.015)
                report["payload"] = engine.blob("report",i,int(self.versions[i]),at,
                                            (*self.gateway_pose[i],max(0,z+noise),self.cap[i]))
                self.wire.schedule(report,"emit")
            elif kind == "report":
                self.receive_report(packet)
            else:
                values = engine.CODECS[kind].unpack(packet["payload"])
                version, generated = values[2:4]
                matched = version == self.versions[i] and generated >= self.last_update[i]
                full = kind == "full" and (version > self.versions[i] or
                                           matched and np.array_equal(values[4:6],self.held[i]))
                if t < generated+LIFETIME-1e-9 and (full or kind == "renew" and matched):
                    if full:
                        self.held[i] = values[4:6]
                        self.versions[i] = version
                    self.last_update[i] = generated
                    self.expiry[i] = generated+LIFETIME
                    self.events.append(dict(time=at,kind=kind,state="applied",agent=i,
                                            valid_until=float(self.expiry[i])))

    def query(self,t):
        action = self.gateway.choose(t,self.wire.public(),self.horizon)
        self.execute_action(t,action)

    def request_report(self,t,r,*,diagnostic=False):
        grant=self.wire.reserve("grant",r,0,t+.05,t)
        if grant is None:
            return False
        report=self.wire.reserve("report",r,0,grant["arrival"],grant["arrival"])
        if report is None:
            return False
        grant.update(report_reservation=report,payload=engine.blob("grant",r,0,t))
        if diagnostic:
            grant["diagnostic"]=report["diagnostic"]=True
        self.wire.schedule(grant,"emit")
        self.gateway.last_poll[r]=t
        self.gateway.poll_pending_until[r]=report["arrival"]+.5
        return True

    def execute_action(self,t,action):
        gateway = self.gateway
        r,j = int(action[0]),int(action[1])
        self.next_query = t + action[5]
        self.queries.append(dict(time=t,report=r,command=j,target=action[2:4].tolist(),
                                 renew=bool(action[4]),next_query=float(self.next_query)))
        self.events.append(dict(time=t,kind="query",state="gateway",agent=-1))
        # Service initiation is on the same 50 ms grid as the public numerical model.
        if r>=0:
            self.request_report(t,r)
        if j>=0:
            renewing=bool(action[4])
            target=action[2:4]
            same=np.array_equal(target,gateway.goal[j])
            gateway.version+=1
            version=int(gateway.epoch[j]) if renewing or same and gateway.epoch[j]>0 else gateway.version
            kind="renew" if renewing else "full"
            packet=self.wire.reserve(kind,j,version,t+.05,t,target)
            if packet is not None:
                packet["payload"]=engine.blob(kind,j,version,t,() if renewing else target)
                self.wire.schedule(packet,"emit")
                gateway.oldgoal[j]=gateway.goal[j].copy()
                gateway.goal[j]=target
                gateway.expiry[j]=t+LIFETIME
                gateway.epoch[j]=version

    def advance(self, tick, state):
        t=tick*PHYSICS_MS/1000
        positions,heading,_=state
        clearance, overlaps = hull_clearance(positions[:, :2],heading)
        self.closest = min(self.closest,clearance)
        self.overlap_steps += int(overlaps>0)
        self.gateway_pose=np.column_stack((positions[:,:2],heading))
        intakes=self.gateway_pose.copy()
        intakes[:,0]+=.28*np.cos(heading)
        intakes[:,1]+=.28*np.sin(heading)
        current=(.03*np.sin(t/10),.02*np.cos(t/13))
        if tick % (PLANT_MS//PHYSICS_MS)==0:
            if tick:
                source=self.active_source(t-.05)
                self.field,_,_,self.cap=self.plant.step(self.field,intakes,self.cap,.05,source,current)
                if source is not None:
                    self.injected+=.05*self.plant.mass(source)
            self.handle_arrivals(t,intakes)
            if t<self.horizon and t>=self.next_query-1e-9:
                self.query(t)
            mass=self.plant.mass(self.field)
            self.rows.append(dict(time_s=t, mass=mass, collected=float(2*len(self.vessels)-self.cap.sum()),
                                  injected=self.injected,
                                  active=int(np.count_nonzero((t<self.expiry-1e-9)&(self.cap>1e-9))),
                                  task_bytes=sum(p["bytes"] for p in self.packets)))
        for i in np.flatnonzero((self.expiry>0)&(abs(t-self.expiry)<1e-8)):
            self.events.append(dict(time=t,kind="expiry",state="thrust_disabled",agent=int(i)))
        if t<self.horizon:
            enabled=(t<self.expiry-1e-9)&(self.cap>1e-9)
            log_heading(self.heading_log,t,self.vessels,heading,enabled)
            thrust=update_actuators(self.vessels,state,self.held,enabled,self.speeds,current,validity=self.expiry-t)
            assert np.all(thrust[~enabled]==0.)
            if tick % (PLANT_MS//PHYSICS_MS)==0:
                for i, xyz in enumerate(positions):
                    self.motion.append((t,i,*xyz,heading[i],self.cap[i],self.expiry[i],
                                        int(enabled[i]),*self.speeds[i],*thrust[i]))

    def write(self, output):
        mass=self.rows[-1]["mass"]
        balance=mass+self.rows[-1]["collected"]-self.initial-self.injected
        increments = zip(self.rows[:-1],self.rows[1:])
        burden = math.fsum((right["time_s"]-left["time_s"])*(right["mass"]+left["mass"])/2
                           for left,right in increments)
        assert abs(balance)<1e-8 and np.min(self.field)>=0 and np.min(self.cap)>=0
        windows={}
        end=0.
        for p in self.packets:
            window=int(math.floor(p["emission"]+1e-9))
            windows[window]=windows.get(window,0)+8*p["bytes"]
            assert p["emission"] >= end-1e-9 and p["serialization_end"] <= window+1+1e-9
            assert abs(p["serialization_end"]-p["emission"]-8*p["bytes"]/32000)<1e-9
            if p["arrival"] is not None:
                expected=math.ceil((p["serialization_end"]+.04-1e-10)/.05)*.05
                assert abs(p["arrival"]-expected)<1e-9
            end=p["serialization_end"]
        assert max(windows.values(),default=0)<=self.quota
        for event in self.events:
            if event["state"]=="applied":
                assert event["time"]<event["valid_until"]-1e-9
        with (output/"trace.csv").open("w",newline="") as fp:
            writer=csv.DictWriter(fp,list(self.rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
        with (output/"motion.csv").open("w",newline="") as fp:
            writer=csv.writer(fp,lineterminator="\n")
            writer.writerow(("time_s","vessel","x_m","y_m","z_m","heading_rad","capacity",
                             "valid_until","enabled","port_rad_s","starboard_rad_s","port_N","starboard_N"))
            writer.writerows(self.motion)
        write_heading(output,self.heading_log)
        (output/"events.json").write_text(json.dumps(dict(packets=self.packets,events=self.events,
                                                     queries=self.queries,charged_bits=windows),indent=2)+"\n")
        (output/"summary.json").write_text(json.dumps(dict(method=self.method, trial_index=self.index,
            source_centers=self.centers.tolist(), initial_mass=self.initial,terminal_mass=mass,
            collected=self.rows[-1]["collected"],released=self.injected,balance_error=balance,
            cumulative_burden=burden,minimum_center_spacing_m=self.closest,
            projected_hull_overlap_steps=self.overlap_steps,
            task_bytes=self.rows[-1]["task_bytes"], basic_step_ms=PHYSICS_MS,
            plant_and_service_tick_ms=PLANT_MS,frames=list(CAPTURE_TIMES)),indent=2)+"\n")
        print(f"{self.method}: terminal mass {mass:.6f}, {self.rows[-1]['task_bytes']} B, balance {balance:.2e}",flush=True)



# Prescribed diagnostic on the same vessel dynamics and finite-volume plant.
SWITCH = {"held":math.inf,"early":6.4,"delayed":13.44,"limited":6.4}
REASSIGN_HORIZON = 22.4
RELEASE_WINDOW = (6.4,9.6)
REASSIGN_FRAMES = (0,5760,8000,12800,17600,22400)


class Reassignment:
    def __init__(self, sim, case):
        self.case=case
        self.vessels=[sim.getFromDef(f"VESSEL_{i}") for i in range(3)]
        self.plant=engine.ScaledPlant(48,EXTENT)
        x,y=self.plant.X,self.plant.Y*4.4/EXTENT

        def lobe(cx,cy,sx,sy,angle):
            a=(x-cx)*math.cos(angle)+(y-cy)*math.sin(angle)
            b=(y-cy)*math.cos(angle)-(x-cx)*math.sin(angle)
            return np.exp(-.5*((a/sx)**2+(b/sy)**2))

        self.field=(.91*lobe(2.60,1.46,.56,.30,.32)+.48*lobe(3.27,1.89,.68,.27,.57)
                    +.82*lobe(4.05,3.03,.68,.31,-.31)+.32*lobe(3.27,2.86,.36,.26,.55))
        native_area=(6.8/68)*(4.4/44)
        ox,oy=np.meshgrid(np.linspace(0,6.8,69),np.linspace(0,4.4,45))
        # Preserve total source mass and its registered temporal window.
        old_x,old_y=x,y
        x,y=ox,oy
        old_field=(.91*lobe(2.60,1.46,.56,.30,.32)+.48*lobe(3.27,1.89,.68,.27,.57)
                   +.82*lobe(4.05,3.03,.68,.31,-.31)+.32*lobe(3.27,2.86,.36,.26,.55))
        x,y=old_x,old_y
        self.field*=native_area*old_field.sum()/self.plant.mass(self.field)
        self.initial=self.plant.mass(self.field)
        source=lobe(3.25,2.72,.44,.19,0)
        self.source=source*(.82/(RELEASE_WINDOW[1]-RELEASE_WINDOW[0])/self.plant.mass(source))
        self.released=0.
        self.capacity=np.array([.75,.16 if case=="limited" else .75,.75])
        self.initial_capacity=self.capacity.copy()
        self.motor_speeds=np.zeros((3,2))
        self.heading_log=[]
        self.rows=[]
        self.closest=float("inf")
        self.overlaps=0
        self.waypoint=np.zeros(3,dtype=int)
        self.route=np.array([[(2.65,1.19),(5.80,1.11)],[(3.05,2.19),(5.80,2.45)],
                             [(3.55,3.12),(5.80,3.34)]])
        self.route[:,:,1]*=EXTENT/4.4
        self.new_target=np.array([5.80,2.78*EXTENT/4.4])

    def advance(self,tick,state):
        now=tick*PHYSICS_MS/1000
        pos,heading,_=state
        center_distance,overlaps=hull_clearance(pos[:,:2],heading)
        self.closest=min(self.closest,center_distance)
        self.overlaps+=int(overlaps>0)
        intakes=np.column_stack((pos[:,:2]+.28*np.column_stack((np.cos(heading),np.sin(heading))),heading))
        current=(.03*np.sin(now/10),.02*np.cos(now/13))
        if tick % (PLANT_MS//PHYSICS_MS)==0:
            if tick:
                source=self.source if RELEASE_WINDOW[0]<=now-.05+1e-9<RELEASE_WINDOW[1] else None
                self.field,_,_,self.capacity=self.plant.step(self.field,intakes,self.capacity,.05,source,current)
                if source is not None:
                    self.released+=.05*self.plant.mass(source)
            removed=self.initial_capacity-self.capacity
            self.rows.append(dict(time_s=now,mass=self.plant.mass(self.field),collected=float(removed.sum()),
                                  middle_collected=float(removed[1]),middle_x=float(pos[1,0]),
                                  middle_y=float(pos[1,1]),middle_capacity=float(self.capacity[1])))
        # Local setpoints are prescribed rather than competing for packet service.
        # A full storage bin gates propulsion just as in the paired demonstration.
        targets=self.route[np.arange(3),self.waypoint].copy()
        reached=(np.linalg.norm(targets-pos[:,:2],axis=1)<.26)&(self.waypoint==0)
        self.waypoint[reached]=1
        targets=self.route[np.arange(3),self.waypoint].copy()
        if now>=SWITCH[self.case]:
            targets[1]=self.new_target
        enabled=(self.capacity>1e-9)&(now>=.42)
        if now<REASSIGN_HORIZON:
            log_heading(self.heading_log,now,self.vessels,heading,enabled)
            thrust=update_actuators(self.vessels,state,targets,enabled,self.motor_speeds,current)
            assert np.all(thrust[~enabled]==0.)

    def write(self,output,frames):
        row=self.rows[-1]
        balance=row["mass"]+row["collected"]-self.initial-self.released
        assert abs(balance)<1e-8 and abs(self.released-.82)<1e-9
        burden=math.fsum((b["time_s"]-a["time_s"])*(a["mass"]+b["mass"])/2
                         for a,b in zip(self.rows,self.rows[1:]))
        with (output/"trace.csv").open("w",newline="") as fp:
            writer=csv.DictWriter(fp,list(row),lineterminator="\n")
            writer.writeheader()
            writer.writerows(self.rows)
        write_heading(output,self.heading_log)
        change=SWITCH[self.case]
        summary=dict(case=self.case, switch_s=change if math.isfinite(change) else None,
                     initial_mass=self.initial, released=self.released, terminal_mass=row["mass"],
                     collected=row["collected"],middle_collected=row["middle_collected"],
                     cumulative_burden=burden,balance_error=balance,minimum_center_spacing_m=self.closest,
                     projected_hull_overlap_steps=self.overlaps,frames_ms=frames)
        (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def log_heading(rows, t, vessels, heading, enabled):
    for i, vessel in enumerate(vessels):
        vx, vy = vessel.getVelocity()[:2]
        speed = math.hypot(vx,vy)
        error = math.degrees(abs(wrap(math.atan2(vy,vx)-heading[i]))) if speed > 1e-9 else 0.
        rows.append((t,i,heading[i],vx,vy,speed,error,int(enabled[i])))


def write_heading(output, rows):
    with (output/"heading.csv").open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(("time_s","vessel","heading_rad","vx_m_s","vy_m_s",
                         "speed_m_s","course_error_deg","enabled"))
        writer.writerows(rows)
    data=np.array(rows)
    stats={}
    for label,mask in (("moving",data[:,5]>=.05),
                       ("moving_enabled",(data[:,5]>=.05)&(data[:,7]==1))):
        errors=data[mask,6]
        stats[label]=dict(samples=len(errors),median_deg=float(np.median(errors)) if len(errors) else None,
                          p95_deg=float(np.quantile(errors,.95)) if len(errors) else None,
                          reverse_percent=float(100*np.mean(errors>90)) if len(errors) else None)
    (output/"heading_summary.json").write_text(json.dumps(stats,indent=2)+"\n")


def field_texture(path, field):
    grid=np.linspace(-.5,47.5,512)
    y,x=np.meshgrid(grid[::-1],grid,indexing="ij")
    concentration=map_coordinates(field,[x,y],order=1,mode="nearest")
    oil=np.clip((concentration-.12)/1.75,0,1)
    opacity=np.clip(oil*1.35,0,.97)
    tint=(.2+.8*np.clip(oil/.75,0,1))[...,None]
    bronze=np.array([.42,.30,.15])
    dark=np.array([.10,.073,.058])
    rgb=(1-tint)*bronze+tint*dark
    surface=np.dstack((rgb,opacity))
    Image.fromarray(np.rint(np.clip(surface,0,1)*255).astype(np.uint8)).save(path)


def add_field(sim,filename):
    url=json.dumps(str(filename))
    normal=json.dumps(str(ROOT/"assets"/"ripples.png"))
    sim.getRoot().getField("children").importMFNodeFromString(-1,f"""
    Shape {{
      appearance PBRAppearance {{
        baseColorMap DEF FIELD_IMAGE ImageTexture {{ url [ {url} ] }}
        normalMap ImageTexture {{ url [ {normal} ] }}
        normalMapFactor 0.08 roughness 0.51 metalness 0.04
      }}
      geometry IndexedFaceSet {{
        coord Coordinate {{ point [ 0 0 -0.003, 6 0 -0.003, 6 6 -0.003, 0 6 -0.003 ] }}
        coordIndex [ 0 1 2 3 -1 ]
        texCoord TextureCoordinate {{ point [ 0 0, 1 0, 1 1, 0 1 ] }}
        texCoordIndex [ 0 1 2 3 -1 ]
      }}
    }}""")
    return sim.getFromDef("FIELD_IMAGE").getField("url")


def main():
    sim=Supervisor()
    output=Path(os.environ["BAY_OUTPUT"])
    if "BAY_PAID_CONFIG" in os.environ:
        from paid_report import run
        run(sim,output,json.loads(os.environ["BAY_PAID_CONFIG"]))
        return
    method=os.environ["BAY_POLICY"]
    capture=os.environ.get("BAY_CAPTURE","1")=="1"
    step_media=int(os.environ.get("BAY_MEDIA_STEP","0"))*1000
    output.mkdir(parents=True,exist_ok=True)
    scripted=method in SWITCH
    if scripted:
        for i in range(3,COUNT):
            sim.getFromDef(f"VESSEL_{i}").remove()
        for i,y in enumerate((1.02,2.18,3.36)):
            vessel=sim.getFromDef(f"VESSEL_{i}")
            vessel.getField("translation").setSFVec3f([.78,y*EXTENT/4.4,.018])
            vessel.getField("rotation").setSFRotation([0,0,1,0])
            vessel.resetPhysics()
    for _ in range(150):
        if sim.step(PHYSICS_MS)==-1:
            return
    m=Reassignment(sim,method) if scripted else Mission(sim,method,int(os.environ["BAY_TRIAL"]))
    end_ms=round(1000*(REASSIGN_HORIZON if scripted else HORIZON))
    benchmark_times=set(REASSIGN_FRAMES if scripted else (t*1000 for t in CAPTURE_TIMES))
    media_times=set(range(0,end_ms+1,step_media)) if step_media else set()
    times=benchmark_times|media_times
    cameras={name:sim.getDevice(name) for name in ("overview","top","detail")} if capture else {}
    field_url=None
    pending={}
    for tick in range(end_ms//PHYSICS_MS+2):
        if pending:
            for name,file in pending.items():
                if cameras[name].saveImage(str(file),100)!=0:
                    raise RuntimeError(f"Cannot save {file.name}")
                cameras[name].disable()
            pending={}
        ms=tick*PHYSICS_MS
        if ms>end_ms:
            break
        m.advance(tick,vessel_states(m.vessels))
        if capture and ms in times:
            image=output/f"field_{ms:05d}.png"
            field_texture(image,m.field)
            if field_url is None:
                field_url=add_field(sim,image)
            else:
                field_url.setMFString(0,str(image))
            names=("top",)
            if not scripted and method=="skimcue":
                if ms==0:
                    names=("overview","top","detail")
                elif ms==30000:
                    names=("overview","top")
            for name in names:
                cameras[name].enable(PHYSICS_MS)
                stamp=f"{ms//1000:02d}" if not scripted and ms in benchmark_times else f"{ms:05d}ms"
                pending[name]=output/f"{name}_{stamp}.png"
        if sim.step(PHYSICS_MS)==-1:
            return
    if scripted:
        m.write(output,sorted(times) if capture else [])
    else:
        m.write(output)
    sim.simulationQuit(0)


if __name__=="__main__":
    main()
