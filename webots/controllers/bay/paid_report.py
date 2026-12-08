"""Matched, native rigid-body continuations for the paid-report intervention."""

import copy
import hashlib
import json
import math
import time

import numpy as np

from bay import COUNT, EXTENT, PHYSICS_MS, PLANT_MS, Mission, engine, score_tight, vessel_states
from pinn.cao_cleanup_20261126 import STEP, build_table, poll_choice


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(type(value).__name__)


class PaidReport(Mission):
    def __init__(self, sim, vessels, cfg):
        self.plan = cfg["plan"]
        self.cut = self.plan["branch"]["native_boundary_s"]
        self.arm = cfg["arm"]
        self.repetition = cfg["future"]
        self.history = cfg["history"]
        self.recipient = self.plan["branch"]["registered_recipients"][self.history]
        network = self.plan["communication"]
        super().__init__(sim, "skimcue", self.plan["history_keys"][self.history],
                         vessels=vessels,horizon=self.plan["horizon_s"],quota=network["quota_bit_s"])
        self.sources = [self.plan["source_peak"] * np.exp(
            -((self.plant.X-x)**2+(self.plant.Y-y)**2)/(2*self.plan["source_sigma_m"]**2))
            for x,y in self.centers]
        self.cao_table = build_table(network["loss"], self.plan["byte_price"])
        self.query_records = []
        self.physical = []
        self.prefix = None
        self.attempt = None
        self.unsafe = 0
        self.admissible = 0
        self.selection_time = 0.
        self.raw_score = score_tight
        # Initialize compiled paths and observer workspaces before timing.
        shadow = copy.deepcopy(self.gateway)
        shadow.choose(0.,self.wire.public(),self.horizon)
        engine.score = self.score

    def active_source(self, start):
        start += 1e-9
        start_fraction, end_fraction = self.plan["source_window_fraction"]
        if start_fraction*self.horizon <= start < end_fraction*self.horizon:
            return self.sources[int(start >= self.plan["source_transition_fraction"]*self.horizon)]
        return None

    def event_rng(self, at, *identity):
        key = [self.index,round(at*1000),*identity]
        if at>=self.cut-1e-9:
            key.extend((0xB311EF26,self.repetition+3000))
        return np.random.default_rng(np.random.SeedSequence(key))

    def receive_report(self, packet):
        if self.arm!="masked" or not packet.get("diagnostic"):
            super().receive_report(packet)

    def score(self,*args):
        values = self.raw_score(*args)
        if self.selection_time>=self.cut-1e-9:
            bank, delays = args[6:8]
            command = bank[:,1]>=0
            eligible = (bank[:,0]<0)&(~command | (delays[:,1] < min(3.,self.horizon-self.selection_time)-1e-9))
            values = np.where(eligible,values,np.inf)
            self.admissible = int(np.count_nonzero(eligible&command&np.isfinite(values)))
        return values

    def prefix_record(self,t):
        g = self.gateway
        state = {k:v for k,v in vars(g).items() if k not in ("plant","query")}
        return dict(time=t, gateway=state, previous_actions=self.queries, packets=self.packets,
                    wire=dict(end=self.wire.end,used=self.wire.used,events=self.wire.events,counter=self.wire.counter),
                    plants=dict(field=self.field,cap=self.cap,injected=self.injected),
                    motors=self.speeds, held=self.held, expiry=self.expiry, versions=self.versions,
                    last_update=self.last_update, physical=self.physical, rows=self.rows)

    def query(self,t):
        self.selection_time = t
        if abs(t-self.cut)<1e-9:
            self.prefix = json.dumps(self.prefix_record(t), default=serializable, sort_keys=True,
                                     separators=(",",":"),allow_nan=False)
        diagnostics = [p["arrival"] for p in self.gateway.arrived if p.get("diagnostic")]
        start_cpu,start_wall = time.process_time(),time.perf_counter()
        if abs(t-self.cut)<1e-9 and self.arm in ("masked","content"):
            pending = self.gateway.poll_pending_until[self.recipient]
            self.attempt = "pending" if t<pending-1e-9 else (
                "reserved" if self.request_report(t,self.recipient,diagnostic=True) else "no_service")
        action = self.gateway.choose(t,self.wire.public(),self.horizon)
        option = None
        if t>=self.cut-1e-9 and self.arm=="cao":
            recipient,choice=poll_choice(self.cao_table,self.gateway,self.wire.public(),t,self.horizon)
            if recipient>=0:
                option=choice["option"]
                action=np.array([recipient,-1,0.,0.,0.,STEP])
        cpu,wall=time.process_time()-start_cpu,time.perf_counter()-start_wall
        self.execute_action(t,action)
        if t<self.cut-1e-9:
            self.next_query=min(self.next_query,self.cut)
        self.query_records.append(dict(time=t,action=action.tolist(),cpu_s=cpu,wall_s=wall,
                                       diagnostic_arrivals=diagnostics, eligible_commands=self.admissible,
                                       max_arrival=self.gateway.last_consumed_arrival,poll_role=option))

    def advance(self,tick,state):
        t=tick*PHYSICS_MS/1000
        pos,heading,orientation=state
        orientation=np.asarray(orientation)
        self.physical.append((t,pos.tolist(),heading.tolist(),orientation.tolist(),
                              [v.getVelocity() for v in self.vessels],self.held.tolist(),
                              self.expiry.tolist(),self.cap.tolist(),self.speeds.tolist()))
        guard = self.plan["qualification"]
        if (np.any(orientation[:,2,2]<math.cos(math.radians(guard["max_tilt_deg"])))
            or np.any(pos[:,2]<guard["min_body_height_m"])
            or np.any(pos[:,:2]<-guard["bounds_margin_m"])
            or np.any(pos[:,:2]>EXTENT+guard["bounds_margin_m"])):
            self.unsafe+=1
        super().advance(tick,state)

    def write(self,output):
        super().write(output)
        if self.prefix is None:
            raise RuntimeError("The common branch boundary was not evaluated.")
        (output/"prefix.json").write_text(self.prefix)
        with (output/"states.jsonl").open("w") as stream:
            for state in self.physical:
                stream.write(json.dumps(state,separators=(",",":"))+"\n")
        (output/"decisions.json").write_text(json.dumps(self.query_records,indent=2)+"\n")
        record = dict(history=self.history,future=self.repetition,arm=self.arm,
                      branch_s=self.cut,diagnostic_reservation=self.attempt,
                      unsafe_steps=self.unsafe,prefix_sha256=hashlib.sha256(self.prefix.encode()).hexdigest())
        (output/"diagnosis.json").write_text(json.dumps(record,indent=2)+"\n")


def run(sim,output,cfg):
    plan=cfg["plan"]
    selected=plan["basin"]["vessel_ids"]
    vessels=[sim.getFromDef(f"VESSEL_{i}") for i in selected]
    for i in range(COUNT):
        if i not in selected:
            sim.getFromDef(f"VESSEL_{i}").remove()
    for v,(x,y) in zip(vessels,plan["basin"]["deployment_xy_m"]):
        v.getField("translation").setSFVec3f([x,y,.018])
        v.getField("rotation").setSFRotation([0,0,1,math.atan2(EXTENT/2-y,EXTENT/2-x)])
        v.resetPhysics()
    assert sim.getBasicTimeStep()==plan["basin"]["physics_step_ms"]==PHYSICS_MS
    assert plan["basin"]["plant_service_tick_ms"]==PLANT_MS
    for _ in range(150):
        if sim.step(PHYSICS_MS)==-1:
            raise RuntimeError("Simulation exited during physical settling.")
    mission=PaidReport(sim,vessels,cfg)
    for tick in range(round(1000*mission.horizon/PHYSICS_MS)+1):
        mission.advance(tick,vessel_states(vessels))
        if tick*PHYSICS_MS<1000*mission.horizon and sim.step(PHYSICS_MS)==-1:
            raise RuntimeError("Simulation exited before the horizon.")
    mission.write(output)
    sim.simulationQuit(0)
