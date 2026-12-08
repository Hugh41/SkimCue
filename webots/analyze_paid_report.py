"""Check causal matching and compute registered suffix contrasts."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def trace(path):
    with path.open(newline="") as stream:
        return [{k:float(v) for k,v in row.items()} for row in csv.DictReader(stream)]


def states(path, branch):
    with path.open() as stream:
        for line in stream:
            item=json.loads(line)
            if item[0]>=branch-1e-9:
                yield item


def first_changed_positions(left,right,branch):
    for a,b in zip(states(left,branch),states(right,branch),strict=True):
        assert a[0]==b[0]
        if any(math.dist(x,y)>1e-10 for x,y in zip(a[1],b[1],strict=True)):
            return a[0]
    return None


def first_changed_action(a,b):
    for i in range(max(len(a),len(b))):
        if i==len(a) or i==len(b):
            return (a if i<len(a) else b)[i]["time"]
        x,y=a[i],b[i]
        if (x["time"],x["action"])!=(y["time"],y["action"]):
            return min(x["time"],y["time"])
    return None


def mission(folder,plan):
    record=read(folder/"diagnosis.json")
    summary=read(folder/"summary.json")
    events=read(folder/"events.json")
    decisions=read(folder/"decisions.json")
    branch=record["branch_s"]
    rows=[r for r in trace(folder/"trace.csv") if r["time_s"]>=branch-1e-9]
    assert rows[0]["time_s"]==branch and rows[-1]["time_s"]==plan["horizon_s"]
    assert hashlib.sha256((folder/"prefix.json").read_bytes()).hexdigest()==record["prefix_sha256"]
    a=math.fsum((v["time_s"]-u["time_s"])*(v["mass"]+u["mass"])/2 for u,v in zip(rows,rows[1:]))
    packets=[p for p in events["packets"] if p["emission"]>=branch-1e-9]
    emitted=sum(p["bytes"] for p in packets)
    second=defaultdict(float)
    for q in decisions:
        assert q["max_arrival"]<=q["time"]+1e-9
        second[math.floor(q["time"]+1e-9)]+=q["cpu_s"]*1000
    timing=dict(query_cpu_ms=max(q["cpu_s"]*1000 for q in decisions),
                query_wall_ms=max(q["wall_s"]*1000 for q in decisions),
                fixed_second_cpu_ms=max(second.values()))
    hard_ok=(record["unsafe_steps"]==0 and summary["projected_hull_overlap_steps"]==0 and
             abs(summary["balance_error"])<1e-8 and
             max(events["charged_bits"].values(),default=0)<=plan["communication"]["quota_bit_s"])
    metrics=dict(A=a,bytes=emitted,J=a+plan["byte_price"]*emitted,R=rows[-1]["collected"]-rows[0]["collected"],
                 terminal_mass=rows[-1]["mass"],hard_qualified=hard_ok,
                 qualified=hard_ok and all(v<=plan["qualification"][k] for k,v in timing.items()),**timing)
    return dict(record=record,metrics=metrics,packets=packets,
                decisions=[q for q in decisions if q["time"]>=branch-1e-9],folder=folder)


def means(rows,keys):
    return {key:math.fsum(row[key] for row in rows)/len(rows) for key in keys}


def analyze(directory):
    plan=read(directory/"plan.json")
    jobs=read(directory/"runs.json")
    assert len(jobs)==plan["mission_count"] and all(job["completed"] for job in jobs)
    groups=defaultdict(dict)
    for job in jobs:
        item=mission(directory/job["case"],plan)
        info=item["record"]
        groups[info["history"],info["future"]][info["arm"]]=item
    rows=[]
    names=plan["arms"]
    keys=("A","bytes","J","R","terminal_mass")
    mission_rows=[]
    for (history,future), group in sorted(groups.items()):
        assert set(group)==set(names)
        assert len({r["record"]["prefix_sha256"] for r in group.values()})==1,(history,future)
        assert all(q["action"][0]<0 for arm in ("none","masked","content") for q in group[arm]["decisions"])
        n,m,c,g=(group[arm] for arm in names)
        diag=lambda item:[p for p in item["packets"] if p.get("diagnostic")]
        used=lambda item:[q for q in item["decisions"] if q["diagnostic_arrivals"]]
        assert diag(c)==diag(m) and not diag(n) and not used(n) and not used(m)
        arrivals=[p["arrival"] for p in diag(c) if p["kind"]=="report" and p["arrival"] is not None]
        consumed=used(c)
        assert len(arrivals)<=1 and len(consumed)<=1
        if consumed:
            assert consumed[0]["time"]>=arrivals[0]-1e-9
        action=first_changed_action(c["decisions"],m["decisions"])
        branch=c["record"]["branch_s"]
        motion=first_changed_positions(c["folder"]/"states.jsonl",m["folder"]/"states.jsonl",branch)
        if action is not None or motion is not None:
            assert consumed and min(t for t in (action,motion) if t is not None)>=consumed[0]["time"]-1e-9
        differences={}
        for left,right in plan["estimands"]:
            differences[f"{left}-{right}"]={k:group[left]["metrics"][k]-group[right]["metrics"][k] for k in keys}
        rows.append(dict(history=history+1,future=future+1,received=bool(arrivals),
                         reservation=c["record"]["diagnostic_reservation"],
                         consumed_at=consumed[0]["time"] if consumed else None,
                         commands_at_consumption=consumed[0]["eligible_commands"] if consumed else None,
                         first_action_change=action,first_position_change=motion,
                         cao_requests=sum(p["kind"]=="grant" and p["generated"]>=branch-1e-9 for p in g["packets"]),
                         cao_delivered=sum(p["kind"]=="report" and p["arrival"] is not None and
                                           p["generated"]>=branch-1e-9 for p in g["packets"]),
                         contrasts=differences))
        for arm in names:
            mission_rows.append(dict(history=history+1,future=future+1,arm=arm,**group[arm]["metrics"]))
    for history in range(len(plan["history_keys"])):
        assert len({groups[history,f][names[0]]["record"]["prefix_sha256"] for f in plan["suffix_repetitions"]})==1
    tags=[f"{a}-{b}" for a,b in plan["estimands"]]
    by_history={str(i):{tag:means([r["contrasts"][tag] for r in rows if r["history"]==i],keys)
                        for tag in tags} for i in range(1,len(plan["history_keys"])+1)}
    def count(predicate):
        return sum(predicate(r) for r in rows)

    summary=dict(missions=len(jobs),pairs=len(rows),qualified=sum(r["qualified"] for r in mission_rows),
                 hard_qualified=sum(r["hard_qualified"] for r in mission_rows),
                 reserved=count(lambda r:r["reservation"]=="reserved"),
                 received=count(lambda r:r["received"]), consumed=count(lambda r:r["consumed_at"] is not None),
                 action_changes=count(lambda r:r["first_action_change"] is not None),
                 trajectory_changes=count(lambda r:r["first_position_change"] is not None),
                 admissible_at_consumption=count(lambda r:(r["commands_at_consumption"] or 0)>0),
                 cao_requests=sum(r["cao_requests"] for r in rows),cao_delivered=sum(r["cao_delivered"] for r in rows),
                 improved_loss={tag:count(lambda r:r["contrasts"][tag]["J"]<-1e-10) for tag in tags},
                 improved_removal={tag:count(lambda r:r["contrasts"][tag]["R"]>1e-10) for tag in tags},
                 by_history=by_history,pairs_detail=rows)
    (directory/"analysis.json").write_text(json.dumps(summary,indent=2)+"\n")
    flat=[{**{k:v for k,v in row.items() if k!="contrasts"},
           **{f"{tag}_{k}":values[k] for tag,values in row["contrasts"].items() for k in keys}}
          for row in rows]
    for name,table in (("paired_effects.csv",flat),("mission_metrics.csv",mission_rows)):
        with (directory/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,list(table[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    print(json.dumps({k:v for k,v in summary.items() if k!="pairs_detail"},indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    analyze(parser.parse_args().results)
