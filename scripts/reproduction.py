"""Execute the registered missions and write a separate first-run ledger."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "experiments"
NAMES = {
    "external": "skimcue_external_panel_20261126",
    "mechanism": "skimcue_mechanism_panel_20261126",
    "prototype": "joint_event_20261121",
    "scale": "scale_quota_20261126",
    "replay": "paired_execution",
}

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path[:0] = [str(ROOT / path) for path in ("code", "code/maintenance", "code/figures")]


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def initialize(kind, cases):
    if kind == "external":
        from run_skimcue_external_panel_20261126 import warm

        warm(cases)
    elif kind == "mechanism":
        from run_skimcue_two_conditions_20261126 import warmup

        warmup(cases)
    else:
        from pinn.joint_event_kernel import warmup

        for count in sorted({case["N"] for case in cases}):
            warmup(count)


def packet_mix(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        packets = json.loads(str(data["metadata"]))["packets"]
    result = dict.fromkeys(("grant", "report", "full", "renew"), 0)
    for packet in packets:
        result[packet["kind"]] += packet["bits"] // 8
    return result


def run_group(kind, index, case, arms, output):
    if kind == "external":
        import run_skimcue_external_panel_20261126 as frozen

        frozen.OUT = output
        return frozen.run_panel(index, case, "missions")
    if kind == "mechanism":
        import run_skimcue_mechanism_panel as frozen

        frozen.OUT = output
        row = frozen.run_group(index, case, "missions")
        for record in row["records"].values():
            if record["complete"]:
                record["packet_bytes"] = packet_mix(ROOT / record["path"])
        return row

    import run_scale_quota_20261126 as scale
    from pinn import joint_event_sim as prototype

    folder = output / "missions" / case["name"] / str(index)
    folder.mkdir(parents=True, exist_ok=False)
    if kind == "prototype":
        offset = index % len(arms)
        order = arms[offset:] + arms[:offset]
    else:
        order = arms if index % 2 == 0 else arms[::-1]
    if kind != "scale":
        scale.simulate = prototype.simulate
    records = {arm: scale.run_arm(index, case, arm, folder) for arm in order}
    if kind != "scale":
        for record in records.values():
            if record["complete"]:
                metrics = record["metrics"]
                record["qualified"] = (metrics["max_query_cpu_ms"] <= 10
                                       and metrics["max_query_wall_ms"] <= 50)
    return {"seed": index, "case": case, "records": records}


def simulate(kind, trials, workers, target, *, first_case=False):
    plan_path = DATA / NAMES[kind] / ("illustration_selection.json" if kind == "replay" else "plan.json")
    plan = read(plan_path)
    if kind == "replay":
        prototype_plan = read(DATA / NAMES["prototype"] / "plan.json")
        cases, arms, indices = [plan["case"]], ["joint", "separated"], [prototype_plan["seeds"][0]]
    else:
        cases, arms, indices = plan["cases"], plan.get("arms", plan.get("modes")), plan["seeds"]
    if trials is not None and kind != "replay":
        if trials > len(indices):
            raise ValueError(f"{kind} has only {len(indices)} registered trials per case")
        indices = indices[:trials]
    if first_case:
        cases = cases[:1]

    output = target / NAMES[kind]
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    print(f"{kind}: {len(indices) * len(cases) * len(arms)} missions on {workers} workers", flush=True)
    rows = []
    with (output / "first_runs.jsonl").open("x") as ledger:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize, initargs=(kind, cases)) as pool:
            jobs = [pool.submit(run_group, kind, index, case, arms, output)
                    for index in indices for case in cases]
            for job in as_completed(jobs):
                row = job.result()
                ledger.write(json.dumps(row, allow_nan=False) + "\n")
                ledger.flush()
                rows.append(row)
                print(f"{kind} {len(rows)}/{len(jobs)} trial groups", flush=True)
    order = {case["name"]: number for number, case in enumerate(cases)}
    rows.sort(key=lambda row: (order[row["case"]["name"]], row["seed"]))
    (output / "groups.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    failures = [(number + 1, arm) for number, row in enumerate(rows)
                for arm, record in row["records"].items() if not record["complete"]]
    elapsed = perf_counter() - started
    write(output / "run.json", dict(elapsed_seconds=elapsed, workers=workers,
                                   trials_per_case=len(indices), cases=list(order), arms=arms,
                                   missions=len(rows) * len(arms), incomplete=failures,
                                   platform=platform.platform(), python=platform.python_version(),
                                   packages={name: version(name) for name in ("numpy", "scipy", "numba", "llvmlite")},
                                   completed_utc=datetime.now(timezone.utc).isoformat()))
    print(f"{kind}: {elapsed:.2f} s, {len(failures)} incomplete missions", flush=True)
    if failures:
        raise RuntimeError(f"See {output / 'first_runs.jsonl'} for the first-run failures")
    return output, rows


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(kind, *, example=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=positive, help="use the first N registered trials per condition")
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/reproduction") / ("example" if example else kind))
    if kind == "exploratory":
        parser.add_argument("--only", nargs="+", choices=("prototype", "scale", "replay"),
                            default=("prototype", "scale", "replay"))
    args = parser.parse_args()
    target = args.output.resolve()
    if not target.is_relative_to((ROOT / "artifacts").resolve()):
        parser.error("--output must be under this checkout's artifacts/ directory")
    if target.exists():
        parser.error("--output must be a new directory")
    kinds = args.only if kind == "exploratory" else [kind]
    if args.trials is not None:
        for item in kinds:
            if item != "replay" and args.trials > len(read(DATA / NAMES[item] / "plan.json")["seeds"]):
                parser.error(f"--trials exceeds the registered count for {item}")
    for item in kinds:
        output, rows = simulate(item, 1 if example else args.trials, args.workers, target,
                                first_case=example)
        if example:
            for arm, record in rows[0]["records"].items():
                m = record["metrics"]
                print(f"{arm:12s} J={m['J']:.8f}  terminal={m['terminal_mass']:.8f}  bytes={m['task_IP_bytes']}")
        from reproduction_results import report

        report(item, output, rows)
