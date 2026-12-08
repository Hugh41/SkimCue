"""Reduce the first-run ledger to benchmark endpoints and plot inputs."""

import csv
import json

import numpy as np
from scipy.stats import t

from reproduction import DATA, NAMES, ROOT, read, write

ENDPOINTS = ("A", "terminal_mass", "task_IP_bytes", "J")


def metric(rows, arm, key):
    return np.asarray([row["records"][arm]["metrics"][key] for row in rows])


def effect(rows, arm, reference, key, *, absolute=False):
    proposed, control = (metric(rows, policy, key) for policy in (arm, reference))
    return proposed - control if absolute else 100 * (proposed / control - 1)


def interval(values, family):
    mean = float(np.mean(values))
    if len(values) == 1:
        return mean, None, None
    critical = t.ppf(1 - .05 / (2 * family), len(values) - 1)
    half = float(critical * np.std(values, ddof=1) / np.sqrt(len(values)))
    return mean, mean - half, mean + half


def csv_output(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def by_case(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["case"]["name"], []).append(row)
    return groups


def qualified(rows, *arms):
    return all(row["records"][arm]["qualified"] for row in rows for arm in arms)


def panel(kind, output, rows):
    external = kind == "external"
    proposed = "candidate" if external else "skimcue"
    plan = read(DATA / NAMES[kind] / "plan.json")
    references = plan["arms"][1:]
    endpoints = ("J", "terminal_mass") if external else ENDPOINTS
    family = len(plan["cases"]) * len(references) * len(endpoints)
    entries, decisions = [], []
    for case, group in by_case(rows).items():
        for reference in references:
            estimates = {}
            for key in endpoints:
                values = effect(group, proposed, reference, key, absolute=key == "task_IP_bytes")
                estimates[key] = interval(values, family)
                mean, low, high = estimates[key]
                if external:
                    entries.append(dict(condition=case, reference=reference, endpoint=key,
                                        mean_pct=mean, lower95_pct=low, upper95_pct=high))
                else:
                    entries.append(dict(case=case, reference=reference, endpoint=key,
                                        mean_change=mean, lower95=low, upper95=high,
                                        lower_pairs=int(np.count_nonzero(values < 0))))
            upper = estimates["terminal_mass"][2]
            guard = None if upper is None else upper <= 1
            loss_lower = None if upper is None else estimates["J"][2] < 0
            resource = qualified(group, proposed, reference)
            advantage = None if upper is None else bool(guard and loss_lower and resource)
            decisions.append(dict(case=case, reference=reference, terminal_guard=guard,
                                  loss_lower=loss_lower, resource_eligible=resource,
                                  qualified_advantage=advantage))
            if external:
                for entry in entries[-len(endpoints):]:
                    entry["qualified_advantage"] = advantage

    csv_output(output / "contrasts.csv", entries)
    write(output / "decisions.json", decisions)
    write(output / "analysis.json", dict(family=family, cases=len(by_case(rows)),
          trials_per_case=len(next(iter(by_case(rows).values()))), decisions=decisions))
    if kind == "mechanism":
        mix = []
        for arm in ("ask_type", "skimcue"):
            group = by_case(rows)["N16_B1024"]
            packets = [row["records"][arm]["packet_bytes"] for row in group]
            mix.append(dict(arm=arm, observations=float(np.mean([p["grant"] + p["report"] for p in packets])),
                            guidance=float(np.mean([p["full"] + p["renew"] for p in packets]))))
        write(output / "packet_mix.json", mix)


def prototype(output, rows):
    groups = by_case(rows)
    arms = ("periodic", "age", "separated", "joint")
    per_case = {}
    for case, group in groups.items():
        per_case[case] = {
            arm: {**{key: float(metric(group, arm, key).mean()) for key in ENDPOINTS},
                  "bytes": float(metric(group, arm, "task_IP_bytes").mean()),
                  "qualified": sum(row["records"][arm]["qualified"] for row in group)}
            for arm in arms
        }
    contrasts = []
    means = {"J": [[] for _ in groups], "terminal": [[] for _ in groups]}
    for ref in arms[:-1]:
        for key, dest in (("J", "J"), ("terminal_mass", "terminal")):
            values = [effect(group, "joint", ref, key) for group in groups.values()]
            for row, value in zip(means[dest], values):
                row.append(float(value.mean()))
            # A trial across all 14 profiles is the sampling unit.
            mean, low, high = interval(np.mean(values, axis=0), 6)
            contrasts.append(dict(reference=ref, metric=key, mean_percent=mean, simultaneous95=[low, high]))
    write(output / "analysis.json", dict(per_case=per_case, contrasts=contrasts))
    write(output / "profile_plot_inputs.json", means)
    entries = [
        dict(case=case, arm=arm, **stats) for case, cell in per_case.items() for arm, stats in cell.items()
    ]
    csv_output(output / "prototype_profiles.csv", entries)
    csv_output(output / "prototype_aggregate.csv", [
        dict(reference=row["reference"], endpoint=row["metric"], mean=row["mean_percent"],
             lower95=row["simultaneous95"][0], upper95=row["simultaneous95"][1]) for row in contrasts
    ])
    name = list(groups)[-1]
    group = groups[name]
    csv_output(output / "profile_14_paired_losses.csv", [
        dict(trial=number, separate_J=row["records"]["separated"]["metrics"]["J"],
             joint_J=row["records"]["joint"]["metrics"]["J"])
        for number, row in enumerate(group, start=1)
    ])
    write(output / "profile_14_loss.json", {
        "case": name, "mean_paired_change_pct": float(effect(group, "joint", "separated", "J").mean()),
        "ratio_of_means": float(metric(group, "joint", "J").mean() / metric(group, "separated", "J").mean()),
    })


def scale(output, rows):
    cells, entries = [], []
    for name, group in by_case(rows).items():
        arms = ("joint", "separated")
        cell = dict(case=group[0]["case"])
        for field, key in (("max_query_cpu_ms", "max_query_cpu_ms"),
                           ("max_query_wall_ms", "max_query_wall_ms"),
                           ("max_fixed_second_cpu_ms", "max_query_cpu_fixed_second_ms")):
            cell[field] = {arm: float(metric(group, arm, key).max()) for arm in arms}
        cell["qualified"] = {arm: sum(row["records"][arm]["qualified"] for row in group) for arm in arms}
        for key in ("J", "terminal_mass", "task_IP_bytes"):
            values = effect(group, *arms, key)
            mean, low, high = interval(values, 12)
            arm_means = {arm: float(metric(group, arm, key).mean()) for arm in arms}
            cell[key] = dict(mean=mean, arm_means=arm_means, seed_values=values.tolist())
            if key != "task_IP_bytes":
                cell[key]["simultaneous95"] = [low, high]
            entries.append(dict(case=name, endpoint=key, mean_pct=mean,
                                lower95_pct=low if key != "task_IP_bytes" else None,
                                upper95_pct=high if key != "task_IP_bytes" else None,
                                joint_mean=arm_means["joint"], separate_mean=arm_means["separated"]))
        cells.append(cell)
    write(output / "analysis.json", dict(cells=cells, family=12))
    csv_output(output / "scale_quota.csv", entries)


def replay(output, rows):
    selection = read(DATA / NAMES["replay"] / "illustration_selection.json")
    write(output / "illustration_selection.json", {"case": selection["case"]})
    folder = output / "illustration"
    folder.mkdir(exist_ok=True)
    for mode, row in rows[0]["records"].items():
        with np.load(ROOT / row["path"], allow_pickle=False) as data:
            meta = json.loads(str(data["metadata"]))
            item = {key: data[key].tolist() for key in ("masses", "trajs", "final_field")}
        item["events"] = {
            "queries": [{"at": query["at"]} for query in meta["queries"]],
            "packets": [{key: packet[key] for key in
                         ("kind", "start", "arrival", "goal", "emitted", "delivered") if key in packet}
                        for packet in meta["packets"]],
            "metrics": {key: meta["metrics"][key] for key in ("charged_second_bits", "task_IP_bytes")},
        }
        write(folder / f"{mode}.json", item)


def figures(kind, output):
    import plot_helpers as plot_helpers
    import plot_benchmarks as renderer

    renderer.EXP = plot_helpers.EXP = output.parent
    renderer.FIG = plot_helpers.FIG = output / "figures"
    renderer.FIG.mkdir(exist_ok=True)
    if kind == "external":
        renderer.external()
    elif kind == "mechanism":
        renderer.mechanism()
        renderer.traffic()
    elif kind == "prototype":
        renderer.profiles()
    elif kind == "scale":
        plot_helpers.scaling()
    elif kind == "replay":
        renderer.execution()


def report(kind, output, rows):
    if kind in ("external", "mechanism"):
        panel(kind, output, rows)
    elif kind == "prototype":
        write(output / "plan.json", {"cases": [group[0]["case"] for group in by_case(rows).values()]})
        prototype(output, rows)
    elif kind == "scale":
        scale(output, rows)
    else:
        replay(output, rows)

    # One-trial statistical subsets do not have intervals or a sample SD.
    trials = read(output / "run.json")["trials_per_case"]
    if trials >= 2 or kind in ("prototype", "replay"):
        figures(kind, output)
