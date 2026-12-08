"""Compare regenerated values against the registered ledger and saved comparison summaries."""

import argparse
import csv
from pathlib import Path

import numpy as np

from reproduction import DATA, NAMES, read, write
from reproduction_results import ENDPOINTS

REFERENCE = DATA / "reproduction_reference"


def csv_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def rows_from(path):
    import json

    return [json.loads(line) for line in path.read_text().splitlines()]


def mission_difference(kind, output):
    saved = {(r["case"], int(r["trial"]), r["arm"]): r
             for r in csv_rows(REFERENCE / f"{kind}_missions.csv")}
    actual = {}
    for row in rows_from(output / "groups.jsonl"):
        for arm, record in row["records"].items():
            key = (row["case"]["name"], row["seed"], arm)
            if key in actual:
                raise ValueError(f"Duplicate mission: {key}")
            actual[key] = record["metrics"]
    settings = read(output / "run.json")
    plan = read(DATA / NAMES[kind] / "plan.json")
    selected = {(case, trial, arm) for case in settings["cases"]
                for trial in plan["seeds"][:settings["trials_per_case"]] for arm in settings["arms"]}
    if not actual or actual.keys() != selected or actual.keys() - saved.keys():
        raise ValueError("Missing or unexpected missions")
    maxima = dict.fromkeys(ENDPOINTS, 0.)
    differing = 0
    for key, outcome in actual.items():
        deltas = {m: abs(outcome[m] - float(saved[key][m])) for m in ENDPOINTS}
        differing += any(diff > (0 if m == "task_IP_bytes" else 1e-9) for m, diff in deltas.items())
        for endpoint, delta in deltas.items():
            maxima[endpoint] = max(maxima[endpoint], delta)
    return dict(missions=len(actual), expected_full=len(saved), outside_tolerance=differing,
                max_abs_difference=maxima)


def tabulate(kind, output):
    external = kind == "external"
    case_key = "condition" if external else "case"
    fields = ("mean_pct", "lower95_pct", "upper95_pct") if external else ("mean_change", "lower95", "upper95")

    def key(row, condition):
        return row[condition], row["reference"], row["endpoint"]

    actual = {key(row, case_key): row for row in csv_rows(output / "contrasts.csv")}
    archived = {key(row, case_key): row for row in csv_rows(DATA / NAMES[kind] / "contrasts.csv")}
    rounded = {key(row, "case"): row for row in csv_rows(
        REFERENCE / ("external_comparison.csv" if external else "mechanism_comparison.csv"))}
    if actual.keys() != rounded.keys() or actual.keys() != archived.keys():
        raise ValueError("Missing or unexpected comparison rows")
    max_archive, max_rounded = {}, {}
    mismatch = []
    for identity, ref in rounded.items():
        endpoint = identity[-1]
        for column, input_column in zip(("mean", "lower95", "upper95"), fields):
            observed = float(actual[identity][input_column])
            original = float(archived[identity][input_column])
            precision = 0 if endpoint == "task_IP_bytes" else 2
            display = float(f"{observed:.{precision}f}")
            max_archive[endpoint] = max(max_archive.get(endpoint, 0.), abs(observed - original))
            max_rounded[endpoint] = max(max_rounded.get(endpoint, 0.), abs(display - float(ref[column])))
            if display != float(ref[column]):
                mismatch.append((identity, column, display, float(ref[column])))
    qualification_disagreements = [
        identity for identity, row in actual.items() if external
        and identity[-1] == "J" and row["qualified_advantage"] != archived[identity]["qualified_advantage"]
    ]
    saved_analysis = read(DATA / NAMES[kind] / "analysis.json")
    guard_disagreements = [
        (row["case"], row["reference"]) for row in read(output / "decisions.json")
        if row["terminal_guard"] != (
            saved_analysis["conditions"][row["case"]]["contrasts"][row["reference"]]
            ["terminal_mass"]["simultaneous95"][1] <= 1)
    ]
    result = dict(max_abs_unrounded=max_archive, max_abs_rounded=max_rounded, rounded_mismatches=mismatch,
                  advantage_disagreements=qualification_disagreements, terminal_guard_disagreements=guard_disagreements)
    if not external:
        expected = {"ask_type": (2661, 1798), "skimcue": (293, 1858)}
        mix = read(output / "packet_mix.json")
        result["packet_mix_max_abs_rounded_bytes"] = max(
            abs(round(row[key]) - value) for row in mix
            for key, value in zip(("observations", "guidance"), expected[row["arm"]])
        )
    return result


def exploratory_intervals(kind, output):
    expected = read(DATA / NAMES[kind] / "analysis.json")
    actual = read(output / "analysis.json")
    if kind == "prototype":
        keys = {"J": "J", "terminal": "terminal_mass"}
        pairs = [
            (reference, next(row for row in actual["contrasts"]
                             if row["reference"] == reference["reference"]
                             and row["metric"] == keys[reference["metric"]]), "mean_percent")
            for reference in expected["contrasts"]
        ]
    else:
        pairs = [(reference[endpoint], observed[endpoint], "mean")
                 for reference, observed in zip(expected["cells"], actual["cells"])
                 for endpoint in ("J", "terminal_mass")]
    return max(abs(x - y) for reference, observed, mean in pairs
               for x, y in zip([reference[mean], *reference["simultaneous95"]],
                               [observed[mean], *observed["simultaneous95"]]))


def replay_difference(output):
    differences = {}
    for arm in ("joint", "separated"):
        original = read(DATA / NAMES["replay"] / "illustration" / f"{arm}.json")
        actual = read(output / "illustration" / f"{arm}.json")
        maxima = {}
        for key in ("masses", "trajs", "final_field"):
            a, b = np.array(actual[key]), np.array(original[key])
            if a.shape != b.shape:
                raise ValueError(f"Replay array shape differs: {arm}/{key}")
            maxima[key] = float(np.max(np.abs(a - b)))
        differences[arm] = dict(array_differences=maxima, same_events=actual["events"] == original["events"])
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="+",
                        help="output roots from one or more reproduction commands")
    args = parser.parse_args()
    failed = False
    found = False
    import json
    for root in args.output:
        for kind, name in NAMES.items():
            output = root / name
            if not (output / "run.json").is_file():
                continue
            found = True
            if kind == "replay":
                result = replay_difference(output)
                failed |= any(not item["same_events"] or max(item["array_differences"].values()) > 1e-9
                              for item in result.values())
            else:
                result = mission_difference(kind, output)
                failed |= bool(result["outside_tolerance"])
                if kind in ("external", "mechanism") and result["missions"] == result["expected_full"]:
                    result["comparison"] = tabulate(kind, output)
                    failed |= (bool(result["comparison"]["rounded_mismatches"])
                               or bool(result["comparison"]["terminal_guard_disagreements"])
                               or result["comparison"].get("packet_mix_max_abs_rounded_bytes", 0) != 0
                               or max(result["comparison"]["max_abs_unrounded"].values()) > 1e-8)
                if kind in ("prototype", "scale") and result["missions"] == result["expected_full"]:
                    result["max_abs_interval_pct"] = exploratory_intervals(kind, output)
                    failed |= result["max_abs_interval_pct"] > 1e-8
            write(output / "repro_check.json", result)
            print(f"{kind}: {json.dumps(result)}")
    if not found:
        parser.error("no completed runs found under the supplied roots")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
