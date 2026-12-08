# SkimCue

**Joint communication and execution scheduling for multi-robot surface-water cleanup.**

SkimCue is an open-source toolkit for simulating cleanup fleets with a shared packet budget. It includes a finite-volume pollution plant, a causal gateway scheduler, matched benchmark runners, and an optional rigid-body coastal basin.

[![License: MIT](https://img.shields.io/badge/license-MIT-2D7362.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-2A5682.svg)](#quick-start)

[![Gateway, shared link, forecasting, and vessel execution](assets/method-overview.png)](assets/method_overview.pdf)

| Shared-link illustration | Recorded execution replay |
| --- | --- |
| ![Asking for a report, sending guidance, or waiting on a shared link](assets/shared_link.gif) | ![Joint and separate scheduling in one matched simulation](assets/execution_replay.gif) |
| Packet order and command expiry shape the vessel's next move. | Paths, remaining pollutant mass, and emitted bytes come from one matched pair. |

## Highlights

- Requests, reports, and guidance share one queue. The scheduler accounts for the service they use, the remaining command validity, and the storage available to collect pollutants.
- In matched benchmarks at both tested link allowances, all eight simultaneous priced-loss intervals favor SkimCue. The two planning comparators miss the terminal-mass guard at the wider allowance.
- With sixteen vessels at 1024 bit/s, mean grant-and-report traffic drops from 2661 to 293 IP bytes relative to Ask-type. Command-and-renewal traffic rises from 1798 to 1858 IP bytes.

## Method overview

The gateway updates its state with arrived reports and its service history. It considers waiting, requesting a report, issuing guidance, reassigning a target, and paired intents. A two-stage forecast scores pollutant burden, emitted bytes, and the continuation available after the next observation. The gateway chooses the lowest-scoring feasible intent. Vessel propulsion follows timely, valid guidance while storage remains available.

## Quick start

Use CPython 3.11.15 on Linux x86-64 for the pinned reference results. Run these commands from the repository root.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
python scripts/run_trial.py --output artifacts/example
python scripts/repro_check.py artifacts/example
```

The example uses eight vessels and a 1024 bit/s link allowance. In this matched trial, SkimCue records a priced loss of 1015.41848 U·s, a terminal mass of 15.79984 U, and 2247 emitted bytes. POMCP records 1032.74421 U·s, 16.08556 U, and 3517 bytes. QMDP has a lower priced loss than SkimCue in this individual trial.

## Benchmarks

| Family | Setting and result | Saved view |
| --- | --- | --- |
| External comparisons | Four comparators at 1024 and 1800 bit/s. Mean paired priced loss falls by 0.76% to 14.40% across the comparisons. | [External comparison](assets/external_comparison.pdf) |
| Mechanism controls | Across the three profiles, cumulative burden versus Ask-type falls by 4.98% to 6.59%, and emitted traffic falls by 973 to 2308 bytes. Only the eight-vessel wider-allowance profile passes the terminal guard in these comparisons. | [Mechanism comparison](assets/mechanism_comparison.pdf) and [traffic accounting](assets/traffic_accounting.pdf) |
| Cross-profile comparisons | Fourteen exploratory profiles. Profile 14 has a 1.26% increase in mean paired priced loss relative to separate scheduling. | [Execution replay](assets/execution_replay.pdf) |
| Fixed-domain scaling | Four, eight, and sixteen vessels at two link allowances. Wider-allowance terminal intervals include zero. | [Scaling data](experiments/scale_quota_20261126/) |
| Rigid-body coastal basin | One matched eight-vessel run, four prescribed reassignment cases, and a paid-report intervention. | [Basin guide and logs](webots/README.md) |

The terminal guard requires the simultaneous upper bound for the relative terminal-mass change to be at most +1%. At 1800 bit/s, the POMCP and QMDP bounds are +1.93% and +1.66%. At sixteen vessels and 1024 bit/s, the burden interval against separate scheduling includes zero and traffic rises by 142 bytes. The delay ablation leaves its separate burden effect unresolved.

## Reproduce the benchmarks

The frozen plans identify the profiles, trial indices, and policy sets. Each policy in a trial shares the environment realization. Use a fresh directory under `artifacts/` for every run.

```sh
python scripts/reproduce_external.py --workers 6 --output artifacts/external
python scripts/reproduce_mechanism.py --workers 8 --output artifacts/mechanism
python scripts/reproduce_exploratory.py --only prototype replay --workers 2 --output artifacts/prototype
python scripts/reproduce_exploratory.py --only scale --workers 2 --output artifacts/scaling
python scripts/repro_check.py artifacts/external artifacts/mechanism artifacts/prototype artifacts/scaling
```

| Family | Missions | Outputs |
| --- | ---: | --- |
| External | 240 | Paired contrasts, guard decisions, and comparison plot |
| Mechanism | 360 | Paired contrasts, guard decisions, packet totals, and comparison plots |
| Prototype and replay | 336 + 2 | Profile summaries, paired effects, and recorded trajectory and packet playback |
| Fixed-domain scaling | 96 | Paired scaling intervals and a comparison plot |

The external and mechanism comparisons use two-sided paired Bonferroni intervals at simultaneous 95% coverage. The checker verifies mission endpoints, full-run comparison summaries, terminal guards, and archived replay arrays and events. It writes `repro_check.json` inside each output family and exits with a nonzero status on numerical mismatches. CPU and wall-clock timings can vary with load and hardware.

### Quick verification

```sh
python scripts/reproduce_external.py --trials 3 --workers 2 --output artifacts/quick-external
python scripts/reproduce_mechanism.py --trials 3 --workers 3 --output artifacts/quick-mechanism
python scripts/reproduce_exploratory.py --only prototype replay --trials 2 --workers 2 --output artifacts/quick-prototype
python scripts/reproduce_exploratory.py --only scale --trials 2 --workers 2 --output artifacts/quick-scaling
python scripts/repro_check.py artifacts/quick-external artifacts/quick-mechanism artifacts/quick-prototype artifacts/quick-scaling
```

The reference platform is Linux x86-64 on a 16-core AMD Ryzen 9 9950X. The lock file pins CPython-compatible NumPy, SciPy, Numba, llvmlite, Matplotlib, and their dependencies. The four mission endpoints match exactly in this environment. Prototype interval endpoints may differ by machine rounding.

To redraw the saved views and animations from included data:

```sh
python code/figures/plot_benchmarks.py --output artifacts/benchmark-plots
python scripts/render_animations.py --output artifacts/animations
```

## Directory structure

| Path | Contents |
| --- | --- |
| `assets/` | Visual overview, animations, and comparison plots |
| `code/pinn/` | Scheduler, comparator adapters, and numerical engine |
| `code/scripts/` | Physical model and packet-service support |
| `code/maintenance/` | Matched mission runners |
| `code/figures/` | Plotting from saved or regenerated results |
| `experiments/` | Frozen plans, benchmark records, and [data details](experiments/README.md) |
| `scripts/` | Benchmark entry points, checker, and animation renderer |
| `webots/` | Optional rigid-body basin, controller, and diagnostic runners |

## License

[MIT](LICENSE).
