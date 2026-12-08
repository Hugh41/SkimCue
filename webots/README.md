# Coastal cleanup basin

This Webots R2025a demonstration runs the SkimCue and Ask-type policies against native rigid-body vessel poses. The registered eight-vessel deployment, 6 m square, 60 s horizon, two pollution sources, and 1024 bit/s quota are shared. Both policies start from the same known state and draw from the same packet-erasure and report-noise realization. The numerical comparisons run on a separate finite-volume reference platform.

## Selection for the paired demonstration

Use the first registered paired trial in the eight-vessel, 1024 bit/s profile of the mechanism comparison, which matches the main eight-vessel tight-quota benchmark and includes the Ask-type control. SkimCue and Ask-type share the registered stochastic realization. Run this pair once with the final world and collision-avoidance settings, and retain the result regardless of the direction of the contrasts. The render is accepted only if the native-step audit finds zero overlaps between the projected hull envelopes. Keep any failed dynamics check and correct the implementation using this same registered pair.

## Run and render

From the SkimCue repository root, install the pinned dependencies and run:

```sh
python webots/run.py --webots /path/to/webots --output artifacts/webots-pair
python webots/plot_bay.py artifacts/webots-pair artifacts/webots-figures
```

The application executable on macOS is inside the Webots app bundle. Pass the desktop application executable for hardware-rendered camera exports. The main interactive viewport is disabled during batch runs. The camera devices produce native PNGs at 2000–2200 px width with antialiasing. Use `--no-capture` for logs alone. Each invocation needs a fresh output directory.

The committed world and material maps are ready to use. To regenerate them, run `python webots/build_world.py`. When running from a separate experiment directory, pass `--repo` with the location of the public SkimCue checkout.

## Model and records

- **Water and land.** Webots' native fluid volume provides buoyancy and vertical damping. The optical surface uses wave normals and an environment map. A separate oil layer is drawn from the evolving conservative finite-volume field. Two Gaussian releases, advection, diffusion, source mass and capacity-limited removal follow the numerical setup. The undulating shoreline blends photo-derived grass, rock and sand materials. Individually shaped rocks, railings, mooring posts, and the antenna feed use scene geometry.
- **Vessels.** The original white twin hulls, brown deck covers and black electronics retain their visual geometry. Each vessel uses two immersed collision bodies, an 8.4 kg nominal mass and an explicit inertia tensor. Horizontal drag has linear and quadratic terms. Independently driven thrusters have first-order rotational response and thrust proportional to signed squared speed. Gaussian collection weights follow the native vessel heading at the bow intake. These are representative simulation parameters. The shared local controller steers around neighboring hulls using measured position and predicted clearance, with forward-thrust gating and short braking when needed. It leaves the gateway targets and command validity rules intact. The vessel can coast after propulsion stops.
- **Timing.** Webots integrates at 10 ms. The oil plant and delivery grid use 50 ms. The public policy engine executes the gateway queries at gaps of 0.5, 1 or 2 s; its serialized link runs at 32 kbit/s with 40 ms propagation, a one-second quota and three-second command validity from generation. The grant, report, command and renewal sizes are 41, 81, 57 and 41 IP bytes. Propulsion is gated at every native step by the applied command's validity and available capacity.
- **Outputs.** `trace.csv` records mission time, load, collection and task bytes. `motion.csv` records poses, capacity, validity, speed and thrust. `events.json` records the query, emission, erasure, arrival, application and expiry events. The visual captions use the labelled field-update times; the native camera acquires on the following 10 ms step. `summary.json` records the integrated burden, conservation residual, minimum center spacing, and projected hull overlap count over native physics ticks.

## Coast materials

The grass and shore albedo maps use photographs by Rob Tuytel. The irregular rock meshes use the shore normal map. The source assets are CC0. [Aerial Grass Rock](https://polyhaven.com/a/aerial_grass_rock) · [Coast Sand Rocks 02](https://polyhaven.com/a/coast_sand_rocks_02)

## Reference demonstration pair

| Policy | Cumulative burden (U·s) | Emitted task bytes | Terminal mass (U) | Minimum center spacing (m) |
| --- | ---: | ---: | ---: | ---: |
| SkimCue | 1055.747 | 2491 | 16.503 | 1.662 |
| Ask-type | 1083.922 | 4325 | 16.840 | 1.653 |

Both policies recorded zero overlapping projected hull envelopes after the heading correction. An earlier attempt with the same registered trial failed the hull-envelope audit. The braking and thrust allocation were corrected before capturing the accepted pair. The selection rule and trial index stayed fixed.

## Heading-control correction and registered rerun

The selected pair is still the first registered eight-vessel, 1024 bit/s mechanism trial. The same stochastic inputs serve both policies. The local mixer now reserves differential authority before allocating surge. It slows or brakes before sharp turns, suppresses unintended longitudinal thrust while pivoting, and aligns toward the measured course near command expiry while propulsion is still permitted. The hull, mass, inertia, damping, thrust response, oil plant and gateway policy are unchanged. Previous motion is audited against the same pair using the former controller.

The prescribed three-vessel diagnostic uses this basin and the same motion and finite-volume dynamics. All four cases reuse the previous four-lobe initial field and the 0.82 U later release, remapped to the square basin with mass preserved. The registrations are hold, switch at 6.4 s, switch at 13.44 s, and switch at 6.4 s with storage capped at 0.16 U. These local prescribed targets isolate timing and storage from the packet policy. When storage is exhausted, propulsion stops under the same rule used in the matched pair.

```sh
python webots/run.py --webots /path/to/webots --media-step 1 --output artifacts/webots-pair
python webots/run.py --webots /path/to/webots --reassignment --media-step 1 --output artifacts/webots-reassignment
python webots/plot_bay.py artifacts/webots-pair artifacts/webots-figures
python webots/plot_bay.py --reassignment artifacts/webots-reassignment artifacts/webots-figures
```

The heading audit samples planar velocity and hull yaw every 10 ms. Its moving threshold is 0.05 m/s and its angle is the absolute wrapped difference between over-ground course and hull yaw. Coasting samples are included in the moving result, and a separate row covers motion while propulsion is enabled.

## Heading audit and prescribed cases

The previous and corrected heading distributions, mission totals and mass balances are in [heading_audit.json](heading_audit.json). SkimCue's median and 95th percentile over moving samples change from 6.30°/18.04° to 4.43°/17.56°. Ask-type changes from 4.95°/27.76° to 5.23°/28.07°. The slower over-ground samples include passive drift after expiry, and neither policy records a reverse-course sample above the moving threshold.

The early prescribed switch increases total removal from 0.515 U to 0.716 U compared with holding. The delayed switch is close to holding. In the limited case the middle vessel fills its 0.16 U bin, loses further propulsion and diverges from the unrestricted early path. No hull envelope overlaps were observed in the four cases.

## Paid-report intervention

The [registered plan](paid_report_plan.json) defines a four-vessel continuation with two common prefixes and four matched futures per prefix. The three report interventions share the refined command selector. The fourth arm reuses the relative-value adapter. The branch occurs at 12.30 s, the first 50 ms service tick after the original registered time.

```sh
python webots/run_paid_report.py --webots /path/to/webots --workers 4 --output artifacts/paid-report
python webots/analyze_paid_report.py artifacts/paid-report
```

With a headless Linux installation, add `--xvfb /path/to/Xvfb` to the run command. The runner preserves the first timings. The analysis checks the complete native prefix within each history and matches the two paid-arm packet logs before computing differences.

[Reference results](paid_report_reference/analysis.json) contain the 32 registered missions, the qualification totals, and the history-wise paired effects.
