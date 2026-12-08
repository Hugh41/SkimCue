# Benchmark archive

The plans define paired profiles, policy sets, and trial indices. The external and mechanism records retain the mission summaries and interval estimates used by the checker. The prototype and scaling folders provide exploratory summaries. [Execution replay inputs](paired_execution/illustration/) record mass, paths, terminal fields, packet events, and quota totals for the matched playback.

The [reference directory](reproduction_reference/) stores unrounded per-mission endpoints and rounded external and mechanism comparison summaries. Entries in the source checksum record distinguish archived execution fingerprints from the current source paths and checksums.

The archive distributes summary and plotting data. A fresh run writes complete numerical mission output under its chosen directory in `artifacts/`. See the [benchmark commands](../README.md#reproduce-the-benchmarks). To render the shipped results without running missions:

```sh
python code/figures/plot_benchmarks.py --output artifacts/benchmark-plots
```
