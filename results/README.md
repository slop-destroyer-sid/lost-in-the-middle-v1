# Results files

- `raw_results.json`: preserved 50-trial baseline outputs from the uploaded project.
- `run_metadata.json`: reconstructed run settings and observed log statistics. It distinguishes settings inferred from the archived script from metadata absent in the original log.
- `evaluation.csv`: trial-level evaluation regenerated from `raw_results.json`.
- `position_summary.csv`: answer/evidence accuracy and descriptive response-time statistics by position.
- `accuracy_by_position.png`: current accuracy plot, including Wilson 95% intervals.
- `response_time_by_position.png`: current response-time distribution plot.

The old 25-trial run is stored in `../archive/legacy_v1/`. The duplicate `raw_results_30docs_baseline.json` was omitted because it was byte-identical to `raw_results.json`.

No new model calls were made while preparing this package.
