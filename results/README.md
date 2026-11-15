# Results

Each `mri-bench bench` call writes one folder:

```
results/<device>/<framework>-<device>-<mode>-<UTC timestamp>/
  summary.jsonl     one line per configuration: timings, CI, throughput, first-call time
  run.json          CLI config, environment (versions, device kind), peak memory
  outputs/*.npy     raw (N, 64) outputs for numerical comparison (git-ignored)
```

`mri-bench compare` writes `numerics.csv`, and the notebook's summary cell writes `performance.csv`.

Commit `summary.jsonl`, `run.json` and the CSVs for runs that appear in the report. Keep the raw `.npy` outputs on Google Drive.
