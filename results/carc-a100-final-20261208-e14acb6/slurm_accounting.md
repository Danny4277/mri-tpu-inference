# Slurm accounting for the final A100 job

Two records exist. They are kept apart because only one of them is complete.

## Final accounting (authoritative)

Retrieved with `sacct` by the job owner after the job ended, and supplied by them for this folder.
It is not in the job's archives.

| Field | Value |
|---|---|
| State | COMPLETED |
| Exit code | 0:0 |
| Elapsed | 01:09:47 |
| Start | 2026-12-08 02:38:23 (cluster local time) |
| End | 2026-12-08 03:48:10 (cluster local time) |
| Resources | 1 A100 GPU, 4 CPUs, 64 GB host memory |
| Batch step MaxRSS | 45,151,280 KiB (reported as 43.06 GiB) |
| Billing | 28 |

The MaxRSS is the batch step's peak resident memory, covering the driver and every benchmark
process it started. It is well under the 64 GB reservation, and no step was killed.

## End-of-job snapshot (incomplete)

`results/FINAL/sacct-at-end.txt` in the job archive was written by the job itself, before it exited.
At that moment `sacct` still reported `RUNNING`, elapsed 01:09:25, with no end time, final exit code
or MaxRSS. Use the record above, not this snapshot.

Node names, partition, account and user names are left out of both records here.
