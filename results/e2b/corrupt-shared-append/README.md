# Quarantined: shared-append corruption (2026-10-11)

These three files were written by THREE Slurm jobs at once (one per device, same seed),
all appending to `sweep_e2b_seed<N>.jsonl` on /storage/project. Appends from different
nodes are not atomic on this filesystem: 49 / 41 / ≥1 lines are unparseable and a few
lines are SPLICES of two rows that still parse (e.g. a "Belady-leaf" row carrying
`oracle_stalls: true` and 56 TB of link traffic). Nothing in them is citeable.

Kept as the record of the failure. The main grid was rerun with one output file per
job (`sweep_e2b-j<JOBID>_seed<N>.jsonl`). The resume logic in `tier_sweep.py` globs
`sweep_*_seed<N>*.jsonl*`, so these files had to be moved OUT of `results/e2b/` or the
spliced rows would have been treated as finished cells.
