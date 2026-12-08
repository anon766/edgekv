# Run one E6 arm from a fresh PACE account

## 1. Clone EdgeKV

```bash
git clone https://github.com/anon766/edgekv.git
cd edgekv
```

## 2. Build the vLLM environment and cache the model

Run this inside the interactive GPU allocation to build vLLM and download Qwen
to that node's local `/tmp` storage:

```bash
bash scripts/remote/pace/e6_fresh_account_setup.sh
```

When run outside an allocation, the script submits the build as a one-CPU CPU
job, using account `coc`, QOS `coc-ice`, and partition `ice-cpu` by default.
Override those if this account uses different Slurm access:

```bash
BUILD_ACCOUNT=<account> BUILD_QOS=<qos> BUILD_PARTITION=<cpu-partition> \
  bash scripts/remote/pace/e6_fresh_account_setup.sh
```

To explicitly build inside the current allocation or queue a separate CPU job,
set `BUILD_MODE=inline` or `BUILD_MODE=queued`. Inline builds use the allocation's
resources. The build job's standard request is 32 GB of RAM, so use a suitably
sized allocation; the earlier 8 GB desktop allocation may be too small.
Inside Slurm, the vLLM environment, uv package cache, and Hugging Face model all
go under `/tmp/edgekv-$USER-$SLURM_JOB_ID`. This avoids scratch quota limits.
Keep setup and the arm run in the same interactive allocation: `/tmp` is local
to the node and is cleared when that allocation ends. If you start a new
allocation, rerun setup to rebuild and recache them. Outside Slurm, the script
falls back to `$HOME/scratch/edgekv`.

Setup also initializes the AgentX trace submodule if needed, then runs its
`fetch_data.sh` to create `third_party/agentic-kv-cache/data/agentx.pkl`. The
trace fetch can download about 1.1 GB and is skipped on later runs when the
prepared pickle already exists.

## 3. Allocate an interactive GPU

Use the account's permitted GPU partition and QOS. For a 64-session run, request
at least 4 CPUs and 160 GB of system RAM; smaller runs may need less. The vLLM
worker script's `#SBATCH` settings do not apply inside an interactive allocation.

For example:

```bash
salloc --account=coc --qos=coc-ice --partition=ice-bw-gpu \
  --gres=gpu:rtx_pro_6000_blackwell:1 \
  --cpus-per-task=4 --mem=160G --time=12:00:00
srun --pty bash -l
cd ~/edgekv
```

## 4. Launch one or more arms in the background

Run setup and this command inside the same allocated GPU session. Pass one or
more arm indexes (`0`–`4`). They run sequentially, then one report is generated.
An optional final argument sets the campaign tag:

```bash
bash scripts/remote/pace/e6_run_arm_interactive.sh 0 1 2
```

To run 32 sessions per arm, set `SESSIONS=32`. `MAXSEQS` defaults to the same
value, and the report/progress files use the selected session count:

```bash
SESSIONS=32 bash scripts/remote/pace/e6_run_arm_interactive.sh 0 1 2
```

Arm indexes: `0` LRU, `1` Tiering LRU, `2` placement only, `3` fetch only,
`4` full proactive EdgeKV. Arms 2, 3, and 4 all use proactive mode for their
enabled EdgeKV components. Each arm runs `fixed:1` and `fixed:64` output cells
at the configured session count. The
script prints the log path; monitor it with `tail -f <log-path>`. It continues
to the next arm if one arm fails and reports the aggregate results at the end.
