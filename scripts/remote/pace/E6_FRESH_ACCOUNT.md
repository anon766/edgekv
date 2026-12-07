# Run one E6 arm from a fresh PACE account

## 1. Clone EdgeKV

```bash
git clone https://github.com/anon766/edgekv.git
cd edgekv
```

## 2. Build the vLLM environment and cache the model

Run this inside an active interactive allocation to build vLLM there, then
download Qwen to the account's own Hugging Face cache:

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
The uv download cache defaults to node-local temporary storage (`$TMPDIR` or
`/tmp`) so large NVIDIA wheels do not use the account's scratch quota. The
installed environment and Hugging Face model remain under the account's scratch
paths.

## 3. Allocate an interactive GPU

Use the account's permitted GPU partition and QOS. For a 64-session run, request
at least 4 CPUs and 160 GB of system RAM; the vLLM worker script's `#SBATCH`
settings do not apply when it is launched inside an interactive allocation.

For example:

```bash
salloc --account=coc --qos=coc-ice --partition=ice-bw-gpu \
  --gres=gpu:rtx_pro_6000_blackwell:1 \
  --cpus-per-task=4 --mem=160G --time=12:00:00
srun --pty bash -l
cd ~/edgekv
```

## 4. Launch one arm in the background

Run this inside the allocated GPU session. Pass the arm index (`0`–`4`); an
optional second argument sets the campaign tag:

```bash
bash scripts/remote/pace/e6_run_arm_interactive.sh 0
```

Arm indexes: `0` LRU, `1` Tiering LRU, `2` placement only, `3` fetch only,
`4` full proactive EdgeKV. Each arm runs `fixed:1` and `fixed:64` cells. The
script prints the log path; monitor it with `tail -f <log-path>`.
