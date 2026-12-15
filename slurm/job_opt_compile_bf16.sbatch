#!/bin/bash
#SBATCH --job-name=job_opt_bf16
#SBATCH --partition=gpu
#SBATCH --nodelist=haskell
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/job_opt_bf16_%j.out
#SBATCH --error=slurm/logs/job_opt_bf16_%j.err

# Follow-up of step 12: before/after of torch.compile in bf16 on 1 GPU (haskell), ONE
# bundled job. Prediction: docs/optimization_bf16.md (committed before any run of this job).
#   baseline bf16 x3 and bf16 --compile x3, interleaved (baseline, compiled, baseline, ...)
#   so slow drift in the node affects both variants equally.
# Same settings for both: seed 1337, global batch 64, seq 256, 500 steps, default lr
# schedule. Only --compile differs. 500 steps gives val_loss_500 for the 2% rule.
# Then one extra profiled bf16 run (not compiled) to measure the share of small
# operations in the bf16 step; its row is marked PROFILED and is not used for timings.
#
# Before submitting: git pull (needs docs/optimization_bf16.md merged and --compile in
# src/train.py) and data/tokenized/ built from the CURRENT corpus (8,952,876 train
# tokens = 17905752 bytes in train.bin; the log prints the size).
# Submit from the repo root:   sbatch slurm/job_opt_compile_bf16.sbatch
# If pending:  squeue --me --start > slurm/logs/queue_$(date +%Y%m%d_%H%M).txt

set -uo pipefail          # no -e: one failed run must not kill the rest of the bundle
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm/logs results/profiles

echo "=================================================="
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Start: $(date)"
echo "=================================================="

module load pytorch/2.8.0
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

# torch.compile (Triton) needs a C compiler and the container has none. The host has gcc
# 10.4.1 on CVMFS; bind /cvmfs into the container and point CC at it (same as
# slurm/job_opt_compile.sbatch). Applies to every run of this job, baseline included.
export APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}/cvmfs"
export CC=/cvmfs/software.eessi.io/versions/2023.06/compat/linux/x86_64/usr/bin/gcc

JOB=opt
SEED=1337                 # same seed everywhere: required by the correctness rule
REPEATS=3
FAILED=0

nvidia-smi
torch-python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))" \
  || { echo "[ERROR] no CUDA device"; exit 1; }
test -s data/tokenized/train.bin -a -s data/tokenized/val.bin \
  || { echo "[ERROR] data/tokenized/{train,val}.bin missing"; exit 1; }
echo "train.bin size: $(stat -c %s data/tokenized/train.bin) bytes (current corpus: 17905752)"
grep -q -- "--compile" src/train.py \
  || { echo "[ERROR] src/train.py has no --compile: git pull first"; exit 1; }

# Fail fast: does torch.compile work in bf16 inside the container on this GPU? Smoke row
# only; if it fails the bundle would only produce failed rows.
echo; echo "=== [CHECK] torch.compile bf16, 30 steps | $(date '+%F %T') ==="
if ! torch-python src/train.py --device cuda --seed "$SEED" --job smoke \
      --experiment compile_check_bf16 --runs_csv results/smoke_runs.csv \
      --data_dir data/tokenized --precision bf16 --max_steps 30 --eval_interval 30 --compile; then
  echo "[ERROR] torch.compile does not work here in bf16: report as 'could not run' with this log"
  exit 1
fi

# run <label> <train.py args...>   (continues on failure, counts failures)
# Every run gets its own empty Inductor/Triton cache directory (and the Inductor caches
# are disabled), so each compiled run pays the full cold compile cost and its wall_s
# shows it. Without this, the compile_check run above would warm the cache for them.
# Arguments given after the label override the defaults below (argparse: last one wins).
run() {
  local label="$1"; shift
  local cache; cache=$(mktemp -d)
  echo; echo "=== [RUN] $label | $(date '+%F %T') ==="
  if env TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TORCHINDUCTOR_CACHE_DIR="$cache/inductor" \
        TRITON_CACHE_DIR="$cache/triton" \
        torch-python src/train.py --device cuda --seed "$SEED" --job "$JOB" \
        --experiment "$label" --data_dir data/tokenized \
        --precision bf16 --seq_len 256 --max_steps 500 --eval_interval 100 \
        --summary_json "slurm/logs/job_opt_bf16_${SLURM_JOB_ID:-local}_${label}.json" "$@"; then
    echo "=== [OK] $label ==="
  else
    echo "=== [FAILED] $label (exit $?) ==="; FAILED=$((FAILED + 1))
  fi
  rm -rf "$cache"
}

for r in $(seq 1 $REPEATS); do
  run "opt_bf16_r$r"
  run "opt_bf16_compile_r$r" --compile
done

# Profiled bf16 run, NOT compiled: trace of 5 steps after the 20-step timing warm-up
# (+2 profiler warm-up steps), so it needs >= 27 steps. Writes
# results/profiles/opt_opt_bf16_profile_<time>_ops.txt (commit it). Its runs.csv row is marked
# PROFILED: profiler overhead distorts its timings, so never compare it with the runs above.
run "opt_bf16_profile" --max_steps 50 --eval_interval 50 \
  --profile --profile_steps 5 --profile_dir results/profiles

echo "=================================================="
echo "Job opt (bf16) finished: $(date) | failed runs: $FAILED"
echo "=================================================="
exit $(( FAILED > 0 ? 1 : 0 ))
