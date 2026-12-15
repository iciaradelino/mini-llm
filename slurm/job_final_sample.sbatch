#!/bin/bash
#SBATCH --job-name=job_final
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm/logs/job_final_%j.out
#SBATCH --error=slurm/logs/job_final_%j.err

# Final model + text samples (plan step 13), for the presentation demo.
#
# Trains the baseline model three times, each from scratch, and samples from each,
# so the slides can show what the model learns as training goes on:
#   1. 50 steps   (almost untrained)
#   2. 500 steps  (exactly the setup of the benchmark runs, val loss ~4.93)
#   3. FINAL_STEPS steps (longer run; val loss logged every 250 steps)
# bf16, 1 GPU: at 13.6-24.3 ms/step (jobs A, B) all three take a few minutes.
# One epoch of train.bin is ~546 steps (8.95M tokens / 16,384 per step), so the
# final run sees the data ~5x; dropout 0.1 limits overfitting. If VAL loss in the
# log starts rising before the end, resubmit with a smaller FINAL_STEPS.
#
# Rows go to results/final_runs.csv, NOT results/runs.csv (these are not timing
# experiments). Checkpoints go to checkpoints/ (git-ignored, ~56 MB each).
#
# Submit from the repo root:
#   sbatch slurm/job_final_sample.sbatch
#   sbatch --export=ALL,FINAL_STEPS=2000 slurm/job_final_sample.sbatch   # other length
# Samples are in slurm/logs/job_final_<jobid>.out and slurm/logs/samples_<jobid>.txt

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm/logs checkpoints

echo "=================================================="
echo "Job ID: ${SLURM_JOB_ID:-local} | Node: $(hostname) | Start: $(date)"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "=================================================="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

module load pytorch/2.8.0
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

SEED=1337
FINAL_STEPS=${FINAL_STEPS:-3000}
JOBID=${SLURM_JOB_ID:-local}
SAMPLES=slurm/logs/samples_${JOBID}.txt
# Prompts for the demo; edit freely. The first is the opening of Don Quijote, which IS
# in the training split (data/README.md): with enough steps the model may continue it
# almost word for word (memorisation). The other two are generic openings, which show
# whether it produces new, Spanish-looking text of its own.
PROMPTS=("En un lugar de la Mancha" "La noche era" "—¿Qué quiere usted? —dijo")

test -s data/tokenized/train.bin -a -s data/tokenized/val.bin -a -s data/tokenized/tokenizer.json \
  || { echo "[ERROR] data/tokenized/ incomplete: run prep_data + tokenize first (REPRODUCE.md)"; exit 1; }

train() {   # train <steps> <label> <extra args...>
  local steps="$1" label="$2"; shift 2
  echo; echo "=== [TRAIN] $label: $steps steps | $(date '+%F %T') ==="
  torch-python src/train.py --device cuda --precision bf16 --seed "$SEED" \
      --data_dir data/tokenized --max_steps "$steps" \
      --job final --experiment "$label" --runs_csv results/final_runs.csv \
      --save_checkpoint "checkpoints/${label}.pt" "$@"
}

sample() {  # sample <label>
  local label="$1"
  echo; echo "=== [SAMPLE] $label ===" | tee -a "$SAMPLES"
  for prompt in "${PROMPTS[@]}"; do
    torch-python src/sample.py --checkpoint "checkpoints/${label}.pt" --device cuda \
        --prompt "$prompt" --num_samples 2 --max_new_tokens 120 \
        --temperature 0.8 --top_k 200 --seed "$SEED" | tee -a "$SAMPLES"
  done
}

FAILED=0
train 50  final_steps50  --warmup_steps 10 --eval_interval 50 --timing_warmup 5 || FAILED=$((FAILED+1))
sample final_steps50 || FAILED=$((FAILED+1))

train 500 final_steps500 --eval_interval 100 || FAILED=$((FAILED+1))
sample final_steps500 || FAILED=$((FAILED+1))

train "$FINAL_STEPS" "final_steps${FINAL_STEPS}" --dropout 0.1 --eval_interval 250 \
    --checkpoint_interval 500 || FAILED=$((FAILED+1))
sample "final_steps${FINAL_STEPS}" || FAILED=$((FAILED+1))

# Greedy decoding (temperature 0) on the final model: deterministic, good for a slide
echo; echo "=== [SAMPLE] final_steps${FINAL_STEPS}, greedy ===" | tee -a "$SAMPLES"
torch-python src/sample.py --checkpoint "checkpoints/final_steps${FINAL_STEPS}.pt" --device cuda \
    --num_samples 1 --max_new_tokens 120 --temperature 0 | tee -a "$SAMPLES"

echo "=================================================="
echo "Job final finished: $(date) | failed steps: $FAILED | samples: $SAMPLES"
echo "=================================================="
exit $(( FAILED > 0 ? 1 : 0 ))
