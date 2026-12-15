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
# Optional settings (environment variables; the defaults reproduce job 46786):
#   FINAL_STEPS              length of the final run (default 3000)
#   N_LAYER, N_HEAD, N_EMBD  model size (default 6, 6, 384 = the 13.87M baseline)
#   ONLY_FINAL=1             skip the 50- and 500-step runs
#   TEMPERATURE, TOP_K       sampling settings (default 0.8, 200; job 46786's tuning
#                            found 0.6 / 40 best, see slurm/logs/samples_tuning.txt)
# A non-default model size adds a tag to the labels, e.g. final_L8E512_steps3000.
#
# Submit from the repo root:
#   sbatch slurm/job_final_sample.sbatch
#   sbatch --export=ALL,FINAL_STEPS=2000 slurm/job_final_sample.sbatch   # other length
#   # bigger model (~29M params), same 3000 steps and dropout as the baseline run,
#   # so its val loss compares directly with job 46786 (4.03):
#   sbatch --export=ALL,N_LAYER=8,N_HEAD=8,N_EMBD=512,ONLY_FINAL=1,TEMPERATURE=0.6,TOP_K=40 \
#       slurm/job_final_sample.sbatch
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
N_LAYER=${N_LAYER:-6}
N_HEAD=${N_HEAD:-6}
N_EMBD=${N_EMBD:-384}
ONLY_FINAL=${ONLY_FINAL:-0}
TEMPERATURE=${TEMPERATURE:-0.8}
TOP_K=${TOP_K:-200}
MODEL_ARGS=(--n_layer "$N_LAYER" --n_head "$N_HEAD" --n_embd "$N_EMBD")
TAG=""
[ "$N_LAYER/$N_HEAD/$N_EMBD" != "6/6/384" ] && TAG="L${N_LAYER}E${N_EMBD}_"
echo "Model: $N_LAYER layers, $N_HEAD heads, width $N_EMBD | final run: $FINAL_STEPS steps | sampling: T $TEMPERATURE, top_k $TOP_K"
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
      --data_dir data/tokenized --max_steps "$steps" "${MODEL_ARGS[@]}" \
      --job final --experiment "$label" --runs_csv results/final_runs.csv \
      --save_checkpoint "checkpoints/${label}.pt" "$@"
}

sample() {  # sample <label>
  local label="$1"
  echo; echo "=== [SAMPLE] $label ===" | tee -a "$SAMPLES"
  for prompt in "${PROMPTS[@]}"; do
    torch-python src/sample.py --checkpoint "checkpoints/${label}.pt" --device cuda \
        --prompt "$prompt" --num_samples 2 --max_new_tokens 120 \
        --temperature "$TEMPERATURE" --top_k "$TOP_K" --seed "$SEED" | tee -a "$SAMPLES"
  done
}

FAILED=0
if [ "$ONLY_FINAL" != "1" ]; then
  train 50  "final_${TAG}steps50"  --warmup_steps 10 --eval_interval 50 --timing_warmup 5 || FAILED=$((FAILED+1))
  sample "final_${TAG}steps50" || FAILED=$((FAILED+1))

  train 500 "final_${TAG}steps500" --eval_interval 100 || FAILED=$((FAILED+1))
  sample "final_${TAG}steps500" || FAILED=$((FAILED+1))
fi

FINAL="final_${TAG}steps${FINAL_STEPS}"
train "$FINAL_STEPS" "$FINAL" --dropout 0.1 --eval_interval 250 \
    --checkpoint_interval 500 || FAILED=$((FAILED+1))
sample "$FINAL" || FAILED=$((FAILED+1))

# Greedy decoding (temperature 0) on the final model: deterministic, good for a slide
echo; echo "=== [SAMPLE] $FINAL, greedy ===" | tee -a "$SAMPLES"
torch-python src/sample.py --checkpoint "checkpoints/${FINAL}.pt" --device cuda \
    --num_samples 1 --max_new_tokens 120 --temperature 0 | tee -a "$SAMPLES"

echo "=================================================="
echo "Job final finished: $(date) | failed steps: $FAILED | samples: $SAMPLES"
echo "=================================================="
exit $(( FAILED > 0 ? 1 : 0 ))
