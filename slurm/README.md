# Slurm scripts

All scripts write their logs to `slurm/logs/` (`#SBATCH --output=slurm/logs/<name>_%j.out`).
Keep every log — they are the evidence for the report, including queue blockers.
Submit every script from the repo root, e.g. `sbatch slurm/cpu_smoke.sbatch`.
Partitions (`cpu`, `gpu`) and GPU models are in `env/cluster.md`.

| Script | Partition / resources | Purpose | Status |
|--------|-----------------------|---------|--------|
| `prep_data.sbatch` | cpu, 4 cores, 8 GB, 30 min | Step 4: download corpus, clean, train/val split | done (jobs 25843, 26989, 27918; 81-work corpus 28436) |
| `tokenize.sbatch` | cpu, 4 cores, 8 GB, 30 min | Step 5: BPE tokenizer, encode `.bin` files, round-trip test | done (jobs 26101, 27919; 81-work corpus 28437) |
| `train_check.sbatch` | cpu, 8 cores, 8 GB, 30 min | Step 6a: single-device `train.py` on `tiny.bin`, 200 steps | done (jobs 26102, 28297: identical losses) |
| `ddp_cpu_check.sbatch` | cpu, 8 cores, 8 GB, 30 min | Step 6b: `train.py` with 1 and 2 gloo processes | done (job 27920) |
| `cpu_smoke.sbatch` | cpu, 8 cores, 16 GB, 45 min | Step 7: full pipeline on the tiny subset (`scripts/pipeline_tiny.sh`), 50 steps | done (jobs 26995, 27921) |
| `job_A_haskell_1gpu.sbatch` | gpu, 1 GPU on haskell (RTX 6000 Ada), 8 cores, 32 GB, 2 h | fp32 ×3, seq-len sweep 128/512/1024 ×3, bf16 ×3, profiler run | done (job 32017) |
| `job_B_julia_1gpu.sbatch` | gpu, 1 RTX PRO 6000 Blackwell on julia (`--gres=gpu:rtx6000bb:1`), 8 cores, 32 GB, 1 h | fp32 ×3, bf16 ×3 (GPU generation comparison) | done (job 32366) |
| `job_C_haskell_2gpu.sbatch` | gpu, 2 RTX 6000 Ada on haskell (`--gres=gpu:rtx6000ada:2`), 16 cores, 64 GB, 1 h | DDP ×3 with `NCCL_P2P_DISABLE=1`, profiler run, DDP ×3 with P2P on, NCCL transport probes | done (job 32368) |
| `job_D_crossnode.sbatch` | gpu, 2 nodes (fortran + julia), 1 task and 1 RTX PRO 6000 Blackwell per node, 8 cores, 32 GB, 1 h | NCCL probe (30 steps) + cross-node DDP fp32 ×3 | done (job 37281; NCCL over TCP sockets) |
| `job_E_cpu_threads.sbatch` | cpu, 64 logical CPUs (= 32 physical cores × 2 SMT), 32 GB, 6 h | 1–32 threads pinned one per physical core (`OMP_PLACES=cores`, `OMP_PROC_BIND=close`) + 64 threads on 32 cores (SMT), ×3, 50 steps (timing only) | done (job 31986; cancelled attempts 28597, 28616, 31985 kept in the job index) |
| `job_opt_compile.sbatch` | gpu, 1 GPU on haskell, 8 cores, 32 GB, 45 min | Step 12: fp32 vs fp32 `--compile`, ×3 each, interleaved; prediction and results in `docs/optimization.md` | done (job 32275 on the current corpus; first run 28862 on the previous corpus; failed attempts 28658, 28778 kept as evidence) |

No script sets `--account` or `--qos`; the cluster assigns them (assignment §7).

## Jobs that depend on each other

`prep_data` → `tokenize` → everything else: each step reads what the previous one
wrote, so submitting them all at once makes the later jobs fail (jobs 27914–27916).
Chain them so Slurm starts each job only after the previous one succeeded:

```bash
J1=$(sbatch --parsable slurm/prep_data.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 slurm/tokenize.sbatch)
sbatch --dependency=afterok:$J2 slurm/cpu_smoke.sbatch
```

See `REPRODUCE.md`, "Run Phase 1 in one go".

## Queue evidence

When a GPU job is pending, save the queue state so it can be reported as a
measured blocker:

```bash
squeue --me --start > slurm/logs/queue_$(date +%Y%m%d_%H%M).txt
```