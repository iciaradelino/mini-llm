# Reproducing the results

Every command below is copy-pasteable on the SciTech cluster. Submit everything
with `sbatch` from the repository root; **never run training on the login node**.
Phase 1 (sections 0–3) takes under 3 minutes of compute in three CPU jobs and
ends with a 50-step training run on the tiny subset. Each job needs the output of
the previous one: either wait for each job to finish (`squeue --me` is empty)
before submitting the next, or chain them as shown in "Run Phase 1 in one go".

## 0. Environment

### Get the code

```bash
git clone https://github.com/iciaradelino/mini-llm.git
cd mini-llm
```

All commands assume you stay in the repository root. `slurm/logs/` already exists
in the clone; Slurm writes every log there. The results in the report come from the tag
`v1.0-final` (`git checkout v1.0-final`), which marks the last commit of the project:
the code, `results/`, the job logs and the final report, scale-up plan and slides in `docs/`.

### Software

```bash
module load pytorch/2.8.0
torch-python -m pip install --user -r env/requirements.txt
```

`pytorch/2.8.0` is the only module needed. It runs PyTorch inside a container and
provides the `torch-python` launcher; every Slurm script calls `torch-python`, not
plain `python`, so the module's interpreter is used. torch is never pip-installed.

| Item | Version / value | Source |
|------|-----------------|--------|
| Module | `pytorch/2.8.0` (only module loaded) | `env/modules.md`, `slurm/logs/env_snapshot_27921.txt` |
| Python | 3.11.13 | jobs 26101, 27921 |
| PyTorch | 2.8.0+cu128 | job 27921 |
| CUDA | 12.8 (bundled with the PyTorch build) | `+cu128` suffix |
| NCCL | 2.27.3+cuda12.9 (bundled with PyTorch) | `NCCL INFO` lines in `slurm/logs/job_C_32368_nccl_p2p_on.log` |
| NVIDIA driver (haskell, julia) | 580.126.09 (driver supports CUDA up to 13.0; PyTorch uses its bundled CUDA 12.8) | `nvidia-smi` in jobs 28862 and 32366 |
| numpy | 2.3.2 (provided by the module) | job 26101 |
| tokenizers | 0.23.3 | `env/requirements.txt` |
| pandas / matplotlib | 3.1.0 / 3.11.2 (analysis only) | `env/requirements.txt` |
| Compiler / flags | none: the project is pure Python; PyTorch and its CUDA kernels come prebuilt in the module | — |
| Slurm account / QoS | none set; assigned by the cluster | assignment brief §7 |

Cluster hardware and partitions: `env/cluster.md`.

### Fixed settings

| Setting | Value |
|---------|-------|
| Random seed | 1337 in every run (`train.py --seed`, default) |
| Model | 6 layers, 6 heads, width 384, 13.87M parameters, vocabulary 8,192 |
| Data | 81 Project Gutenberg works, 12 held out for validation (`data/README.md`) |
| Pipeline contract | `docs/interfaces.md` (file formats, `train.py` flags, `runs.csv` rules) |

### Environment variables set by the Slurm scripts

| Variable | Value | Script |
|----------|-------|--------|
| `OMP_NUM_THREADS` | `$SLURM_CPUS_PER_TASK` (halved per rank in 2-process CPU DDP) | `train_check`, `ddp_cpu_check`, `cpu_smoke`, `job_A` |
| `TOKENIZERS_PARALLELISM` | `true` | `tokenize` |
| `RAYON_NUM_THREADS` | `$SLURM_CPUS_PER_TASK` | `tokenize` |
| `NCCL_P2P_DISABLE` | `1` only in the P2P-off runs of job C; NCCL then falls back to shared memory (SHM) instead of P2P, see the probe logs | job C |
| `NCCL_DEBUG` | `VERSION` in the runs (prints the NCCL version), `INFO` in the two 30-step transport probes | job C |
| `OMP_PLACES` / `OMP_PROC_BIND` | `cores` / `close`: one thread per physical core up to 32 threads | job E |
| `APPTAINER_BIND` | adds `/cvmfs`, so the container can see the host's gcc | `job_opt_compile` |
| `CC` | `/cvmfs/software.eessi.io/versions/2023.06/compat/linux/x86_64/usr/bin/gcc` (gcc 10.4.1): C compiler that Triton needs for `torch.compile` | `job_opt_compile` |
| `TORCHINDUCTOR_FORCE_DISABLE_CACHES` | `1` in the compiled runs, so each one pays the full (cold) compile cost | `job_opt_compile` |

### Run Phase 1 in one go

Each step reads the files the previous step writes, so submitting all jobs at once
fails (jobs 27914–27916 did exactly that). `--dependency=afterok:<id>` makes Slurm
start a job only after the previous one has finished successfully:

```bash
J1=$(sbatch --parsable slurm/prep_data.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 slurm/tokenize.sbatch)
J3=$(sbatch --parsable --dependency=afterok:$J2 slurm/cpu_smoke.sbatch)
echo "submitted $J1 -> $J2 -> $J3"
```

`squeue --me` shows the waiting jobs with reason `(Dependency)`. If one job fails,
the jobs after it are never started; check its log in `slurm/logs/`. Sections 1–3
describe each job and how to check its result.

## 1. Data (cpu partition)

```bash
sbatch slurm/prep_data.sbatch
```

| Resources | Runtime | Log |
|-----------|---------|-----|
| cpu, 1 task, 4 cores, 8 GB, 30 min limit | ~30 s with `data/raw/` already downloaded; ~18 min on a fresh account (81 downloads, job 32013), close to the limit | `slurm/logs/prep_data_<jobid>.out` |

`src/prepare_corpus.py` (standard library only) downloads 81 public-domain works from
Project Gutenberg's mirror, `https://gutenberg.pglaf.org/cache/epub/<id>/pg<id>.txt`
(Gutenberg asks automated downloads to use a mirror), into `data/raw/` (cached:
existing files are not downloaded again), strips the Gutenberg header, footer and
licence text, normalises to UTF-8 and writes:

- `data/clean/train/` — 69 works, 29.80 MB
- `data/clean/val/` — 12 works held out whole, 3.13 MB:
  *Poesías completas* (Machado), *Misericordia* (Galdós), *La Tribuna* (Pardo Bazán),
  *Cañas y barro* (Blasco Ibáñez), *Cuentos y diálogos* (Valera), *Don Álvaro*
  (Duque de Rivas), *Sab* (Gómez de Avellaneda), *El Buscón* (Quevedo),
  *Fuente Ovejuna* (Lope de Vega), *Niebla* (Unamuno), *Luces de bohemia*
  (Valle-Inclán), *Azul...* (Darío)
- `data/clean/catalog.csv` — one row per work with its literary movement and genre

The full list of works with Gutenberg IDs, movement, genre and split is in `data/README.md`.
Compute nodes reach Project Gutenberg (verified in jobs 25843, 26989 and 27918). If a node has
no internet, copy the 81 files into `data/raw/` first and the script uses them.

Check: the log ends with `Train Corpus Size: 29.80 MB`, `Val Corpus Size: 3.13 MB`
and `catalog.csv (81 works)`.

## 2. Tokenizer and encoding (cpu partition)

Needs `data/clean/` from step 1.

```bash
sbatch slurm/tokenize.sbatch
```

| Resources | Runtime | Log |
|-----------|---------|-----|
| cpu, 1 task, 4 cores, 8 GB, 30 min limit | ~15 s | `slurm/logs/tokenize_<jobid>.out` |

The job runs, in order:

```bash
torch-python src/train_tokenizer.py --vocab_size 8192   # BPE on data/clean/train only
torch-python src/encode.py --tiny_tokens 1500000         # .bin files + meta.json
torch-python src/test_roundtrip.py                       # decode(encode(text)) == text
sha256sum data/tokenized/*.bin data/tokenized/tokenizer.json
```

Outputs in `data/tokenized/`:

| File | Tokens |
|------|--------|
| `train.bin` | 8,952,876 |
| `val.bin` | 960,245|
| `tiny.bin` | 1,500,000 (prefix of `train.bin`) |
| `tokenizer.json`, `meta.json` | — |

Format: flat little-endian uint16, no header; load with
`np.memmap("data/tokenized/train.bin", dtype=np.uint16, mode="r")`.

Check: the round-trip test passes, and the token counts and SHA-256 hashes in the log
match `meta.json`. Reruns produce byte-identical files.

## 3. CPU smoke test (cpu partition)

Needs `data/raw/` from step 1 (the pipeline stops if fewer than 81 raw files exist).

```bash
sbatch slurm/cpu_smoke.sbatch
```

| Resources | Runtime | Log |
|-----------|---------|-----|
| cpu, 1 task, 8 cores, 16 GB, 45 min limit | ~1.5 min | `slurm/logs/cpu_smoke_<jobid>.out`, `slurm/logs/env_snapshot_<jobid>.txt` |

The job loads the module, saves `module list`, the Python version and `pip freeze`
to `slurm/logs/env_snapshot_<jobid>.txt`, then runs `scripts/pipeline_tiny.sh`:
prepare corpus → train tokenizer → encode → memmap check → 50 training steps on
`tiny.bin`. The training command it runs is:

```bash
torch-python src/train.py --data_dir data/tokenized_smoke --dataset tiny --device cpu \
    --seed 1337 --max_steps 50 --global_batch 16 --warmup_steps 5 \
    --eval_interval 25 --eval_iters 5 --log_interval 10 --num_threads 8 \
    --job smoke --runs_csv results/smoke_runs.csv \
    --experiment smoke_single_<jobid> --summary_json slurm/logs/smoke_summary_<jobid>.json
```

Smoke outputs go to `data/tokenized_smoke/` and `results/smoke_runs.csv` (both
git-ignored), so the test never touches `data/tokenized/` or `results/runs.csv`.

Expected result:
- the log ends with `[PIPELINE OK]`;
- training loss falls from about 9.07 (≈ ln 8192, a model that has learned nothing)
  to about 6.6, and the validation loss at step 50 is below 7;
- one row with `status = ok` is appended to `results/smoke_runs.csv`.

Reference runs: jobs 26995 and 27921 (validation loss at step 50: 6.79 and 6.80),
both on the earlier 30-work corpus. The 81-work corpus changes `tiny.bin`, so the
exact values differ slightly; the checks above still apply.

To also test 2-process DDP with the gloo backend:

```bash
sbatch --export=ALL,RUN_DDP=1 slurm/cpu_smoke.sbatch
```

### Correctness check

`src/check_correctness.py` fills the `valid` column of `results/runs.csv` (rule in
`README.md`, matching in `docs/interfaces.md` §5). It uses the standard library
only and takes milliseconds, so it can run on the login node:

```bash
python3 tests/test_check_correctness.py     # expected: last line starts with PASSED
python3 src/check_correctness.py            # after every job that adds rows
```

## 4. Experiments

All experiment jobs need `data/tokenized/` from sections 1–2 and append their rows
to `results/runs.csv`.

| Job | Script | Resources | Seed | What it runs | Status |
|-----|--------|-----------|------|--------------|--------|
| A | `slurm/job_A_haskell_1gpu.sbatch` | gpu, 1 GPU on haskell, 8 cores, 32 GB, 2 h | 1337 | fp32 ×3, seq-len sweep 128/512/1024 ×3, bf16 ×3, profiler run | **done**: job 32017, 16 rows; bf16 3.28× faster than fp32, same loss |
| B | `slurm/job_B_julia_1gpu.sbatch` | gpu, 1 RTX PRO 6000 Blackwell on julia (`--gres=gpu:rtx6000bb:1`), 8 cores, 32 GB, 1 h | 1337 | fp32 ×3, bf16 ×3 | **done**: job 32366, 6 rows; 2.1× (fp32) and 1.8× (bf16) faster than haskell |
| C | `slurm/job_C_haskell_2gpu.sbatch` | gpu, 2 RTX 6000 Ada on haskell (`--gres=gpu:rtx6000ada:2`), 16 cores, 64 GB, 1 h | 1337 | DDP ×3 with P2P off, profiler run, DDP ×3 with P2P on; NCCL transport probes | **done**: job 32368, 7 rows; 1.9× faster than 1 GPU; P2P on and off equally fast |
| D | `slurm/job_D_crossnode.sbatch` | gpu, 2 nodes (fortran + julia), 1 RTX PRO 6000 Blackwell each, 8 cores, 32 GB, 1 h | 1337 | NCCL probe (30 steps) + cross-node DDP fp32 ×3 | **done**: job 37281, 3 rows, all `valid = yes`; NCCL over TCP sockets (no InfiniBand): ~30 ms exposed communication per step, 42–53 ms/step, slower than 1 Blackwell GPU (37.8 ms) |
| E | `slurm/job_E_cpu_threads.sbatch` | cpu, 64 logical CPUs = 32 physical cores × 2 SMT threads, 32 GB, 6 h | 1337 | 1–32 threads pinned to physical cores + 64 threads on 32 cores (SMT), ×3, 50 steps (timing only, `valid = n/a`) | **done**: job 31986, 21 rows; speed-up 15.8× at 32 cores; SMT 6 % slower |
| opt | `slurm/job_opt_compile.sbatch` | gpu, 1 GPU on haskell, 8 cores, 32 GB, 45 min | 1337 | fp32 ×3 and fp32 `--compile` ×3, interleaved (step 12) | **done**: job 32275 on the current corpus, 6 rows, all `valid = yes`; `torch.compile` 0.86 % faster, prediction refuted; `docs/optimization.md` |

Rows from the first optimization job (28862) were trained on the corpus of
2026-11-01 (30 works). They are kept, never deleted, in
`results/runs_corpus_20261101.csv` (same schema), so that `check_correctness.py`
never compares them with runs on the current corpus. Every row in
`results/runs.csv` was trained on the current corpus: tokenizer `1c5df265502e`,
`train.bin` 8,952,876 tokens.

Submit each one from the repository root, e.g. `sbatch slurm/job_E_cpu_threads.sbatch`.
Job 28862 confirmed the GPU setup: partition `gpu`, `--gres=gpu:1`, node haskell
(NVIDIA RTX 6000 Ada Generation).
If a GPU job stays pending, save the queue state as evidence:
`squeue --me --start > slurm/logs/queue_$(date +%Y%m%d_%H%M).txt`.

After each job:

```bash
python3 src/check_correctness.py     # fills `valid` for the new rows
git add results/runs.csv slurm/logs/ results/profiles/
```

then commit, open a PR, and add the job to the job log index below.

## 5. Analysis

```bash
python3 src/check_correctness.py     # 1. fill `valid`
python3 src/summarize_results.py     # 2. tables in results/summary.md, plots in results/plots/
```

`summarize_results.py` needs pandas, numpy and matplotlib (`env/requirements.txt`;
on a laptop, `python3 -m pip install --user pandas matplotlib numpy`). Every value
it reports is the median of the repeats of one configuration; profiled runs are
left out of the timing tables.

## 6. Final model and samples

The experiment jobs never save checkpoints (no I/O inside timed runs), so the demo
model is trained again in its own job, with checkpoints kept, and `src/sample.py`
generates text from it. Same seed and data, so the 500-step model is the
benchmarked one (val loss 4.9253, identical to the Job B bf16 runs). Full results
and observations: `docs/text_generation.md`.

```bash
# Baseline model, 50 / 500 / 3,000 steps + samples (job 46786)
sbatch slurm/job_final_sample.sbatch

# Bigger model (8 layers, 8 heads, width 512 = 29.5M), 3,000 steps only (job 46804)
sbatch --export=ALL,N_LAYER=8,N_HEAD=8,N_EMBD=512,ONLY_FINAL=1,TEMPERATURE=0.6,TOP_K=40 \
    slurm/job_final_sample.sbatch

# Sampling settings comparison on the saved 3,000-step model (no training)
module load pytorch/2.8.0
srun -p cpu --cpus-per-task=4 --mem=8G --time=00:15:00 bash -c '
for T in 0.5 0.6 0.7; do
  for P in "—¿Qué quiere usted? —dijo" "La noche era" "En un lugar de la Mancha"; do
    torch-python src/sample.py --checkpoint checkpoints/final_steps3000.pt \
      --prompt "$P" --temperature $T --top_k 40 \
      --num_samples 3 --max_new_tokens 150 --seed 7
  done
done' | tee slurm/logs/samples_tuning.txt
```

| Resources | Runtime | Outputs |
|-----------|---------|---------|
| gpu, 1 GPU (any model), 8 cores, 32 GB, 30 min limit | ~2.5 min (job 46786), ~2 min (job 46804) | `slurm/logs/job_final_<jobid>.out`, `slurm/logs/samples_<jobid>.txt`, one row per training run in `results/final_runs.csv` (not `results/runs.csv`); checkpoints in `checkpoints/` (git-ignored) |

Check: the log ends with `failed steps: 0`, and the validation loss of each run
falls at every evaluation (`grep "VAL loss" slurm/logs/job_final_<jobid>.out`).

## Job log index

Every submitted job (job ID, script, dates, outcome). Raw logs are in `slurm/logs/`.

| Job ID | Script | Node | Started | Outcome |
|--------|--------|------|---------|---------|
| 25843 | `slurm/prep_data.sbatch` | julia | 2026-10-30 17:50 | completed, 30 s; first corpus build |
| 26101 | `slurm/tokenize.sbatch` | haskell | 2026-11-01 14:20 | completed, 11 s; round-trip test passed |
| 26102 | `slurm/train_check.sbatch` | fortran | 2026-11-01 14:22 | completed, 3.5 min; 200 steps, val loss 6.67 → 6.06 |
| 26989 | `slurm/prep_data.sbatch` | fortran | 2026-11-04 12:07 | completed, 30 s; corpus rebuilt, 18.30 MB clean |
| 26995 | `slurm/cpu_smoke.sbatch` | fortran | 2026-11-04 12:13 | completed, 1 min 12 s; `[PIPELINE OK]` |
| 27913 | `slurm/prep_data.sbatch` | fortran | 2026-11-09 16:37 | completed, 30 s; fresh clone (Phase 1 reproduction by another team member) |
| 27914 | `slurm/tokenize.sbatch` | fortran | 2026-11-09 16:37 | failed: submitted together with 27913, `data/clean/` did not exist yet |
| 27915 | `slurm/cpu_smoke.sbatch` | fortran | 2026-11-09 16:37 | failed: submitted together with 27913, only 3/30 raw files present |
| 27916 | `slurm/ddp_cpu_check.sbatch` | fortran | 2026-11-09 16:37 | failed: submitted together with 27913, `tiny.bin` did not exist yet |
| 27918 | `slurm/prep_data.sbatch` | fortran | 2026-11-09 16:37 | completed, <1 s (raw files cached); resubmission, with 27919–27921 chained after it via `--dependency` |
| 27919 | `slurm/tokenize.sbatch` | fortran | 2026-11-09 16:37 | completed, 11 s; round-trip test passed |
| 27920 | `slurm/ddp_cpu_check.sbatch` | fortran | 2026-11-09 16:38 | completed, 4.5 min; 1 vs 2 gloo processes, val loss at step 100: 6.4359 vs 6.4229 (0.2 %) |
| 27921 | `slurm/cpu_smoke.sbatch` | fortran | 2026-11-09 16:44 | completed, 1 min 11 s; `[PIPELINE OK]`; `env_snapshot_27921.txt` |
| 28297 | `slurm/train_check.sbatch` | fortran | 2026-11-10 19:54 | completed, 3.5 min; 200 steps, val loss 6.67 → 6.06, identical to job 26102 (same seed, same data) |
| 28436 | `slurm/prep_data.sbatch` | fortran | 2026-11-11 08:57 | completed, <1 s (raw files cached); 81-work corpus, 33.26 MB clean |
| 28437 | `slurm/tokenize.sbatch` | fortran | 2026-11-11 08:57 | completed, 18 s; 81-work corpus, round-trip test passed |
| 28581 | `slurm/prep_data.sbatch` | fortran | 2026-11-11 16:19 | completed, 2 s (raw files cached); current cleaning (editors' notes removed, PR #19): 81 works, 32.93 MB clean |
| 28582 | `slurm/tokenize.sbatch` | fortran | 2026-11-11 16:19 | completed, 17 s; tokenizer `1c5df265502e`, train.bin 8,952,876 tokens; round-trip test passed |
| 28597 | `slurm/job_E_cpu_threads.sbatch` | haskell | 2026-11-11 16:47 | cancelled after 20 min: `--cpus-per-task=64` gave 32 physical cores × 2 SMT threads (CPUs 4-35,260-291); its single row (`cpu_threads1_r1`, 15,259 ms/step) is not used |
| 28616 | `slurm/job_E_cpu_threads.sbatch` | — | 2026-11-11 17:07 | cancelled while pending (`QOSMaxCpuPerUserLimit`): `--hint=nomultithread` needs 128 logical CPUs, above the QoS limit of 64 |
| 28658 | `slurm/job_opt_compile.sbatch` | haskell | 2026-11-11 19:53 | failed in the 30-step compile check: `--device cuda` without an index crashed in `torch.cuda.set_device` (fixed in PR #27) |
| 28778 | `slurm/job_opt_compile.sbatch` | haskell | 2026-11-12 12:51 | failed in the 30-step compile check: Triton found no C compiler in the container (fixed in PR #28: bind `/cvmfs`, set `CC`) |
| 28862 | `slurm/job_opt_compile.sbatch` | haskell | 2026-11-12 17:03 | completed, 5.5 min; first successful GPU job; 6 runs, all `valid = yes`; `torch.compile` 0.75 % faster (prediction refuted, see `docs/optimization.md`); trained on the corpus of 2026-11-01, so its rows are in `results/runs_corpus_20261101.csv`; queue state in `slurm/logs/queue_*.txt` |
| 31985 | `slurm/job_E_cpu_threads.sbatch` | — | 2026-11-17 18:53 | cancelled while pending: submitted from an outdated checkout that still had `--hint=nomultithread`; resubmitted as 31986 |
| 31986 | `slurm/job_E_cpu_threads.sbatch` | fortran | 2026-11-17 18:55 | completed, 1 h 30 min; Job E on AMD EPYC 9755: 1–32 physical cores (pinned) + 64-thread SMT point, ×3; 21 rows, 0 failed; speed-up 15.8× at 32 cores (49 % efficiency), SMT 6 % slower |
| 32013 | `slurm/prep_data.sbatch` | fortran | 2026-11-17 19:13 | completed, 17.5 min; fresh account (hpca24), all 81 works downloaded from the mirror (~25 s each); 32.93 MB clean |
| 32016 | `slurm/tokenize.sbatch` | fortran | 2026-11-17 19:31 | completed, 23 s; tokenizer `1c5df265502e`, train.bin 8,952,876 tokens (identical to 28582); round-trip test passed |
| 32017 | `slurm/job_A_haskell_1gpu.sbatch` | haskell | 2026-11-17 21:00 | completed, 8 min; 16 runs, 0 failed; fp32 79.8 ms/step, bf16 24.3 ms/step (3.28×) with the same loss; seq-len sweep and profiler trace; queue state in `slurm/logs/queue_20261117_2006.txt` |
| 32275 | `slurm/job_opt_compile.sbatch` | haskell | 2026-11-18 14:07 | completed, 5 min 42 s; repetition of 28862 on the current corpus (8,952,876 tokens); 6 runs, all `valid = yes`; `torch.compile` 0.86 % faster, prediction still refuted |
| 32366 | `slurm/job_B_julia_1gpu.sbatch` | julia | 2026-11-18 19:06 | completed, 2 min; RTX PRO 6000 Blackwell; 6 runs, 0 failed; fp32 37.8 ms/step, bf16 13.6 ms/step; same loss as job A |
| 32368 | `slurm/job_C_haskell_2gpu.sbatch` | haskell | 2026-11-18 19:23 | completed, 4 min; 2 × RTX 6000 Ada, DDP; 7 runs, 0 failed; 41.5 ms/step (1.9× vs 1 GPU), 2.7 ms exposed communication; P2P off falls back to SHM with no slowdown; NCCL 2.27.3 |
| 37281 | `slurm/job_D_crossnode.sbatch` | fortran + julia | 2026-11-25 00:33 | completed, ~3 min; 2 × RTX PRO 6000 Blackwell on two nodes, DDP; 3 fp32 runs, 0 failed; NCCL used TCP sockets (`NET/Socket`, no InfiniBand); ~30 ms exposed communication, 42–53 ms/step vs 37.8 ms on 1 GPU (job 32366), so cross-node is slower than a single GPU; probe log `slurm/logs/job_D_37281_nccl_probe.log` |
| 46786 | `slurm/job_final_sample.sbatch` | fortran | 2026-12-15 15:52 | completed, 2.5 min; 1 × RTX PRO 6000 Blackwell, bf16; demo model trained 3 times with checkpoints: 50 / 500 / 3,000 steps, val loss 6.53 / 4.93 / 4.03 (500 steps identical to job B bf16); text samples in `slurm/logs/samples_46786.txt`; sampling settings compared afterwards with `srun` on the cpu partition (`slurm/logs/samples_tuning.txt`), T 0.6 / top-k 40 best |
| 46804 | `slurm/job_final_sample.sbatch` (`N_LAYER=8,N_HEAD=8,N_EMBD=512,ONLY_FINAL=1`) | fortran | 2026-12-15 17:12 | completed, 1.5 min; bigger model (29.5M parameters), 3,000 steps: val loss 3.917 vs 4.033 for the 13.87M model, 21.9 vs 13.9 ms/step (1.58× for 2.13× the parameters); `docs/text_generation.md` |
| 46954 | `slurm/job_opt_compile_bf16.sbatch` | haskell | 2026-12-15 | cancelled while pending, never ran: both GPUs of haskell were allocated to other users and the estimated start (2026-12-18) was after the deadline; follow-up `torch.compile` in bf16 not measured, prediction in `docs/optimization_bf16.md` |
