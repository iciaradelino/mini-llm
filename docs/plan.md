# Project plan

Tick items off as they are done. Milestones: first GPU results by **Session 25**,
deliverables before **Session 29**.

## Phase 0 — Organize
- [x] 1. Split roles (`docs/roles.md`)
- [x] 2. Instructor questions settled (`docs/roles.md`: route matches the brief, no account needed, GPU work bundled)
- [x] 3. Create the repository skeleton; record cluster facts in `env/cluster.md` (partitions, GPU models and inter-node network recorded; per-user QoS limits still TODO)

## Phase 1 — Data and code (CPU only)
- [x] 4. Corpus script: download, strip Gutenberg headers/licence, hold out 1–2 works (cpu partition) — jobs 25843, 26989, 27918; expanded to 81 works (69 train, 12 val) in job 28436
- [x] 5. Train BPE tokenizer (~8k, train only), encode to `.bin`, make tiny subset — jobs 26101, 27919; 81-work corpus in job 28437
- [x] 6. Training script from nanoGPT: CLI args, DDP, per-phase timing (skip ~20 warm-up), append to `results/runs.csv` — single device job 26102 (reproduced exactly by 28297); 1 vs 2 gloo processes job 27920 (val loss differs by 0.2 %)
- [x] 7. CPU smoke test on cpu partition; verify `module load pytorch/2.8.0` in a job — jobs 26995, 27921
- [x] 8. Correctness rule in README — operational definition in `docs/interfaces.md` §5; `src/check_correctness.py` with test `tests/test_check_correctness.py`

## Phase 2 — First GPU results (Session 25)
- [x] 9. Submit first bundled GPU job as soon as CPU test passes; save `squeue --start` output if blocked — first GPU job: job opt, submitted 2026-11-11 (28658), first successful run 28862 on 2026-11-12; queue state in `slurm/logs/queue_*.txt`
- [x] 10. CPU/OpenMP thread sweep: 1,2,4,8,16,32,64 threads × 3 repeats — job 31986: 1–32 physical cores + 64-thread SMT point (QoS caps us at 64 logical CPUs = 32 cores); 15.8× at 32 cores, SMT 6 % slower

## Phase 3 — GPU experiments
- [x] Job A — 1 GPU haskell: fp32 ×3, seq-len 128–1024, bf16 ×3, profiler — job 32017
- [x] Job B — 1 GPU julia: fp32 ×3, bf16 ×3 — job 32366
- [x] Job C — 2 GPU haskell: DDP ×3, P2P off ×3, profiler — job 32368
- [x] Job D — cross-node DDP ×3 (SKIPPED with reason if never scheduled) — job 37281 (fp32 ×3), NCCL over TCP sockets; slower than 1 GPU
- [x] Job E — CPU thread sweep (= step 10) — job 31986

## Phase 4 — Bottleneck and optimization
- [x] 11. Analyse profiler output (A, C); save table/screenshot to `results/profiles/` — operator tables of Job A and Job C committed; analysis in `docs/profiling.md`
- [x] 12. One optimization with predicted effect; before/after on same workload; apply correctness rule — `torch.compile`, job 32275 on the current corpus (first run 28862 on the old corpus): prediction refuted (0.86 % faster instead of 10–30 %), all 6 runs `valid = yes`; `docs/optimization.md`

## Phase 5 — Final model and analysis
- [x] 13. Final model with best config; samples from "En un lugar de la Mancha" — `slurm/job_final_sample.sbatch`: job 46786 (13.87M, 50/500/3,000 steps, val loss 4.03; minutes, not hours, since bf16 on one Blackwell takes 13.9 ms/step), sampling settings compared (T 0.6 / top-k 40 best), job 46804 (29.5M, val loss 3.92, 1.58× step time); `docs/text_generation.md`
- [x] 14. Analysis script: medians, speedup, efficiency, all plots — `src/summarize_results.py` → `results/summary.md`, `results/plots/` (jobs A–E and opt 32275; `gpu_scaling_comm.png` splits the step into compute and exposed communication)

## Phase 6 — Deliverables (before Session 29)
- [ ] 15. Technical report (5–7 pages, nine sections, technology matrix)
- [ ] 16. EuroHPC scale-up plan (1–2 pages, Leonardo/LUMI, node-hours)
- [ ] 17. REPRODUCE.md complete; all logs and raw CSV committed — sections 0–5 and job index up to date (jobs A–E, opt); section 6 (final model) done; the final tag remains
- [x] 18. Presentation (5 slides, 5 minutes) — progress presentation given on 2026-11-24

## Risks and fallbacks
- GPU queue blocks us → CPU experiments still give baseline, scaling and sensitivity results; document the queue as a measured blocker.
- Job D never scheduled → record as SKIPPED with reason.
- Never run training on the login node.