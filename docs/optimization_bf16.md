# Follow-up optimization: `torch.compile` in bf16

> This file is committed **before** any bf16 run with `--compile`. The prediction
> below must not be edited afterwards; results go in a separate section at the end,
> in a later commit. It continues `docs/optimization.md` (fp32, 0.86 % faster than
> eager, prediction of 10–30 % refuted).

## What changes

Train with `--compile` and `--precision bf16`, changing nothing else: same model,
data, seed, global batch, learning-rate schedule, GPU and node as the bf16 baseline
of Job A. Validation and checkpoints use the plain model.

## Why it could help more than in fp32

The fp32 profile (`docs/profiling.md`) showed 72 % of the step in matrix
multiplications, which `torch.compile` does not speed up, and only 19 % in small
operations. In bf16 the matrix multiplications run on the tensor cores and the step
falls from 79.8 to 24.3 ms (Job A), so the small operations weigh more. In addition,
autocast adds cast operations that fusion can merge with their neighbours.

This is reasoning plus one estimate, not a measurement: the bf16 step has not been
profiled. My estimate of its composition (fp32 small-operation time of about 14 ms,
roughly halved by the smaller bf16 activations, attention at about 2–3 ms on tensor
cores) is that the small operations are about 30 % of `t_fwd_bwd_ms` in bf16 against
19 % in fp32. The measured fp32 result gives the other anchor: fusion saved about
0.7 ms per step there, around 5 % of the time of the operations it can fuse. I do
not assume it will do much better here, which is why the prediction below is lower
than the one for fp32.

## Prediction

Single GPU on haskell (RTX 6000 Ada), bf16 autocast, baseline model, global batch 64,
seq 256, `--max_steps 500`, seed 1337. Baseline from Job A (median of 3,
`baseline_bf16_r1..3`): `t_step_ms` 24.34, `t_fwd_bwd_ms` 22.44, `t_optim_ms` 1.36,
`peak_mem_mb` 3076, `val_loss_500` 4.92677, `wall_s` about 13.5–13.9.

| Quantity | Prediction |
|----------|------------|
| `t_step_ms` (median) | **2–10 % lower** than the same run without `--compile` (central guess: about 5 %, that is 1.2 ms) |
| Compared with fp32 | a larger relative gain than the 0.86 % measured in fp32 (this is the main claim) |
| `tokens_per_s` | 2–11 % higher (the same change, expressed as a rate) |
| `t_fwd_bwd_ms` | carries almost all of the gain |
| `t_data_ms`, `t_optim_ms` | unchanged (within noise): only the model is compiled |
| `val_loss_500` | within 0.5 % of the uncompiled bf16 run (the 2 % rule should pass easily) |
| `peak_mem_mb` | lower, by 5–20 % (central guess 10 %); fp32 gave −8.8 % |
| `wall_s` (total run time) | **higher** than the baseline's 13.5–13.9 s, by about 5–10 s: each compiled run pays the full cold compile time, and 500 steps save only about 0.6 s at the central guess |
| break-even | roughly 4000 steps at the central guess (compile cost of 5 s divided by 1.2 ms), so the gain does not pay off in a 500-step run |

## How it will be measured

- One bundled job on haskell (1 × RTX 6000 Ada), a copy of
  `slurm/job_opt_compile.sbatch` with `--precision bf16`: three baseline runs and
  three compiled runs, **interleaved**, each compiled run with an empty cache
  directory so the compile cost is cold.
- Labels `opt_bf16_r$r` and `opt_bf16_compile_r$r` (the compiled rows are then
  excluded from the baselines by `src/check_correctness.py`), `--job opt`.
- One extra run `opt_bf16_profile` with `--profile` (not compiled, row marked
  `PROFILED`) to measure the real share of small operations in bf16 and check the
  estimate above. It is not used for timings.
- Compare the **median over the 3 repeats** of `t_step_ms`, `tokens_per_s`,
  `peak_mem_mb`, and report `wall_s` of every run.
- Correctness: `src/check_correctness.py` on the compiled rows.

## What would refute the prediction

- The gain in `t_step_ms` is below 2 %, or the compiled run is slower.
- The gain is above 10 %: then my estimate of the small-operation share was too low.
- The relative gain is not larger than the fp32 one (0.86 %): then the idea that
  bf16 makes small operations matter more does not hold.
- `val_loss_500` differs by more than 2 % from the baseline (`valid = no`).
- Compilation fails in bf16, in which case the result is "could not run", reported
  with the error log.

If the gain is below the prediction, the profile run will show whether the small
operations are really only about 30 % of the bf16 step or less.

## Results

*(to be filled in after the measurements, below this line, without editing the
sections above)*

### Not measured

This measurement was not run, so the prediction above is neither confirmed nor
refuted. The job (`slurm/job_opt_compile_bf16.sbatch`, Slurm job 46954) was submitted
on 2026-12-15 and stayed pending: both GPUs of haskell, the only node with the RTX 6000
Ada that the prediction and the bf16 baseline of Job A refer to, were allocated to
other users (`AllocTRES` showed `gres/gpu=2` of 2, with `AllocMem` at about half of
`RealMemory`, so memory was not the limit). Slurm estimated a start on 2026-12-18,
after the project deadline, and running on another GPU model would not be comparable
with the baseline. The job was cancelled before it started.

The prediction is kept as written. The question stays open: whether `torch.compile`
gains more in bf16 than the 0.86 % measured in fp32. The script is ready to run
unchanged if a GPU becomes available.
