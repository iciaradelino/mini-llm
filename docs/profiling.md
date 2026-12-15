# Profiler analysis (step 11)

Where does the time of one training step go? The profiler runs record 5 steps of one
run on rank 0 (`--profile`, top 30 operators). Their timings include profiler overhead,
so the rows are marked `PROFILED` in `runs.csv` and are never compared with normal runs.
Only the *shares* of time are used here.

## Job A: one RTX 6000 Ada, fp32 (job 32017)

Source: `results/profiles/A_profile_fp32_20261117-210842_ops.txt`. Total GPU kernel time
over the 5 recorded steps: 374.7 ms (about 75 ms per step, close to the 79.8 ms
measured without the profiler). The CPU side (416.9 ms) is not the limit: the GPU is
busy, not waiting for the next launch.

| Part of the step | GPU time (5 steps) | Share |
|---|---|---|
| Matrix multiplication (`aten::mm`) | 268.4 ms | 71.6 % |
| Attention (`_efficient_attention` forward 8.7 ms + backward 25.8 ms) | 34.5 ms | 9.2 % |
| Everything else (small operations) | 71.8 ms | 19.2 % |

The small operations that appear in the top 30:

| Operation | GPU time | Share |
|---|---|---|
| GELU, forward + backward | 17.6 ms | 4.7 % |
| `log_softmax`, forward + backward (loss over 8192 tokens) | 16.6 ms | 4.4 % |
| Layer norm backward | 10.6 ms | 2.8 % |
| AdamW step | 6.1 ms | 1.6 % |
| `cat` | 4.5 ms | 1.2 % |

The rest (about 4 %) is spread over operators below the top 30, such as the layer norm
forward and the residual additions.

### What this shows

1. **The step is compute-bound on matrix multiplication.** About 72 % of the GPU time is
   in `aten::mm`, in many calls of about 0.7 ms each.
2. **The matrix multiplications do not use the tensor cores.** Every kernel is an
   `ampere_sgemm_*` or `cutlass_80_simt_sgemm_*` kernel, the single-precision CUDA-core
   kernels. This is why bf16 is 3.3x faster on the same GPU (79.8 to 24.3 ms): it moves
   exactly this 72 % onto the tensor cores.
3. **Attention is small, which explains the sequence-length result.** Attention is 9 % of
   the step, so making sequences 8x longer raises the cost per token by only 13 %.
4. **The backward pass of attention is about 3x its forward pass** (25.8 vs 8.7 ms), as
   usual for fused attention.

### Reading the `torch.compile` result with this profile

The operations that `torch.compile` can fuse are the small ones, at most 19 % of the step
even if fusion removed them completely. The prediction of 10-30 % (docs/optimization.md)
therefore needed fusion to remove more than half of that time, and its upper end (30 %)
is more than all non-matmul time together (28 %, small operations plus attention). The
measured 0.86 % agrees with the profile: each small operation is already a single
efficient kernel, so fusing them saves little. The prediction was written before the
profiler was read, and it is kept as written.

### Limits

- Only the fp32 run of Job A was profiled. The bf16 step has a different mix (matrix
  multiplications are about 3x faster, so the small operations weigh more); its shares
  are not measured.
- Five steps of one run, with no repeat.

## Job C: two RTX 6000 Ada, DDP (job 32368)

Source: `results/profiles/C_ddp2_profile_fp32_20261118-192540_ops.txt`. The profiled run is
`ddp2_profile_fp32`: 2 GPUs on haskell, fp32, `NCCL_P2P_DISABLE=1` (NCCL goes through shared
memory), global batch 64 = 32 sequences per GPU, 5 steps recorded on rank 0. Total GPU kernel
time over the 5 steps: 197.8 ms (39.6 ms per step; the profiled run's step median was
41.0 ms, with profiler overhead).

| Part of the step (rank 0) | GPU time (5 steps) | Per step | Share |
|---|---|---|---|
| Matrix multiplication (`aten::mm`) | 122.9 ms | 24.6 ms | 62.1 % |
| Gradient all-reduce (`ncclDevKernel_AllReduce_Sum_f32_RING_LL`) | 18.0 ms | 3.6 ms | 9.1 % |
| Attention (`_efficient_attention` forward 4.8 ms + backward 10.9 ms) | 15.7 ms | 3.1 ms | 7.9 % |
| Small operations in the top 30 (see below) | 27.6 ms | 5.5 ms | 14.0 % |
| Operators below the top 30 | 13.6 ms | 2.7 ms | 6.9 % |

The small operations in the top 30: `log_softmax` forward + backward 8.2 ms (4.2 %), AdamW step
5.6 ms (2.8 %), layer norm backward 5.4 ms (2.7 %), GELU backward 5.1 ms (2.6 %), `copy_` 3.2 ms
(1.6 %).

### What this shows

1. **The step is still compute-bound on matrix multiplication.** `aten::mm` is 62 % of the GPU
   time and uses the same CUDA-core `sgemm` kernels as on one GPU (no tensor cores in fp32).
   Per step it takes 24.6 ms against 53.7 ms in Job A, 46 %: each GPU processes half of the
   batch, so a little under half of the time is what the split predicts.
2. **Communication is a small part of the GPU time.** The all-reduce kernels take 3.6 ms per
   step, 9.1 % of the kernel time. NCCL uses a ring algorithm with the low-latency protocol
   (`RING_LL`). This agrees with the 96 % scaling efficiency in `results/summary.md`.
3. **Most of the communication is not hidden behind the backward pass.** The run measured
   2.8 ms per step of exposed communication (`comm_ms`, the `no_sync()` comparison), against
   3.6 ms of all-reduce kernel time in the profile: roughly three quarters of it is exposed and
   about 0.8 ms overlaps with computation. This is an estimate from two different
   measurements, and the kernel time includes any time a rank waits for the other. The profile
   gives durations, not when the kernels run, so it cannot say *why* so little overlaps. A
   plausible but untested reason is that the backward pass of this small model is short
   (about 25 ms) and the last gradient bucket can only be sent when it ends. The timeline
   (`.pt.trace.json`, not committed) would show it directly.
4. **The optimizer step does not shrink with two GPUs.** AdamW takes 1.1 ms per step here and
   1.2 ms in Job A, because every rank updates all the parameters. It is a small fixed cost
   that the split does not reduce.

### Limits

- Only the P2P-disabled configuration was profiled (the setting the module help requires on
  haskell). The runs with P2P on are as fast (41.8 ms against 41.5 ms in `results/summary.md`)
  but have no profile.
- Five steps on rank 0 of one run, with no repeat. Rank 1 was not recorded. The timings include
  profiler overhead, so only the shares are used.
- Only the top 30 operators are listed. The table shows 15 all-reduce kernel launches (3 per
  step) for 20 all-reduce calls (4 per step); the fourth call is probably the small loss
  average, whose kernel is not in the top 30. The profile does not label them.
- fp32 only. The bf16 step was not profiled in Job C.
