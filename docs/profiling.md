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

Pending. The profiler ran (`ddp2_profile_fp32`, P2P disabled, 50 steps) and wrote
`C_ddp2_profile_fp32_20261118-192540_ops.txt` on the cluster, but the table has not been
committed. The question to answer with it is how the all-reduce (NCCL) kernels overlap
with the backward pass: the run measured 2.8 ms of communication not hidden behind
computation (`comm_ms`, `slurm/logs/job_C_32368.out`).
