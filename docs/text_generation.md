# Text generation demo (step 13)

What the trained model has learned, shown by letting it write. This covers the
demo job, the sampling settings and a bigger-model comparison, all run on
2026-12-15.

## Why a separate training job

The experiment jobs (A–E, opt) are timing runs: they train the model, write
timings and losses to `results/runs.csv`, and then discard the weights.
`train.py --save_checkpoint` is off by default so that no checkpoint I/O happens
inside a measured run (`docs/interfaces.md`). There was therefore no saved model
to generate text from, and one short extra job had to train it again, this time
keeping the weights.

This reproduces the benchmarked model rather than creating a different one: every
run uses seed 1337 and the same data, so the same command gives the same model.
The 500-step run below reaches a validation loss of **4.9253, identical to the
Job B bf16 runs**.

The settings come from the earlier experiments:

| Setting | Why |
|---|---|
| bf16 | 3.3× faster than fp32 with the same loss (Jobs A, B), passes the 2 % rule |
| 1 GPU | cross-node DDP over TCP is slower than one GPU (Job D) |
| no `torch.compile` | only 0.86 % faster, adds compile time (job opt) |

## Files

| File | What it is |
|---|---|
| `slurm/job_final_sample.sbatch` | trains with `--save_checkpoint`, then runs `src/sample.py` |
| `src/sample.py` | generates text from a checkpoint (temperature, top-k) |
| `results/final_runs.csv` | one row per demo training run (kept apart from `results/runs.csv`, so the timing tables and plots are unaffected) |
| `slurm/logs/job_final_46786.out`, `samples_46786.txt` | baseline model: 50, 500 and 3,000 steps |
| `slurm/logs/samples_tuning.txt` | 3,000-step model sampled at temperature 0.5, 0.6 and 0.7 |
| `slurm/logs/job_final_46804.out`, `samples_46804.txt` | bigger model (29.5M parameters), 3,000 steps |

Checkpoints are written to `checkpoints/` on the cluster and are not committed
(git-ignored, about 56 MB for the baseline model). They can be regenerated with
the commands below.

## How to run it

From the repository root, with `data/tokenized/` in place (REPRODUCE.md §1–2):

```bash
# Baseline model, 50 / 500 / 3,000 steps + samples (job 46786)
sbatch slurm/job_final_sample.sbatch

# Bigger model, 3,000 steps only, best sampling settings (job 46804)
sbatch --export=ALL,N_LAYER=8,N_HEAD=8,N_EMBD=512,ONLY_FINAL=1,TEMPERATURE=0.6,TOP_K=40 \
    slurm/job_final_sample.sbatch
```

Options (environment variables; the defaults reproduce job 46786):

| Variable | Default | Meaning |
|---|---|---|
| `FINAL_STEPS` | 3000 | length of the final run |
| `N_LAYER`, `N_HEAD`, `N_EMBD` | 6, 6, 384 | model size; a non-default size adds a tag to the labels (`final_L8E512_steps3000`) |
| `ONLY_FINAL` | 0 | `1` skips the 50- and 500-step runs |
| `TEMPERATURE`, `TOP_K` | 0.8, 200 | sampling settings |

Sampling from a saved checkpoint without training (CPU node, a few seconds):

```bash
module load pytorch/2.8.0
srun -p cpu --cpus-per-task=4 --mem=8G --time=00:15:00 \
  torch-python src/sample.py --checkpoint checkpoints/final_steps3000.pt \
  --prompt "En un lugar de la Mancha" --temperature 0.6 --top_k 40 --num_samples 3
```

## 1. Baseline model learning over time (job 46786)

Node fortran, 1 × RTX PRO 6000 Blackwell, bf16, 13.87M parameters, seed 1337.
Each run trains from scratch. The 3,000-step run uses dropout 0.1, because it sees
the training data about 5.5 times (one epoch is about 546 steps).

| Steps | Wall time | Step time | Val loss | What the text looks like |
|---:|---:|---:|---:|---|
| 50 | 5 s | 13.9 ms | 6.53 | frequent words and punctuation in whitespace; the prompt has almost no effect |
| 500 | 8 s | 14.0 ms | 4.93 | Spanish-shaped: dialogue dashes, play format, names such as *don Quijote*; many invented words |
| 3,000 | 45 s | 13.9 ms | 4.03 | mostly grammatical dialogue, prose and verse; still little meaning |

In the 3,000-step run, validation loss fell at every evaluation (5.34 at step 250,
4.41 at 1,000, 4.13 at 2,000, 4.03 at 3,000) and was flattening at the end. Training
loss (3.86) stayed close to it, so the run did not overfit.

Observations:

- **The model uses the prompt.** At 3,000 steps, "—¿Qué quiere usted? —dijo" gives a
  dialogue, "La noche era" gives prose and "En un lugar de la Mancha" gives verse.
  At 50 steps all three prompts give nearly the same output.
- **It learns style, not text.** Don Quijote is in the training split, but the
  model never continues the novel's real opening. It writes new text in the style
  of the corpus, reusing its characters (don Quijote, Sancho, Dulcinea, *la
  Regenta*, *doña Lupe*) and mixing characters from different books in one scene.
- **Greedy decoding loops.** With temperature 0 the model repeats "¿Qué es esto?"
  indefinitely, the usual failure of always taking the most likely token. This is
  why the samples use random sampling.

## 2. Sampling settings

The 3,000-step model was sampled with top-k 40 at three temperatures (seed 7, three
prompts, three samples each; `slurm/logs/samples_tuning.txt`). Generation only,
no training: `srun` on the cpu partition.

| Temperature | Result |
|---:|---|
| 0.5 | cleanest words, but repetitive ("—¿Y qué? —Sí, sí. —¿Y qué?") |
| **0.6** | **best balance**: grammatical, almost no invented words, little repetition |
| 0.7 | livelier, but invented words return |
| 0.8 (top-k 200, job 46786) | most invented words |

Example at temperature 0.6 (prompt "En un lugar de la Mancha", sample 2):

> — No has de hacer —dijo don Quijote—; que a este buen tiempo he de hablar de las
> armas de mi amo […]
>
> — Yo no creo —respondió Sancho—, sino que lo sé.
>
> — Así es —replicó don Quijote—, y, para el momento que tengo de decir, como soy
> un loco de mis pensamientos […]

## 3. Bigger model (job 46804)

Same data, seed, 3,000 steps, dropout 0.1 and sampling settings as section 1; only
the model size changes: 8 layers, 8 heads, width 512 (29.5M parameters, 2.13×).
Both runs used bf16 on the same GPU model (node fortran, 1 × RTX PRO 6000 Blackwell,
`results/final_runs.csv`), so the step times compare directly.

| | 13.9M (job 46786) | 29.5M (job 46804) | Change |
|---|---:|---:|---:|
| Final val loss | 4.033 | 3.917 | −2.9 % |
| Perplexity (e^loss) | 56.4 | 50.2 | −11 % |
| Final train loss | 3.86 | 3.63 | |
| Train – val gap | 0.17 | 0.28 | |
| Step time | 13.9 ms | 21.9 ms | 1.58× |
| Throughput | 1.18M tokens/s | 0.75M tokens/s | |
| Wall time | 45 s | 72 s | |

Observations:

- **The bigger model is better at every evaluation** (step 500: 4.69 vs 4.80;
  1,000: 4.32 vs 4.41; 2,000: 4.02 vs 4.13), so the baseline was limited by its
  size. The returns diminish: 2.13× the parameters gives a 2.9 % lower loss.
- **Cost grows more slowly than size.** 2.13× the parameters costs 1.58× the step
  time, so the GPU does about 35 % more work per second. The larger matrix
  multiplications use the GPU better; the profiler shows that matrix
  multiplication is 72 % of the step (`docs/profiling.md`), so the small model does
  not fill the GPU.
- **Data becomes the limit.** The train–val gap grows from 0.17 to 0.28: the bigger
  model starts to fit its training text better than unseen text. With 9M training
  tokens, a still bigger model would overfit; more data and compute are needed
  together (EuroHPC scale-up plan).
- **The samples improve modestly**: fewer invented words, and Quijote characters in
  their right context (*el bachiller Sansón Carrasco*, *la Trifaldi*). Repetition
  and the greedy loop remain.

## Limits

- One run per configuration (no repeats), so differences of a few hundredths in
  loss are not significant on their own; the bigger model's lead at every
  evaluation is the stronger evidence.
- Text quality is judged by reading samples, not measured.
- A 14–30M-parameter model trained for about a minute writes Spanish-looking text,
  not coherent stories.
