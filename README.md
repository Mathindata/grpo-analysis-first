# GRPO, analysis first

**Predict what RL post-training will do, then test it.** GRPO + LoRA on Qwen2.5-0.5B-Instruct for grade-school math (GSM8K), run on free Kaggle T4 GPUs.

Most GRPO projects run the trainer and report the score. This one works the other way:

1. **Analyse** what the GRPO update actually optimizes, with exact formulas checked by simulation.
2. **Measure** the starting point (per-question difficulty, reward noise, how big a gain can be detected).
3. **Predict** what training should change.
4. **Run** only the experiments that test those predictions.

![Results of run A](figures/fig_results.png)

*Base model vs. the GRPO-trained model (run A, 200 steps), both through the same evaluation script with the same seeds. (a) Accuracy on GSM8K test (1,319 questions; greedy, and 4 samples per question at T = 1) and MATH-500 (500 problems, greedy, 2,048-token budget). p-values are exact McNemar tests on the questions where the two models disagree. (b) Median answer length on the sampled GSM8K test answers, split by right and wrong. Labels give the share cut off at the 512-token cap.*

## Main results (run A)

| | base | GRPO | change |
|---|---|---|---|
| GSM8K test, greedy | 49.9% | **53.1%** | +3.2 pts (174 questions gained, 132 lost, p = 0.02) |
| GSM8K test, sampled at T = 1 | 36.3% | **51.1%** | +14.8 pts |
| MATH-500, greedy | 34.0% | 34.2% | +0.2 pts (p = 1.0) |
| Wrong answers cut off at 512 tokens (sampled) | 14.1% | 3.8% | |

- **GRPO mostly sharpened the model.** Sampled accuracy rose about 4.6 times more than greedy accuracy, and token entropy fell from 0.23 to 0.09. The gap between greedy and sampled accuracy shrank from 13.6 to 2.2 points. Most of the gain is probability mass moving onto reasoning paths the model already ranked highest.
- **The greedy gain is real but modest.** +3.2 points with p = 0.02, just above the smallest gain this test set can detect (about 3 points, see below).
- **No transfer to harder math.** MATH-500 did not move. Together with the train/test gap found in the baseline (below), this points to "better at GSM8K-style problems", not "better at math".

## The analysis

Full derivations: [`analysis/analysis_note.md`](analysis/analysis_note.md). Toy simulator: [`analysis/toy_grpo.py`](analysis/toy_grpo.py).

**An exact result.** For a question with 0/1 reward and model accuracy $p$, condition on the number $m$ of correct answers among the other $G-1$ samples in the group. Using $\pi\nabla\log\pi = \nabla\pi$:

$$E[\hat g] = w_G(p)\,\nabla p, \qquad w_G(p) = E_{m\sim \mathrm{Bin}(G-1,p)}\big[A(1,m) - A(0,m)\big].$$

This holds for any advantage built from the group's rewards, at any $G$, with no approximation. So GRPO climbs $\sum_q W_G(p_q)$ with $W_G' = w_G$:

- **mean-only advantage** ($r - \bar r$): $w_G = (G-1)/G$, a constant, so it climbs plain accuracy;
- **std-normalized advantage** (GRPO as published), large $G$: $w \to 1/\sqrt{p(1-p)}$, so it climbs $\sum_q 2\arcsin\sqrt{p_q}$;
- **finite $G$:** the weight is capped at $\sqrt{G-1}$.

The exact formula matched 400,000 simulated groups at all 27 test points (largest |z| = 1.76).

![GRPO weighting](figures/fig_grpo_weights.png)

*(a) Weight of each question in the update, relative to a question the model gets right half the time. At G = 8 the std-normalized weighting is mild: 1.33 times at p = 0.05, not the 2.29 of the large-G limit. (b) Chance that all G answers agree, which makes the whole group's gradient zero.*

What this changed in the experiments:

- **Std vs mean is mostly a step-size difference at G = 8.** At p = 0.5 the std-normalized update is about 2.1 times larger, so a fair comparison gives each its own learning rate (run C uses 2 × LR).
- **Questions with 0/K or K/K correct carry no gradient.** Dropping them raised the share of useful groups at G = 8 from 70.7% to 85.3%.
- **PPO clipping never fires here.** TRL takes one gradient step per batch of samples, so the probability ratio is always 1 (the clip share was exactly 0 at every step). The method is REINFORCE with a group-normalized baseline, which is exactly the setting the analysis studies.

## Baseline facts that shaped the plan

From [`notebooks/01_baseline_eval.ipynb`](notebooks/01_baseline_eval.ipynb): 1,000 training questions × 16 samples at T = 1, plus the full test set.

- **Possible contamination.** At T = 1 the model is right 49.6% of the time on GSM8K *training* questions but 36.3% on *test* questions. The two sets were written to come from the same distribution, so the likeliest reason is that the model saw GSM8K training problems before. Only test-set results are reported.
- **Sampling at T = 1 costs 13.6 points** against greedy decoding (49.9% vs 36.3%). This predicted that GRPO, which trains on T = 1 samples, would gain most by sharpening. That is what happened.
- **Wrong answers are longer and often cut off:** median 342 vs 259 tokens, and 13.8% vs 0.7% hit the 512-token cap.
- **Smallest detectable gain.** With n = 1,319, a paired comparison has a standard error of $\sqrt{d/n}$, where $d$ is the share of questions where the models disagree. In run A, $d$ = 23.2%, giving 1.33 points, so gains under about 3 points cannot be told from noise.

## Training dynamics

![Training curves](figures/fig_training.png)

*Run A, 200 steps of 8 questions × 8 answers. Grey: per step. Blue: 15-step rolling mean. Means of the first vs the last 25 steps: reward 0.55 → 0.70, entropy 0.23 → 0.09, length 303 → 257 tokens, groups with no signal 25% → 49%.*

Panel (d) is a practical finding. By the end, half the groups gave no gradient because the model got all 8 answers right or all 8 wrong. Longer runs need fresh or harder questions, or re-filtering every epoch.

## Predictions and status

| prediction (made before training) | status |
|---|---|
| GRPO mainly sharpens: sampled accuracy rises much more than greedy | **confirmed** (+14.8 vs +3.2 pts) |
| Dropping 0/K and K/K questions saves compute | **applied** (useful groups 70.7% → 85.3%); training set then wore out during the run |
| Per-answer length normalization lets wrong answers grow longer | **not seen in run A**: lengths fell, likely because cut-off answers always score 0. Run B compares the two normalizers directly |
| Std vs mean advantage differ mainly by step size | **pending**: run C (mean-only at 2 × LR) |
| Per-question gains lean only mildly toward hard questions (ratio ≈ 1.3, not 2.3) | **pending**: per-question analysis |

## Setup

| | |
|---|---|
| model | Qwen2.5-0.5B-Instruct, LoRA rank 16 on all attention and MLP projections |
| data | 834 GSM8K training questions (1,000 profiled, all-right and all-wrong dropped) |
| GRPO | G = 8, 8 questions per step, 200 steps, lr 5e-5 constant, no KL term, T = 1, 512 new tokens |
| reward | 1 if the parsed final answer equals the gold answer, else 0 |
| library | TRL 1.20.0 (`loss_type` and `scale_rewards` set per run) |
| hardware | Kaggle, 2 × T4 (training on one, vLLM evaluation on the other); 3.7 h of training |

Runs:

| run | advantage | loss normalizer | lr | status |
|---|---|---|---|---|
| A | std-normalized | per answer (published GRPO) | 5e-5 | done |
| B | std-normalized | constant (Dr. GRPO style) | 5e-5 | in progress |
| C | mean-only | per answer | 1e-4 | next |

## Repository

```
analysis/     derivation note, toy simulator, Monte Carlo check
notebooks/    01 baseline eval, 02 GRPO training + paired evaluation (Kaggle)
src/          answer parser, reward, unbiased no-signal estimator, McNemar test, MATH checker
tests/        unit tests for src/
results/      baseline summary; run A metrics, config and full training log
figures/      figures used here
```

Reproduce:

- **Analysis (CPU, seconds):** `pip install -r requirements.txt`, then `python analysis/toy_grpo.py` and `python -m pytest tests`.
- **Experiments:** run `notebooks/01_baseline_eval.ipynb` on Kaggle (GPU T4 × 2, internet on). Then add its output as an input to `notebooks/02_grpo_train_eval.ipynb`, set `RUN`, and commit. Run A first: it also evaluates the base model, which runs B and C compare against.

## Limitations

- One seed per run. The greedy gain sits close to the detection limit.
- GSM8K training questions are likely in the model's pretraining data (see the baseline section).
- Across Kaggle sessions, the base model's greedy answers differed on 18 of 1,319 test questions (vLLM nondeterminism). For that reason, every comparison uses a base-model evaluation from the same session and script.
- A 0.5B model and 512 training tokens. The findings are about the method's behaviour, not about the best reachable accuracy.
