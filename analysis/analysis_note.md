# GRPO with binary rewards: what the update climbs, before any GPU run

Analysis-first notes for the GRPO + LoRA project (Qwen2.5-0.5B, GSM8K training, MATH-500 eval).
Every number here comes from `toy_grpo.py` (exact formulas, Monte Carlo checks, a toy policy).

## 1. Setup

Take one question $q$. The policy $\pi_\theta$ writes an answer $o$; the reward is $r(o)\in\{0,1\}$.
Let $p=P_{\pi_\theta}(r=1)$ be the model's accuracy on this question.
GRPO samples $G$ answers $o_1,\dots,o_G$, computes an advantage $A_i$ from the group's rewards, and uses the gradient estimate

$$\hat g=\frac1G\sum_{i=1}^{G}A_i\,\nabla_\theta\log\pi_\theta(o_i).$$

(Clipping and the KL term are left out here: at the first step of each batch the clip ratio is 1, so this is the direction the update starts from.)

Two choices of advantage:

- **mean-only**: $A_i=r_i-\bar r$
- **std-normalized** (GRPO as published): $A_i=(r_i-\bar r)/s$, with $s$ the group's standard deviation, and $A_i=0$ when $s=0$.

## 2. Exact result: the expected update is a scalar times $\nabla p$

Fix answer $i$ and let $m$ be the number of correct answers among the **other** $G-1$. Then $A_i$ depends only on $r_i$ and $m$: write $A(1,m)$ and $A(0,m)$.
Condition on the other answers and sum over $o_i$, using $\pi\nabla\log\pi=\nabla\pi$:

$$E[A_i\nabla\log\pi(o_i)\mid m]=\sum_{o}\nabla\pi(o)\,A(r(o),m)=A(1,m)\nabla p+A(0,m)\nabla(1-p)=\big[A(1,m)-A(0,m)\big]\nabla p.$$

Since $m\sim\text{Bin}(G-1,p)$,

$$E[\hat g]=w_G(p)\,\nabla p,\qquad w_G(p)=E_m\big[A(1,m)-A(0,m)\big].$$

This holds for **any** advantage that is built from the group's rewards, at any $G$, with no approximation.
So, summed over questions, GRPO climbs $\sum_q W_G(p_q)$ with $W_G'=w_G$.

**Mean-only.** $A(1,m)=1-\frac{m+1}{G}$ and $A(0,m)=-\frac mG$, so $w_G=\frac{G-1}{G}$, a constant.
Mean-only GRPO climbs plain accuracy, $\sum_q p_q$ (the factor $\frac{G-1}{G}$ comes from the answer being part of its own baseline).

**Std-normalized, large $G$.** $\bar r\to p$ and $s\to\sqrt{p(1-p)}$, so $w\to 1/\sqrt{p(1-p)}$.
Because $\frac{d}{dp}\,2\arcsin\sqrt p=\frac1{\sqrt{p(1-p)}}$, std-normalized GRPO climbs $\sum_q 2\arcsin\sqrt{p_q}$, not accuracy.

**Std-normalized, finite $G$.** When $p\to0$ almost all groups have $m=0$; the only update comes from a lone correct answer, with $A=\sqrt{G-1}$. So $w_G(0^+)=\sqrt{G-1}$: finite $G$ caps the weight.
Checked numerically: $w_G(p\to0)$ equals $\sqrt{G-1}$ to three decimals for $G=4,8,16,64$.

**Check.** For $G=8$, 9 values of $p$ and 3 advantage types, the exact $w_G(p)\,p(1-p)$ matched a Monte Carlo average over 400,000 simulated groups: largest |z| = 1.76 over the 27 checks (`mc_check.csv`).

## 3. How strong is the reweighting at the group sizes we can afford?

![GRPO weighting by question accuracy](fig_grpo_weights.png)

Panel a: weight on $\nabla p$ relative to $p=0.5$. Panel b: probability that a group carries no signal.

| | weight at $p=0.05$ relative to $p=0.5$ |
|---|---|
| mean-only | 1 |
| std-normalized, $G=8$ | 1.33 |
| std-normalized, $G\to\infty$ | 2.29 |

At $G=8$ the reweighting is mild. The arcsin picture is the large-$G$ limit, not what happens at our budget.

A second effect is plain scale: at $p=0.5$, $G=8$, the std-normalized weight is about 2.1 times the mean-only weight (0.928/0.5 against 0.875).
So "std vs no std" changes the step size at least as much as it changes the weighting. **A fair comparison must tune the learning rate for each.**

## 4. Groups with no signal

All $G$ answers alike (all right or all wrong) gives $A_i=0$ for the whole group: $P=p^G+(1-p)^G$.

| | $p=0.1$ | $p=0.3$ | $p=0.5$ |
|---|---|---|---|
| $G=4$ | 0.656 | 0.248 | 0.125 |
| $G=8$ | 0.430 | 0.058 | 0.008 |
| $G=16$ | 0.185 | 0.003 | 0.000 |

With $\hat p_q$ from the baseline eval, this gives the share of useful training questions for each $G$ before any training.

## 5. Toy policy (CPU, seconds)

Softmax policy over 4 answers per question, 32 features, one shared "skill" direction that helps the correct answer, with question-specific strength (so difficulty varies and learning transfers to held-out questions). 2,000 training and 1,000 held-out questions, 300 steps of 64 questions, $G=8$, 5 seeds, 3 learning rates. Held-out accuracy starts at 0.364 (mean over seeds).

Best gain in held-out accuracy (mean over 5 seeds; seed sd about 0.005):

| method | best lr | gain |
|---|---|---|
| std-normalized | 1.0 | 0.357 |
| std + drop 0/8 and 8/8 questions | 1.0 | 0.354 |
| mean-only | 1.0 | 0.352 |
| SFT on the correct answer | 0.1 | 0.273 |

Read with care:
- Once the learning rate is tuned, the three GRPO variants differ by about one seed sd. This agrees with section 3: at $G=8$ the weighting effect is small.
- SFT doing worse is a property of this toy (it also fits answer-specific noise features). It is not evidence about LLMs.

## 6. Length bias (argument only, not yet simulated)

The published GRPO loss averages over each answer's own tokens, so answer $i$'s tokens get weight $A_i/|o_i|$.
For a wrong answer ($A_i<0$), a longer answer is pushed down less per token.
**Hypothesis:** with per-answer length normalization, the length of wrong answers grows faster than with a constant normalizer.
This is a claim to test with logging, not a result.

Related work to read and check: the "Dr. GRPO" paper, *Understanding R1-Zero-Like Training: A Critical Perspective* (bibliographic details to be checked), which discusses both the std and the length terms.

## 7. Before training: assumptions to check

1. **Reward correctness.** Hand-check about 100 base-model outputs against the answer parser; report its error rate.
2. **Detectable effect.** On the GSM8K test set ($n=1319$), a paired comparison has standard error $\sqrt{d/n}$, where $d$ is the share of questions on which the two models disagree. Minimum detectable gain (two-sided 5%, 80% power): 2.44 points at $d=0.10$, 2.99 at $d=0.15$, 3.45 at $d=0.20$. Gains below about 3 points need more samples per question or more seeds.
3. **Headroom and spread of $p$.** From the baseline eval with several samples per question: the histogram of $\hat p_q$ and the share of useful groups (section 4).

## 8. Predictions for the real runs

1. Mean-only and std-normalized GRPO reach similar accuracy once each has its own tuned learning rate; untuned, std-normalized looks better because its steps are about 2 times larger.
2. Per-question gains under std normalization lean slightly toward low-$p$ questions, at a ratio near 1.3, not 2.3.
3. Dropping questions with $\hat p=0$ or $1$ saves compute in proportion to section 4's table, with little effect on final accuracy.
4. Wrong-answer length grows faster with per-answer length normalization (section 6).

Each experiment is chosen to test one of these.
