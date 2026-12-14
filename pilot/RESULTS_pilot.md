# Results: looped vs. standard transformer on ListOps

Kaggle notebook: `sabuhi0x/looped-vs-standard-transformer-listops` (GPU T4, run time 3,535 s, 3 seeds per model).
All models are trained from scratch. Training data has depth 1–4; depth 5–8 is never seen in training (OOD).

## Models

| Model | Unique layers | Layer applications | Parameters | Train time per run |
|---|---|---|---|---|
| std-6L | 6 | 6 | 4.75 M | 425 s |
| std-2L | 2 | 2 | 1.59 M | 154 s |
| looped-2L × T | 2 (shared) | 2T (T = 3 → 6) | 1.59 M | 529 s |

The looped model is trained with a random T ∈ {2,…,6} per batch. It uses input injection: h(t+1) = Block(h(t) + e).

## Main result (test accuracy, mean ± std over 3 seeds)

| Model | Depth 1–4 (in-distribution) | Depth 5–8 (OOD) |
|---|---|---|
| std-6L | 0.859 ± 0.013 | 0.490 ± 0.003 |
| std-2L | 0.682 ± 0.006 | 0.434 ± 0.006 |
| looped-2L × 3 | 0.840 ± 0.011 | 0.487 ± 0.015 |

At equal compute (T = 3 means 6 layer applications), the looped model recovers 89 % of the gain of std-6L over std-2L, with 3× fewer parameters.

## Accuracy by depth

| Model | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|---|---|---|
| std-6L | .997 | .919 | .782 | .739 | .614 | .523 | .454 | .368 |
| std-2L | .892 | .665 | .586 | .586 | .504 | .473 | .400 | .360 |
| looped × 3 | .995 | .895 | .760 | .711 | .602 | .518 | .450 | .379 |

## Test-time loops (looped model, no retraining)

| T | d2 | d3 | d4 | d5 | d8 |
|---|---|---|---|---|---|
| 1 | .587 | .519 | .519 | .439 | .313 |
| 3 | .895 | .760 | .711 | .602 | .379 |
| 5 | .924 | .798 | .737 | .623 | .370 |
| 7 | .922 | .806 | .741 | .626 | .369 |
| 12 | .913 | .797 | .735 | .619 | .355 |

- Best T per depth: d1 5, d2 5, d3 7, d4 8, d5 7, d6 5, d7 4, d8 3. Harder problems benefit from more loops.
- With 5–8 loops the looped model beats std-6L at depths 2, 3 and 5.
- Very deep OOD inputs (d7–d8) do not benefit, and too many loops slightly hurt ("overthinking").

## Inside the loop (seed 0, one forward pass with T = 12, answer read after each loop)

- Accuracy rises fast: loop 1 → 2 → 3 at depth 2 is .570 → .833 → .906, reaching .942 at loop 5.
- 90 % of the best accuracy is reached after 2–3 loops.
- The share of answers that change between loops falls from 41.5 % (loop 2) to 1.9 % (loop 12). The latent state converges towards a fixed point.

## Cost (batch 256, T4)

| Model | Latency |
|---|---|
| std-2L | 50 ms |
| std-6L | 148 ms |
| looped × 3 | 150 ms |
| looped × 12 | 602 ms |

Looping saves parameters (memory), not time: compute grows linearly with T.

## Limitations

- No real depth/length extrapolation: OOD inputs are about 4× longer (mean 77 vs. 18 tokens) and all models fall towards 0.4.
- One synthetic dataset, small models, 3 seeds.
- A fixed T was chosen on validation; adaptive halting (ACT) is a natural next step.

---

# Part 2: Qwen3 with and without thinking (nested functions)

Kaggle notebook: `sabuhi0x/qwen3-direct-vs-reasoning-nested-functions` (code: `qwen_reasoning_nested.py` / `.ipynb`,
numbers in `qwen_results.json`). Pretrained Qwen3-0.6B and Qwen3-1.7B, no fine-tuning, 2× T4 (one model per GPU).

Task: `f(x) = x + 7`, `g(x) = 2x`, `h(x) = x - 3`; compute a random nesting such as `g(h(f(f(7))))` (depth = number of
function calls, 1-6), 20 problems per depth.

* **Thinking off:** `enable_thinking=False` and the reply is pre-filled with `Answer:`, so the number must come at once
  (greedy decoding).
* **Thinking on:** `enable_thinking=True`, Qwen's recommended sampling (T = 0.6, top-p 0.95), at most 2,560 tokens;
  a trace still thinking at the limit counts as wrong.

| Depth | 0.6B off | 0.6B on | 1.7B off | 1.7B on |
|---|---|---|---|---|
| 1 | 0.85 | 1.00 | 0.85 | 1.00 |
| 2 | 0.05 | 1.00 | 0.30 | 1.00 |
| 3 | 0.00 | 1.00 | 0.00 | 0.90 |
| 4 | 0.00 | 0.75 | 0.05 | 1.00 |
| 5 | 0.05 | 0.50 | 0.00 | 0.75 |
| 6 | 0.00 | 0.15 | 0.00 | 0.25 |

Mean thinking length (tokens), depth 1 → 6: 0.6B 494, 605, 850, 1081, 1244, 1505; 1.7B 767, 1085, 1281, 1359, 1975, 2348.
Traces cut off at the 2,560-token limit: 0.6B 10 % at depth 5-6; 1.7B 20 % (depth 5) and 35 % (depth 6).

Example `g(h(f(f(7)))) = 36`: without thinking Qwen3-0.6B answers 14 (= f(7), one of four steps), Qwen3-1.7B answers 28;
with thinking both write f(7) = 14, f(14) = 21, h(21) = 18, g(18) = 36.

**Reading:** without thinking, a fixed stack of layers manages about one function call; writing intermediate results
and reading them back (one more forward pass per token) solves depth 1-4. The model also thinks longer on deeper
problems, the same "more steps for harder problems" effect as extra loops in Part 1. The drop at depth 5-6 is partly
the token limit, not only reasoning errors.
