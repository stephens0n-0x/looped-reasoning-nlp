# Teaching language models to reason step by step: looped transformers vs. "thinking" LLMs

**Natural Language Processing coursework report** · Vilnius Tech, Faculty of Fundamental Sciences, December 2026  
**Author:** Sabuhi Aghayev, group DIPfu-24/2 (solo project)  
**Repository:** <https://github.com/stephens0n-0x/looped-reasoning-nlp>  
**Related preprint:** S. Aghayev, *K-Loop* (Zenodo, [10.5281/zenodo.24987797](https://doi.org/10.5281/zenodo.24987797)), code <https://github.com/stephens0n-0x/k-loop>

## 1. Problem and research question

Many NLP questions need several reasoning steps. For example, the answer must be derived by chaining facts stated in the text rather than looked up. A standard transformer has a fixed number of layers, so a fixed amount of computation per answer. There are two ways to let a model compute more on harder questions:
- **inside the network**, with a *looped* transformer that re-applies the same layers several times;
- **in text**, with a *thinking* LLM that writes its reasoning out before answering (chain of thought).

**Question:** on English multi-step reasoning, (1) does a small looped transformer trained from scratch reason better than a standard one with the same compute, and can it use extra loops at test time? (2) How much does writing the reasoning out help a real pretrained LLM, and at what cost?

## 2. Task and data

I wrote a ProntoQA-style generator (`prontoqa_gen.py`), which produces short English stories about made-up concepts. For example:

> *Max is a wumpus. Every wumpus is a yumpus. Every zumpus is red. Every yumpus is not red. True or false: Max is red.* → **False** (2 hops)

- Because the words are invented, world knowledge cannot help: the answer has to be found by chaining the "Every …" rules. The number of rules in the chain is the number of **hops** (reasoning steps).
- Distractor rules mention the same property with the opposite polarity. Labels are balanced, so 50 % is guessing.
- As in ProntoQA, the chain's rules stay in order and distractors are inserted at random positions.
- Training uses 100,000 questions with 1–4 hops. Evaluation uses 3,000 new questions per hop count. 1–4 hops are *in distribution*; 5–8 hops are longer than anything seen in training.
- For the LLM part I also used **GSM8K**: 60 random problems from the official test set of grade-school maths word problems in English.

## 3. Methods

**Part 1: models trained from scratch.** All use word-level tokens, model width 256, 8 heads, pre-LayerNorm blocks with rotary positions, and a classification read-out from a `<cls>` token.

| Model | Unique layers | Layer applications | Parameters |
|---|---|---|---|
| std-6L (standard) | 6 | 6 | 4.75 M |
| std-2L (standard) | 2 | 2 | 1.60 M |
| **looped-2L × T** | 2 (shared) | 2 × T (T = 3 at test) | 1.60 M |

- **Looped model.** The two layers are applied T times, and the input embedding is added again at every loop (input injection). During training T is drawn at random from 2–6, so that the model learns to use any number of loops.
- **Training.**
  - AdamW (lr 5e-4, weight decay 0.1), 1-epoch warm-up + cosine schedule, batch 256, 20 epochs, mixed precision on a Kaggle T4.
  - 2 seeds per model.
- **Test-time loop sweep.** At test time I vary T from 1 to 12 and read the answer after every loop.

**Part 2: Qwen3 with thinking off vs. on.** Qwen3-0.6B and Qwen3-1.7B (open weights, not trained further) answered:
- 12 reasoning questions per hop count (1, 2, 3, 4, 6, 8);
- the 60 GSM8K problems.

The two modes:
- **Thinking off:** the chat template with `enable_thinking=False`; the reply is pre-filled with "Answer:" and decoded greedily.
- **Thinking on:** the model first writes its reasoning, sampled with Qwen's recommended settings (T 0.6, top-p 0.95), up to 2,560 tokens.

Answers were parsed automatically. A reasoning trace cut off at the limit counts as wrong.

## 4. Results, Part 1: looped vs. standard transformers

| Model | 1–4 hops | 5–8 hops | **1 hop** | Validation (seed 0 / 1) |
|---|---|---|---|---|
| std-6L | 0.690 ± 0.046 | 0.710 ± 0.033 | 0.578 | 0.730 / 0.674 |
| std-2L | 0.645 ± 0.005 | 0.686 ± 0.031 | 0.485 | 0.651 / 0.652 |
| **looped-2L × 3** | **0.823 ± 0.140** | **0.860 ± 0.110** | **0.791** | 0.735 / 0.926 |

**A shortcut in the data.** All models score *higher* on longer chains, which should not happen if they reasoned. I checked a simple heuristic: answer from the last sentence that mentions the asked property. It is right 50 % of the time at 1 hop, but 66 % at 2 hops and 89 % at 8 hops, because the final chain rule tends to come late in long stories.

| hops | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| shortcut | .50 | .66 | .74 | .80 | .83 | .86 | .87 | .89 |
| std-6L | .58 | .66 | .73 | .79 | .80 | .76 | .69 | .59 |
| looped × 3 | **.79** | **.78** | **.84** | **.88** | **.90** | **.89** | .85 | .81 |

The standard models stay at or below the shortcut, so they mostly learned the shortcut. The looped model beats it on 1–6 hops.

I therefore treat **1-hop questions as the clean comparison**, since there the shortcut equals guessing. On them, the looped model reaches **79 %**, against 58 % for the standard model that is 3× bigger with the same compute.

**Extra loops are what helps.** On 1-hop questions the looped model is at 58 % with 1 loop (the same as std-6L), 77 % with 2, 79 % with 3 and 81 % with 5. After about 5 loops it stops changing: the share of answers that still change between consecutive loops falls from 20 % at loop 2 to 1 % from loop 5 on.

**Cost:** on a batch of 256 questions, std-6L takes 48 ms and looped × 3 takes 49 ms, the same compute with 3× fewer parameters. Looped × 12 takes 196 ms.

**Limits.** The 5–8 hop scores are inflated by the shortcut. The two looped seeds differ a lot (73 % vs. 93 % validation), so more seeds are needed. With fully shuffled sentences none of the models learned at all (validation ≈ 52 %).

## 5. Results, Part 2: Qwen3 thinking off vs. on

| Model, mode | 1 hop | 2 | 3 | 4 | 6 | 8 | GSM8K |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, off | .33 | .17 | .25 | .33 | .42 | .25 | .08 |
| Qwen3-0.6B, on | .92 | .92 | 1.00 | .92 | .92 | .92 | **.72** |
| Qwen3-1.7B, off | .92 | .50 | .67 | .42 | .83 | .33 | .13 |
| Qwen3-1.7B, on | 1.00 | 1.00 | 1.00 | .83 | 1.00 | 1.00 | **.90** |

- **Logic questions.** Writing the reasoning out raises accuracy to 83–100 % at every depth. Without it, Qwen3-1.7B falls to 33 % at 8 hops, and the 0.6B model is below chance.
- **GSM8K.** Thinking turns 13 % into 90 % (1.7B) and 8 % into 72 % (0.6B).
- **A typical success.** With thinking on, the 0.6B model writes the chain ("Sam is a jompus → gorpus → yumpus; every yumpus is not small") and answers *False* correctly. Without thinking, it answers *True*.
- **Cost.** With thinking on, Qwen3-1.7B writes about **886 tokens** per logic question (700–1,200 on GSM8K), against 2 tokens without thinking: roughly 440× more generation. Traces cut at the limit: ≤ 8 % on logic, 7–17 % on GSM8K.
- **Sample size.** 12 questions per hop count is small: one question changes the score by 8 points.

## 6. Connection to my K-Loop paper

Both experiments say the same thing: **harder questions need more computation steps**. A thinking LLM buys them by writing text, which is slow and expensive; a looped model buys them inside the network. My preprint K-Loop studies looped LLMs at scale. It finds three problems:
1. the hidden state oscillates (flips sign) when looping beyond the training horizon;
2. the usual halting rule stops too early because it looks only one loop ahead;
3. the attention cache grows with every loop.

K-Loop adds three small fixes:
- a secant-based damping step (Secant-Loop, +80 parameters, 11× fewer flips);
- non-myopic halting trained with a frozen backbone (SLAL);
- a compact attention cache (AG-KV, 28× less KV memory at 32 loops).

Results:
- On Qwen2.5-0.5B the learned number of loops grows from 1.0 to 6.7 as questions go from 1 to 9 hops.
- At 1.55 B parameters it reaches 72.1 % on unseen 6–9 hop questions, against 70.7 % for the strongest looped baseline and 68.3 % for a standard model.

## 7. Conclusions, limitations and use of AI

1. On English multi-step reasoning, a small **looped** transformer beat a 3× bigger standard transformer (79 % vs. 58 % on 1-hop questions), and the gain comes from its extra loops.
2. **Writing reasoning out** helps a real LLM enormously (GSM8K 13 % → 90 %), but costs hundreds of times more generated text.
3. Synthetic benchmarks can contain shortcuts: checking a trivial heuristic changed how I report the results.

**Limitations:** synthetic task, few seeds, small LLM samples, and no looped *pretrained* LLM in this coursework (that is the topic of K-Loop).

**Use of AI:** an AI coding assistant (Claude, Anthropic) helped write code and documents and ran the Kaggle notebooks in my browser with my permission. I checked the outputs and am responsible for the content (see `CONTRIBUTION_LOG.md`).

**Reproduce:** import `looped_vs_standard_prontoqa.ipynb` (about 58 min) or `qwen3_nlp_reasoning.ipynb` into Kaggle (GPU T4 × 2, Internet on) and choose Run All. All numbers are in `RESULTS.md` and `results/`.
