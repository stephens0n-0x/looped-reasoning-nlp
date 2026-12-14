# Looped transformers and "thinking" LLMs for natural-language reasoning

NLP coursework, Vilnius Tech (Sabuhi Aghayev, group DIPfu-24/2, December 2026).

**Question.** Harder questions need more reasoning steps. Can a language model take those steps, either by
**looping** its layers (a looped transformer) or by **writing its reasoning out** (a "thinking" LLM)?

| Part | What | Code | Kaggle notebook |
|---|---|---|---|
| 1 | Looped vs. standard transformers trained **from scratch** on English multi-hop reasoning (ProntoQA-style) | `looped_prontoqa.py` / `looped_vs_standard_prontoqa.ipynb` | `sabuhi0x/looped-vs-standard-transformer-prontoqa` |
| 2 | **Qwen3** 0.6B / 1.7B with thinking off vs. on, on the same English reasoning questions and on **GSM8K** maths word problems | `qwen_nlp_reasoning.py` / `qwen3_nlp_reasoning.ipynb` | `sabuhi0x/qwen3-thinking-on-off-nlp-reasoning` |
| Paper | **K-Loop**: stable, adaptive looped LLMs (my preprint) | — | [Zenodo 10.5281/zenodo.24987797](https://doi.org/10.5281/zenodo.24987797), code: [stephens0n-0x/k-loop](https://github.com/stephens0n-0x/k-loop) |
| Pilot | First experiments on synthetic puzzles (ListOps, nested functions) | `pilot/` | `looped-vs-standard-transformer-listops`, `qwen3-direct-vs-reasoning-nested-functions` |

Report: [`REPORT.pdf`](REPORT.pdf) ([markdown](REPORT.md)) · full numbers: [`RESULTS.md`](RESULTS.md) · [`MODEL_CARD.md`](MODEL_CARD.md) · [`CONTRIBUTION_LOG.md`](CONTRIBUTION_LOG.md).

## The task (ProntoQA-style, `prontoqa_gen.py`)

```
Max is a wumpus. Every wumpus is a yumpus. Every zumpus is red. Every yumpus is not red.
True or false: Max is red.                                              -> False (2 hops)
```

Made-up words (no world knowledge helps). The answer needs a chain of "Every ..." rules: **hops = reasoning steps**.
Distractor rules mention the same property with the opposite answer, labels are balanced (50 % = guessing).
As in ProntoQA, the chain's rules keep their order and distractors are inserted between them.
Training: 1–4 hops; test: 1–4 hops and 5–8 hops (never seen).

## Run

Kaggle, GPU T4 x2: import a notebook (File → Import Notebook) and Run All. Part 2 needs Internet on (models and
GSM8K come from Hugging Face). Locally: `pip install torch transformers datasets pandas matplotlib`, then
`python looped_prontoqa.py` (set `NLP_WORK=.`) or run the notebooks. `SMOKE=1` runs a tiny CPU version of Part 1.

## AI assistant disclosure

Code and documents were developed with help from an AI coding assistant (Claude, Anthropic). I ran the
experiments on my Kaggle account, checked the outputs and am responsible for the content.
