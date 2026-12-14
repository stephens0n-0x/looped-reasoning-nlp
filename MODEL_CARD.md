# Model card: looped transformer for multi-step English reasoning

**Author:** Sabuhi Aghayev, group DIPfu-24/2, NLP coursework, Vilnius Tech, December 2026.
**Code:** `looped_prontoqa.py` / `looped_vs_standard_prontoqa.ipynb` (Kaggle `sabuhi0x/looped-vs-standard-transformer-prontoqa`, version 3).

## Model details
- **Architecture:**
  - encoder-only transformer, width 256, 8 heads, pre-LayerNorm, rotary positions, word-level vocabulary (58 words);
  - 2 unique layers applied **T times** (looped), with the input embedding added at every loop;
  - read-out from a `<cls>` token into 2 classes (true / false);
  - 1.6 M parameters.
- **Training:**
  - 100,000 generated ProntoQA-style questions with 1–4 hops, 20 epochs;
  - AdamW (lr 5e-4, wd 0.1), warm-up + cosine schedule, batch 256;
  - T drawn at random from 2–6 at every step;
  - 2 seeds.
- **Compared with:** standard transformers with 6 layers (4.75 M parameters) and 2 layers (1.6 M), trained the same way.
- **Also evaluated (not trained):** Qwen3-0.6B and Qwen3-1.7B (Apache-2.0, Hugging Face) with thinking off/on.

## Intended use
A research and teaching model that shows whether repeated computation (loops) helps multi-step reasoning. It only understands the synthetic vocabulary of `prontoqa_gen.py`. **It is not a general language model** and must not be used on real text.

## Evaluation (3,000 new questions per hop count, mean of 2 seeds)

| Metric | Looped × 3 | Standard 6-layer |
|---|---|---|
| 1-hop accuracy (cleanest test; guessing = 50 %) | **0.791** | 0.578 |
| 1–4 hops (in distribution) | 0.823 ± 0.140 | 0.690 ± 0.046 |
| 5–8 hops (longer than training) | 0.860 ± 0.110 | 0.710 ± 0.033 |
| Latency, batch 256, T4 | 49 ms | 48 ms |

Loops at test time (1-hop accuracy): 1 loop 0.58, 3 loops 0.79, 5 loops 0.81, 12 loops 0.80.

## Known limitations
- **Shortcut in the data.** Answering from the last sentence that mentions the asked property is right 50–89 % of the time, more often on longer questions. That is why the 5–8 hop scores are inflated; 1-hop accuracy is the fair measure.
- **Seed variance is high:** the two looped seeds reached 73 % and 93 % validation accuracy.
- The task is synthetic, with made-up words and fixed sentence templates.
- With fully shuffled sentences none of the models learned within the training budget.

## Ethics
The data is fully synthetic, with no personal data; GSM8K is a public benchmark (MIT licence). An AI coding assistant helped write the code; see `CONTRIBUTION_LOG.md`.
