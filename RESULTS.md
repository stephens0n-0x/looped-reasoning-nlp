# Results

## Part 1 — looped vs. standard transformers, trained from scratch on English reasoning

Kaggle `sabuhi0x/looped-vs-standard-transformer-prontoqa` (version 3, ~58 min on a T4). 100k training questions
(1–4 hops), 20 epochs, 2 seeds per model. Test: 6,000 questions with 1–4 hops and 6,000 with 5–8 hops.

| Model | Parameters | Layer applications | Test 1–4 hops | Test 5–8 hops | 1-hop only | Validation (seed 0 / 1) |
|---|---|---|---|---|---|---|
| std-6L | 4.75 M | 6 | 0.690 ± 0.046 | 0.710 ± 0.033 | 0.578 | 0.730 / 0.674 |
| std-2L | 1.60 M | 2 | 0.645 ± 0.005 | 0.686 ± 0.031 | 0.485 | 0.651 / 0.652 |
| looped-2L × 3 | 1.60 M | 6 | **0.823 ± 0.140** | **0.860 ± 0.110** | **0.791** | 0.735 / **0.926** |

**A shortcut in the data.** Answering from the *last* sentence that mentions the asked word (e.g. "red") is right
50 % of the time at 1 hop but 66 / 74 / 80 / 83 / 86 / 87 / 89 % at 2–8 hops, because the chain's final rule tends to
come late in long questions. This is why every model scores *higher* on long chains. Per hop count:

| hops | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| shortcut | .50 | .66 | .74 | .80 | .83 | .86 | .87 | .89 |
| std-6L | .58 | .66 | .73 | .79 | .80 | .76 | .69 | .59 |
| std-2L | .49 | .63 | .70 | .76 | .76 | .74 | .67 | .58 |
| looped × 3 | **.79** | **.78** | **.84** | **.88** | **.90** | **.89** | .85 | .81 |

The standard models stay at or below the shortcut; the looped model beats it on 1–6 hops. The cleanest comparison
is **1-hop questions** (shortcut = guessing): looped 79 %, std-6L 58 %, std-2L 49 %.

**Loops at test time** (looped model, 1-hop accuracy): 1 loop 0.58, 2 loops 0.77, 3 loops 0.79, 5 loops 0.81,
12 loops 0.80. Without extra loops it is no better than std-6L; it converges after ~5 loops (answers that still change
between consecutive loops: 20 % at loop 2, 1 % from loop 5).

**Cost:** std-6L 48 ms and looped × 3 49 ms per batch of 256 (same compute, 3× fewer parameters); looped × 12 196 ms.

**Limits:** the shortcut makes the 5–8 hop scores unfair as a test of reasoning; the two looped seeds differ a lot
(73 % vs. 93 % validation); with shuffled sentences none of the models learned at all within 12 epochs (val ≈ 52 %).

## Part 2 — Qwen3 with thinking off vs. on

Kaggle `sabuhi0x/qwen3-thinking-on-off-nlp-reasoning` (version 2, outputs saved). 12 questions per hop count,
60 random GSM8K test problems. Thinking off: reply pre-filled with "Answer:", greedy. Thinking on: max 2,560 tokens.

| | 1 | 2 | 3 | 4 | 6 | 8 | GSM8K |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, off | .33 | .17 | .25 | .33 | .42 | .25 | .08 |
| Qwen3-0.6B, on | .92 | .92 | 1.00 | .92 | .92 | .92 | **.72** |
| Qwen3-1.7B, off | .92 | .50 | .67 | .42 | .83 | .33 | .13 |
| Qwen3-1.7B, on | 1.00 | 1.00 | 1.00 | .83 | 1.00 | 1.00 | **.90** |

Thinking length (1.7B): about 700–1,200 tokens per question (mean 886 on the logic questions) vs. 2 tokens with
thinking off. Traces cut at the token limit: ≤ 8 % on logic, 7–17 % on GSM8K (counted as wrong).
Small samples: one logic question = 8 percentage points.

## Pilot (synthetic puzzles, `pilot/`)

ListOps and nested functions; see [`pilot/RESULTS_pilot.md`](pilot/RESULTS_pilot.md).
