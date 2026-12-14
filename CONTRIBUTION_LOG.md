# Contribution log

**Team:** Sabuhi Aghayev, group DIPfu-24/2 (solo project).
**Repository:** https://github.com/stephens0n-0x/looped-reasoning-nlp

| Area | Work | Done by |
|---|---|---|
| Idea and framing | research question (looped vs. thinking reasoning), link to my K-Loop paper, focus on an NLP application after teacher feedback | Sabuhi Aghayev |
| Pilot | ListOps and nested-function experiments (`pilot/`) | Sabuhi Aghayev (code drafted by AI, runs on my Kaggle) |
| Data | ProntoQA-style English generator with distractors; GSM8K sample | Sabuhi Aghayev (code drafted by AI) |
| Part 1 | standard vs. looped transformers from scratch, 2 seeds, loop sweep, shortcut check | Sabuhi Aghayev (code drafted by AI, runs on my Kaggle) |
| Part 2 | Qwen3 0.6B / 1.7B thinking off vs. on, logic and GSM8K | Sabuhi Aghayev (code drafted by AI, runs on my Kaggle) |
| K-Loop paper | method, experiments and writing of the preprint (Zenodo 10.5281/zenodo.24987797) | Sabuhi Aghayev |
| Documents | report, model card, results, presentation | Sabuhi Aghayev (drafted with AI) |

## Timeline
| Date | Step |
|---|---|
| 13 Dec 2026 | Pilot on synthetic puzzles (ListOps, nested functions) |
| 14 Dec 2026 | Teacher feedback: focus on an NLP application. Switched to English multi-hop reasoning (ProntoQA-style) and GSM8K |
| 14 Dec 2026 | First run stayed at chance (shuffled sentences). Changed to ordered chains with inserted distractors, 100k questions, 20 epochs (Kaggle version 3, 58 min) |
| 14 Dec 2026 | Qwen3 thinking off/on run (Kaggle, 2× T4). Found the "last mention" shortcut and changed the reporting to 1-hop questions |
| 14 Dec 2026 | Report, model card, presentation; published the repository |

**AI assistant use:** Claude (Anthropic) drafted code and documents, and ran the Kaggle notebooks and the GitHub upload in my browser with my permission. I checked the results and can explain every part of the code.
