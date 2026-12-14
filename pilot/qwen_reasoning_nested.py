# %% [markdown]
# # Does reasoning fix nested function problems? Qwen3 direct answer vs. thinking
#
# Part 2 of the NLP coursework. Part 1 trained a looped transformer from scratch on ListOps and showed
# that extra loops (more compute steps) help on deeper problems.
#
# Here we test the same idea on a real pretrained LLM, **Qwen3** (the model family used in
# Sebastian Raschka's *Build a Reasoning Model (From Scratch)*). Problems are nested function calls such as
# `h(f(g(4)))` with depth 1-6 (depth = number of function applications = reasoning steps).
#
# * **Direct** (`enable_thinking=False`): the model must output the number at once, so all steps happen
#   inside one forward pass through its fixed stack of layers (like the standard transformer in Part 1).
# * **Reasoning** (`enable_thinking=True`): the model writes intermediate results and attends back to them.
#   Every generated token is one more pass through the network, so it can spend as many steps as it needs
#   (like adding loops in Part 1).
#
# Needs: GPU (T4 is enough) and Internet on (to download the models from Hugging Face).

# %%
import json, os, subprocess, sys, time
import torch

MODELS = ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B']   # one per GPU, run in parallel
OUT = '/kaggle/working/outputs' if os.path.isdir('/kaggle/working') else 'outputs'
os.makedirs(OUT, exist_ok=True)
print('GPUs:', torch.cuda.device_count())

# %% [markdown]
# ## 1. The experiment code (written to `worker.py`, one process per model and GPU)
#
# Problems: 3 functions `f(x) = x + 7`, `g(x) = 2x`, `h(x) = x - 3`, random nesting of depth 1-6, 20 per depth.
# Direct mode: the reply is pre-filled with "Answer:" and decoded greedily, so the number must come at once. Reasoning mode: Qwen's recommended sampling (T = 0.6, top-p 0.95),
# at most 2,560 tokens; if the model is still thinking at the limit, the answer counts as wrong.

# %%
WORKER = r'''import json, os, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
DEPTHS = [1, 2, 3, 4, 5, 6]
N_PER_DEPTH = 20
BATCH = 10
MAX_THINK_TOKENS = 2560
SEED = 0
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
FUNCS = {'f': (lambda x: x + 7, 'f(x) = x + 7'),
         'g': (lambda x: 2 * x, 'g(x) = 2x'),
         'h': (lambda x: x - 3, 'h(x) = x - 3')}
DEFS = ', '.join(d for _, d in FUNCS.values())


def make_problem(depth, rng):
    x0 = rng.randint(1, 9)
    seq = [rng.choice('fgh') for _ in range(depth)]  # applied innermost first
    expr, val, steps = str(x0), x0, []
    for name in seq:
        new = FUNCS[name][0](val)
        steps.append(f'{name}({val}) = {new}')
        expr, val = f'{name}({expr})', new
    return {'depth': depth, 'expr': expr, 'answer': val, 'steps': steps}


rng = random.Random(SEED)
PROBLEMS = [make_problem(d, rng) for d in DEPTHS for _ in range(N_PER_DEPTH)]


def prompt_text(p, thinking):
    q = f'Let {DEFS}. Compute {p["expr"]}.'
    if thinking:
        return q + ' Work it out step by step, then end with "Answer: <integer>".'
    return q + ' Reply with only "Answer: <integer>" and nothing else.'


def parse(text):
    """Return (predicted int or None, finished_thinking flag)."""
    finished = True
    if '<think>' in text and '</think>' not in text:
        return None, False  # ran out of tokens while thinking
    tail = text.split('</think>')[-1]
    m = re.findall(r'Answer:\s*\**\s*(-?\d+)', tail)
    if m:
        return int(m[-1]), finished
    m = re.findall(r'\\boxed\{\s*(-?\d+)\s*\}', tail) or re.findall(r'-?\d+', tail)
    return (int(m[-1]) if m else None), finished


assert parse('<think>g(4)=8</think>\n\nAnswer: 15') == (15, True)
assert parse('<think>still going') == (None, False)
assert parse('Answer: -2') == (-2, True)
assert parse('so it is \\boxed{12}.') == (12, True)


def load(name):
    tok = AutoTokenizer.from_pretrained(name, padding_side='left')
    dtype = torch.float16 if DEV == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation='sdpa').to(DEV).eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, problems, thinking, seed):
    texts = [tok.apply_chat_template([{'role': 'user', 'content': prompt_text(p, thinking)}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=thinking) for p in problems]
    if not thinking:  # the reply is pre-filled with "Answer:", so the number has to come at once
        texts = [t + 'Answer: ' for t in texts]
    kw = dict(max_new_tokens=MAX_THINK_TOKENS, do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if thinking \
        else dict(max_new_tokens=6, do_sample=False)

    def run_batch(chunk, seed_):
        try:
            enc = tok(chunk, return_tensors='pt', padding=True).to(DEV)
            torch.manual_seed(seed_)
            gen = model.generate(**enc, **kw, pad_token_id=tok.pad_token_id)[:, enc['input_ids'].shape[1]:]
            res = []
            for row in gen:
                keep = row[row != tok.pad_token_id]
                res.append((tok.decode(keep, skip_special_tokens=False).replace('<|im_end|>', '').strip(), int(len(keep))))
            del enc, gen; torch.cuda.empty_cache()
            return res
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                return [('<think> (out of memory)', kw['max_new_tokens'])]
            h = len(chunk) // 2
            print(f'  out of memory with batch {len(chunk)}, splitting', flush=True)
            return run_batch(chunk[:h], seed_) + run_batch(chunk[h:], seed_ + 1)

    outs, n_tokens = [], []
    for i in range(0, len(texts), BATCH):
        for o, n in run_batch(texts[i:i + BATCH], seed + i):
            outs.append(('Answer: ' + o) if not thinking else o); n_tokens.append(n)
        print(f'  {"think" if thinking else "direct"} {min(i + BATCH, len(texts))}/{len(texts)}', flush=True)
    return outs, n_tokens



def run(name, out_dir):
    t0 = time.time()
    tok, model = load(name)
    short = name.split('/')[-1]
    results, examples = {}, {}
    for thinking in (False, True):
        mode = 'reasoning' if thinking else 'direct'
        outs, ntok = generate(tok, model, PROBLEMS, thinking, SEED)
        rows = []
        for p, o, n in zip(PROBLEMS, outs, ntok):
            pred, fin = parse(o)
            rows.append({'depth': p['depth'], 'correct': pred == p['answer'], 'finished': fin, 'tokens': n})
        by = {}
        for d in DEPTHS:
            r = [x for x in rows if x['depth'] == d]
            by[d] = {'acc': sum(x['correct'] for x in r) / len(r), 'tokens': sum(x['tokens'] for x in r) / len(r),
                     'unfinished': sum(not x['finished'] for x in r) / len(r)}
        results[f'{short}/{mode}'] = {'by_depth': by, 'overall': sum(x['correct'] for x in rows) / len(rows)}
        k = DEPTHS.index(4) * N_PER_DEPTH
        examples[f'{short}/{mode}'] = {'expr': PROBLEMS[k]['expr'], 'answer': PROBLEMS[k]['answer'],
                                          'steps': PROBLEMS[k]['steps'], 'output': outs[k][:4000]}
        with open(f'{out_dir}/raw_{short}_{mode}.jsonl', 'w') as f:
            for p, o, r in zip(PROBLEMS, outs, rows):
                f.write(json.dumps({**p, 'output': o, **r}) + '\n')
        json.dump({'results': results, 'examples': examples}, open(f'{out_dir}/part_{short}.json', 'w'), indent=1)
        print(short, mode, {d: round(v['acc'], 3) for d, v in by.items()}, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
'''
open('worker.py', 'w').write(WORKER)
sys.path.insert(0, os.getcwd())
from worker import PROBLEMS, parse, prompt_text, DEPTHS, N_PER_DEPTH
print(len(PROBLEMS), 'problems; example:', PROBLEMS[N_PER_DEPTH * 3])
print(prompt_text(PROBLEMS[N_PER_DEPTH * 3], False))
print(prompt_text(PROBLEMS[N_PER_DEPTH * 3], True))

# %% [markdown]
# ## 2. Run both models in parallel (GPU 0 and GPU 1)

# %%
procs = []
for i, name in enumerate(MODELS):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(i % max(1, torch.cuda.device_count()))}
    log = open(f'{OUT}/log_{name.split("/")[-1]}.txt', 'w')
    procs.append((name, subprocess.Popen([sys.executable, 'worker.py', name, OUT], env=env, stdout=log, stderr=subprocess.STDOUT), log))
t0 = time.time()
while any(p.poll() is None for _, p, _ in procs):
    time.sleep(120)
    for name, p, _ in procs:
        lines = open(f'{OUT}/log_{name.split("/")[-1]}.txt').read().strip().splitlines()
        print(f'[{time.time() - t0:5.0f}s] {name}: {lines[-1][:150] if lines else "starting"}', flush=True)
for name, p, log in procs:
    log.close(); print(name, 'exit code', p.returncode)

RESULTS, EXAMPLES = {}, {}
for name in MODELS:
    part = json.load(open(f'{OUT}/part_{name.split("/")[-1]}.json'))
    RESULTS.update(part['results']); EXAMPLES.update(part['examples'])
json.dump({'results': RESULTS, 'examples': EXAMPLES,
           'config': {'models': MODELS, 'depths': DEPTHS, 'n_per_depth': N_PER_DEPTH}},
          open(f'{OUT}/qwen_results.json', 'w'), indent=1)

# %% [markdown]
# ## 4. Results

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for key, r in RESULTS.items():
    ls = '-' if key.endswith('reasoning') else '--'
    ax[0].plot(DEPTHS, [r['by_depth'][str(d)]['acc'] for d in DEPTHS], ls, marker='o', label=key)
    if key.endswith('reasoning'):
        ax[1].plot(DEPTHS, [r['by_depth'][str(d)]['tokens'] for d in DEPTHS], marker='o', label=key)
ax[0].set(xlabel='nesting depth', ylabel='accuracy', ylim=(0, 1.02), title='Direct vs reasoning')
ax[1].set(xlabel='nesting depth', ylabel='mean generated tokens', title='How long it thinks')
for a in ax: a.legend(); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(f'{OUT}/qwen_direct_vs_reasoning.png', dpi=150); plt.show()

print(f'{"":28s}' + ''.join(f'd{d:<7d}' for d in DEPTHS) + 'overall')
for key, r in RESULTS.items():
    print(f'{key:28s}' + ''.join(f'{r["by_depth"][str(d)]["acc"]:<8.2f}' for d in DEPTHS) + f'{r["overall"]:.3f}')

# %%
for key, e in EXAMPLES.items():
    print('=' * 80, f'\n{key}: {e["expr"]} = {e["answer"]}   ({"; ".join(e["steps"])})\n', e['output'][:1500])
