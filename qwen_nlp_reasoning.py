# %% [markdown]
# # Do reasoning models need to "think"? Qwen3 on natural-language reasoning
#
# Part 2 of the NLP coursework. Part 1 trained looped transformers from scratch on English multi-hop reasoning.
# Here we test a real pretrained LLM, **Qwen3** (0.6B and 1.7B; the model family used in Sebastian Raschka's
# *Build a Reasoning Model (From Scratch)*), on two NLP reasoning tasks:
#
# * **ProntoQA-style** multi-hop questions in English ("Every wumpus is a yumpus ... True or false: Max is red."),
#   1-8 hops, 12 questions per hop count.
# * **GSM8K** grade-school maths word problems (60 random questions from the official test set).
#
# Two modes, same weights:
# * **Thinking off** (`enable_thinking=False`, reply pre-filled with `Answer:`): the model must answer at once.
# * **Thinking on** (`enable_thinking=True`): it writes its reasoning first (max 2,560 tokens; still thinking at the
#   limit counts as wrong).
#
# Needs: GPU T4 x2 and Internet on (models and GSM8K come from Hugging Face). Both models run in parallel, one per GPU.

# %%
import json, os, subprocess, sys, time
import torch
MODELS = ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B']
OUT = '/kaggle/working/outputs' if os.path.isdir('/kaggle/working') else 'outputs'
os.makedirs(OUT, exist_ok=True)
print('GPUs:', torch.cuda.device_count())

# %%
WORKER = r'''import json, os, random, re, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HOPS = [1, 2, 3, 4, 6, 8]
N_PER_HOP = 12
N_GSM = 60
BATCH = 10
MAX_THINK_TOKENS = 2560
SEED = 0
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

CONCEPTS = ['wumpus', 'yumpus', 'zumpus', 'dumpus', 'rompus', 'numpus', 'tumpus', 'vumpus', 'impus', 'jompus',
            'gorpus', 'shumpus', 'lempus', 'sterpus', 'grimpus', 'lorpus', 'brimpus', 'fompus', 'kerpus', 'quimpus']
PROPS = ['red', 'blue', 'small', 'large', 'hot', 'cold', 'shy', 'loud', 'bitter', 'sweet', 'wooden', 'metallic',
         'happy', 'sad', 'bright', 'dull']
NAMES = ['Max', 'Alex', 'Sam', 'Wren', 'Fae', 'Rex', 'Polly', 'Stella', 'Sally', 'Tom']


def article(w):
    return 'an' if w[0] in 'aeiou' else 'a'


def make_example(hops, rng):
    cs = rng.sample(CONCEPTS, hops + 6)
    chain, rest = cs[:hops], cs[hops:]
    prop = rng.choice(PROPS)
    truth = rng.random() < 0.5
    name = rng.choice(NAMES)
    neg = lambda pos: '' if pos else 'not '
    fact = f'{name} is {article(chain[0])} {chain[0]}.'
    chain_rules = [f'Every {a} is {article(b)} {b}.' for a, b in zip(chain, chain[1:])]
    chain_rules.append(f'Every {chain[-1]} is {neg(truth)}{prop}.')
    distract = []
    # distractor chain ending in the same property with the opposite polarity
    dl = rng.randint(1, 3)
    dchain = rest[:dl]
    distract += [f'Every {a} is {article(b)} {b}.' for a, b in zip(dchain, dchain[1:])]
    distract.append(f'Every {dchain[-1]} is {neg(not truth)}{prop}.')
    # a branch from the main chain to another property, and unrelated rules
    if hops > 1 and rng.random() < 0.5:
        distract.append(f'Every {rng.choice(chain[:-1])} is {neg(rng.random() < 0.5)}{rng.choice([p for p in PROPS if p != prop])}.')
    for c in rest[dl:dl + 2]:
        distract.append(f'Every {c} is {neg(rng.random() < 0.5)}{rng.choice([p for p in PROPS if p != prop])}.')
    # as in ProntoQA, the rules of the chain appear in order; distractor rules are inserted at random places
    out = [fact] + chain_rules
    for d in distract:
        out.insert(rng.randint(1, len(out)), d)
    facts, rules = out[:1], out[1:]
    context = ' '.join(facts + rules)
    question = f'True or false: {name} is {prop}.'
    proof = [f'{name} is {article(chain[0])} {chain[0]}.'] + \
            [f'{name} is {article(b)} {b}.' for b in chain[1:]] + [f'{name} is {neg(truth)}{prop}.']
    return {'hops': hops, 'context': context, 'question': question, 'answer': truth, 'proof': proof}


def words(text):
    return text.lower().replace('.', ' .').replace(':', ' :').split()


VOCAB = ['<pad>', '<cls>'] + sorted({w for w in words(' '.join(
    ['every is a an not true or false : .'] + CONCEPTS + PROPS + [n for n in NAMES]))})



def build_problems():
    rng = random.Random(SEED); P = []
    for h in HOPS:
        for _ in range(N_PER_HOP):
            ex = make_example(h, rng)
            P.append({'task': 'prontoqa', 'group': h, 'question': ex['context'] + ' ' + ex['question'],
                      'gold': 'true' if ex['answer'] else 'false', 'proof': ex['proof']})
    try:
        from datasets import load_dataset
        ds = load_dataset('openai/gsm8k', 'main', split='test')
        idx = random.Random(SEED).sample(range(len(ds)), N_GSM)
        for i in idx:
            gold = ds[i]['answer'].split('####')[-1].strip().replace(',', '')
            P.append({'task': 'gsm8k', 'group': 'gsm8k', 'question': ds[i]['question'], 'gold': gold, 'proof': []})
    except Exception as e:
        print('GSM8K not loaded:', e, flush=True)
    return P


PROBLEMS = build_problems()


def prompt_text(p, thinking):
    if p['task'] == 'prontoqa':
        q = p['question'] + ' Answer with True or False.'
        fmt = '"Answer: True" or "Answer: False"'
    else:
        q = p['question']
        fmt = '"Answer: <number>"'
    if thinking:
        return q + f' Think step by step, then end with {fmt}.'
    return q + f' Reply with only {fmt} and nothing else.'


NUM = r'-?\d[\d,]*\.?\d*'
def parse(text, task):
    """Return (prediction string or None, finished_thinking flag)."""
    if '<think>' in text and '</think>' not in text:
        return None, False
    tail = text.split('</think>')[-1]
    if task == 'prontoqa':
        m = re.findall(r'Answer:\s*\**\s*(true|false)', tail, re.I) or re.findall(r'\b(true|false)\b', tail, re.I)
        return (m[-1].lower() if m else None), True
    m = re.findall(r'Answer:\s*\**\s*\$?\s*(' + NUM + ')', tail) or re.findall(r'\\boxed\{\s*\$?(' + NUM + r')', tail) \
        or re.findall(NUM, tail)
    if not m: return None, True
    v = m[-1].replace(',', '').rstrip('.')
    try:
        v = float(v); v = str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return None, True
    return v, True


assert parse('<think>x</think>\n\nAnswer: False', 'prontoqa') == ('false', True)
assert parse('Answer: 1,250', 'gsm8k') == ('1250', True)
assert parse('<think>still', 'gsm8k') == (None, False)
assert parse('so \\boxed{18}.', 'gsm8k') == ('18', True)


def load(name):
    tok = AutoTokenizer.from_pretrained(name, padding_side='left')
    dtype = torch.float16 if DEV == 'cuda' else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation='sdpa').to(DEV).eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, problems, thinking, seed):
    texts = [tok.apply_chat_template([{'role': 'user', 'content': prompt_text(p, thinking)}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=thinking) for p in problems]
    if not thinking:  # the reply is pre-filled with "Answer:", so the answer has to come at once
        texts = [t + 'Answer: ' for t in texts]
    kw = dict(max_new_tokens=MAX_THINK_TOKENS, do_sample=True, temperature=0.6, top_p=0.95, top_k=20) if thinking \
        else dict(max_new_tokens=10, do_sample=False)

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
    groups = list(dict.fromkeys(p['group'] for p in PROBLEMS))
    for thinking in (False, True):
        mode = 'reasoning' if thinking else 'direct'
        outs, ntok = generate(tok, model, PROBLEMS, thinking, SEED)
        rows = []
        for p, o, n in zip(PROBLEMS, outs, ntok):
            pred, fin = parse(o, p['task'])
            rows.append({'group': p['group'], 'pred': pred, 'correct': pred == p['gold'], 'finished': fin, 'tokens': n})
        by = {}
        for g in groups:
            r = [x for x in rows if x['group'] == g]
            by[str(g)] = {'acc': sum(x['correct'] for x in r) / len(r), 'tokens': sum(x['tokens'] for x in r) / len(r),
                          'unfinished': sum(not x['finished'] for x in r) / len(r), 'n': len(r)}
        results[f'{short}/{mode}'] = {'by_group': by}
        ex = {}
        for key, cond in [('prontoqa_3hops', lambda p: p['group'] == 3), ('gsm8k', lambda p: p['task'] == 'gsm8k')]:
            k = next((i for i, p in enumerate(PROBLEMS) if cond(p)), None)
            if k is not None:
                ex[key] = {'question': PROBLEMS[k]['question'], 'gold': PROBLEMS[k]['gold'], 'proof': PROBLEMS[k]['proof'],
                           'output': outs[k][:3000] + (' ... ' + outs[k][-800:] if len(outs[k]) > 3800 else outs[k][3000:]),
                           'pred': rows[k]['pred']}
        examples[f'{short}/{mode}'] = ex
        with open(f'{out_dir}/raw_{short}_{mode}.jsonl', 'w') as f:
            for p, o, r in zip(PROBLEMS, outs, rows):
                f.write(json.dumps({**p, 'output': o, **r}) + '\n')
        json.dump({'results': results, 'examples': examples}, open(f'{out_dir}/part_{short}.json', 'w'), indent=1)
        print(short, mode, {g: round(v['acc'], 3) for g, v in by.items()}, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2])
'''
open('worker.py', 'w').write(WORKER)
sys.path.insert(0, os.getcwd())
from worker import PROBLEMS, prompt_text
print(len(PROBLEMS), 'problems')
print(prompt_text(PROBLEMS[30], False)); print(prompt_text(PROBLEMS[-1], True))

# %% [markdown]
# ## Run both models in parallel (GPU 0 and GPU 1)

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
        print(f'[{time.time() - t0:5.0f}s] {name}: {lines[-1][:160] if lines else "starting"}', flush=True)
for name, p, log in procs:
    log.close(); print(name, 'exit code', p.returncode)
RESULTS, EXAMPLES = {}, {}
for name in MODELS:
    f = f'{OUT}/part_{name.split("/")[-1]}.json'
    if os.path.exists(f):
        part = json.load(open(f)); RESULTS.update(part['results']); EXAMPLES.update(part['examples'])
json.dump({'results': RESULTS, 'examples': EXAMPLES}, open(f'{OUT}/qwen_nlp_results.json', 'w'), indent=1)

# %% [markdown]
# ## Results

# %%
for key, r in RESULTS.items():
    print(key.ljust(24), '  '.join(f"{g}: {v['acc']:.2f} ({v['tokens']:.0f} tok, {v['unfinished']:.2f} cut)" for g, v in r['by_group'].items()))
for key, e in EXAMPLES.items():
    for task, x in e.items():
        print('=' * 90, f"\n{key} / {task} | gold {x['gold']} | pred {x['pred']}\n", x['output'][-700:])
