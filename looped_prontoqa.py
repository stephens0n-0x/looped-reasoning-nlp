# %% [markdown]
# # Looped vs. standard transformers for natural-language reasoning (ProntoQA-style, trained from scratch)
#
# **Question.** Does a transformer that *reuses* one small block many times (a **looped transformer**) reason as well
# as a transformer that *stacks* different layers on an **NLP task** — and can it "think longer" at test time?
#
# **Task: multi-hop reasoning in English sentences** (ProntoQA-style, Saparov & He 2023; the benchmark also used in the
# K-Loop paper). Example (2 hops):
# `Max is a wumpus. Every wumpus is a yumpus. Every yumpus is not red. Every zumpus is red. ... True or false: Max is red.` → False
# The model must chain the "Every ..." rules: **hops = number of reasoning steps**. Distractor rules mention the same
# property with the opposite answer, the chain's rules keep their order (as in ProntoQA) with distractor rules inserted between them, labels are balanced (50 % majority baseline).
# Train on 1–4 hops; test on 1–4 hops (in-distribution) and 5–8 hops (never seen in training).
#
# **Models** (all trained from scratch on word tokens, 2 seeds each, d=256, 8 heads, pre-LN, RoPE positions):
# | name | unique layers | layer applications | parameters |
# |---|---|---|---|
# | `std-6L` | 6 | 6 | ~4.8 M |
# | `std-2L` | 2 | 2 | ~1.6 M |
# | `looped-2Lx3` | 2 (shared) | 2 × T loops, trained with T ∈ {2,…,6}, reported at T = 3 and more | ~1.6 M |
#
# **Kaggle settings:** GPU T4, Internet off is fine. Outputs: `outputs/` and `results_bundle.zip`.

# %%
import os, json, math, time, random, copy
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
try:
    display
except NameError:
    display = print

SMOKE = os.environ.get('SMOKE') == '1'
OUT = Path(os.environ.get('NLP_WORK', '/kaggle/working')) / 'outputs'; (OUT / 'figures').mkdir(parents=True, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'; AMP = device == 'cuda'
SEEDS = [0, 1]
N_TRAIN = 3000 if SMOKE else 100_000
N_EVAL = 200 if SMOKE else 3000
EPOCHS = 2 if SMOKE else 20
MAX_LEN = 256
TRAIN_DEPTHS = [1, 2, 3, 4]
OOD_DEPTHS = [5, 6, 7, 8]
RESULTS = {'smoke': SMOKE}
def save():
    json.dump(RESULTS, open(OUT / 'results.json', 'w'), indent=1, default=str)
print(device, torch.__version__, '| smoke', SMOKE)

# %% [markdown]
# ## 1. Data: natural-language multi-hop reasoning generator

# %%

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


TOK = {t: i for i, t in enumerate(VOCAB)}
N_CLASSES = 2

def make_split(depths, n, seed):
    rng = random.Random(seed); X, Y, D = [], [], []
    while len(X) < n:
        d = depths[len(X) % len(depths)]
        ex = make_example(d, rng)
        t = words(ex['context'] + ' ' + ex['question'])
        if len(t) + 1 > MAX_LEN: continue
        X.append([TOK['<cls>']] + [TOK[w] for w in t]); Y.append(int(ex['answer'])); D.append(d)
    return X, np.array(Y), np.array(D)

t0 = time.time()
train = make_split(TRAIN_DEPTHS, N_TRAIN, 1)
val = make_split(TRAIN_DEPTHS, N_EVAL, 2)
test_id = make_split(TRAIN_DEPTHS, N_EVAL * 2, 3)
test_ood = make_split(OOD_DEPTHS, N_EVAL * 2, 4)
lens = lambda s: np.array([len(x) for x in s[0]])
stats = pd.DataFrame({name: dict(n=len(s[0]), mean_len=round(lens(s).mean(), 1), max_len=int(lens(s).max()),
                                 depths=str(sorted(set(s[2].tolist()))), majority_class_acc=round(np.bincount(s[1]).max() / len(s[1]), 3))
                      for name, s in [('train', train), ('val', val), ('test_id', test_id), ('test_ood', test_ood)]}).T
display(stats); RESULTS['data'] = stats.to_dict('index')
print('example:', ' '.join(VOCAB[i] for i in train[0][5][1:]), '=>', train[1][5], f'({time.time()-t0:.0f}s)')
with open(OUT / 'examples.txt', 'w') as f:
    for i in range(20): f.write(f"depth {train[2][i]}: {' '.join(VOCAB[j] for j in train[0][i][1:])}  =>  {bool(train[1][i])}\n")
save()

def to_tensors(split):
    X, Y, D = split
    L = max(len(x) for x in X); arr = np.zeros((len(X), L), dtype=np.int64)
    for i, x in enumerate(X): arr[i, :len(x)] = x
    return torch.from_numpy(arr), torch.from_numpy(Y), torch.from_numpy(D)
TR, VA, TI, TO = map(to_tensors, [train, val, test_id, test_ood])

# %% [markdown]
# ## 2. Models
# One pre-LN transformer block = RoPE multi-head self-attention + GELU MLP. The classifier reads the `<cls>` token.
# `Looped` applies the same blocks T times and re-adds the input embedding before each loop.

# %%
D_MODEL, N_HEADS, D_FF, DROPOUT = (64, 4, 128, 0.1) if SMOKE else (256, 8, 1024, 0.1)

def rope_cache(L, dh, dev):
    inv = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=dev).float() / dh))
    f = torch.outer(torch.arange(L, device=dev).float(), inv)
    return f.cos()[None, None], f.sin()[None, None]

def rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(D_MODEL), nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL); self.proj = nn.Linear(D_MODEL, D_MODEL)
        self.mlp = nn.Sequential(nn.Linear(D_MODEL, D_FF), nn.GELU(), nn.Linear(D_FF, D_MODEL))
        self.drop = nn.Dropout(DROPOUT)
    def forward(self, x, pad_mask, cos, sin):
        B, L, _ = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, L, 3, N_HEADS, -1).permute(2, 0, 3, 1, 4)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=pad_mask, dropout_p=DROPOUT if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, L, -1)))
        return x + self.drop(self.mlp(self.ln2(x)))

class Classifier(nn.Module):
    def __init__(self, n_layers, looped=False, train_loops=(2, 6), eval_loops=3):
        super().__init__()
        self.emb = nn.Embedding(len(VOCAB), D_MODEL)
        self.blocks = nn.ModuleList([Block() for _ in range(n_layers)])
        self.ln = nn.LayerNorm(D_MODEL); self.head = nn.Linear(D_MODEL, N_CLASSES)
        self.looped, self.train_loops, self.eval_loops = looped, train_loops, eval_loops
    def forward(self, x, loops=None, return_all=False):
        B, L = x.shape
        pad = (x != 0)[:, None, None, :]
        cos, sin = rope_cache(L, D_MODEL // N_HEADS, x.device)
        e = self.emb(x); h = e; outs = []
        if not self.looped:
            for blk in self.blocks: h = blk(h, pad, cos, sin)
            return self.head(self.ln(h[:, 0]))
        T = loops or (random.randint(*self.train_loops) if self.training else self.eval_loops)
        for _ in range(T):
            h = h + e if _ > 0 else h                      # input injection
            for blk in self.blocks: h = blk(h, pad, cos, sin)
            if return_all: outs.append(self.head(self.ln(h[:, 0])))
        return outs if return_all else self.head(self.ln(h[:, 0]))

MODELS = {
    'std-6L': dict(n_layers=6, looped=False),
    'std-2L': dict(n_layers=2, looped=False),
    'looped-2Lx3': dict(n_layers=2, looped=True),
}
n_params = lambda m: sum(p.numel() for p in m.parameters())
RESULTS['params'] = {k: n_params(Classifier(**v)) for k, v in MODELS.items()}
print(RESULTS['params'])

# %% [markdown]
# ## 3. Training
# AdamW (lr 5e-4, wd 0.1), 1 epoch warm-up + cosine, batch 256, mixed precision, gradient clipping 1.0.
# Every run keeps the epoch with the best validation accuracy. Batches are length-bucketed (sorted chunks) for speed.

# %%
def batches(T, bs, shuffle, g=None):
    X, Y, D = T
    n = len(X)
    if shuffle:
        idx = torch.randperm(n, generator=g)
        lens_ = (X[idx] != 0).sum(1)
        chunks = [idx[i:i + bs * 50] for i in range(0, n, bs * 50)]                # sort inside big chunks
        order = torch.cat([c[torch.argsort((X[c] != 0).sum(1))] for c in chunks])
        bl = [order[i:i + bs] for i in range(0, n, bs)]
        bl = [bl[i] for i in torch.randperm(len(bl), generator=g)]
    else:
        order = torch.argsort((X != 0).sum(1)); bl = [order[i:i + bs] for i in range(0, n, bs)]
    for b in bl:
        L = int((X[b] != 0).sum(1).max())
        yield X[b, :L].to(device), Y[b].to(device), D[b]

@torch.no_grad()
def evaluate_model(m, T, loops=None, per_loop=False):
    m.eval(); P, Ys, Ds = [], [], []
    for xb, yb, db in batches(T, 512, False):
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
            out = m(xb, loops=loops, return_all=per_loop)
        P.append(torch.stack([o.argmax(-1) for o in out], 0).cpu() if per_loop else out.argmax(-1).cpu())
        Ys.append(yb.cpu()); Ds.append(db)
    P = torch.cat(P, -1); Y = torch.cat(Ys); Dd = torch.cat(Ds)
    return P, Y, Dd

def acc_by_depth(P, Y, Dd):
    return {int(d): round(float((P[Dd == d] == Y[Dd == d]).float().mean()), 4) for d in sorted(set(Dd.tolist()))}

LOG = OUT / 'experiments.csv'
if LOG.exists(): LOG.unlink()
def train_run(name, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = Classifier(**MODELS[name]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=0.1, betas=(0.9, 0.98))
    spe = math.ceil(len(TR[0]) / 256); total = EPOCHS * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / spe if s < spe else 0.5 * (1 + math.cos(math.pi * (s - spe) / max(1, total - spe))))
    scaler = torch.amp.GradScaler('cuda', enabled=AMP); g = torch.Generator().manual_seed(seed)
    best, hist, t = (-1, None, 0), [], time.time()
    for ep in range(EPOCHS):
        m.train(); tl, nb = 0.0, 0
        for xb, yb, _ in batches(TR, 256, True, g):
            with torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
                loss = F.cross_entropy(m(xb).float(), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); tl += loss.item(); nb += 1
        P, Y, _ = evaluate_model(m, VA); va = float((P == Y).float().mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / nb, val_acc=va))
        if va > best[0]: best = (va, copy.deepcopy(m.state_dict()), ep + 1)
    m.load_state_dict(best[1]); dt = time.time() - t
    pd.DataFrame(hist).to_csv(OUT / f'hist_{name}_s{seed}.csv', index=False)
    torch.save(best[1], OUT / f'{name}_s{seed}.pt') if seed == 0 else None
    pd.DataFrame([dict(run=name, seed=seed, best_epoch=best[2], val_acc=round(best[0], 4), train_time_s=round(dt, 1))]).to_csv(LOG, mode='a', header=not LOG.exists(), index=False)
    print(f'{name:12s} seed {seed}: val acc {best[0]:.4f} (epoch {best[2]}, {dt:.0f}s)')
    return m

TRAINED = {}
for name in MODELS:
    TRAINED[name] = [train_run(name, s) for s in SEEDS]
save()

# %% [markdown]
# ## 4. Results: accuracy by depth (mean ± std over seeds)
# Depth 1–4 = same difficulty as training; depth 5–8 = more reasoning steps than ever seen.

# %%
rows = []
for name, ms in TRAINED.items():
    per = [{**acc_by_depth(*evaluate_model(m, TI)), **acc_by_depth(*evaluate_model(m, TO))} for m in ms]
    idp = [float((lambda P, Y, D: (P == Y).float().mean())(*evaluate_model(m, TI))) for m in ms]
    ood = [float((lambda P, Y, D: (P == Y).float().mean())(*evaluate_model(m, TO))) for m in ms]
    r = dict(model=name, params_M=round(RESULTS['params'][name] / 1e6, 2),
             layer_applications=MODELS[name]['n_layers'] * (3 if MODELS[name]['looped'] else 1),
             id_acc=f'{np.mean(idp):.4f} ± {np.std(idp, ddof=1):.4f}', ood_acc=f'{np.mean(ood):.4f} ± {np.std(ood, ddof=1):.4f}')
    for d in TRAIN_DEPTHS + OOD_DEPTHS: r[f'd{d}'] = round(float(np.mean([p[d] for p in per])), 4)
    rows.append(r)
main = pd.DataFrame(rows); main.to_csv(OUT / 'results_by_depth.csv', index=False); display(main)
RESULTS['main'] = rows; save()

fig, ax = plt.subplots(figsize=(7.5, 4.2))
for r, c, mk in zip(rows, ['#23373B', '#8FA3A6', '#EB811B'], ['s', 'o', 'D']):
    ds = TRAIN_DEPTHS + OOD_DEPTHS
    ax.plot(ds, [r[f'd{d}'] for d in ds], marker=mk, color=c, lw=2, label=f"{r['model']} ({r['params_M']} M params)")
ax.axvspan(4.5, 8.5, color='#EEE', zorder=0); ax.text(6.5, 0.97, 'never seen in training', ha='center', va='top', color='#666')
ax.set_xlabel('hops (reasoning steps)'); ax.set_ylabel('test accuracy'); ax.set_ylim(0, 1); ax.legend(frameon=False)
ax.spines[['top', 'right']].set_visible(False); plt.tight_layout(); plt.savefig(OUT / 'figures' / 'acc_by_depth.png', dpi=160); plt.show()

# %% [markdown]
# ## 5. Thinking longer: more loops at test time
# The looped model was trained with T ∈ {2,…,6} loops. Here we vary T from 1 to 12 at test time, with no retraining.
# If extra loops help on deeper (harder) problems, the model is spending its extra compute on extra reasoning steps.

# %%
LOOPS = list(range(1, 13))
sweep = []
for s, m in zip(SEEDS, TRAINED['looped-2Lx3']):
    for T in LOOPS:
        a = {**acc_by_depth(*evaluate_model(m, TI, loops=T)), **acc_by_depth(*evaluate_model(m, TO, loops=T))}
        sweep.append(dict(seed=s, loops=T, **{f'd{d}': v for d, v in a.items()}))
sw = pd.DataFrame(sweep).groupby('loops').mean().drop(columns='seed').round(4)
sw.to_csv(OUT / 'loop_sweep.csv'); display(sw)
best_T = {f'd{d}': int(sw[f'd{d}'].idxmax()) for d in TRAIN_DEPTHS + OOD_DEPTHS}
RESULTS['loop_sweep'] = sw.reset_index().to_dict('records'); RESULTS['best_loops_per_depth'] = best_T
RESULTS['ood_acc_T3_vs_best'] = dict(T3=float(sw.loc[3, [f'd{d}' for d in OOD_DEPTHS]].mean()),
                                     best_T=int(sw[[f'd{d}' for d in OOD_DEPTHS]].mean(1).idxmax()),
                                     best=float(sw[[f'd{d}' for d in OOD_DEPTHS]].mean(1).max()))
print(RESULTS['ood_acc_T3_vs_best']); save()

fig, ax = plt.subplots(figsize=(7.5, 4.2))
cmap = plt.get_cmap('viridis')
for i, d in enumerate(TRAIN_DEPTHS + OOD_DEPTHS):
    ax.plot(LOOPS, sw[f'd{d}'], marker='o', ms=3, color=cmap(i / 7), lw=2, label=f'{d} hops', ls='-' if d <= 4 else '--')
ax.axvspan(1.5, 6.5, color='#F4E3D0', zorder=0); ax.text(4, 0.03, 'loops seen in training', ha='center', color='#8A5A2B')
std6 = [r for r in rows if r['model'] == 'std-6L'][0]
ax.set_xlabel('loops T at test time (each loop = 2 layers)'); ax.set_ylabel('test accuracy'); ax.set_ylim(0, 1)
ax.legend(ncol=2, frameon=False, fontsize=8); ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'loop_sweep.png', dpi=160); plt.show()

# %% [markdown]
# ## 6. How it works: reading the answer after every loop
# We apply the classifier head to the `<cls>` state after each loop of a single forward pass (T = 12). Shallow
# problems should be solved after few loops; deeper problems need more — the "latent reasoning steps" become visible.

# %%
m = TRAINED['looped-2Lx3'][0]
def pad_to(X, L): return F.pad(X, (0, L - X.shape[1]))
Lmax = max(TI[0].shape[1], TO[0].shape[1])
BOTH = (torch.cat([pad_to(TI[0], Lmax), pad_to(TO[0], Lmax)]), torch.cat([TI[1], TO[1]]), torch.cat([TI[2], TO[2]]))
P_all, Y_all, D_all = evaluate_model(m, BOTH, loops=12, per_loop=True)
per_loop = pd.DataFrame({f'd{d}': [float((P_all[t][D_all == d] == Y_all[D_all == d]).float().mean()) for t in range(12)]
                         for d in TRAIN_DEPTHS + OOD_DEPTHS}, index=range(1, 13)).round(4)
per_loop.index.name = 'after_loop'; per_loop.to_csv(OUT / 'per_loop_readout.csv'); display(per_loop)
# loops needed to first reach 90% of the final accuracy, per depth
need = {d: int(next((t for t in per_loop.index if per_loop.loc[t, d] >= 0.9 * per_loop[d].max()), 12)) for d in per_loop.columns}
RESULTS['loops_to_90pct_of_best'] = need; print(need)
# how often the prediction changes between consecutive loops ("thinking" activity)
flips = [float((P_all[t] != P_all[t - 1]).float().mean()) for t in range(1, 12)]
RESULTS['prediction_change_rate'] = [round(f, 4) for f in flips]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
im = ax[0].imshow(per_loop.T.values, aspect='auto', cmap='magma', vmin=0, vmax=1)
ax[0].set_yticks(range(8)); ax[0].set_yticklabels([f'{d} hops' for d in TRAIN_DEPTHS + OOD_DEPTHS])
ax[0].set_xticks(range(12)); ax[0].set_xticklabels(range(1, 13)); ax[0].set_xlabel('answer read after loop')
plt.colorbar(im, ax=ax[0], label='accuracy')
ax[1].bar(range(2, 13), flips, color='#23373B'); ax[1].set_xlabel('loop'); ax[1].set_ylabel('share of answers that changed')
ax[1].spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'per_loop_readout.png', dpi=160); plt.show()
save()

# %% [markdown]
# ## 7. Compute and efficiency

# %%
def latency(m, loops=None, n=20):
    xb = TO[0][:256, :int((TO[0][:256] != 0).sum(1).max())].to(device); m.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=AMP):
        for _ in range(3): m(xb, loops=loops)
        if device == 'cuda': torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n): m(xb, loops=loops)
        if device == 'cuda': torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000
eff = []
for name in MODELS:
    m = TRAINED[name][0]
    eff.append(dict(model=name, params_M=round(RESULTS['params'][name] / 1e6, 2), loops='-' if not MODELS[name]['looped'] else 3,
                    ms_per_batch_256=round(latency(m, 3 if MODELS[name]['looped'] else None), 2)))
eff.append(dict(model='looped-2L, T=12', params_M=round(RESULTS['params']['looped-2Lx3'] / 1e6, 2), loops=12,
                ms_per_batch_256=round(latency(TRAINED['looped-2Lx3'][0], 12), 2)))
eff = pd.DataFrame(eff); eff.to_csv(OUT / 'efficiency.csv', index=False); display(eff); RESULTS['efficiency'] = eff.to_dict('records')

ex = pd.read_csv(LOG); RESULTS['train_time_s_mean'] = ex.groupby('run').train_time_s.mean().round(1).to_dict()
fig, ax = plt.subplots(figsize=(7.5, 3.6))
for name, c in zip(MODELS, ['#23373B', '#8FA3A6', '#EB811B']):
    h = pd.read_csv(OUT / f'hist_{name}_s0.csv'); ax.plot(h.epoch, h.val_acc, color=c, lw=2, label=name)
ax.set_xlabel('epoch'); ax.set_ylabel('validation accuracy (depth 1–4)'); ax.legend(frameon=False); ax.spines[['top', 'right']].set_visible(False)
plt.tight_layout(); plt.savefig(OUT / 'figures' / 'training_curves.png', dpi=160); plt.show()
save()

import zipfile
with zipfile.ZipFile(OUT.parent / 'results_bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob('*'):
        if p.is_file(): z.write(p, p.relative_to(OUT.parent))
print('done')
