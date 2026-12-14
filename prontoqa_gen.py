"""ProntoQA-style natural-language multi-hop reasoning (fictional ontology, like Saparov & He, 2023).

Example (2 hops):
  Max is a wumpus. Every wumpus is a yumpus. Every yumpus is not red. Every zumpus is red. ...
  True or false: Max is red.   ->  False
The number of hops = how many "Every ..." rules must be chained to reach the answer.
Distractors: a second chain that ends in the SAME property with the OPPOSITE polarity, plus unrelated rules,
so the answer cannot be guessed from the words alone. As in ProntoQA, the chain's rules keep their order and the
distractor rules are inserted at random places between them.
"""
import random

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


if __name__ == '__main__':
    rng = random.Random(0)
    for h in (1, 3, 6):
        ex = make_example(h, rng)
        print(h, ex['context'], ex['question'], ex['answer'], '| proof:', ' '.join(ex['proof']))
        print('  tokens:', len(words(ex['context'] + ' ' + ex['question'])))
    print(len(VOCAB), 'words in vocab')
