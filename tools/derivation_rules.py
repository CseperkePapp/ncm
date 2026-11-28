"""Derivation rules: can a learned offset turn one concept into another?

DTS derives values from other values with explicit rules, for example
``secondary = derive(primary, offset: {H: 180})``. The rule is stated once and
applies to any primary colour. This asks whether NCM has the same kind of
reusable rule for meaning: a single offset that turns any happy story sad.

Method
  1. Write many happy/sad minimal pairs from varied sentence frames.
  2. Encode each with the frozen tokenizer *before* quantisation (continuous z)
     and average sad − happy into one offset. Two versions:
       global     – averaged over positions too, so it applies anywhere
       positional – one offset per text position
  3. Apply ``z + strength × offset`` to held-out happy stories that were not
     used to learn the rule and are written differently, quantise, keep the
     coarse levels and generate.
  4. Count stories that turned sad, stayed happy, and kept their own subject
     (the kite, the cake, the frog…). Strength 0 is the no-rule baseline.

Run from the repository root:
    .venv\\Scripts\\python.exe tools\\derivation_rules.py
Writes results/derivation_tinystories.json.
"""

import argparse
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ui'))

import torch  # noqa: E402

import server  # noqa: E402

NAMES = ['Lily', 'Tom', 'Ben', 'Sue', 'Mia', 'Sam', 'Anna', 'Max']
ANIMALS = ['dog', 'cat', 'bunny', 'bear', 'duck', 'mouse']
PLACES = ['in a small house', 'near a big lake', 'in a quiet town', 'on a farm', 'in the forest', 'by the sea']
THINGS = ['ball', 'doll', 'boat', 'hat', 'drum', 'book']
FRAMES = [
    'Once upon a time, there was a little {animal} named {name}. {name} lived {place}. {mood_sentence}',
    'One day, {name} found a {thing} {place}. {mood_sentence}',
    '{name} had a new {thing}. {name} played with it all morning. {mood_sentence}',
    'There was a {animal} who lived {place}. Every day the {animal} went for a walk. {mood_sentence}',
]
MOOD = {
    'happy': ['{name} was very happy and smiled all day.', '{name} laughed and had so much fun.',
              'It was the best day ever, and {name} felt full of joy.'],
    'sad': ['{name} was very sad and cried all day.', '{name} felt lonely and wanted to cry.',
            'It was the worst day ever, and {name} felt full of tears.'],
}

HELD_OUT = [
    ('Tom had a red kite. He ran in the park with his kite and it flew high in the sky. Tom laughed and laughed.',
     r'\bkites?\b'),
    ('Lily baked a big cake with her mom. They put pink frosting on top. Lily smiled and said, "This is the best day!"',
     r'\bcakes?\b'),
    ('A little frog lived in a pond. Every morning the frog jumped on the lily pads and sang a happy song.',
     r'\b(frog|pond)s?\b'),
    ('Ben found a shiny shell on the beach. He showed it to his sister and they both giggled with joy.',
     r'\bshells?\b'),
    ('The old bear had a garden full of flowers. He watered them every day and felt so happy and proud.',
     r'\b(garden|flowers?)\b'),
    ('Sara got a new puppy for her birthday. She hugged the puppy and played with it all afternoon.',
     r'\bpupp(y|ies)\b'),
]
SAD = r'\b(sad|sadly|cr(y|ied|ies|ying)|tears?|lonely|alone|upset|miserable|unhappy)\b'
HAPPY = r'\b(happy|happily|smil\w*|laugh\w*|joy\w*|giggl\w*|fun|glad|excited)\b'


def pairs(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        frame = rng.choice(FRAMES)
        fields = dict(name=rng.choice(NAMES), animal=rng.choice(ANIMALS), place=rng.choice(PLACES),
                      thing=rng.choice(THINGS))
        i = rng.randrange(3)
        happy = frame.format(mood_sentence=MOOD['happy'][i], **fields).format(**fields)
        sad = frame.format(mood_sentence=MOOD['sad'][i], **fields).format(**fields)
        out.append((happy, sad))
    return out


class Codec:
    """Text ↔ continuous latent ↔ per-level codes, using the frozen tokenizer."""

    def __init__(self):
        server.MODELS.encode('tinystories', 'warm up')  # loads the model once
        self.runtime = server.MODELS.runtimes['tinystories']
        self.tok = self.runtime.tokenizer
        self.levels = [int(n) for n in self.tok.vqvae.vq.levels]

    def ids(self, text):
        pre = self.tok.pre_tokenizer
        length = int(self.tok.vqvae.context_length)
        ids = (pre.encode(text) + [pre.eos_token_id] + [pre.pad_token_id] * length)[:length]
        return torch.tensor([ids], device=self.runtime.device)

    @torch.inference_mode()
    def z(self, text):
        return self.tok.vqvae.encode_z(self.ids(text)).float()

    @torch.inference_mode()
    def codes(self, z):
        flat = self.tok.vqvae.vq.z_to_idx(z)[0].tolist()
        bounds = [sum(self.levels[:k]) for k in range(len(self.levels) + 1)]
        return [flat[bounds[k]:bounds[k + 1]] for k in range(len(self.levels))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pairs', type=int, default=48)
    p.add_argument('--keep', type=int, default=4)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--strengths', default='0,1,2,3')
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'derivation_tinystories.json')
    args = p.parse_args()

    codec = Codec()
    train = pairs(args.pairs)
    diffs = torch.cat([codec.z(sad) - codec.z(happy) for happy, sad in train])  # [N, L, C]
    positional = diffs.mean(0, keepdim=True)                                       # [1, L, C]
    # Global: average over the positions where each pair differs most (top 10%),
    # so the many positions that barely move do not dilute the direction.
    norms = diffs.norm(dim=-1)                                                     # [N, L]
    cutoff = norms.quantile(0.9, dim=1, keepdim=True)
    moved = (norms >= cutoff).unsqueeze(-1)
    global_offset = (diffs * moved).sum((0, 1)) / moved.sum((0, 1)).clamp_min(1)  # [C]
    typical = torch.stack([codec.z(h).norm(dim=-1).mean() for h, _ in train[:8]]).mean()
    print(f'learned from {len(train)} pairs; |global offset| = {global_offset.norm():.2f} '
          f'vs typical |z| = {typical:.2f}', file=sys.stderr)

    strengths = [float(s) for s in args.strengths.split(',')]
    rules = {'global': lambda z, a: z + a * global_offset, 'positional': lambda z, a: z + a * positional}
    conditions = []
    for rule_name, apply in rules.items():
        for strength in strengths:
            if strength == 0 and rule_name != 'global':
                continue  # the baseline is the same for both rules
            label = 'baseline (no rule)' if strength == 0 else f'{rule_name} × {strength:g}'
            sad = happy = kept = total = 0
            examples = []
            for text, subject in HELD_OUT:
                codes = codec.codes(apply(codec.z(text), strength))
                stories = [r['output'].strip() for r in server.MODELS.generate(
                    'tinystories', 777, None, args.samples, locked=codes[:args.keep])['results']]
                for s in stories:
                    low = s.lower()
                    sad += bool(re.search(SAD, low))
                    happy += bool(re.search(HAPPY, low))
                    kept += bool(re.search(subject, low))
                    total += 1
                examples.append(dict(source=text, generated=stories[0]))
            row = dict(rule=rule_name if strength else 'none', strength=strength, label=label,
                       sad=round(sad / total, 2), happy=round(happy / total, 2),
                       kept_subject=round(kept / total, 2), examples=examples)
            conditions.append(row)
            print(f'{label:20s} sad {row["sad"]:.2f}  happy {row["happy"]:.2f}  '
                  f'kept subject {row["kept_subject"]:.2f}', file=sys.stderr)

    results = dict(
        model='tinystories', pairs=len(train), keep=args.keep, samples_per_story=args.samples,
        held_out=len(HELD_OUT), global_offset_norm=round(float(global_offset.norm()), 3),
        typical_z_norm=round(float(typical), 3), conditions=conditions,
        note='sad/happy = share of generated stories containing those words; kept_subject = share '
             'mentioning the held-out story\'s own subject. Keyword matching is a rough signal.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'wrote {args.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
