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
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ui'))

import torch  # noqa: E402

import mood_rule  # noqa: E402  (ui/mood_rule.py: the shared rule)
import server  # noqa: E402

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


class Codec:
    """Text -> continuous latent -> per-level codes, using the frozen tokenizer."""

    def __init__(self):
        server.MODELS.encode('tinystories', 'warm up')  # loads the model once
        self.runtime = server.MODELS.runtimes['tinystories']

    def z(self, text):
        return mood_rule.text_to_z(self.runtime, text)

    def codes(self, z):
        return mood_rule.z_to_codes(self.runtime, z)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pairs', type=int, default=48)
    p.add_argument('--keep', type=int, default=4)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--strengths', default='0,1,2,3')
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'derivation_tinystories.json')
    args = p.parse_args()

    codec = Codec()
    train = mood_rule.pairs(args.pairs)
    positional, global_offset = mood_rule.learn_offsets(codec.runtime, args.pairs)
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
