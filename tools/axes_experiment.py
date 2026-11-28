"""Axes experiment: does NCM have independent, DTS-style axes?

DTS controls a design through independent axes (Tone, Emphasis, Size,
Density, Shape): change one and the others stay put. This asks whether NCM's
coarse codes split the same way for stories, using minimal-pair texts that
differ in exactly one attribute: character, setting or mood.

1. Where does each attribute live?
   Encode every combination, and for pairs that differ in one attribute only,
   measure which levels and positions of the codes change.
2. Do attributes compose?
   Start from a base story's codes and copy over only the positions that one
   attribute changed ("deltas"), then two, then all three. Generate from the
   result and check which attributes appear in the text, compared with the base
   and with the target text encoded directly.
3. Do levels act as an axis?
   Mix levels: theme levels from one story with detail levels from another.

Run from the repository root:
    .venv\\Scripts\\python.exe tools\\axes_experiment.py
Writes results/axes_tinystories.json.
"""

import argparse
from itertools import product
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ui'))

import server  # noqa: E402

TEMPLATE = ('Once upon a time, there was a little {character} named Max. Max lived {setting}. '
            'Every day Max felt very {mood}, and {mood_line}')

AXES = {
    'character': {
        'dog': dict(character='dog'),
        'cat': dict(character='cat'),
        'bird': dict(character='bird'),
    },
    'setting': {
        'forest': dict(setting='in a big green forest'),
        'city': dict(setting='in a busy city with tall buildings'),
        'beach': dict(setting='by the sea on a sunny beach'),
    },
    'mood': {
        'happy': dict(mood='happy', mood_line='he laughed and played with all his friends.'),
        'sad': dict(mood='sad', mood_line='he cried because he was all alone.'),
    },
}

# Words that count as evidence of each attribute value in a generated story.
EVIDENCE = {
    'character': {'dog': r'\b(dog|puppy|pup|bark\w*|woof)\b', 'cat': r'\b(cat|kitten|kitty|meow\w*|purr\w*)\b',
                  'bird': r'\b(bird|birdie|wings?|fly|flew|tweet\w*|chirp\w*|nest)\b'},
    'setting': {'forest': r'\b(forest|woods|trees?)\b', 'city': r'\b(city|town|buildings?|streets?|cars?)\b',
                'beach': r'\b(beach|sea|ocean|sand|waves?|shells?)\b'},
    'mood': {'happy': r'\b(happy|laugh\w*|smil\w*|fun|joy\w*)\b',
             'sad': r'\b(sad|cr(y|ied|ies|ying)|alone|lonely|tears?|upset)\b'},
}


def text_for(choice):
    fields = {}
    for axis, value in choice.items():
        fields.update(AXES[axis][value])
    return TEMPLATE.format(**fields)


def detect(story):
    story = story.lower()
    return {axis: {value: bool(re.search(pattern, story)) for value, pattern in values.items()}
            for axis, values in EVIDENCE.items()}


def generate(codes, keep, n, seed):
    results = server.MODELS.generate('tinystories', seed, None, n, locked=codes[:keep])['results']
    return [r['output'].strip() for r in results]


def score(stories, choice):
    """Share of stories showing each intended value, and each competing value."""
    found = [detect(s) for s in stories]
    out = {}
    for axis, value in choice.items():
        intended = sum(f[axis][value] for f in found) / len(found)
        others = {v: sum(f[axis][v] for f in found) / len(found) for v in AXES[axis] if v != value}
        out[axis] = dict(value=value, hit=round(intended, 2),
                         others={k: round(v, 2) for k, v in others.items()})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--keep', type=int, default=4, help='levels kept when generating (default 4)')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--depth', type=int, default=6, help='levels analysed for code differences')
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'axes_tinystories.json')
    args = p.parse_args()

    # Encode every combination.
    axes = list(AXES)
    combos = [dict(zip(axes, values)) for values in product(*(AXES[a] for a in axes))]
    key = lambda c: tuple(c[a] for a in axes)  # noqa: E731
    encoded = {}
    for c in combos:
        encoded[key(c)] = server.MODELS.encode('tinystories', text_for(c))['codes']
    levels = [len(level) for level in next(iter(encoded.values()))]
    depth = min(args.depth, len(levels))
    print(f'encoded {len(combos)} texts; level sizes {levels[:depth]}', file=sys.stderr)

    # 1. Where does each attribute live? Fraction of codes that change per level.
    where = {}
    for axis in axes:
        diffs = [[0, 0] for _ in range(depth)]
        positions = [[0] * levels[k] for k in range(depth)]
        pairs = 0
        for c in combos:
            for v in AXES[axis]:
                if v <= c[axis]:
                    continue
                other = dict(c, **{axis: v})
                a, b = encoded[key(c)], encoded[key(other)]
                pairs += 1
                for k in range(depth):
                    for i, (x, y) in enumerate(zip(a[k], b[k])):
                        diffs[k][0] += x != y
                        diffs[k][1] += 1
                        positions[k][i] += x != y
        where[axis] = dict(
            pairs=pairs,
            changed_by_level=[round(d / t, 2) for d, t in diffs],
            changed_positions_level2=[round(n / pairs, 2) for n in positions[1]] if depth > 1 else [],
            changed_positions_level3=[round(n / pairs, 2) for n in positions[2]] if depth > 2 else [])
        print(f'{axis:10s} codes changed per level: {where[axis]["changed_by_level"]}', file=sys.stderr)

    # 2. Composition by copying per-attribute deltas onto a base.
    base = dict(character='dog', setting='forest', mood='happy')
    target = dict(character='cat', setting='beach', mood='sad')

    def with_delta(codes, axis):
        """Copy the positions that change when only ``axis`` moves from base to target."""
        source = encoded[key(base)]
        variant = encoded[key(dict(base, **{axis: target[axis]}))]
        out = [list(level) for level in codes]
        for k in range(len(levels)):
            for i, (x, y) in enumerate(zip(source[k], variant[k])):
                if x != y:
                    out[k][i] = y
        return out

    conditions = {}

    def run(name, codes, intended):
        stories = generate(codes, args.keep, args.samples, seed=4242)
        conditions[name] = dict(intended=intended, score=score(stories, intended), example=stories[0])
        s = conditions[name]['score']
        line = '  '.join(f'{a}={s[a]["value"]}:{s[a]["hit"]:.2f}' for a in axes)
        print(f'{name:34s} {line}', file=sys.stderr)

    base_codes = encoded[key(base)]
    run('base (dog, forest, happy)', base_codes, base)
    run('target encoded directly', encoded[key(target)], target)
    for axis in axes:
        run(f'base + {axis} delta', with_delta(base_codes, axis), dict(base, **{axis: target[axis]}))
    composed = base_codes
    for axis in axes:
        composed = with_delta(composed, axis)
    run('base + all three deltas', composed, target)
    agreement = sum(x == y for k in range(args.keep) for x, y in zip(composed[k], encoded[key(target)][k]))
    total = sum(levels[:args.keep])

    # 3. Levels as an axis: theme levels from one story, detail levels from another.
    split = max(1, args.keep // 2)
    mixed_ab = [list(level) for level in base_codes[:split]] + [list(level) for level in encoded[key(target)][split:]]
    mixed_ba = [list(level) for level in encoded[key(target)][:split]] + [list(level) for level in base_codes[split:]]
    run(f'levels 1-{split} base, rest target', mixed_ab, base)
    run(f'levels 1-{split} target, rest base', mixed_ba, target)

    results = dict(
        model='tinystories', template=TEMPLATE, keep=args.keep, samples=args.samples,
        where=where, conditions=conditions,
        composed_vs_target_agreement=round(agreement / total, 2),
        note='hit = share of generated stories containing words for the intended value; '
             'others = the same for the competing values. Keyword matching is a rough signal.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding='utf-8')
    print(f'composed codes match directly-encoded target on {agreement}/{total} kept codes', file=sys.stderr)
    print(f'wrote {args.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
