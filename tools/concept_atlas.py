"""Build a concept atlas: name NCM's coarse codes with a sentence-embedding model.

DTS framing:
  primitive values  = NCM's coarse code levels (anonymous numbers)
  semantic tokens   = named concepts that point at a set of coarse codes
  relationships     = the trained generator, which fills in the finer levels

Steps:
  1. Generate many stories, keeping every level's codes.
  2. Embed each story with all-MiniLM-L6-v2 (mean pooling) and cluster with k-means.
  3. Name each cluster by its most distinctive words.
  4. For each cluster, take the most typical story (medoid) and test how many coarse
     levels must be kept for re-generations to land back in the same cluster.
  5. Report how much the level-1 root code alone predicts the cluster.

Run from the repository root:
    .venv\\Scripts\\python.exe tools\\concept_atlas.py --stories 512 --clusters 16
Writes ui/concepts/<task>.json, which the UI reads.
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ui'))

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402

import server  # noqa: E402  (ui/server.py: model loading + level locking)

EMBEDDER = 'sentence-transformers/all-MiniLM-L6-v2'
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just let me more
most my myself no nor not now of off on once only or other our ours out over own same she should so
some such than that the their theirs them themselves then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your
yours one day time upon said says went go going get got like liked loved love saw see wanted want
very big little small happy sad also back away all very lot many much make made came come look looked
""".split())


def log(message):
    print(message, file=sys.stderr, flush=True)


class Embedder:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER)
        self.model = AutoModel.from_pretrained(EMBEDDER).eval()

    @torch.inference_mode()
    def __call__(self, texts, batch=64):
        vectors = []
        for start in range(0, len(texts), batch):
            enc = self.tokenizer(texts[start:start + batch], padding=True, truncation=True,
                                 max_length=256, return_tensors='pt')
            out = self.model(**enc).last_hidden_state
            mask = enc['attention_mask'].unsqueeze(-1).float()
            pooled = (out * mask).sum(1) / mask.sum(1)
            vectors.append(torch.nn.functional.normalize(pooled, dim=-1))
        return torch.cat(vectors)


def kmeans(x, k, seed=0, iters=100):
    """Spherical k-means with k-means++ init; deterministic for a given seed."""
    g = torch.Generator().manual_seed(seed)
    centers = [x[torch.randint(len(x), (1,), generator=g)].squeeze(0)]
    for _ in range(1, k):
        d = 1 - (x @ torch.stack(centers).T).max(dim=1).values
        probs = d.clamp_min(0) ** 2
        centers.append(x[torch.multinomial(probs / probs.sum(), 1, generator=g)].squeeze(0))
    c = torch.stack(centers)
    for _ in range(iters):
        assign = (x @ c.T).argmax(dim=1)
        new = torch.stack([x[assign == j].mean(0) if (assign == j).any() else c[j] for j in range(k)])
        new = torch.nn.functional.normalize(new, dim=-1)
        if torch.allclose(new, c):
            break
        c = new
    return (x @ c.T).argmax(dim=1), c


def words(text):
    found = (re.sub(r"'s$", '', w).strip("'") for w in re.findall(r"[a-z']+", text.lower()))
    return set(w for w in found if len(w) > 2 and w not in STOPWORDS)


def keywords(docs_in, docs_all, top=4, min_df=3):
    df_in, df_all = Counter(), Counter()
    for d in docs_in:
        df_in.update(words(d))
    for d in docs_all:
        df_all.update(words(d))
    n_in, n_all = len(docs_in), len(docs_all)
    scored = []
    for w, c in df_in.items():
        if c < min(min_df, n_in):
            continue
        lift = math.log((c / n_in) / ((df_all[w] + 1) / (n_all + 1)))
        scored.append((lift * math.sqrt(c / n_in), w))
    return [w for _, w in sorted(scored, reverse=True)[:top]]


def slug(parts):
    return '-'.join(parts[:3]) or 'misc'


def unique_name(words_ranked, taken_ids):
    """First three keywords, swapping in later ones if that name is already used."""
    name = slug(words_ranked)
    extra = iter(words_ranked[3:])
    while f'concept.{name}' in taken_ids:
        nxt = next(extra, None)
        parts = name.split('-')
        name = '-'.join(parts[:-1] + [nxt]) if nxt else f'{name}-{len(taken_ids)}'
    return name


def generate_batch(task, seed, size, temperature=None, locked=None):
    return server.MODELS.generate(task, seed, temperature, size, locked=locked)['results']


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', default='tinystories')
    p.add_argument('--stories', type=int, default=512)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--clusters', type=int, default=16)
    p.add_argument('--validate', type=int, default=6, help='re-generations per concept per keep depth')
    p.add_argument('--keep', default='1,2,3,4', help='keep depths to test for each concept')
    p.add_argument('--target', type=float, default=0.75, help='consistency needed to accept a depth')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    out = args.out or ROOT / 'ui' / 'concepts' / f'{args.task}.json'
    started = time.perf_counter()

    # 1. Generate a corpus, keeping all level codes.
    stories, codes = [], []
    for i, start in enumerate(range(0, args.stories, args.batch)):
        size = min(args.batch, args.stories - start)
        for r in generate_batch(args.task, 1000 + i, size):
            stories.append(r['output'].strip())
            codes.append(r['codes'])
        log(f'generated {len(stories)}/{args.stories}  ({time.perf_counter() - started:.0f}s)')

    # 2. Embed and cluster.
    log('embedding with ' + EMBEDDER)
    embed = Embedder()
    vectors = embed(stories)
    assign, centers = kmeans(vectors, args.clusters)

    # 3. How much does the level-1 root code alone predict the concept?
    by_root = defaultdict(list)
    for c, a in zip(codes, assign.tolist()):
        by_root[c[0][0]].append(a)
    repeated = {r: a for r, a in by_root.items() if len(a) >= 2}
    root_purity = (sum(Counter(a).most_common(1)[0][1] for a in repeated.values())
                   / max(1, sum(len(a) for a in repeated.values())))
    largest = Counter(assign.tolist()).most_common(1)[0][1] / len(stories)
    log(f'{len(by_root)} distinct root codes; root→concept purity {root_purity:.2f} '
        f'(baseline {largest:.2f}) over {len(repeated)} repeated roots')

    # 4. Name, pick a medoid, and test keep depths.
    depths = [int(d) for d in args.keep.split(',')]
    concepts = []
    for j in range(args.clusters):
        members = (assign == j).nonzero().flatten().tolist()
        if not members:
            continue
        sims = vectors[members] @ centers[j]
        medoid = members[int(sims.argmax())]
        names = keywords([stories[m] for m in members], stories, top=6)
        name = unique_name(names, {c['id'] for c in concepts})
        names = name.split('-') + [w for w in names if w not in name.split('-')]
        names = names[:4]
        tested = {}
        chosen = None
        for depth in depths:
            results = generate_batch(args.task, 50_000 + j, args.validate, locked=codes[medoid][:depth])
            got = (embed([r['output'] for r in results]) @ centers.T).argmax(dim=1)
            tested[depth] = round(float((got == j).float().mean()), 2)
            if chosen is None and tested[depth] >= args.target:
                chosen = depth
        chosen = chosen or max(depths, key=lambda d: (tested[d], -d))
        concepts.append(dict(
            id=f'concept.{name}', name=name.replace('-', ' · '), keywords=names,
            share=round(len(members) / len(stories), 3), keep=chosen,
            consistency=tested[chosen], consistency_by_keep=tested,
            codes=codes[medoid][:max(depths)], example=stories[medoid]))
        log(f'  {name:32s} {len(members):4d} stories  keep {chosen}  '
            f'consistency {tested}')

    concepts.sort(key=lambda c: -c['share'])
    atlas = dict(
        task=args.task, embedder=EMBEDDER, stories=len(stories), clusters=args.clusters,
        method='k-means on MiniLM embeddings; concept codes = medoid story\'s coarse levels',
        root_code=dict(distinct=len(by_root), purity=round(root_purity, 3),
                       baseline=round(largest, 3), repeated_roots=len(repeated)),
        concepts=concepts)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(atlas, indent=1, ensure_ascii=False), encoding='utf-8')
    log(f'wrote {out}  ({time.perf_counter() - started:.0f}s total)')


if __name__ == '__main__':
    main()
