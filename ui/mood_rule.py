"""A learned derivation rule: the happy-to-sad offset in the tokenizer's latent.

DTS derives values with stated rules (``secondary = primary + {H: 180}``).
This is the learned equivalent for meaning: the average difference between
sad and happy versions of the same sentences, measured before quantisation.
Adding ``strength × offset`` to a story's latent makes it sadder; subtracting
makes it happier. tools/derivation_rules.py measured the effect: the
per-position offset at strength 4 turned 96% of new happy stories sad while
keeping their subject; strengths above about 6 start erasing the subject.

Nothing here imports the UI server, so both the server and the experiment
script can use it.
"""

import random

import torch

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


def pairs(n, seed=0):
    """Happy/sad minimal pairs from varied sentence frames (deterministic for a seed)."""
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


def text_ids(runtime, text):
    tok = runtime.tokenizer
    pre = tok.pre_tokenizer
    length = int(tok.vqvae.context_length)
    ids = (pre.encode(text) + [pre.eos_token_id] + [pre.pad_token_id] * length)[:length]
    return torch.tensor([ids], device=runtime.device)


@torch.inference_mode()
def text_to_z(runtime, text):
    """Continuous latent [1, L, C] before quantisation."""
    return runtime.tokenizer.vqvae.encode_z(text_ids(runtime, text)).float()


@torch.inference_mode()
def codes_to_z(runtime, codes):
    """Latent [1, L, C] rebuilt from the given levels only (coarse levels give a coarse latent)."""
    vq = runtime.tokenizer.vqvae.vq
    full = int(vq.levels[-1])
    z = torch.zeros(1, full, vq.embeddings[0].embedding_dim, device=runtime.device)
    last = len(vq.levels) - 1
    for k, level in enumerate(codes):
        emb = vq.embeddings[k](torch.tensor([level], device=runtime.device))
        part = vq._up_to_full(emb, k, full) if k != last else emb
        z = z + vq._apply_quant_resi(part, k)
    return z.float()


@torch.inference_mode()
def z_to_codes(runtime, z):
    vq = runtime.tokenizer.vqvae.vq
    flat = vq.z_to_idx(z)[0].tolist()
    levels = [int(n) for n in vq.levels]
    bounds = [sum(levels[:k]) for k in range(len(levels) + 1)]
    return [flat[bounds[k]:bounds[k + 1]] for k in range(len(levels))]


def learn_offsets(runtime, n_pairs=48):
    """Return (positional [1, L, C], global [C]) sad-minus-happy offsets."""
    train = pairs(n_pairs)
    diffs = torch.cat([text_to_z(runtime, sad) - text_to_z(runtime, happy) for happy, sad in train])
    positional = diffs.mean(0, keepdim=True)
    # Global: average over each pair's most-changed positions (top 10%), so the
    # many positions that barely move do not dilute the direction.
    norms = diffs.norm(dim=-1)
    moved = (norms >= norms.quantile(0.9, dim=1, keepdim=True)).unsqueeze(-1)
    global_offset = (diffs * moved).sum((0, 1)) / moved.sum((0, 1)).clamp_min(1)
    return positional, global_offset


def apply_mood(runtime, codes, strength, offset, *, keep=None, text=None):
    """Shift the fullest available latent by ``strength × offset``, then keep ``keep`` levels.

    The base is the text's own latent when ``text`` is given, otherwise one rebuilt
    from *all* of ``codes``. An earlier version rebuilt it from the kept levels only;
    that latent is small, so the same offset was far too strong and often erased the
    story (found by the Relationship Instrument's Phase 1 measurement).
    """
    keep = len(codes) if keep is None else keep
    base = text_to_z(runtime, text) if text else codes_to_z(runtime, codes)
    return z_to_codes(runtime, base + strength * offset)[:keep]
