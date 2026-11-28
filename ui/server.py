"""Local web UI for NCM generation.

Run from the repository root:
    .venv\\Scripts\\python.exe ui\\server.py

Then open http://127.0.0.1:7860. Models are loaded on first use and kept in
memory, so only the first request for each task pays the loading cost.
"""

import argparse
import hashlib
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from generate import build_parser  # noqa: E402
from utils.generation import Generator  # noqa: E402
from utils.sample_display import sudoku_board  # noqa: E402
from utils.sample_generation import generate_samples, load_generation_config, load_inputs  # noqa: E402

CONFIG_DIR = ROOT / 'configs' / 'generation'
PAGE = Path(__file__).with_name('index.html')
CONCEPT_DIR = Path(__file__).with_name('concepts')  # written by tools/concept_atlas.py

TASK_INFO = {
    'tinystories': ('TinyStories', 'Short children\'s stories, written from nothing.'),
    'lm1b-small': ('LM1B · small', 'News-style sentences, smallest model.'),
    'lm1b-medium': ('LM1B · medium', 'News-style sentences, medium model.'),
    'lm1b-large': ('LM1B · large', 'News-style sentences, largest model.'),
    'xsum': ('XSum summaries', 'One-sentence summaries of BBC articles.'),
    'wmt14': ('WMT14 De→En', 'German to English translation.'),
    'sudoku-easy': ('Sudoku · easy', 'Solves an easy Sudoku board.'),
    'sudoku-medium': ('Sudoku · medium', 'Solves a medium Sudoku board.'),
    'sudoku-hard': ('Sudoku · hard', 'Solves a hard Sudoku board.'),
}


def base_options(**overrides):
    """CLI-equivalent options, adjusted for CPU the same way generate.py does."""
    argv = ['--config', str(CONFIG_DIR / 'tinystories.yaml')]
    for name, value in overrides.items():
        if value is not None:
            argv += ['--' + name.replace('_', '-'), str(value)]
    args = build_parser().parse_args(argv)
    if not torch.cuda.is_available():
        args.cuda_graphs = False
        args.compile = False
        args.precision = 'fp32'
    return args


def available_tasks():
    tasks = []
    for path in sorted(CONFIG_DIR.glob('*.yaml')):
        name = path.stem
        label, about = TASK_INFO.get(name, (name, ''))
        ready, missing = True, ''
        try:
            config, model_config = load_generation_config(path, base_options())
            split = config.get('split', 'test')
            for key in (split, split + '_refs') if model_config.data else ():
                target = Path(config.data_dir) / model_config.data[key]
                if not target.is_file():
                    raise FileNotFoundError(f'Missing data: {target}')
        except (ValueError, FileNotFoundError) as error:
            ready, missing = False, str(error)
        tasks.append(dict(id=name, label=label, about=about, ready=ready, missing=missing,
                          sudoku=name.startswith('sudoku')))
    return tasks


class Models:
    """Load each task's generator once and serialize generation calls."""

    def __init__(self):
        self.runtimes = {}
        self.lock = threading.Lock()

    def encode(self, task, text):
        """Turn written text into the model's codes, one list per level.

        This lets a person author the values (VT) directly instead of only
        picking from discovered concepts.
        """
        if task.startswith('sudoku'):
            raise ValueError('Writing your own concept works for text models only')
        text = text.strip()
        if not text:
            raise ValueError('Write a sentence or two first')
        path = CONFIG_DIR / f'{task}.yaml'
        if not path.is_file():
            raise ValueError(f'Unknown task: {task}')
        args = base_options()
        config, model_config = load_generation_config(path, args)
        with self.lock:
            if task not in self.runtimes:
                self.runtimes[task] = Generator(model_config, config.checkpoint_dir, args, trajectory=True)
            runtime = self.runtimes[task]
            tokenizer = runtime.tokenizer
            pre = tokenizer.pre_tokenizer
            length = int(tokenizer.vqvae.context_length)
            ids = pre.encode(text)
            truncated = len(ids) + 1 > length
            ids = (ids + [pre.eos_token_id] + [pre.pad_token_id] * length)[:length]
            with torch.inference_mode():
                flat = tokenizer.vqvae.encode(torch.tensor([ids], device=runtime.device))[0].tolist()
            levels = [int(n) for n in tokenizer.vqvae.vq.levels]
        bounds = [sum(levels[:k]) for k in range(len(levels) + 1)]
        return dict(codes=[flat[bounds[k]:bounds[k + 1]] for k in range(len(levels))],
                    level_sizes=levels, truncated=truncated)

    def mood_offset(self, task, runtime):
        """The learned happy-to-sad offset for a task (learned once, a few seconds)."""
        if not hasattr(self, 'offsets'):
            self.offsets = {}
        if task not in self.offsets:
            import mood_rule
            self.offsets[task] = mood_rule.learn_offsets(runtime)[0]  # per-position rule
        return self.offsets[task]

    def generate(self, task, seed, temperature, samples, root=None, locked=None, mood=0.0,
                 source_codes=None, source_text=None):
        """Generate samples.

        In DTS terms: ``root`` and ``locked`` are the values (VT), the trained
        model and sampling settings are the relationships (DT), and the decoded
        text is the computed output (EffectiveConfig).

        root: one level-1 code for every sample (ignored when ``locked`` is given).
        locked: codes for levels 1..N, copied from an earlier result; only the
        levels after N are generated.
        """
        path = CONFIG_DIR / f'{task}.yaml'
        if not path.is_file():
            raise ValueError(f'Unknown task: {task}')
        args = base_options(seed=seed, samples=samples, batch_size=samples)
        config, model_config = load_generation_config(path, args)
        inputs = load_inputs(config, model_config)
        with self.lock:
            started = time.perf_counter()
            loaded = task in self.runtimes
            if not loaded:
                self.runtimes[task] = Generator(model_config, config.checkpoint_dir, args, trajectory=True)
            runtime = self.runtimes[task]
            default_temperature = float(model_config.generation.get('temperature', 1.0))
            runtime.sampling['temperature'] = default_temperature if temperature is None else temperature
            load_seconds = time.perf_counter() - started

            levels = [int(n) for n in runtime.tokenizer.vqvae.vq.levels]
            vocab = [int(e.num_embeddings) for e in runtime.tokenizer.vqvae.vq.embeddings]
            forced = []
            if locked:
                if len(locked) >= len(levels):
                    raise ValueError(f'Can lock at most {len(levels) - 1} of {len(levels)} levels')
                for k, codes in enumerate(locked):
                    if len(codes) != levels[k] or not all(0 <= int(c) < vocab[k] for c in codes):
                        raise ValueError(f'Locked level {k + 1} must have {levels[k]} codes in 0–{vocab[k] - 1}')
                    forced.append([int(c) for c in codes])
            elif root is not None:
                if levels[0] != 1 or not 0 <= root < vocab[0]:
                    raise ValueError(f'Root code must be in 0–{vocab[0] - 1}')
                forced.append([root])
            # Learned derivation rule: shift the kept values toward sad (+) or happy (−).
            applied_mood = 0.0
            if mood and forced and not task.startswith('sudoku'):
                import mood_rule
                # Apply to the fullest source available (its text, or all its levels), then keep.
                full = source_codes if source_codes and len(source_codes) >= len(forced) else forced
                forced = mood_rule.apply_mood(runtime, full, mood, self.mood_offset(task, runtime),
                                              keep=len(forced), text=source_text)
                applied_mood = mood
            captured = {}

            @torch.inference_mode()
            def generate_tokens(prefix, initial=None):
                size = prefix.shape[0]
                tensors = [torch.tensor([codes] * size, dtype=torch.long, device=runtime.device)
                           for codes in forced]
                with runtime.autocast():
                    codes, latent = runtime.model.generate(
                        initial, prefix, forced_levels=tensors, **runtime.sampling)
                    tokens = runtime.pick_tokens(runtime.decoder(latent[:, -1]))
                captured.setdefault('codes', []).extend(codes.tolist())
                return tokens, latent

            runtime.generate_tokens = generate_tokens
            started = time.perf_counter()
            records = list(generate_samples(runtime, config, inputs))
            generate_seconds = time.perf_counter() - started
        sudoku = task.startswith('sudoku')
        bounds = [sum(levels[:k]) for k in range(len(levels) + 1)]
        results = []
        for record, flat in zip(records, captured.get('codes', [])):
            def show(text, ids):
                return sudoku_board(ids) if sudoku else text
            codes = [flat[bounds[k]:bounds[k + 1]] for k in range(len(levels))]
            digest = hashlib.sha256(json.dumps(record['raw_ids']).encode()).hexdigest()[:12]
            item = dict(output=show(record['output'], record['raw_ids']), levels=[],
                        codes=codes, hash=digest, root=codes[0][0] if levels[0] == 1 else None)
            if 'prompt' in record:
                item['prompt'] = show(record['prompt'], record['prompt_ids'])
            if 'reference' in record:
                item['reference'] = show(record['reference'], record['reference_ids'])
            for step in record.get('trajectory', []):
                item['levels'].append(dict(level=step['level'], codes=step['codes'],
                                           text=show(step['text'], step['raw_ids'])))
            results.append(item)
        return dict(task=task, seed=seed, temperature=runtime.sampling['temperature'],
                    sudoku=sudoku, results=results, device=str(runtime.device),
                    locked_levels=len(forced), level_sizes=levels, mood=applied_mood,
                    load_seconds=round(load_seconds, 2) if not loaded else 0,
                    generate_seconds=round(generate_seconds, 2))


MODELS = Models()


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, body, content_type='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.path = self.path.split('?', 1)[0]  # ignore query strings such as cache-busters
        if self.path in ('/', '/index.html'):
            self._send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
        elif self.path.startswith('/api/concepts/'):
            name = self.path.rsplit('/', 1)[-1]
            atlas = CONCEPT_DIR / f'{name}.json'
            if name.replace('-', '').isalnum() and atlas.is_file():
                self._send(200, atlas.read_bytes())
            else:
                self._send(200, dict(concepts=[]))
        elif self.path == '/api/tasks':
            self._send(200, dict(tasks=available_tasks(),
                                 device='cuda' if torch.cuda.is_available() else 'cpu'))
        else:
            self._send(404, dict(error='Not found'))

    def do_POST(self):
        if self.path not in ('/api/generate', '/api/encode'):
            self._send(404, dict(error='Not found'))
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            request = json.loads(self.rfile.read(length) or b'{}')
            if self.path == '/api/encode':
                text = str(request.get('text', ''))[:4000]
                self._send(200, MODELS.encode(str(request.get('task', 'tinystories')), text))
                return
            seed = int(request.get('seed', 7))
            samples = int(request.get('samples', 1))
            temperature = request.get('temperature')
            temperature = None if temperature is None else float(temperature)
            if not 0 <= seed <= 2**31 - 1 or not 1 <= samples <= 8:
                raise ValueError('seed must be 0–2147483647 and samples 1–8')
            if temperature is not None and not 0 <= temperature <= 3:
                raise ValueError('temperature must be between 0 and 3')
            root = request.get('root')
            root = None if root in (None, '') else int(root)
            locked = request.get('locked') or None
            if locked is not None and not (isinstance(locked, list) and all(isinstance(l, list) for l in locked)):
                raise ValueError('locked must be a list of code lists')
            mood = float(request.get('mood') or 0)
            if not -10 <= mood <= 10:
                raise ValueError('mood must be between -10 and 10')
            source_codes = request.get('source_codes') or None
            if source_codes is not None and not (isinstance(source_codes, list) and all(isinstance(l, list) for l in source_codes)):
                raise ValueError('source_codes must be a list of code lists')
            source_codes = [[int(c) for c in level] for level in source_codes] if source_codes else None
            source_text = str(request.get('source_text') or '')[:4000] or None
            self._send(200, MODELS.generate(str(request.get('task', 'tinystories')),
                                            seed, temperature, samples, root=root, locked=locked,
                                            mood=mood, source_codes=source_codes, source_text=source_text))
        except (ValueError, KeyError, json.JSONDecodeError) as error:
            self._send(400, dict(error=str(error)))
        except Exception as error:  # surface model errors in the page
            self._send(500, dict(error=f'{type(error).__name__}: {error}'))

    def log_message(self, fmt, *args):
        sys.stderr.write('[ncm-ui] ' + fmt % args + '\n')


def main():
    parser = argparse.ArgumentParser(description='Local web UI for NCM')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--no-browser', action='store_true', help='do not open a browser tab')
    args = parser.parse_args()
    # On Windows, SO_REUSEADDR lets a second server bind a port that is already in
    # use, so an old copy would keep answering. Refuse instead.
    ThreadingHTTPServer.allow_reuse_address = False
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError:
        print(f'Port {args.port} is already in use. Is NCM already running in another window?\n'
              f'Close that window first, or start this one with --port {args.port + 1}.', flush=True)
        sys.exit(1)
    url = f'http://127.0.0.1:{args.port}'
    print(f'NCM UI running at {url}  (close this window or press Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
