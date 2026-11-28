"""Local web UI for NCM generation.

Run from the repository root:
    .venv\\Scripts\\python.exe ui\\server.py

Then open http://127.0.0.1:7860. Models are loaded on first use and kept in
memory, so only the first request for each task pays the loading cost.
"""

import argparse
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

    def generate(self, task, seed, temperature, samples):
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
            started = time.perf_counter()
            records = list(generate_samples(runtime, config, inputs))
            generate_seconds = time.perf_counter() - started
        sudoku = task.startswith('sudoku')
        results = []
        for record in records:
            def show(text, ids):
                return sudoku_board(ids) if sudoku else text
            item = dict(output=show(record['output'], record['raw_ids']), levels=[])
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
        if self.path in ('/', '/index.html'):
            self._send(200, PAGE.read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/tasks':
            self._send(200, dict(tasks=available_tasks(),
                                 device='cuda' if torch.cuda.is_available() else 'cpu'))
        else:
            self._send(404, dict(error='Not found'))

    def do_POST(self):
        if self.path != '/api/generate':
            self._send(404, dict(error='Not found'))
            return
        try:
            length = int(self.headers.get('Content-Length', 0))
            request = json.loads(self.rfile.read(length) or b'{}')
            seed = int(request.get('seed', 7))
            samples = int(request.get('samples', 1))
            temperature = request.get('temperature')
            temperature = None if temperature is None else float(temperature)
            if not 0 <= seed <= 2**31 - 1 or not 1 <= samples <= 8:
                raise ValueError('seed must be 0–2147483647 and samples 1–8')
            if temperature is not None and not 0 <= temperature <= 3:
                raise ValueError('temperature must be between 0 and 3')
            self._send(200, MODELS.generate(str(request.get('task', 'tinystories')),
                                            seed, temperature, samples))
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
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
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
