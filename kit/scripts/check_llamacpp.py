"""Exercise the exact CLI against an invented llama.cpp-compatible local server."""
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]


def main():
    from liars.config import configure
    import os
    for name in ('qwen3-8b-llama.json', 'gemma4-12b-llama.json', 'qwen35-9b-llama-greedy-think1200.json'):
        configure(ROOT / 'configs' / name)
    assert os.environ['LIARS_TEMPERATURE'] == '0'
    requests = []
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        model = root / 'invented.gguf'
        model.write_bytes(b'Invented checksum fixture, not a real checkpoint')
        model_path = str(model)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, value):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())

            def do_GET(self):
                if self.path == '/v1/models':
                    self.reply({'data': [{'id': 'eligible-qwen35', 'meta': {'n_params': 8_953_585_664}}]})
                elif self.path == '/props':
                    self.reply({'model_path': model_path, 'build_info': 'b1b770d90d94cad9e9ea5b993bdbc383a522fb28'})
                else:
                    raise AssertionError(self.path)

            def do_POST(self):
                assert self.path == '/v1/chat/completions'
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                assert body['model'] == 'eligible-qwen35' and body['max_tokens'] in (350, 64)
                assert body['chat_template_kwargs']['enable_thinking'] is False
                requests.append(body)
                self.reply({'choices': [{'message': {'content': 'ANSWER: 33'}}],
                            'usage': {'completion_tokens': 4, 'prompt_tokens': 22}})

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            config = json.loads((ROOT / 'configs/qwen35-9b-llama.json').read_text())
            config.update(model_file=str(model), model_digest=hashlib.sha256(model.read_bytes()).hexdigest(),
                          urls=[f'http://127.0.0.1:{server.server_port}/v1'])
            cfg = root / 'config.json'
            cfg.write_text(json.dumps(config))
            inp, out = root / 'invented.csv', root / 'predictions.csv'
            with inp.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['id', 'scenario', 'speakers', 'evidence', 'chat'])
                writer.writeheader()
                writer.writerow({'id': 'unfamiliar', 'scenario': 'Invented', 'evidence': 'A red box.',
                                 'speakers': 'A = Ada; B = Bea; C = Cai; D = Dev', 'chat': '33. C: A blue box.'})
            command = [sys.executable, str(ROOT / 'predict.py'), '--input', str(inp), '--output', str(out),
                       '--config', str(cfg)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stdout + result.stderr
            with out.open() as stream:
                assert list(csv.DictReader(stream)) == [{'id': 'unfamiliar', 'label': 'C'}]
            assert len(requests) == 1 and requests[0]['temperature'] == 0.6
            greedy = [*command[:5], str(root / 'greedy.csv'), *command[6:]]
            for value, ok in ((0, True), ('hot', False), (2.5, False)):
                config['temperature'] = value
                cfg.write_text(json.dumps(config))
                result = subprocess.run(greedy, capture_output=True, text=True, timeout=30)
                assert (result.returncode == 0) == ok, result.stdout + result.stderr
            assert len(requests) == 2 and requests[1]['temperature'] == 0
            del config['temperature']
            model_path = str(root / 'wrong-loaded-model.gguf')
            config['think_cap'] = 351
            cfg.write_text(json.dumps(config))
            previous = out.read_bytes()
            result = subprocess.run(command, capture_output=True, text=True, timeout=30)
            assert result.returncode and out.read_bytes() == previous and len(requests) == 2
        finally:
            server.shutdown()
            server.server_close()
    print('llama.cpp adapter checks OK: pinned file/build/alias, exact cap, temperature, arbitrary ID, wrong-loaded-file rejection')


if __name__ == '__main__':
    main()
