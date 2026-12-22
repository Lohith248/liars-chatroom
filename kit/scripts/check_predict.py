"""Runnable invented-input checks: python -m scripts.check_predict. No competition data."""
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[1]


def main():
    requests = []
    digest = '1' * 64
    broken = False
    parameter_count = 8_190_735_360
    redirect = False
    followed_redirects = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, value):
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(value).encode())

        def do_GET(self):
            if self.path == '/forbidden-redirect':
                followed_redirects.append(self.path)
                self.reply({})
                return
            assert self.path == '/api/tags'
            if redirect:
                self.send_response(302)
                self.send_header('Location', '/forbidden-redirect')
                self.end_headers()
                return
            self.reply({'models': [{'name': 'qwen3:8b', 'digest': digest}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/api/show':
                self.reply({'model_info': {'general.parameter_count': parameter_count}})
                return
            assert self.path == '/api/chat'
            assert body['model'] == 'qwen3:8b' and body['stream'] is False
            requests.append(body)
            prompt = body['messages'][1]['content']
            answer = 'ANSWER: 7' if 'Evidence: The box is red.' in prompt else 'ANSWER: 19'
            content = '' if broken or ('force-me' in prompt and body['think']) else answer
            self.reply({'message': {'content': content, 'thinking': 'Invented reasoning'},
                        'eval_count': 5, 'prompt_eval_count': 20})

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inp, out, cfg = root / 'invented.csv', root / 'predictions.csv', root / 'model.json'
            config = json.loads((ROOT / 'configs/qwen3-8b.json').read_text())
            config.update(urls=[f'http://127.0.0.1:{server.server_port}'], model_digest=digest)

            def write_config():
                cfg.write_text(json.dumps(config))

            def write_rows(rows):
                with inp.open('w', newline='', encoding='utf-8') as stream:
                    writer = csv.DictWriter(stream, fieldnames=['id', 'scenario', 'speakers', 'evidence', 'chat'])
                    writer.writeheader()
                    writer.writerows({'id': cid, 'scenario': 'Invented ' + extra,
                                      'speakers': 'A = Ada; B = Bea; C = Cai; D = Dev',
                                      'evidence': 'The box is ' + color + '.',
                                      'chat': '7. B: The box is blue.\n19. D: The box is red.'}
                                     for cid, color, extra in rows)

            def predict(*extra, success=True, reproduce=False):
                env = {**os.environ, 'LIARS_MODEL': 'gpt-oss:20b', 'LIARS_K': '99',
                       'LIARS_METHOD': 'calculator', 'LIARS_DATA': str(root / 'absent-data')}
                command = ([sys.executable, '-m', 'scripts.reproduce', str(inp), str(out), '--rounds', '1']
                           if reproduce else [sys.executable, str(ROOT / 'predict.py'), '--input', str(inp),
                                              '--output', str(out)])
                result = subprocess.run(command + ['--config', str(cfg), *extra], cwd=ROOT,
                                        env=env, capture_output=True, text=True, timeout=30)
                assert (result.returncode == 0) == success, result.stdout + result.stderr
                return result

            def labels():
                with out.open(newline='', encoding='utf-8') as stream:
                    return list(csv.DictReader(stream))

            write_config()
            write_rows([('novel-9', 'red', ''), ('invented-2', 'green', '')])
            Path(str(out) + '.cached.jsonl').write_text(json.dumps({'id': 'novel-9', 'pred': 'A'}) + '\n')
            predict(reproduce=True)
            assert labels() == [{'id': 'novel-9', 'label': 'B'}, {'id': 'invented-2', 'label': 'D'}]
            assert len(requests) == 2, 'must infer rather than use legacy cached answers'
            predict()
            assert len(requests) == 2, 'identical input/model/config must resume'
            write_rows([('invented-2', 'red', ''), ('novel-9', 'green', ''), ('new', 'red', 'force-me')])
            predict()
            assert labels() == [{'id': 'invented-2', 'label': 'B'}, {'id': 'novel-9', 'label': 'D'},
                                {'id': 'new', 'label': 'B'}]
            assert len(requests) == 6 and sum(not body['think'] for body in requests[2:]) == 1
            summaries = list(Path(str(out) + '.state').glob('*/summary.*.json'))
            summary = max((json.loads(path.read_text()) for path in summaries), key=lambda row: row['rows'])
            assert summary['forced_chains'] == 1 and summary['completion_tokens'] == 20
            assert summary['prompt_tokens'] == 80
            config['thinking'] = False
            write_config()
            predict()
            assert len(requests) == 9, 'thinking/config changes must invalidate resume'
            previous = out.read_bytes()
            config['model_digest'] = '2' * 64
            write_config()
            predict(success=False)
            assert out.read_bytes() == previous and len(requests) == 9, 'wrong model must fail closed'
            digest = config['model_digest']
            parameter_count = 20_914_757_184
            predict(success=False)
            assert len(requests) == 9, 'mislabelled over-cap served model must fail closed'
            parameter_count = 8_190_735_360
            predict()
            assert len(requests) == 12, 'model identity changes must invalidate resume'
            config['publisher_model'] = 'Qwen/Qwen3-14B'
            config['publisher_revision'] = '40c069824f4251a91eefaf281ebe4c544efd3e18'
            write_config()
            predict(success=False)
            config['publisher_model'] = 'Qwen/Qwen3-8B'
            config['publisher_revision'] = 'b968826d9c46dd6066d109eabc6255188de91218'
            config['urls'] = ['https://example.com']
            write_config()
            predict(success=False)
            config['urls'] = [f'http://127.0.0.1:{server.server_port}']
            write_config()
            write_rows([('redirect-boundary', 'red', '')])
            redirect = True
            predict(success=False)
            assert not followed_redirects, 'local inference must never follow HTTP redirects'
            redirect = False
            write_rows([('duplicate', 'red', ''), ('duplicate', 'green', '')])
            predict(success=False)
            inp.write_text('wrong,headers\n1,2\n')
            predict(success=False)
            write_rows([('bad-sender', 'red', '')])
            inp.write_text(inp.read_text().replace('7. B:', '7. E:'))
            predict(success=False)
            write_rows([('bad-table', 'red', '')])
            inp.write_text(inp.read_text().replace('D = Dev', 'A = Another'))
            predict(success=False)
            write_rows([('unanswered', 'red', '')])
            broken = True
            predict(success=False)
            assert out.read_bytes() == previous, 'unanswered cases must preserve previous output'
            broken = False
            write_rows([('shard-a', 'red', ''), ('shard-b', 'green', '')])
            predict('--shard', '0/2', success=False)
            assert out.read_bytes() == previous
            predict('--shard', '1/2')
            assert labels() == [{'id': 'shard-a', 'label': 'B'}, {'id': 'shard-b', 'label': 'D'}]
            predict('--shard', '2/2', success=False)
            predict('--output', str(inp), success=False)
            write_rows([('partial-a', 'red', ''), ('partial-b', 'green', '')])
            result = predict()
            summary = next(json.loads(line) for line in result.stdout.splitlines() if line.startswith('{'))
            state = Path(str(out) + '.state') / summary['state_key']
            trace = next(state.glob('*.jsonl'))
            first_line = trace.read_bytes().splitlines(keepends=True)[0]
            trace.write_bytes(first_line + b'{"id":"interrupted","text":"\xe2')
            previous_calls = len(requests)
            predict()
            assert len(requests) == previous_calls + 1, 'resume must retain complete records and retry only the interrupted case'
            assert labels() == [{'id': 'partial-a', 'label': 'B'}, {'id': 'partial-b', 'label': 'D'}]
            previous = out.read_bytes()
            (state / 'corrupted.jsonl').write_bytes(b'{invalid complete record}\n')
            predict(success=False)
            assert out.read_bytes() == previous, 'complete malformed records must not be silently ignored'
            write_rows([])
            predict()
            assert labels() == []
    finally:
        server.shutdown()
        server.server_close()
    print('prediction checks OK: fresh inference, resume isolation, forced usage, schema, fail-closed export')


if __name__ == '__main__':
    main()
