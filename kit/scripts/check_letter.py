"""Invented checks for the E1b letter pass: letter probabilities, prompt, fallbacks, both local APIs."""
import json
import math
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

replies = []
seen = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        seen.append((self.path, body))
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(replies.pop(0)).encode())


def lp(token, p, alts=()):
    return {'token': token, 'logprob': math.log(p), 'top_logprobs': [{'token': t, 'logprob': math.log(q)} for t, q in alts]}


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ.update(LIARS_URLS=f'http://127.0.0.1:{server.server_port}/v1', LIARS_MODEL='invented', LIARS_API='llamacpp',
                  LIARS_PASS='letter', LIARS_THINKING='0')
from liars import llm  # noqa: E402  (reads the environment above)

case = {'id': 'inv-1', 'scenario': 'Invented', 'speakers': 'A = Ada; B = Bea; C = Cai; D = Dev',
        'names': {'A': 'Ada', 'B': 'Bea', 'C': 'Cai', 'D': 'Dev'}, 'evidence': 'The box is red.',
        'msgs': [(1, 'B', 'The box is blue.'), (2, 'D', 'Nice day.')]}
usage = {'completion_tokens': 2, 'prompt_tokens': 50}
# first position is markdown, the second carries the speaker distribution (incl. " B" and a non-speaker token)
replies.append({'choices': [{'message': {'content': '**B**'}, 'logprobs': {'content': [
    lp('**', .9, [('**', .9), ('Speaker', .05)]),
    lp('B', .6, [('B', .6), (' B', .1), ('C', .2), ('X', .05), ('Bea', .05)])]}}], 'usage': usage})
r = llm.solve(case)
path, body = seen[-1]
assert path == '/v1/chat/completions' and body['max_tokens'] == 4 and body['temperature'] == 0
assert body['logprobs'] is True and body['chat_template_kwargs'] == {'enable_thinking': False}
assert 'Method:' not in body['messages'][0]['content'] and 'only the letter' in body['messages'][0]['content']
assert r['pred'] == 'B' and abs(r['chains'][0]['probs']['B'] - .7 / .9) < 1e-9 and set(r['votes']) == {'B', 'C'}
assert abs(r['chains'][0]['confidence'] - .7 / .9) < 1e-9 and r['chains'][0]['tok'] == 2
assert r['chains'][0]['prompt_tok'] == 50 and not r['chains'][0]['forced']
# no logprobs returned: fall back to the text letter, with zero confidence
replies.append({'choices': [{'message': {'content': 'C'}}], 'usage': usage})
r = llm.solve(case)
assert r['pred'] == 'C' and r['chains'][0]['confidence'] == 0.0, r
# nothing usable: unanswered (counted), never invented
replies.append({'choices': [{'message': {'content': 'Message 1'}}], 'usage': usage})
assert llm.solve(case)['pred'] is None
# Ollama native API: logprobs are requested and mapped
llm.API = 'ollama'
replies.append({'message': {'content': 'D'}, 'logprobs': [lp('D', .55, [('D', .55), ('A', .45)])],
                'eval_count': 1, 'prompt_eval_count': 40})
r = llm.solve(case)
path, body = seen[-1]
assert path == '/v1/api/chat' or path.endswith('/api/chat')
assert body['logprobs'] is True and body['top_logprobs'] == 20 and body['think'] is False
assert r['pred'] == 'D' and abs(r['chains'][0]['probs']['A'] - .45) < 1e-9
server.shutdown()
print('letter-pass checks OK: speaker probabilities, markdown skip, text fallback, unanswered stays None, ollama mapping')
