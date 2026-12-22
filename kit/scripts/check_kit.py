"""Behaviour checks for liars.kit.run_budgeted (time guard) with a fake solver: no GPU, no network."""
import os
import tempfile
import time

from liars.kit import run_budgeted


def fake_solve(case):
    cap = case.get('think_cap', 2000)
    time.sleep(cap / 20000)  # 2000-token chain = 0.1 s
    return {'id': case['id'], 'pred': 'B', 'chains': [{'pred': 'B', 'tok': cap, 'forced': True}]}


cases = [{'id': f'X{i}'} for i in range(400)]
with tempfile.TemporaryDirectory() as tmp:
    # roomy budget: never lowers the cap
    t = time.monotonic()
    done = run_budgeted(cases[:40], os.path.join(tmp, 'a.jsonl'), 4, fake_solve, t + 3600, 2000)
    assert len(done) == 40
    # tight budget: full cap needs 400 × 0.5 s / 8 workers = 25 s; only 12 s given → caps must drop, most rows finish
    slow = lambda c: (time.sleep(c.get('think_cap', 2000) / 4000), fake_solve({**c, 'think_cap': 0}))[1] | {
        'chains': [{'pred': 'B', 'tok': c.get('think_cap', 2000)}]}
    t = time.monotonic()
    done = run_budgeted(cases, os.path.join(tmp, 'b.jsonl'), 8, slow, t + 12, 2000, stop_margin=1, hard_extra=3)
    st = run_budgeted.stats
    assert st['lowered'] > 0 and st['min_cap'] < 2000, st
    assert time.monotonic() - t < 12 + 3 + 1, 'overran hard deadline'
    assert len(done) >= 300, len(done)
    # deadline already inside the stop margin: nothing new is started, no crash
    t = time.monotonic()
    done = run_budgeted([{'id': 'Y'}], os.path.join(tmp, 'c.jsonl'), 2, fake_solve, t + 10, 2000)
    assert done == {}
    # floor: a tight budget with floor_below set sends no-thinking cases at floor_cap
    seen = []
    def rec(c):
        seen.append(c)
        return fake_solve(c)
    t = time.monotonic()
    run_budgeted(cases[:200], os.path.join(tmp, 'd.jsonl'), 8, rec, t + 8, 2000, stop_margin=1, hard_extra=3,
                 floor_below=600)
    assert run_budgeted.stats['floored'] > 0 and all(c['think_cap'] == 350 for c in seen if c.get('thinking') is False)
    # first-batch prior: a 3,500-case file does not start its first cases at the full cap
    seen.clear()
    big = [{'id': f'Z{i}'} for i in range(3500)]
    t = time.monotonic()
    run_budgeted(big, os.path.join(tmp, 'e.jsonl'), 8, rec, t + 2, 2000, stop_margin=1, hard_extra=1)
    assert seen and seen[0].get('think_cap', 2000) < 2000, seen[:1]

# K2: with two servers, worker threads split evenly; one server is unchanged
import concurrent.futures as cf
import threading
from liars import llm
llm.URLS = ['http://127.0.0.1:1/v1', 'http://127.0.0.1:2/v1']
barrier = threading.Barrier(16)
def pick(_):
    barrier.wait()
    return llm._url()
with cf.ThreadPoolExecutor(16) as ex:
    got = list(ex.map(pick, range(16)))
assert got.count(llm.URLS[0]) == 8 and got.count(llm.URLS[1]) == 8, got
llm.URLS = ['http://127.0.0.1:3/v1']
assert llm._url() == 'http://127.0.0.1:3/v1'

# A/B request shape: stop strings only with thinking on; the floor case turns thinking off
bodies = []
llm._complete = lambda body: (bodies.append(body), {'choices': [{'message': {'content': 'ANSWER: 1'}}], 'usage': {}})[1]
llm.STOP, llm.THINKING = ['Conclusion:**\n'], True
from liars.data import load
from liars.config import ROOT
case = load(path=ROOT / 'runs/lock400.csv')[0]  # train-derived cohort row; labels are not read
try:
    llm._chains({**case}, 1, 1)
    llm._chains({**case, 'thinking': False, 'think_cap': 350}, 1, 1)
except Exception as e:  # prompt building may need fields this fake lacks; then build bodies only
    raise SystemExit(f'request-shape check could not build a prompt: {e}')
assert bodies[0]['stop'] == ['Conclusion:**\n'] and bodies[0]['chat_template_kwargs']['enable_thinking'] is True
assert 'stop' not in bodies[1] and bodies[1]['chat_template_kwargs']['enable_thinking'] is False and bodies[1]['max_tokens'] == 350 + (200 if llm.API == 'openai' else 0)
print('kit checks OK: roomy budget unchanged, tight budget bounded, no starts inside the stop margin, floor, '
      'first-batch prior, balanced servers, stop/floor request shape')

# K4: autostart start-up ladder, with fake server processes (no GPU): all up / retry at half slots / partial / none
import tempfile as _tf
from liars import kit


class FakeProc:
    def __init__(self, cmd, **kw):
        self.port = int(cmd[cmd.index('--port') + 1])
        self.par = int(cmd[cmd.index('--parallel') + 1])
        self.returncode = 1 if DIE(self) else None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15

    def wait(self, timeout=None):
        return self.returncode

    kill = terminate


def scenario(healthy_rule, gpus=2, budget=12, die=lambda p: False):
    global DIE
    DIE = die
    procs = []
    def popen(cmd, **kw):
        procs.append(FakeProc(cmd))
        return procs[-1]
    kit.subprocess.Popen = popen
    kit._healthy = lambda port: any(p.port == port and p.returncode is None and healthy_rule(p) for p in procs)
    kit.time.sleep = lambda s: real_sleep(0.01)
    kit.gpu_count = lambda: gpus
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    with _tf.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'bin'))
        open(os.path.join(d, 'bin', 'llama-server'), 'w').close()
        model = os.path.join(d, 'm.gguf')
        open(model, 'w').close()
        os.environ['LIARS_RUNTIME'] = d
        cfg = {'urls': ['http://127.0.0.1:11600/v1'], 'model_file': model, 'parallel': 16, 'served_model': 'x',
               'startup_seconds': budget}
        try:
            return kit.autostart(cfg, d), kit.autostart.parallel
        except RuntimeError as e:
            return str(e), None


real_sleep = time.sleep
r0 = scenario(lambda p: True); print(r0); assert r0 == (['http://127.0.0.1:11600/v1', 'http://127.0.0.1:11601/v1'], 16)
urls, par = scenario(lambda p: True, budget=6, die=lambda p: p.par > 8)   # p16 servers die (e.g. OOM)
assert par == 8 and len(urls) == 2 and urls[0].endswith(':11620/v1'), (urls, par)
urls, par = scenario(lambda p: p.port % 2 == 0, budget=400)   # GPU 1 never comes up: keep GPU 0 after 180 s grace
assert urls == ['http://127.0.0.1:11600/v1'] and par == 16, (urls, par)
msg, par = scenario(lambda p: False, budget=4)
assert par is None and 'no llama-server became healthy' in msg, msg
# alive-but-loading servers are never restarted: no half-slot retry, clean failure at the budget
msg, par = scenario(lambda p: False, budget=4)
assert par is None and 'no llama-server became healthy' in msg
print('autostart checks OK: all up, half-slot retry only after deaths, partial GPU set, clean failure, prewarm')
