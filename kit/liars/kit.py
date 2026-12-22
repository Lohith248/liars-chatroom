"""Final-kit plumbing: start the bundled llama.cpp server on every visible GPU, and run under a wall-clock budget.

Both are opt-in through the config ("autostart": true, "time_limit_seconds": N); older configs behave exactly as before.
Nothing here reads labels or touches the network beyond 127.0.0.1.
"""
import atexit
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import urllib.request

from .config import ROOT


def _healthy(port):
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200 and b"ok" in r.read()
    except Exception:  # noqa: BLE001
        return False


def gpu_count():
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return len([x for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if x.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return max(1, sum(line.startswith("GPU ") for line in out.splitlines()))
    except Exception:  # noqa: BLE001
        return 1


def autostart(config, log_dir):
    """Start one llama-server per GPU unless one already answers on the first configured port. Returns URL list."""
    base = int(config["urls"][0].rsplit(":", 1)[1].split("/")[0])
    if _healthy(base):
        return config["urls"]
    runtime = os.environ.get("LIARS_RUNTIME", str(ROOT / "runtime"))
    server = os.path.join(runtime, "bin", "llama-server")
    model = str((ROOT / config["model_file"]).resolve())
    if not os.path.isfile(server) or not os.path.isfile(model):
        raise FileNotFoundError(f"kit incomplete: need {server} and {model}")
    os.chmod(server, 0o755)
    visible = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
    gpus = visible or [str(i) for i in range(gpu_count())]
    budget = float(config.get("startup_seconds", 2400))  # whole start-up budget incl. the model pre-read
    t_start = time.monotonic()
    _prewarm(model, t_start + budget * 0.8)
    par = config["parallel"]
    for attempt, port0 in ((1, base), (2, base + 20)):  # second attempt (only if servers DIED): half the slots
        remaining = budget - (time.monotonic() - t_start)
        if remaining < min(60, budget / 4):
            break
        # a server that is alive but still loading is never restarted (that throws its progress away): attempt 1
        # may use the whole remaining budget; attempt 2 only happens if every attempt-1 process exited early
        urls = _start(config, server, model, runtime, gpus, par, port0, log_dir, attempt, remaining)
        if urls:
            autostart.parallel = par
            return urls
        if par == 1:
            break
        par = max(1, par // 2)
        print(f"retrying llama-server start with parallel {par}", flush=True)
    raise RuntimeError(f"no llama-server became healthy within {budget:.0f} s; see {log_dir}/server*.log")


def _prewarm(path, deadline):
    """Read the model file once, sequentially, so the servers' mmap loads come from the page cache. On slow
    network storage (seen on a fresh Kaggle dataset: >25 min of random-access 'loading model') one sequential
    pass is far faster, and both GPU servers then share the cached pages."""
    size = os.path.getsize(path)
    done, t0, last = 0, time.monotonic(), time.monotonic()
    try:
        with open(path, "rb", buffering=0) as f:
            while True:
                chunk = f.read(64 << 20)
                if not chunk:
                    break
                done += len(chunk)
                now = time.monotonic()
                if now - last >= 30:
                    last = now
                    print(f"[prewarm {now - t0:5.0f}s] model read {done >> 20}/{size >> 20} MiB "
                          f"({(done >> 20) / max(1e-6, now - t0):.0f} MiB/s)", flush=True)
                if now > deadline:
                    print("[prewarm] stopped at the start-up deadline; servers load the rest themselves", flush=True)
                    return
    except OSError as e:
        print(f"[prewarm] skipped: {e}", flush=True)
        return
    print(f"[prewarm] model read in {time.monotonic() - t0:.0f} s", flush=True)


def _tail(path, n=3):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4000))
            return [x.decode("utf-8", "replace") for x in f.read().splitlines()[-n:]]
    except OSError:
        return []


def _start(config, server, model, runtime, gpus, par, port0, log_dir, attempt, limit):
    """Start one server per GPU; wait up to `limit` s. Returns URLs of the servers that became healthy (keeps a
    partial set: once one GPU is up, others get 180 s more), stopping the rest. Empty list = nothing started."""
    procs, ports = [], []
    for i, gpu in enumerate(gpus):
        port = port0 + i
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
                   LD_LIBRARY_PATH=os.path.join(runtime, "bin") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
        log = open(os.path.join(log_dir, f"server{i}.a{attempt}.log"), "ab")
        procs.append(subprocess.Popen(
            [server, "--model", model, "--alias", config["served_model"], "--host", "127.0.0.1", "--port", str(port),
             "--parallel", str(par), "--ctx-size", str(8192 * par), "--n-gpu-layers", "99",
             "--reasoning-format", "deepseek", "--offline", *config.get("server_args", [])], env=env, stdout=log, stderr=log))
        ports.append(port)

    def stop(which):
        for i in which:
            if procs[i].poll() is None:
                procs[i].terminate()
        for i in which:
            try:
                procs[i].wait(timeout=30)
            except subprocess.TimeoutExpired:
                procs[i].kill()
    atexit.register(stop, range(len(procs)))
    t0 = time.monotonic()
    first_up, last_note = None, 0.0
    while True:
        now = time.monotonic()
        up = [i for i in range(len(procs)) if procs[i].poll() is None and _healthy(ports[i])]
        alive = [i for i in range(len(procs)) if procs[i].poll() is None]
        if up and first_up is None:
            first_up = now
        if len(up) == len(procs) or (up and (not set(alive) - set(up) or now - first_up > 180)) \
                or (now - t0 > limit) or not alive:
            break
        if now - last_note >= 60:
            last_note = now
            for i in range(len(procs)):
                state = "up" if i in up else ("starting" if i in alive else f"exited rc={procs[i].returncode}")
                tail = _tail(os.path.join(log_dir, f"server{i}.a{attempt}.log"), 1)
                print(f"[start {now - t0:5.0f}s] GPU {gpus[i]} parallel {par}: {state} | {tail[-1][:160] if tail else ''}",
                      flush=True)
        time.sleep(2)
    stop([i for i in range(len(procs)) if i not in up])
    if not up:
        for i in range(len(procs)):
            print(f"llama-server GPU {gpus[i]} attempt {attempt} did not come up; last log lines:", flush=True)
            for line in _tail(os.path.join(log_dir, f"server{i}.a{attempt}.log"), 15):
                print("   ", line[:300], flush=True)
        return []
    urls = [f"http://127.0.0.1:{ports[i]}/v1" for i in up]
    print(f"servers up on {len(urls)} of {len(procs)} GPU(s), parallel {par}: {urls}", flush=True)
    return urls


def run_budgeted(cases, out_path, par, solve, deadline, cap_max, cap_min=300, safety=0.85, stop_margin=60,
                 hard_extra=240, floor_below=0, floor_cap=350, prior_rate=7.5):
    """Like liars.run.run, but sizes each case's thinking cap from the measured token rate so that all cases finish
    before `deadline` (time.monotonic()). Cases not started by the deadline are left unanswered (caller falls back)."""
    done = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            done[r["id"]] = r
    todo = [c for c in cases if c["id"] not in done]
    t0 = time.monotonic()
    tokens = 0
    finished = 0
    caps = []
    floored = [0]
    with open(out_path, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(par) as ex:
        pending = {}
        queue = list(todo)

        def submit():
            nonlocal queue
            while queue and len(pending) < par:
                now = time.monotonic()
                remaining = deadline - now
                if remaining < stop_margin:
                    return
                if finished >= par and tokens > 0:
                    rate = tokens / max(1e-6, now - t0)  # completion tokens per second, all servers together
                else:
                    rate = prior_rate * par  # deliberately low prior (tok/s per slot) until a rate is measured
                left = len(queue) + len(pending)
                cap = int(min(cap_max, max(cap_min, rate * remaining * safety / max(1, left))) // 100 * 100)
                case = queue.pop(0)
                if floor_below and cap < floor_below:  # too little budget to think usefully: no-thinking floor
                    cap = floor_cap
                    case = {**case, "think_cap": floor_cap, "thinking": False}
                elif cap < cap_max:
                    case = {**case, "think_cap": cap}
                caps.append(cap)
                floored[0] += case.get("thinking") is False
                pending[ex.submit(solve, case)] = case

        submit()
        while pending:
            wait = max(1.0, deadline + hard_extra - time.monotonic())
            got, _ = cf.wait(list(pending), timeout=wait, return_when=cf.FIRST_COMPLETED)
            if not got:
                print(f"time guard: {len(pending)} in-flight cases abandoned at the hard deadline", file=sys.stderr)
                break
            for fu in got:
                c = pending.pop(fu)
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001
                    print("ERR", c["id"], str(e)[:200], file=sys.stderr)
                    continue
                done[c["id"]] = r
                finished += 1
                tokens += sum(ch.get("tok", 0) for ch in r.get("chains", []))
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                if finished % 50 == 0:
                    print(f"{finished}/{len(todo)} done, {tokens / max(1e-6, time.monotonic() - t0):.0f} tok/s, "
                          f"current cap {caps[-1]}", file=sys.stderr, flush=True)
            submit()
        ex.shutdown(wait=False, cancel_futures=True)
    stats = {"started": len(caps), "min_cap": min(caps) if caps else None, "lowered": sum(c < cap_max for c in caps),
             "floored": floored[0]}
    print("time guard:", json.dumps(stats), file=sys.stderr, flush=True)
    run_budgeted.stats = stats
    return done
