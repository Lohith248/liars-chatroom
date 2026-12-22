"""L2: open-weight LLM reasoner over an OpenAI-compatible server (vLLM). Stdlib only.

Per case: k sampled reasoning chains (thinking capped); any chain cut off by the cap gets a forced
final answer; the sender is chosen by majority vote over chains. If the first k are not unanimous,
k more are drawn.

env: LIARS_URLS   comma list of base urls, e.g. http://127.0.0.1:8000/v1
     LIARS_MODEL  served model name
"""
import collections
import hashlib
import json
import math
import os
import itertools
import random
import threading
import re
import time
import urllib.request

from .l0 import annotate_level, timeline
from .combine import vote
from .config import RejectRedirects

URLS = os.environ.get("LIARS_URLS", "http://127.0.0.1:8000/v1").split(",")
STOP = [s + "\n" for s in os.environ.get("LIARS_STOP", "").split("|") if s]  # early stop: wrap-up header alone on its line
_local, _next = threading.local(), itertools.count()


def _url():
    """Bind each worker thread to one server so slots are split evenly over GPUs (one URL: unchanged)."""
    if len(URLS) == 1:
        return URLS[0]
    if getattr(_local, "urls", None) is not URLS:
        _local.urls, _local.url = URLS, URLS[next(_next) % len(URLS)]
    return _local.url
MODEL = os.environ.get("LIARS_MODEL", "liars")
THINK_CAP = int(os.environ.get("LIARS_THINK_CAP", "5000"))
K = int(os.environ.get("LIARS_K", "4"))
K_EXTRA = int(os.environ.get("LIARS_K_EXTRA", "4"))
EFFORT = os.environ.get("LIARS_EFFORT", "")  # gpt-oss: low|medium|high
API = os.environ.get("LIARS_API", "openai")
THINKING = os.environ.get("LIARS_THINKING", "1") == "1"

SYSTEM = """You check claims made in a group chat against verified evidence.

Facts of the task:
- Only the evidence and the speaker table are true. Chat messages are claims; one speaker's claim never proves another speaker wrong.
- Exactly one message makes a claim that CANNOT be true together with the evidence. Find it.
- A claim that is merely unverified, unlikely, or about something the evidence does not cover is NOT a contradiction. "Not mentioned" is never a contradiction, unless the evidence says its list, log or record is complete.
- Questions, opinions, greetings and filler are never the answer.
- "I", "me", "my" mean the sender. Use the speaker table to get the sender's name: the evidence may talk about the sender by name.
- A claim about another person or thing ("I saw X do Y") contradicts the evidence if Y could not have happened.
- A person or object cannot be in two places at once when the evidence says the places are separate.
- "Between 8:00 AM and 9:00 AM" and "from 8:00 AM to 9:00 AM" include both endpoints.
- Use the literal meaning of the words, basic logic, and exact arithmetic. Clock times have their 24-hour value in [brackets] and dates have their weekday in [brackets]; these values are exact.
- The answer is the message whose claim is impossible; report its number.

Method: list the exact facts the evidence fixes and what follows from them (compute derived times, counts and dates). Then check each message that makes a checkable claim: CONSISTENT, CANNOT-CHECK or CONTRADICTION, with the arithmetic written out. Be brief; do not re-check messages you have settled.
End with one final line in exactly this form:
ANSWER: <message number>"""

PROMPT_VERSION = os.environ.get("LIARS_PROMPT", "v1")
if PROMPT_VERSION == "v2":
    SYSTEM += """
Apply each restriction only to the times, people and objects it explicitly covers. A restriction during a window says nothing about times outside that window. Distinguish a minimum duration from an exact duration; compare elapsed minutes with the stated bound. Before committing, verify the candidate against the original evidence, including its scope and endpoints."""
elif PROMPT_VERSION != "v1":
    raise ValueError("LIARS_PROMPT must be v1 or v2")

FORCE = "\n\nI am out of time, so I commit to the single most clearly impossible claim now.\n</think>\n\nANSWER:"


TEMPERATURE = float(os.environ.get("LIARS_TEMPERATURE", "0.6"))  # 0 = greedy (G5 stability test)
L0_LEVEL = int(os.environ.get("LIARS_L0", "1"))  # 2 = E3 derived values (end times, durations, timeline)


def user_prompt(case):
    chat = "\n".join(f"{n}. {s} ({case['names'].get(s, '?')}): {annotate_level(t, L0_LEVEL)}"
                     for n, s, t in case["msgs"])
    evidence = annotate_level(case['evidence'], L0_LEVEL)
    order = timeline(evidence) if L0_LEVEL >= 2 else ""
    return (f"Scenario: {case['scenario']}\nSpeakers: {case['speakers']}\n"
            f"Evidence: {evidence}\n" + (f"Evidence clock times in order: {order}\n" if order else "")
            + f"\nChat:\n{chat}")


def _post(path, body, timeout=3600):
    url = _url().rstrip("/") + path
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), RejectRedirects())
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


ANS = re.compile(r"ANSWER:\s*\**\s*(?:message\s*)?#?\s*(\d+)", re.I)


def parse_answer(text, case):
    m = ANS.findall(text or "")
    if not m:
        return None
    by_n = {n: s for n, s, _ in case["msgs"]}
    return by_n.get(int(m[-1]))


METHOD = os.environ.get("LIARS_METHOD", "direct")
if METHOD not in ("direct", "calculator"):
    raise ValueError("LIARS_METHOD must be direct or calculator")


def _complete(body):
    if API == "ollama":
        result = _post("/api/chat", {"model": MODEL, "messages": body["messages"], "stream": False,
                       "think": body.get("chat_template_kwargs", {}).get("enable_thinking", THINKING),
                       "options": {"num_predict": body["max_tokens"], "num_ctx": 8192,
                                   "seed": body["seed"], "temperature": body.get("temperature", 0.6),
                                   "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.0},
                       **({"logprobs": True, "top_logprobs": body["top_logprobs"]} if body.get("logprobs") else {})})
        return {"choices": [{"message": {"content": result["message"].get("content", ""),
                             "reasoning_content": result["message"].get("thinking", "")},
                             "logprobs": {"content": result.get("logprobs") or []}}],
                "usage": {"completion_tokens": result.get("eval_count", 0),
                          "prompt_tokens": result.get("prompt_eval_count", 0)}}
    if METHOD == "calculator":
        from .calculator import complete
        if body.get("n", 1) != 1:
            raise ValueError("calculator requires LIARS_N_PARAM=0")
        return complete(body, _post)
    return _post("/chat/completions", body)


N_PARAM = os.environ.get("LIARS_N_PARAM", "1") == "1"  # 0 for servers without n>1 (Ollama)


def _chains(case, n, seed):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(case)}]
    if METHOD == "calculator":
        from .calculator import INSTRUCTION
        msgs[0]["content"] += INSTRUCTION
    cap = case.get("think_cap", THINK_CAP)  # the kit's time guard may lower it per case; absent = unchanged
    thinking = case.get("thinking", THINKING)  # the time guard may switch a case to the no-thinking floor
    body = {"model": MODEL, "messages": msgs, "n": n,
            "max_tokens": cap + (200 if API == "openai" else 0), "seed": seed,
            "temperature": TEMPERATURE, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.5,
            "chat_template_kwargs": {"enable_thinking": thinking}}
    if STOP and thinking:
        body["stop"] = STOP
    if EFFORT:
        body["reasoning_effort"] = EFFORT
    if N_PARAM:
        d = _complete(body)
        choices = d["choices"]
    else:
        ds = [_complete({**body, "n": 1, "seed": seed * 100 + i}) for i in range(n)]
        choices = [x["choices"][0] for x in ds]
        d = {"usage": {key: sum(x.get("usage", {}).get(key, 0) for x in ds)
                       for key in ("completion_tokens", "prompt_tokens")}}
    out = []
    for sample, ch in enumerate(choices):
        msg = ch["message"]
        think = msg.get("reasoning_content") or msg.get("reasoning") or ""
        text = msg.get("content") or ""
        if "</think>" in text:  # no reasoning parser on the server
            think, text = text.split("</think>", 1)
            think = think.replace("<think>", "")
        pred = parse_answer(text, case)
        forced = False
        force_usage = {}
        if pred is None:  # cut off by the cap (or no answer line): force a final answer from its reasoning
            forced = True
            try:
                if API in ("ollama", "llamacpp"):
                    f = _complete({"model": MODEL, "max_tokens": 64, "temperature": 0, "seed": seed,
                                   "messages": msgs + [{"role": "assistant", "content": think or text},
                                   {"role": "user", "content": "Commit now. Reply only ANSWER: <message number>."}],
                                   "chat_template_kwargs": {"enable_thinking": False}})
                    pred = parse_answer(f["choices"][0]["message"].get("content"), case)
                else:
                    f = _post("/chat/completions", {
                        "model": MODEL, "max_tokens": 8, "temperature": 0, "seed": seed,
                        "messages": msgs + [{"role": "assistant", "content": "<think>\n" + think + FORCE}],
                        "add_generation_prompt": False, "continue_final_message": True,
                        "chat_template_kwargs": {"enable_thinking": True}})
                    pred = parse_answer("ANSWER:" + (f["choices"][0]["message"].get("content") or ""), case)
                force_usage = f.get("usage", {})
            except Exception:  # noqa: BLE001
                pred = None
        out.append({**({"calculator": ch["calculator"]} if "calculator" in ch else {}), "pred": pred, "forced": forced, "think": think, "text": text,
                    "generation": {"model": MODEL, "effort": EFFORT, "seed": seed, "sample": sample,
                                   "cap": cap, "n_param": N_PARAM, **({"temperature": TEMPERATURE} if TEMPERATURE != 0.6 else {}), "api": API, "thinking": thinking,
                                   **({"stop": len(STOP)} if STOP and thinking else {}),
                                   "prompt": hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()},
                    "tok": d.get("usage", {}).get("completion_tokens", 0) // max(n, 1)
                           + force_usage.get("completion_tokens", 0),
                    "prompt_tok": d.get("usage", {}).get("prompt_tokens", 0) // max(n, 1)
                                  + force_usage.get("prompt_tokens", 0)})
    return out


PASS = os.environ.get("LIARS_PASS", "chain")  # "letter": E1b pass A, the sender letter only plus its probabilities
LETTER_SYSTEM = (SYSTEM.split("\n\nMethod:")[0] + "\n\nDo not explain and do not show any working. Reply with only "
                 "the letter of the speaker (A, B, C or D) whose message makes the impossible claim.")
LETTER_TOKEN = re.compile(r"^[\s*(\[]*([A-D])[\s*).\]:]*$")


def _letter(case, seed):
    """One short no-thinking call; the confidence signal is the probability mass on each speaker letter."""
    msgs = [{"role": "system", "content": LETTER_SYSTEM}, {"role": "user", "content": user_prompt(case)}]
    d = _complete({"model": MODEL, "messages": msgs, "max_tokens": 4, "temperature": 0, "seed": seed,
                   "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}})
    choice = d["choices"][0]
    text = choice["message"].get("content") or ""
    letters = sorted(case["names"]) or list("ABCD")
    probs = {}
    for position in (choice.get("logprobs") or {}).get("content") or []:
        for alt in position.get("top_logprobs") or [position]:
            m = LETTER_TOKEN.match(alt.get("token", ""))
            if m and m.group(1) in letters:
                probs[m.group(1)] = probs.get(m.group(1), 0.0) + math.exp(alt["logprob"])
        if probs:  # the first position that names a speaker carries the decision
            break
    total = sum(probs.values())
    probs = {key: value / total for key, value in sorted(probs.items())} if total else {}
    m = re.search(r"\b([A-D])\b", text)
    pred = max(probs, key=probs.get) if probs else (m.group(1) if m and m.group(1) in letters else None)
    usage = d.get("usage", {})
    return {"pred": pred, "forced": False, "probs": probs, "confidence": probs.get(pred, 0.0) if pred else 0.0,
            "think": "", "text": text,
            "generation": {"model": MODEL, "seed": seed, "sample": 0, "cap": 4, "api": API, "thinking": False,
                           "pass": "letter",
                           "prompt": hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()},
            "tok": usage.get("completion_tokens", 0), "prompt_tok": usage.get("prompt_tokens", 0)}


def solve(case, seed=None):
    """Returns {'pred': letter, 'votes': Counter, 'chains': [...]}."""
    started = time.monotonic()
    if seed is None:
        seed = case.get("seed", int(os.environ.get("LIARS_SEED", "0")))  # per-case seed: top-ups never repeat a chain
    if PASS == "letter":
        chain = _letter(case, seed)
        return {"id": case["id"], "pred": chain["pred"], "votes": dict(chain["probs"]), "chains": [chain],
                "latency_seconds": time.monotonic() - started}
    chains = _chains(case, K, seed)
    votes = collections.Counter(c["pred"] for c in chains if c["pred"])
    if K_EXTRA and (len(votes) != 1 or sum(votes.values()) < K):
        chains += _chains(case, K_EXTRA, seed + 1)
    # unforced chains count fully, forced ones half
    votes = vote(chains)
    pred = votes.most_common(1)[0][0] if votes else None
    return {"id": case["id"], "pred": pred, "votes": dict(votes), "chains": chains,
            "latency_seconds": time.monotonic() - started}
