"""Run the solver over a split, resumable (one JSON line per case).

usage: python -m liars.run <split: train|test> <out.jsonl> [--limit N] [--sample N] [--par 64]
Only predict.py should be the entry point for split=test (rule 10e); this module is shared plumbing.
"""
import argparse
import concurrent.futures as cf
import json
import os
import random
import sys
import time

from .data import load
from . import llm


def run(cases, out_path, par=64):
    done = {}
    if os.path.exists(out_path):
        for ln in open(out_path, encoding="utf-8"):
            r = json.loads(ln)
            done[r["id"]] = r
    todo = [c for c in cases if c["id"] not in done]
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(par) as ex:
        futs = {ex.submit(llm.solve, c): c for c in todo}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            c = futs[fu]
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001  -- keep going; retried on next resume
                print("ERR", c["id"], str(e)[:200], file=sys.stderr)
                continue
            for k in ("label", "family"):
                if k in c:
                    r[k] = c[k]
            done[c["id"]] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)} {(time.time() - t0) / i:.1f}s/case", file=sys.stderr, flush=True)
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["train", "csv"])  # test goes through predict.py only
    ap.add_argument("--csv", default="", help="labelled CSV (e.g. synthetic) when split=csv")
    ap.add_argument("out")
    ap.add_argument("--sample", type=int, default=0, help="stratified: N cases per primary family")
    ap.add_argument("--ids", default="", help="file with one id per line")
    ap.add_argument("--par", type=int, default=64)
    a = ap.parse_args()
    cases = load(a.split) if a.split == "train" else load(path=a.csv)
    if a.sample:
        from .data import primary_family
        by = {}
        for c in cases:
            by.setdefault(c["family"].split("+")[0] if c.get("family") else primary_family(c), []).append(c)
        rnd = random.Random(0)
        cases = [c for v in by.values() for c in rnd.sample(v, min(a.sample, len(v)))]
    if a.ids:
        keep = set(open(a.ids).read().split())
        cases = [c for c in cases if c["id"] in keep]
    run(cases, a.out, a.par)
