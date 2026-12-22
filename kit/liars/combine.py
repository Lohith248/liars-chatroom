"""Merge result files into a submission. Chains for the same case are pooled across files (any box,
any shard, any top-up round); each answered chain votes 1 (0.5 if forced), times its file's weight.
Reads only result .jsonl files and data/sample_submission.csv (for id order) -- never test.csv.

usage: python -m liars.combine out.csv run1.jsonl[:w] run2.jsonl[:w] ...
"""
import collections
import csv
import os
import sys
import json

from .data import DATA


def vote(chains):
    votes = collections.Counter()
    for c in chains:
        if c.get("pred"):
            votes[c["pred"]] += c.get("weight", 1) * (0.5 if c.get("forced") else 1.0)
    return votes


def pooled(specs, recover_tail=False):
    """Count each recorded generation once, including when files were copied between boxes."""
    pool = collections.defaultdict(list)
    seen = {}
    for spec in specs:
        path, _, weight = spec.rpartition(":") if spec.count(":") > (1 if os.name == "nt" and spec[1:2] == ":" else 0) else (spec, "", "")
        weight = float(weight or 1)
        if not 0 < weight < float("inf"):
            raise ValueError("vote weights must be finite and positive")
        with open(path, 'rb') as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    if recover_tail and not ln.endswith(b'\n'):
                        continue
                    raise
                for c in r.get("chains") or [{"pred": r["pred"]}]:
                    identity = c.get("generation") or {k: c.get(k) for k in ("pred", "forced", "text", "think")}
                    key = (r["id"], json.dumps(identity, sort_keys=True))
                    if key in seen:
                        if seen[key] != weight:
                            raise ValueError("the same generation has conflicting vote weights")
                        continue
                    seen[key] = weight
                    pool[r["id"]].append({**c, "weight": weight})
    return pool


def main(out, specs):
    pool = pooled(specs)
    votes = {i: vote(chs) for i, chs in pool.items()}
    ids = [row["id"] for row in csv.DictReader(open(os.path.join(DATA, "sample_submission.csv"), encoding="utf-8"))]
    missing = sum(not votes.get(i) for i in ids)
    if missing:
        raise ValueError(f"refusing export: {missing} cases have no prediction")
    invalid = sum(c.get("pred") not in (None, "A", "B", "C", "D") for i in ids for c in pool[i])
    if invalid:
        raise ValueError(f"refusing export: {invalid} invalid predictions")
    nch = {i: sum(bool(c.get("pred")) for c in pool[i]) for i in ids}
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["id", "label"])
        for i in ids:
            wr.writerow([i, votes[i].most_common(1)[0][0]])
    split = sum(len(votes[i]) > 1 for i in ids)
    print(f"wrote {out}: {len(ids)} ids, missing {sum(not votes[i] for i in ids)}, "
          f"chains/case min {min((nch[i] for i in ids), default=0)} mean {sum(nch.values()) / max(len(ids), 1):.2f}, "
          f"split votes {split}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
