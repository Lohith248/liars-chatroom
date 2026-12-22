"""Build the frozen syn-eval cohort: eval-partition families only, every row re-verified by the semantic audit.

usage: python -m scripts.build_syn_eval [per_family=40] [pairs=80] [eval|train]
Writes runs/syn_<part>.csv (no label/family columns), runs/syn_<part>.csv.gold.csv (id,label,family).
The train partition (E5 trace pool) uses its own seed and ID prefix ST; it never shares families with eval.
"""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

from synth.gen import FAMILIES, make_case
from scripts.audit_synthetic_semantic import check_row

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261114_2


def build(per_family=40, pairs=80, part='eval'):
    audit = json.loads((ROOT / 'runs/synthetic_semantic_audit_v1.json').read_text())
    assert audit['semantic_gold_certified'], 'semantic audit not certified'
    gen_sha = hashlib.sha256((ROOT / 'synth/gen.py').read_bytes()).hexdigest()
    assert audit['generator_sha256'] == gen_sha, 'generator changed since the audit'
    names = json.loads((ROOT / 'runs/synthetic_audit_v4_partitions.json').read_text())[
        'effective_partitions'][f'synthetic_{part}_families']
    fams = {f.__name__: f for f in FAMILIES}
    r = random.Random(SEED if part == 'eval' else SEED + 1)
    plan = [[n] for n in sorted(names) for _ in range(per_family)] + [r.sample(sorted(names), 2) for _ in range(pairs)]
    rows = []
    for i, combo in enumerate(plan):
        row = make_case(r, f"{'SE' if part == 'eval' else 'ST'}{i:05d}", [fams[n] for n in combo])
        ok, why, _ = check_row(row)
        assert ok, (row['id'], why)  # certified grammar: any failure is a defect, never filtered away
        rows.append(row)
    r.shuffle(rows)
    return rows


def main():
    part = sys.argv[3] if len(sys.argv) > 3 else 'eval'
    rows = build(*[int(x) for x in sys.argv[1:3]], part=part)
    out = ROOT / f'runs/syn_{part}.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'scenario', 'speakers', 'evidence', 'chat'])
        w.writeheader()
        w.writerows({k: x[k] for k in w.fieldnames} for x in rows)
    with open(str(out) + '.gold.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'label', 'family'])
        w.writeheader()
        w.writerows({k: x[k] for k in w.fieldnames} for x in rows)
    for p in (out, Path(str(out) + '.gold.csv')):
        print(p.name, len(rows), hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
