"""Re-score any prediction file, or compare two runs paired on the same rows.

Standard library only. Run from the evidence/ folder.

  python score.py predictions/syn_es_t3000.csv gold/syn_eval.gold.csv
  python score.py predictions/syn_es_t3000.csv gold/syn_eval.gold.csv --base predictions/syn_greedy_t2000.csv
  python score.py --all          # every syn-eval result in the README, in one table

Paired mode prints fixes (base wrong, new right), regressions (base right, new wrong) and, when the gold
file has a `family` column (syn-eval), the net change per family: the quantities our gate G3 uses.
"""
import argparse
import collections
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path, column='label'):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return {r['id']: r[column] for r in rows}, rows


def score(pred_path, gold_path):
    pred, _ = read(pred_path)
    gold, rows = read(gold_path)
    missing = set(gold) - set(pred)
    extra = set(pred) - set(gold)
    correct = sum(pred.get(i) == g for i, g in gold.items())
    return correct, len(gold), missing, extra, rows


def paired(new_path, base_path, gold_path):
    new, _ = read(new_path)
    base, _ = read(base_path)
    gold, rows = read(gold_path)
    fixes = [i for i in gold if base.get(i) != gold[i] and new.get(i) == gold[i]]
    regressions = [i for i in gold if base.get(i) == gold[i] and new.get(i) != gold[i]]
    per_family = collections.Counter()
    if rows and 'family' in rows[0]:
        fam = {r['id']: r['family'] for r in rows}
        for i in fixes:
            per_family[fam[i]] += 1
        for i in regressions:
            per_family[fam[i]] -= 1
    return fixes, regressions, per_family


ALL = [
    # (prediction file, gold file, value quoted in the methodology)
    ('predictions/syn_greedy_t1200.csv', 'gold/syn_eval.gold.csv', 392),
    ('predictions/syn_greedy_t2000.csv', 'gold/syn_eval.gold.csv', 397),
    ('predictions/syn_es_t3000.csv', 'gold/syn_eval.gold.csv', 399),
]
PAIRS = [
    # (new, base, gold, quoted fixes, quoted regressions)
    ('predictions/syn_es_t3000.csv', 'predictions/syn_greedy_t2000.csv', 'gold/syn_eval.gold.csv', 3, 1),
]


def run_all():
    ok = True
    print(f"{'prediction file':48} {'correct':>9}  quoted  match")
    for p, g, quoted in ALL:
        c, n, missing, extra, _ = score(HERE / p, HERE / g)
        good = c == quoted and not missing and not extra
        ok &= good
        print(f'{p:48} {c:>4}/{n:<4}  {quoted:>6}  {"yes" if good else "NO"}')
    print()
    print(f"{'paired comparison (new vs base)':72} fixes regr  quoted  match")
    for new, base, g, qf, qr in PAIRS:
        fixes, regressions, fam = paired(HERE / new, HERE / base, HERE / g)
        good = (len(fixes), len(regressions)) == (qf, qr)
        ok &= good
        label = f'{Path(new).stem} vs {Path(base).stem}'
        worst = f'  worst family {min(fam.values())}' if fam else ''
        print(f'{label:72} {len(fixes):>5} {len(regressions):>4}  {qf}/{qr:<4}  {"yes" if good else "NO"}{worst}')
    print()
    print('ALL QUOTED RESULTS REPRODUCED' if ok else 'MISMATCH: see rows marked NO')
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pred', nargs='?')
    ap.add_argument('gold', nargs='?')
    ap.add_argument('--base', help='second prediction file for a paired comparison')
    ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    if a.all or not a.pred:
        raise SystemExit(0 if run_all() else 1)
    c, n, missing, extra, _ = score(a.pred, a.gold)
    print(f'{c}/{n} correct ({100 * c / n:.2f}%), {len(missing)} ids missing, {len(extra)} unexpected ids')
    if a.base:
        fixes, regressions, fam = paired(a.pred, a.base, a.gold)
        print(f'vs base: {len(fixes)} fixes, {len(regressions)} regressions, net {len(fixes) - len(regressions):+d}')
        for f, v in sorted(fam.items(), key=lambda kv: kv[1]):
            print(f'  {f}: {v:+d}')


if __name__ == '__main__':
    main()
