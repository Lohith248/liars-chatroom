"""Offline inference entry point. Only this module reads inference inputs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

from liars.config import ROOT, configure, fingerprint, verify_model
from liars.data import load
from liars.combine import pooled, vote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--config', default=str(ROOT / 'configs/final.json'))
    parser.add_argument('--shard', default='', help='optional zero-based i/n; incomplete export fails')
    args = parser.parse_args()
    started = time.monotonic()
    input_path, output = Path(args.input).resolve(), Path(args.output).resolve()
    if input_path == output:
        parser.error('input and output must be different files')
    config = configure(args.config)
    digest, identity = fingerprint(hashlib.sha256(input_path.read_bytes()).hexdigest(), config)
    cases = load(path=input_path)
    ids = [case['id'] for case in cases]
    if any(not cid for cid in ids) or len(set(ids)) != len(ids):
        raise ValueError('input IDs must be nonempty and unique')
    for case in cases:
        if not case['msgs'] or len({number for number, _, _ in case['msgs']}) != len(case['msgs']):
            raise ValueError('each input needs chat messages with unique message numbers')
        if any(sender not in 'ABCD' for sender in case['names']):
            raise ValueError('speaker keys must be A, B, C or D')
    selected, tag = cases, 'all'
    if args.shard:
        index, count = map(int, args.shard.split('/'))
        if not 0 <= index < count:
            raise ValueError('shard must satisfy 0 <= i < n')
        selected, tag = cases[index::count], f's{index}of{count}'
    state = Path(str(output) + '.state') / digest
    state.mkdir(parents=True, exist_ok=True)
    (state / 'manifest.json').write_text(json.dumps(identity, indent=2) + '\n', encoding='utf-8')
    pool = pooled([str(path) for path in sorted(state.glob('*.jsonl'))], recover_tail=True)

    def needs(chains):
        answered = sum(chain.get('pred') in ('A', 'B', 'C', 'D') for chain in chains)
        votes = vote(chains).most_common(2)
        return answered < config['min_chains'] or (answered < config['max_chains']
                and len(votes) > 1 and votes[0][1] - votes[1][1] < 2)

    todo = [case for case in selected if needs(pool[case['id']])]
    print(f"shard {args.shard or 'all'}: {len(selected)} cases, {len(todo)} need chains", flush=True)
    limit = config.get('time_limit_seconds')
    if todo:
        try:
            infer(config, todo, pool, state, tag, started, limit)
        except Exception:  # noqa: BLE001
            if not limit:
                raise
            # time-budgeted kit: never end without a predictions file; whatever was answered is kept below
            import traceback
            traceback.print_exc()
            print('KIT ERROR: inference stopped early (see traceback above); exporting every row anyway', flush=True)
        pool = pooled([str(path) for path in sorted(state.glob('*.jsonl'))], recover_tail=True)
    if any(chain.get('pred') not in (None, 'A', 'B', 'C', 'D')
           for cid in ids for chain in pool[cid]):
        raise ValueError('invalid prediction in resume state')
    missing = sum(not vote(pool[cid]) for cid in ids)
    fallback = None
    if missing and limit:  # time-budgeted kit: every row must get a label; unanswered rows take the commonest label
        counts = vote([chain for cid in ids for chain in pool[cid]])
        fallback = counts.most_common(1)[0][0] if counts else 'A'
        print(f'time guard: {missing} unanswered rows get fallback label {fallback}', flush=True)
    elif missing:
        raise RuntimeError(f'export refused: {missing} cases unanswered; previous output preserved')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', newline='', encoding='utf-8', dir=output.parent,
                                         prefix=output.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(['id', 'label'])
            writer.writerows((cid, vote(pool[cid]).most_common(1)[0][0] if vote(pool[cid]) else fallback)
                             for cid in ids)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()
    summary = {'rows': len(ids), 'state_key': digest, 'wall_seconds': time.monotonic() - started,
               'forced_chains': sum(bool(chain.get('forced')) for cid in ids for chain in pool[cid]),
               'unanswered': missing, 'pending': sum(needs(pool[cid]) for cid in ids),
               'completion_tokens': sum(chain.get('tok', 0) for cid in ids for chain in pool[cid]),
               'prompt_tokens': sum(chain.get('prompt_tok', 0) for cid in ids for chain in pool[cid])}
    (state / f'summary.{time.time_ns()}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)
    print('wrote', output, flush=True)


def infer(config, todo, pool, state, tag, started, limit):
    servers, par = 1, config['parallel']
    if config.get('autostart'):  # start the bundled servers first; verification below then checks every one
        from liars.kit import autostart
        urls = autostart(config, str(state))
        os.environ['LIARS_URLS'] = ','.join(urls)
        servers, par = len(urls), getattr(autostart, 'parallel', par)
        verify_model({**config, 'urls': urls})
    else:
        verify_model(config)
    from liars.run import run
    from liars import llm
    llm.URLS = os.environ['LIARS_URLS'].split(',')
    for case in todo:
        case['seed'] = 1 + len(pool[case['id']])
    out_path = str(state / f'{tag}.{time.time_ns()}.jsonl')
    if limit:
        from liars.kit import run_budgeted
        deadline = started + limit - config.get('reserve_seconds', 600)
        run_budgeted(todo, out_path, par * servers, llm.solve, deadline, config['think_cap'],
                     floor_below=config.get('floor_below', 0), floor_cap=config.get('floor_cap', 350))
    else:
        run(todo, out_path, par * servers)


if __name__ == '__main__':
    main()
