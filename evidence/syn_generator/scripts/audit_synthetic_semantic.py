"""Independent SEMANTIC audit of rendered synthetic cases (all families except the excluded one).

Reads only the rendered row text (speakers, evidence, chat) and recomputes, per family, which chat
messages the evidence contradicts. It never calls generator internals or uses the stored label to
decide; the label is compared afterwards. A row passes when exactly one message is contradicted, its
speaker letter equals the label, every message is either a recognised family claim or neutral filler,
and no checker hits an ambiguous boundary. Any failure in a family's grammar fails that family.

usage: python -m scripts.audit_synthetic_semantic [n_per_family]
"""
import calendar
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
TM = r'\d{1,2}:\d{2} [AP]M'
DT = r'\d{1,2} [A-Z][a-z]+ \d{4}'
AMB = 'ambiguous'
PROBE = '<<probe>>'  # activity probe: a checker returns False iff its evidence sentence is present
NEUTRAL = {"Can we sort this out quickly?", "Who has the records?", "This is getting confusing.",
           "Thanks for checking, everyone.", "Should we ask the manager?", "Let's keep it short.",
           "Is anyone writing this down?", "Can we go over it once more?", "I just want a clear answer.",
           "Does anyone have more details?", "Who set up this rule anyway?", "Let's not argue about it."}


def mins(text):
    v = dt.datetime.strptime(text, '%I:%M %p')
    return v.hour * 60 + v.minute


def day(text):
    return dt.datetime.strptime(text, '%d %B %Y').date()


def strict_inside(t, lo, hi):
    """True inside, False outside, AMB on a boundary (never certify a boundary reading)."""
    if t in (lo, hi):
        return AMB
    return lo < t < hi


# Each checker: (evidence, speaker_name, text) -> None (not this family's message), False (consistent),
# True (contradicted) or AMB. It is a no-op (always None) when its evidence sentence is absent.

def bus_timetable(ev, who, text):
    m = re.search(r'The route 7 bus left ([^.]+?) every (\d+) minutes from (' + TM + ') to (' + TM + r'), and at no other times\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    stop, every, lo, hi = m[1], int(m[2]), mins(m[3]), mins(m[4])
    if text == f'I waited at {stop} at ' + text.rsplit(' at ', 1)[-1] and text.startswith('I waited'):
        return False
    t = (re.fullmatch(r'I caught the bus at ' + re.escape(stop) + r' at (' + TM + r')\.', text)
         or re.fullmatch(r'At (' + TM + r') I got on the route 7 bus at ' + re.escape(stop) + r'\.', text)
         or re.fullmatch(r'The route 7 bus I took left ' + re.escape(stop) + r' at (' + TM + r')\.', text)
         or re.fullmatch(r'I took the route 7 bus that left ' + re.escape(stop) + r' at (' + TM + r')\.', text))
    if not t:
        return None
    t = mins(t[1])
    return not (lo <= t <= hi and (t - lo) % every == 0)


def timezone(ev, who, text):
    m = re.search(r'The call started at (' + TM + r') (\w+) time and lasted exactly one hour\. (\w+) time was (\d+) hours( 30 minutes)? (ahead of|behind) (\w+) time that day\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    t, a, b = mins(m[1]), m[2], m[3]
    assert m[7] == a
    diff = (int(m[4]) * 60 + (30 if m[5] else 0)) * (1 if m[6] == 'ahead of' else -1)
    if re.fullmatch(rf'I was in {a} at {TM}\.', text):
        return False
    for pattern, expected in ((rf'I joined from {b} at ({TM}) {b} time, right at the start\.', t + diff),
                              (rf'For me in {a} the call ended at ({TM})\.', t + 60),
                              (rf'In {b} it was ({TM}) when the call started\.', t + diff)):
        x = re.fullmatch(pattern, text)
        if x:
            return mins(x[1]) != expected % 1440
    return None


def average(ev, who, text):
    m = re.search(r'Exactly three people sat the ([^.]+?): (\w+), (\w+) and one other person\. The average of the three scores was exactly (\d+)\. (\w+) scored (\d+) and (\w+) scored (\d+)\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    sub, n1, n2, avg = m[1], m[2], m[3], int(m[4])
    assert (m[5], m[7]) == (n1, n2)
    x, y = int(m[6]), int(m[8])
    if text in (f'I was the third person to sit the {sub}.', f'The {sub} was hard.'):
        return False
    s = re.fullmatch(rf'(?:My score on the {sub} was (\d+)|I got (\d+) on the {sub})\.', text)
    if s:
        return int(s[1] or s[2]) != 3 * avg - x - y
    s = re.fullmatch(rf"(\w+)'s score was (\d+)\.", text)
    if s and s[1] in (n1, n2):
        return int(s[2]) != (x if s[1] == n1 else y)
    return None


def queue(ev, who, text):
    m = re.search(r'Exactly four people queued at ([^.]+?) and were served one at a time, in queue order\. (\w+) was directly behind (\w+), (\w+) was last, and (\w+) was directly ahead of (\w+)\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    place, behind, front, last, penult, last2 = m.groups()
    assert last == last2
    order = [front, behind, penult, last]
    assert len(set(order)) == 4
    if text == f'The queue at {place} moved slowly.':
        return False
    words = ['first', 'second', 'third', 'fourth']
    s = (re.fullmatch(r'I was number (\d) in the queue\.', text)
         or re.fullmatch(r'I was served (first|second|third|fourth)\.', text)
         or re.fullmatch(rf'I was served (first|second|third|last) at {re.escape(place)}\.', text))
    if not s:
        return None
    pos = int(s[1]) - 1 if s[1].isdigit() else (3 if s[1] == 'last' else words.index(s[1]))
    return order[pos] != who


def loan_period(ev, who, text):
    m = re.search(r'(\w+) borrowed the ([^.]+?) on (' + DT + r')\. Every loan lasts exactly (\d+) days, and the .+? must be returned on the last day of the loan, which is (\d+) days after the day it was borrowed\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    borrower, item, d0, n = m[1], m[2], day(m[3]), int(m[5])
    assert int(m[4]) == n
    if text == f'Is the {item} in good condition?':
        return False
    s = re.fullmatch(rf"(?:The {item}|{borrower}'s {item}) was due back on ({DT})\.", text)
    if s:
        return day(s[1]) != d0 + dt.timedelta(days=n)
    s = re.fullmatch(rf'I borrowed the {item} on ({DT})\.', text)
    if s:
        return who != borrower or day(s[1]) != d0
    return None


def printer(ev, who, text):
    m = re.search(r'Only one person could use ([^.]+?) at a time\. From (' + TM + ') to (' + TM + r') (\w+) used \1 without a break\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    dev, a, b, user = m[1], mins(m[2]), mins(m[3]), m[4]
    if re.fullmatch(rf'I walked past {re.escape(dev)} at {TM}\.', text):
        return False
    s = re.fullmatch(rf'I (?:was using|used) {re.escape(dev)} at ({TM})\.', text)
    if not s:
        return None
    if who == user:
        return False
    return strict_inside(mins(s[1]), a, b)


def floors(ev, who, text):
    m = re.search(r'The building has floors 0 to (\d+)\. The service lift stopped only at floors (\d+) to (\d+), and that day it was the only lift running\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    top, lo, hi = map(int, m.groups())
    s = re.fullmatch(r'I (?:took the lift to|rode the lift straight up to) floor (\d+)\.', text)
    if s:
        return not lo <= int(s[1]) <= hi
    s = re.fullmatch(r'I (?:took the stairs to floor|was on floor) (\d+)(?: at lunch)?\.', text)
    if s:
        return not 0 <= int(s[1]) <= top
    return None


def recipe_ratio(ev, who, text):
    m = re.search(r'Every batch used exactly (\d+) times as much (\w+) as (\w+), by weight\. The only batch made that day used (\d+) grams of \3\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    k, a, b, base = int(m[1]), m[2], m[3], int(m[4])
    if text == f'I bought the {a}.':
        return False
    for pattern, expected in ((rf'The batch had (\d+) grams of {a}\.', base * k),
                              (rf'Altogether the batch used (\d+) grams of {a} and {b}\.', base * (k + 1)),
                              (rf'I weighed the {a} for the batch: (-?\d+) grams\.', base * k)):
        s = re.fullmatch(pattern, text)
        if s:
            return int(s[1]) != expected
    return None


def relative_date(ev, who, text):
    m = re.search(r'The ([^.]+?) started on the (first|second|third) (\w+) of (\w+) (\d{4}) and ran for exactly (\d+) consecutive days\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    name, ordinal, wd, month, year, n = m[1], m[2], m[3], m[4], int(m[5]), int(m[6])
    mo, w = list(calendar.month_name).index(month), list(calendar.day_name).index(wd)
    hits = [d for d in (dt.date(year, mo, x) for x in range(1, calendar.monthrange(year, mo)[1] + 1)) if d.weekday() == w]
    start = hits[['first', 'second', 'third'].index(ordinal)]
    if text == f'The {name} was crowded.':
        return False
    s = re.fullmatch(rf'I (?:went to|was at) the {name} on ({DT})\.', text)
    if s:
        return not 0 <= (day(s[1]) - start).days < n
    return None


def weight_limit(ev, who, text):
    m = re.search(r'The rowing boat could carry at most (\d+) kg\. On the 10:00 AM trip it carried (\w+) \((\d+) kg\) and (\w+) \((\d+) kg\) and nobody else\'s luggage\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    cap, p0, w0, p1, w1 = int(m[1]), m[2], int(m[3]), m[4], int(m[5])
    if text == 'The lake was calm that morning.':
        return False
    if text == 'I was on the 10:00 AM boat trip.':
        return False if who in (p0, p1) else AMB
    s = re.fullmatch(r'I was on the 10:00 AM boat trip too, and I weigh (\d+) kg\.', text)
    if s:
        return True if who in (p0, p1) else w0 + w1 + int(s[1]) > cap or AMB
    s = re.fullmatch(r'I weigh (\d+) kg, so I waited for the next boat\.', text)
    if s:
        return who in (p0, p1)
    return None


def call_log(ev, who, text):
    m = re.search(r"(\w+)'s phone log lists every call \1 made or received that day\. It shows exactly one call: with (\w+), from (" + TM + ') to (' + TM + r')\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    owner, other, a, b = m[1], m[2], mins(m[3]), mins(m[4])
    if re.fullmatch(rf'I sent {owner} an email at {TM}\.', text):
        return False
    s = re.fullmatch(rf'{owner} was on the phone at ({TM})\.', text)
    if s:
        if mins(s[1]) == a:  # the logged call starts then: on the phone (inclusive start)
            return False
        inside = strict_inside(mins(s[1]), a, b)
        return AMB if inside == AMB else not inside
    if text == f'I spoke to {other} on the phone that day.':
        return False if who == owner else AMB
    s = re.fullmatch(rf'I phoned {owner} at ({TM}) and we talked\.', text)
    if s:
        return who != other
    return None


def lockers(ev, who, text):
    m = re.search(r'Lockers 1 to 4 each had a different colour: locker 1 was (\w+), locker 2 (\w+), locker 3 (\w+) and locker 4 (\w+)\. (\w+) used locker 1, and (\w+) used locker 3\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    cols, u1, u3 = m.groups()[:4], m[5], m[6]
    if text == 'The changing room needs new lights.':
        return False
    s = re.fullmatch(r'My locker was (?:the )?(\w+)(?: one)?\.', text)
    if s:
        if who not in (u1, u3):
            return AMB
        return s[1] != cols[0 if who == u1 else 2]
    if text == 'I used locker 3.':
        return False if who == u3 else AMB
    return None


def transfer_rooms(ev, who, text):
    m = re.search(r'At (' + TM + r') the hall had exactly (\d+) (\w+) and the office had exactly (\d+)\. At (' + TM + r'), (\d+) \3 were moved from the hall to the office\. Nothing else moved in or out of either room until (' + TM + r')\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    t1, hall, obj, office, tm, moved, t2 = mins(m[1]), int(m[2]), m[3], int(m[4]), mins(m[5]), int(m[6]), mins(m[7])
    if text == f'I carried some {obj} later that day.':
        return False
    for pattern, room in ((rf'At ({TM}) the office had (-?\d+) {obj}\.', 'office'),
                          (rf'There were (-?\d+) {obj} in the hall at ({TM})\.', 'hall'),
                          (rf'At ({TM}) I counted (-?\d+) {obj} in the hall\.', 'hall')):
        s = re.fullmatch(pattern, text)
        if s:
            when, count = (mins(s[1]), int(s[2])) if s[1].count(':') else (mins(s[2]), int(s[1]))
            if when == tm or not t1 <= when <= t2:
                return AMB
            after = moved if when > tm else 0
            return count != (office + after if room == 'office' else hall - after)
    return None


def capacity_units(ev, who, text):
    m = re.search(r'The (\w+) could hold at most (\d+) (litres|kilograms)\. It was filled once that morning and never refilled\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    cont, cap, unit = m[1], int(m[2]), m[3]
    small = 'millilitres' if unit == 'litres' else 'grams'
    if text in (f'The {cont} was full when I first saw it.', f'I washed the {cont} afterwards.'):
        return False
    s = re.fullmatch(rf'I (?:poured (\d+) {small} out of the {cont}|emptied the {cont} and got (\d+) {small} out of it)\.', text)
    if s:
        return int(s[1] or s[2]) > cap * 1000
    return None


def membership(ev, who, text):
    m = re.search(r'Everyone in the ([^.]+?) is also in the ([^.]+?)\. (\w+) is in the \1\. (\w+) is not in the \2\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    a, b, inside, outside = m.groups()
    if text == f'The {b} meets on Thursdays.':
        return False
    if text in (f"I'm in the {b}.", f'I joined the {a} last year and I\'m still in it.'):
        return who == outside
    if text in (f"I'm not in the {a}.", f"I've never been in the {b}."):
        return who == inside
    return None


def day_count(ev, who, text):
    m = re.search(r'The ([^.]+?) ran every day from (' + DT + ') to (' + DT + r'), counting both days, with no breaks\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    what, d0, d1 = m[1], day(m[2]), day(m[3])
    if text == f'The {what} was well organised.':
        return False
    s = re.fullmatch(rf'I was there on the last day, ({DT})\.', text)
    if s:
        return day(s[1]) != d1
    s = re.fullmatch(rf'(?:The {what} lasted|Altogether the {what} lasted) (\d+) days(?: in total)?\.', text)
    if s:
        return int(s[1]) != (d1 - d0).days + 1
    s = re.fullmatch(rf'I was at the {what} on ({DT})\.', text)
    if s:
        return not d0 <= day(s[1]) <= d1
    return None


def first_arrival(ev, who, text):
    m = re.search(r'(\w+) unlocked ([^.]+?) at (' + TM + r') and was the first person inside that day\. Nobody was inside \2 before \3\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    opener, place, t = m[1], m[2], mins(m[3])
    if re.fullmatch(rf'I waited outside {re.escape(place)} at {TM}\.', text):
        return False
    s = re.fullmatch(rf'I opened {re.escape(place)} at ({TM})\.', text)
    if s:
        return who != opener or mins(s[1]) != t
    s = re.fullmatch(rf'I was (?:already )?inside {re.escape(place)} at ({TM})\.', text)
    if s:
        return AMB if mins(s[1]) == t else mins(s[1]) < t
    return None


def talk_schedule(ev, who, text):
    m = re.search(r'The seminar had exactly (\d+) talks, one after another\. The first started at (' + TM + r')\. Each talk lasted exactly (\d+) minutes, and there was a (\d+)-minute break between consecutive talks\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    k, t0, length, gap = int(m[1]), mins(m[2]), int(m[3]), int(m[4])
    ords = ['first', 'second', 'third', 'fourth']
    if text == 'The talks were interesting.':
        return False
    s = re.fullmatch(rf'(?:The (\w+) talk began at|I gave the (\w+) talk, which started at) ({TM})\.', text)
    if s:
        i = ords.index(s[1] or s[2])
        return True if i >= k else mins(s[3]) != t0 + i * (length + gap)
    s = re.fullmatch(rf'The last talk finished at ({TM})\.', text)
    if s:
        return mins(s[1]) != t0 + (k - 1) * (length + gap) + length
    return None


def constant_speed(ev, who, text):
    m = re.search(r'(The \w+(?: \w+)?) left at (' + TM + r') and travelled (\d+) km at a constant (\d+) km/h without stopping, then arrived\.', ev)
    if not m:
        return None
    if text == PROBE:
        return False
    veh, t0, dist, v = m[1], mins(m[2]), int(m[3]), int(m[4])
    if (dist * 60) % v:
        return AMB
    t1 = t0 + dist * 60 // v
    low = veh[0].lower() + veh[1:]
    if text == f'{veh} was comfortable.':
        return False
    s = re.fullmatch(rf'(?:{veh} arrived at|I met {low} when it arrived at) ({TM})\.', text)
    if s:
        return mins(s[1]) != t1
    s = re.fullmatch(rf'I was on {low} at ({TM})\.', text)
    if s:
        return strict_inside(mins(s[1]), t0, t1) is not True and AMB
    return None


CHECKERS = [bus_timetable, timezone, average, queue, loan_period, printer, floors, recipe_ratio, relative_date,
            weight_limit, call_log, lockers, transfer_rooms, capacity_units, membership, day_count, first_arrival,
            talk_schedule, constant_speed]


def check_row(row):
    """Return (ok, reason, contradicted_letters) from the rendered row only (label used only to compare)."""
    names = dict(part.split(' = ') for part in row['speakers'].split('; '))
    ev = row['evidence']
    active = [f for f in CHECKERS if f(ev, None, PROBE) is not None]
    if not active:
        return False, 'no family evidence recognised', []
    hits = []
    for line in row['chat'].split('\n'):
        m = re.fullmatch(r'(\d+)\. ([ABCD]): (.+)', line)
        if not m:
            return False, f'bad chat line {line!r}', []
        letter, text = m[2], m[3]
        verdicts = [v for v in (f(ev, names[letter], text) for f in active) if v is not None]
        if not verdicts:
            if text in NEUTRAL:
                continue
            return False, f'unrecognised message {text!r}', []
        if len(verdicts) > 1:
            return False, f'message claimed by two families {text!r}', []
        if verdicts[0] == AMB:
            return False, f'ambiguous message {text!r}', []
        if verdicts[0]:
            hits.append(letter)
    if len(hits) != 1:
        return False, f'{len(hits)} contradicted messages', hits
    if hits[0] != row['label']:
        return False, f'label {row["label"]} but contradicted speaker {hits[0]}', hits
    return True, 'ok', hits


def truthful_row(r, fams):
    """Control: render the families with lie=False everywhere (generator internals unused by the checker)."""
    from synth.gen import NAMES, FILLER
    P = r.sample(NAMES, 8)
    ev, msgs = [], []
    for f in fams:
        _, e, c = f(r, P, lie=False)
        ev += e
        msgs += [(r.randrange(4) if spk is None else spk, text) for spk, text, _ in c]
    msgs += [(r.randrange(4), r.choice(FILLER)) for _ in range(r.randint(1, 5))]
    r.shuffle(msgs)
    return {'speakers': '; '.join(f'{"ABCD"[i]} = {P[i]}' for i in range(4)), 'evidence': ' '.join(ev),
            'chat': chr(10).join(f'{i}. {"ABCD"[s]}: {t}' for i, (s, t) in enumerate(msgs, 1)), 'label': None}


def audit(n=1000, seed=20261114):
    from synth.gen import FAMILIES, make_case  # generator used only to RENDER rows
    partition = json.loads((ROOT / 'runs/synthetic_audit_v4_partitions.json').read_text())
    families = {f.__name__: f for f in FAMILIES}
    parts = partition['effective_partitions']
    r = random.Random(seed)
    report = {}

    def run(key, make, expect_hits):
        fails = {}
        for i in range(n):
            row = make(i)
            ok, reason, hits = check_row(row)
            if expect_hits == 0:
                ok = reason == '0 contradicted messages'
            if not ok:
                fails.setdefault(' '.join(reason.split(' ')[:2]), []).append(reason)
        report[key] = {'rows': n, 'failures': sum(map(len, fails.values())),
                       'examples': {k: v[:2] for k, v in fails.items()}}

    for name in sorted(x for p_ in parts.values() for x in p_):
        f = families[name]
        run(name, lambda i: make_case(r, f'AU{i:05d}', [f]), 1)
        run(name + ':truthful', lambda i: truthful_row(r, [f]), 0)
    for pname, fams in parts.items():  # composed cases stay inside one partition
        run(pname + ':pairs', lambda i: make_case(r, f'AP{i:05d}', [families[x] for x in r.sample(fams, 2)]), 1)
        run(pname + ':pairs_truthful', lambda i: truthful_row(r, [families[x] for x in r.sample(fams, 2)]), 0)
    return report


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    report = audit(n)
    sha = lambda q: hashlib.sha256((ROOT / q).read_bytes()).hexdigest()
    bad = {k: v for k, v in report.items() if v['failures']}
    out = {'n_per_check': n, 'seed': 20261114, 'checks': report,
           'generator_sha256': sha('synth/gen.py'), 'verifier_sha256': sha('scripts/audit_synthetic_semantic.py'),
           'partitions_sha256': sha('runs/synthetic_audit_v4_partitions.json'),
           'semantic_gold_certified': not bad,
           'scope': 'text-level recomputation of the contradicted speaker from rendered rows; single-family, '
                    'same-partition pairs, and all-truthful controls; boundary readings counted as failures'}
    (ROOT / 'runs/synthetic_semantic_audit_v1.json').write_text(json.dumps(out, indent=1))
    print('CERTIFIED' if not bad else 'FAILED', {k: (v['failures'], v['examples']) for k, v in bad.items()})


if __name__ == '__main__':
    main()
