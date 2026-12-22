"""L0: family-agnostic normaliser. Adds exact values inline so the model never does clock/calendar lookups.

  "1:10 PM"       -> "1:10 PM [13:10]"
  "noon"          -> "noon [12:00]"
  "7 April 2026"  -> "7 April 2026 [Tuesday]"

Level 2 (E3, opt-in via config "l0": 2) also writes exact derived values next to the text they come from:
  "from 1:00 PM [13:00] to 4:45 PM [16:45]"  -> "... 4:45 PM [16:45; 3 h 45 min after 13:00]"
  "at 2:10 PM [14:10] for 40 minutes"        -> "... for 40 minutes [until 14:50]"
  "20 minutes after 9:50 AM [09:50]"         -> "... [09:50; +20 min = 10:10]"
  "from 3 March 2026 [..] to 9 March 2026 [..]" -> "... [6 days after 3 March 2026]"
  "10 days after 3 March 2026 [Tuesday]"     -> "... [Tuesday; +10 days = 13 March 2026, Friday]"
and timeline() lists the evidence clock times in order. Nothing is inferred about who is lying.
"""
import datetime as dt
import re

MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}
TIME = re.compile(r"\b(\d{1,2}):(\d{2})\s?([AP])\.?M\b(?! \[)", re.I)
WORD_TIME = re.compile(r"\b(noon|midday|midnight)\b(?! \[)", re.I)
DATE = re.compile(r"\b(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4})\b(?! \[)")


def _t(m):
    h, mi, ap = int(m[1]), int(m[2]), m[3].upper()
    h = h % 12 + (12 if ap == "P" else 0)
    return f"{m[0]} [{h:02d}:{mi:02d}]"


def _d(m):
    try:
        return f"{m[0]} [{dt.date(int(m[3]), MONTHS[m[2]], int(m[1])).strftime('%A')}]"
    except ValueError:
        return m[0]


def annotate(text):
    text = TIME.sub(_t, text)
    text = WORD_TIME.sub(lambda m: f"{m[0]} [{'00:00' if m[1].lower() == 'midnight' else '12:00'}]", text)
    return DATE.sub(_d, text)


NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
       "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
       "forty-five": 45, "ninety": 90}
N = r"(\d+|" + "|".join(sorted(NUM, key=len, reverse=True)) + r")"
AT = r"\d{1,2}:\d{2}\s?[AP]\.?M \[(\d\d):(\d\d)\]"
DT = r"(\d{1,2}) (" + "|".join(MONTHS) + r") (\d{4}) \[\w+\]"
RANGE = re.compile(r"\b(from|between) " + AT + r" (to|and|until|till) " + AT, re.I)
DUR = re.compile(r"\bfor " + N + r" (minute|hour)s?(?:,? (?:and )?" + N + r" minutes?)?\b(?! \[)", re.I)
START = re.compile(AT)


def _for_sentence(s):
    """'from T: X for D1, then Y for D2' -> cumulative 'until' times. One duration needs its start within 40
    characters (no other clock time between); several need an explicit 'then' chain. Otherwise nothing."""
    start = START.search(s)
    if not start or len(START.findall(s)) != 1 or "[until " in s:
        return s
    durs = [m for m in DUR.finditer(s) if m.start() > start.end()]
    if not durs or (len(durs) == 1 and durs[0].start() - start.end() > 40) or (len(durs) > 1 and " then " not in s):
        return s
    t, out, pos = int(start[1]) * 60 + int(start[2]), [], 0
    for m in durs:
        t += _n(m[1]) * (60 if m[2].lower() == "hour" else 1) + (_n(m[3]) if m[3] else 0)
        if t >= 1440:
            return s
        out.append(s[pos:m.end()] + f" [until {_hm(t)}]")
        pos = m.end()
    return "".join(out) + s[pos:]
OFFSET = re.compile(r"\b" + N + r" (minute|hour)s? (after|before|later than|earlier than) " + AT, re.I)
DRANGE = re.compile(r"\bfrom " + DT + r" (to|until|till|through) " + DT, re.I)
DOFF = re.compile(r"\b" + N + r" (day|week)s? (after|before) " + DT, re.I)


def _n(x):
    return int(x) if x.isdigit() else NUM[x.lower()]


def _hm(m):
    return f"{m // 60 % 24:02d}:{m % 60:02d}"


def _dur(m):
    h, mi = divmod(m, 60)
    return " ".join(x for x in (f"{h} h" if h else "", f"{mi} min" if mi or not h else "") if x)


def _close(text, end):
    """Insert a derived note inside the bracket that ends at index end-1 ("[16:45]" -> "[16:45; note]")."""
    return lambda note: text[:end - 1] + "; " + note + "]" + text[end:]


def _apply(pattern, text, note):
    out, pos = [], 0
    for m in pattern.finditer(text):
        add = note(m)
        if add is None or "; " in text[m.end() - 8:m.end()]:
            continue
        out.append(text[pos:m.end() - 1] + "; " + add + "]")
        pos = m.end()
    return "".join(out) + text[pos:]


def _date(d, mo, y):
    return dt.date(int(y), MONTHS[mo.capitalize()], int(d))


def derive(text):
    """Level-2 L0 on already-annotated text. Idempotent; exact arithmetic only."""
    def rng(m):
        a, b = int(m[2]) * 60 + int(m[3]), int(m[5]) * 60 + int(m[6])
        return None if b < a else f"{_dur(b - a)} after {m[2]}:{m[3]}"
    text = _apply(RANGE, text, rng)

    def off(m):
        k = _n(m[1]) * (60 if m[2].lower() == "hour" else 1)
        t = int(m[4]) * 60 + int(m[5]) + (k if m[3].lower().startswith(("after", "later")) else -k)
        return None if not 0 <= t < 1440 else f"{'+' if t > int(m[4]) * 60 + int(m[5]) else '-'}{_dur(k)} = {_hm(t)}"
    text = _apply(OFFSET, text, off)

    text = "".join(_for_sentence(part) for part in re.split(r"(?<=\.)(\s+)", text))

    def dr(m):
        try:
            a, b = _date(m[1], m[2], m[3]), _date(m[5], m[6], m[7])
        except (ValueError, KeyError):
            return None
        return None if b < a else f"{(b - a).days} days after {m[1]} {m[2]} {m[3]}"
    text = _apply(DRANGE, text, dr)

    def do(m):
        try:
            k = _n(m[1]) * (7 if m[2].lower() == "week" else 1)
            d = _date(m[4], m[5], m[6]) + dt.timedelta(days=k if m[3].lower() == "after" else -k)
        except (ValueError, KeyError, OverflowError):
            return None
        return f"{'+' if m[3].lower() == 'after' else '-'}{k} days = {d.day} {d.strftime('%B %Y')}, {d.strftime('%A')}"
    return _apply(DOFF, text, do)


def timeline(annotated_evidence):
    times = sorted({(int(h), int(mi)) for h, mi in re.findall(r"\[(\d\d):(\d\d)[;\]]", annotated_evidence)})
    return ", ".join(f"{h:02d}:{mi:02d}" for h, mi in times) if len(times) >= 2 else ""


def annotate_level(text, level):
    text = annotate(text)
    return derive(text) if level >= 2 else text


if __name__ == "__main__":
    s = annotate("At 1:10 PM on 7 April 2026, before noon, 12:05 AM.")
    assert s == "At 1:10 PM [13:10] on 7 April 2026 [Tuesday], before noon [12:00], 12:05 AM [00:05].", s
    assert annotate(s) == s  # idempotent
    e = annotate_level("The room was booked from 1:00 PM to 4:45 PM. Nobody could enter between 9:20 AM and 12:20 PM.", 2)
    assert e == ("The room was booked from 1:00 PM [13:00] to 4:45 PM [16:45; 3 h 45 min after 13:00]. Nobody could enter "
                 "between 9:20 AM [09:20] and 12:20 PM [12:20; 3 h after 09:20]."), e
    assert derive(e) == e and timeline(e) == "09:20, 12:20, 13:00, 16:45", timeline(e)
    c = annotate_level("I used it at 2:10 PM for 40 minutes. I left 20 minutes after 9:50 AM.", 2)
    assert c == ("I used it at 2:10 PM [14:10] for 40 minutes [until 14:50]. I left 20 minutes after 9:50 AM "
                 "[09:50; +20 min = 10:10]."), c
    assert derive(c) == c
    b = annotate_level("Room 4 was booked without gaps from 10:10 AM, first by finance for 1 hour 15 minutes, then by "
                       "sales for 45 minutes, then by HR for 2 hours.", 2)
    assert b == ("Room 4 was booked without gaps from 10:10 AM [10:10], first by finance for 1 hour 15 minutes "
                 "[until 11:25], then by sales for 45 minutes [until 12:10], then by HR for 2 hours [until 14:10]."), b
    assert derive(b) == b
    u = "The lift ran for 2 hours. At 3:00 PM the line, which had stood still all day and was long, opened for 30 minutes."
    assert annotate_level(u, 2) == annotate(u)  # duration not tied to the start within 40 characters
    assert annotate_level("At 9:00 AM Ana spoke for 20 minutes and Bo for 10 minutes.", 2).count("until") == 0  # no 'then'
    d = annotate_level("It ran from 3 March 2026 to 9 March 2026. The fee is due 10 days after 3 March 2026.", 2)
    assert d == ("It ran from 3 March 2026 [Tuesday] to 9 March 2026 [Monday; 6 days after 3 March 2026]. The fee is "
                 "due 10 days after 3 March 2026 [Tuesday; +10 days = 13 March 2026, Friday]."), d
    assert derive(d) == d
    assert annotate_level("from 11:00 PM to 1:00 AM", 2) == "from 11:00 PM [23:00] to 1:00 AM [01:00]"  # no wrap guess
    assert annotate_level("from 1:00 PM to 4:45 PM", 1) == "from 1:00 PM [13:00] to 4:45 PM [16:45]"
    print("l0 ok")
