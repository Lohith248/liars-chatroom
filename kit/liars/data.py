"""Case loading and parsing (stdlib only, so it runs on the GPU boxes too).

Compliance (rules 10e): only predict.py may pass split="test". Everything else uses train.
"""
import csv
import os
import re

DATA = os.environ.get("LIARS_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
LINE = re.compile(r"^(\d+)\.\s*([ABCD]):\s?(.*)$")


def parse(row):
    msgs = []
    for ln in row["chat"].splitlines():
        m = LINE.match(ln.strip())
        if m:
            msgs.append((int(m[1]), m[2], m[3]))
        elif re.match(r'^\d+\.\s*', ln.strip()):
            raise ValueError('numbered chat messages require an A/B/C/D sender')
        elif msgs and ln.strip():  # wrapped line: glue to previous message
            n, s, t = msgs[-1]
            msgs[-1] = (n, s, t + " " + ln.strip())
    names = dict(p.split(" = ", 1) for p in row["speakers"].split("; "))
    if set(names) != set('ABCD') or len(row['speakers'].split('; ')) != 4 or not all(names.values()):
        raise ValueError('speaker table requires exactly four unique A/B/C/D names')
    return {**row, "msgs": msgs, "names": names}


def load(split="train", path=None):
    with open(path or os.path.join(DATA, f"{split}.csv"), encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        required = {"id", "scenario", "speakers", "evidence", "chat"}
        if not required <= set(rows.fieldnames or []):
            raise ValueError("CSV requires id, scenario, speakers, evidence and chat columns")
        cases = []
        for row in rows:
            if any(row[key] is None for key in required) or None in row:
                raise ValueError("CSV row has missing or extra fields")
            cases.append(parse(row))
        return cases


# Family tags for TRAIN reporting only (derived from train.csv, see eda/census.py). Never used for prediction.
FAMILIES = [
    ("resource-dependency", r"only while|could be lit only|could run only|shut off|was off from"),
    ("vehicle-away", r"did not return before|unless the .* was at"),
    ("opening-days", r"was a (Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"),
    ("exit-log", r"shows exactly \w+ (exits|entries)"),
    ("left-came-back", r"left the [\w ]+ at .*came back"),
    ("attendance", r"attendance sheet|Everyone on the list"),
    ("rota", r"rota exactly|following this rota|exactly one person worked"),
    ("event-duration", r"(began|started) at .* (lasted|ran for) exactly"),
    ("count-invariant", r"held exactly \w+ [\w ]+,? (from|and no)|[Ff]rom .* held exactly|No [\w ]+ was added or removed"),
    ("ownership", r"sold it to|sold the|Nobody else owned"),
    ("booking", r"booked|During each booking"),
    ("only-these-people", r"[Oo]nly \w+ and \w+ were at|[Nn]obody else was at"),
    ("role-lookup", r"was the only [\w-]+ on duty"),
    ("arrival-order", r"first arrived"),
    ("keypad", r"code \d+"),
    ("tank-level", r"litres|kilograms|bags at|per hour"),
    ("sealed", r"stayed sealed from|without breaking the seal"),
    ("badge-door", r"scanning their own|opened only for|inactive before"),
    ("custody", r"held it|handed it to|Only one person held"),
    ("object-location", r"stayed in the .* from"),
    ("travel-time", r"every route from"),
    ("speed", r"km/h"),
    ("tickets", r"% of|Exactly half of"),
    ("birthdates", r"was born on"),
    ("vpn", r"VPN"),
    ("capacity", r"at most \w+ passengers|seating exactly|shared (one|the other)"),
    ("share-out", r"was cut into|pieces|slices|metres"),
    ("no-entry", r"Nobody could (enter|be inside|use)"),
    ("single-entry", r"(went|walked) into the"),
    ("stayed-in-room", r"stayed in the [\w ]+\.|separate rooms"),
]
FAMILY_NAMES = [f for f, _ in FAMILIES]


def families(case):
    return [n for n, rx in FAMILIES if re.search(rx, case["evidence"])] or ["untagged"]


def primary_family(case):
    return families(case)[0]
