"""Code-only synthetic case generator (no model involved; rule 10c).

Families here are NEW kinds of reasoning invented for training breadth (not copied from train families
and never informed by test.csv). Each family function returns evidence sentences plus claims; the
framework adds filler, uncheckable claims and composition (two families in one case, one liar).

usage: python -m synth.gen <n_cases> <out.csv> [seed]
"""
import csv
import datetime as dt
import random
import sys

NAMES = ("Aarav Abebe Ada Aiko Amara Anil Ari Asha Ayla Bea Bilal Bo Cai Carlos Chen Chloe Dara Dev Diego Elif "
         "Ella Emeka Erik Esra Farid Femi Gita Hana Hugo Ines Ivo Jae Jana Jin Joao Kai Kemal Kiri Lars Lea Leila "
         "Lin Luca Maya Mei Milan Mira Nadia Nia Nils Obi Olga Omar Pablo Pia Quinn Rafa Rana Rui Saba Sami Sol "
         "Tara Teo Tess Theo Uma Vera Vik Wren Xia Yara Yusuf Zara Zoe").split()
FILLER = ["Can we sort this out quickly?", "Who has the records?", "This is getting confusing.",
          "Thanks for checking, everyone.", "Should we ask the manager?", "Let's keep it short.",
          "Is anyone writing this down?", "Can we go over it once more?", "I just want a clear answer.",
          "Does anyone have more details?", "Who set up this rule anyway?", "Let's not argue about it."]


def T(m):  # minutes since midnight -> "1:05 PM"
    h, mi = divmod(m % 1440, 60)
    return f"{(h % 12) or 12}:{mi:02d} {'AM' if h < 12 else 'PM'}"


def D(d):
    return f"{d.day} {d.strftime('%B %Y')}"


def pick_time(r, lo=7 * 60, hi=20 * 60, step=5):
    return r.randrange(lo // step, hi // step) * step


def other(r, lo, hi, avoid_lo, avoid_hi, step=5):
    """a time in [lo,hi] outside [avoid_lo, avoid_hi]"""
    while True:
        t = pick_time(r, lo, hi, step)
        if not avoid_lo <= t <= avoid_hi:
            return t


def C(spk, text, lie=False):
    return (spk, text, lie)


# ---------------------------------------------------------------- families
# each: fam(r, P, lie) -> (scenario, [evidence sentences], [claims]); P = 4 speaker names + extras.
# spk is an index 0..3 into the speakers, or None (framework picks a random speaker).

def bus_timetable(r, P, lie):
    start, every = r.choice([6 * 60, 6 * 60 + 15, 7 * 60]), r.choice([12, 15, 20, 30])
    stop = r.choice(["Elm Street", "the library", "the market", "the river gate"])
    ev = [f"The route 7 bus left {stop} every {every} minutes from {T(start)} to {T(start + every * 30)}, "
          f"and at no other times."]
    good = [start + every * r.randrange(1, 25) for _ in range(3)]
    cl = [C(None, r.choice(["I caught the bus at {stop} at {t}.", "At {t} I got on the route 7 bus at {stop}.",
                            "The route 7 bus I took left {stop} at {t}."]).format(stop=stop, t=T(t))) for t in good]
    if lie:
        t = start + every * r.randrange(1, 25) + r.choice([5, 10]) % every or 5
        cl.append(C(None, f"I took the route 7 bus that left {stop} at {T(t)}.", True))
    cl.append(C(None, f"I waited at {stop} at {T(pick_time(r))}."))
    return f"Commuters disagree about which buses they caught at {stop}.", ev, cl


def battery(r, P, lie):
    dev = r.choice(["the drone", "the tablet", "the speaker", "the torch"])
    t0, start, rate = pick_time(r, 7 * 60, 10 * 60), r.choice([100, 90, 80]), r.choice([5, 10, 15, 20])
    ev = [f"{dev.capitalize()} was at {start}% charge at {T(t0)}. From then on it lost exactly {rate} percentage points "
          f"every hour and was never charged that day."]
    cl = []
    for _ in range(2):
        h = r.randrange(1, start // rate)
        cl.append(C(None, r.choice(["At {t} {d} showed {p}%.", "{D} read {p}% at {t}."]).format(
            t=T(t0 + 60 * h), d=dev, D=dev.capitalize(), p=start - rate * h)))
    if lie:
        h = r.randrange(1, start // rate)
        p = start - rate * h + r.choice([-2, 2, 1]) * rate
        if r.random() < .3:
            p = min(100, start + rate)
        cl.append(C(None, f"I checked {dev} at {T(t0 + 60 * h)} and it showed {p}%.", True))
    cl.append(C(None, f"I used {dev} at {T(t0 + 30)}."))
    return f"Housemates argue about the battery level of {dev}.", ev, cl


def timezone(r, P, lie):
    cities = [("Lisbon", 0), ("Cairo", 2), ("Dubai", 4), ("Delhi", 5.5), ("Tokyo", 9), ("Sydney", 10)]
    (a, oa), (b, ob) = r.sample(cities, 2)
    diff = int((ob - oa) * 60)
    t = r.choice([9, 10, 11, 14, 15, 16]) * 60
    ev = [f"The call started at {T(t)} {a} time and lasted exactly one hour. {b} time was "
          f"{abs(diff) // 60} hours{' 30 minutes' if abs(diff) % 60 else ''} {'ahead of' if diff > 0 else 'behind'} {a} time that day."]
    cl = [C(None, f"I joined from {b} at {T(t + diff)} {b} time, right at the start."),
          C(None, f"For me in {a} the call ended at {T(t + 60)}.")]
    if lie:
        cl.append(C(None, f"In {b} it was {T(t + diff + r.choice([-60, 60, 120]))} when the call started.", True))
    cl.append(C(None, f"I was in {a} at {T(t - 120)}."))
    return f"Colleagues in {a} and {b} disagree about the call times.", ev, cl


def average(r, P, lie):
    sub = r.choice(["quiz", "test", "practice exam"])
    x, y = r.randrange(50, 95), r.randrange(50, 95)
    z = r.randrange(50, 95)
    while (x + y + z) % 3:
        z += 1
    avg = (x + y + z) // 3
    n1, n2 = P[4], P[5]
    ev = [f"Exactly three people sat the {sub}: {n1}, {n2} and one other person. The average of the three scores was exactly {avg}. "
          f"{n1} scored {x} and {n2} scored {y}."]
    who = r.randrange(4)
    cl = [C(who, f"I was the third person to sit the {sub}.")]
    cl.append(C(who, f"My score on the {sub} was {z}.") if not lie else C(who, f"I got {z + r.choice([-5, 5, 10])} on the {sub}.", True))
    cl.append(C(None, f"{n1}'s score was {x}."))
    cl.append(C(None, f"The {sub} was hard."))
    return f"Students compare their {sub} scores.", ev, cl


def queue(r, P, lie):
    order = r.sample(P[:4], 4)
    place = r.choice(["the ticket desk", "the bakery", "the passport counter"])
    ev = [f"Exactly four people queued at {place} and were served one at a time, in queue order. "
          f"{order[1]} was directly behind {order[0]}, {order[3]} was last, and {order[2]} was directly ahead of {order[3]}."]
    cl = []
    for i in r.sample(range(4), 2):
        cl.append(C(P.index(order[i]), r.choice(["I was number {k} in the queue.", "I was served {o}."]).format(
            k=i + 1, o=["first", "second", "third", "fourth"][i])))
    if lie:
        i = r.randrange(4)
        j = r.choice([k for k in range(4) if k != i])
        cl.append(C(P.index(order[i]), f"I was served {['first', 'second', 'third', 'last'][j]} at {place}.", True))
    cl.append(C(None, f"The queue at {place} moved slowly."))
    return f"Customers argue about the queue at {place}.", ev, cl


def loan_period(r, P, lie):
    item, days = r.choice([("library book", 14), ("projector", 3), ("tent", 7), ("camera", 5)])
    d0 = dt.date(2026, r.randrange(1, 13), r.randrange(1, 20))
    who = r.randrange(4)
    ev = [f"{P[who]} borrowed the {item} on {D(d0)}. Every loan lasts exactly {days} days, and the {item} must be returned "
          f"on the last day of the loan, which is {days} days after the day it was borrowed."]
    due = d0 + dt.timedelta(days=days)
    cl = [C(None, f"The {item} was due back on {D(due)}."), C(who, f"I borrowed the {item} on {D(d0)}.")]
    if lie:
        cl.append(C(r.choice([x for x in range(4) if x != who]),
                    f"{P[who]}'s {item} was due back on {D(due + dt.timedelta(days=r.choice([-2, -1, 1, 2])))}.", True))
    cl.append(C(None, f"Is the {item} in good condition?"))
    return f"Friends argue about when the {item} was due back.", ev, cl


def printer(r, P, lie):
    dev = r.choice(["the printer", "the 3D printer", "the laser cutter", "the oven"])
    a, b = pick_time(r, 9 * 60, 15 * 60), 0
    b = a + r.choice([30, 45, 60, 90])
    who = r.randrange(4)
    ev = [f"Only one person could use {dev} at a time. From {T(a)} to {T(b)} {P[who]} used {dev} without a break."]
    cl = [C(who, f"I was using {dev} at {T(r.randrange(a, b, 5))}."),
          C(None, f"I used {dev} at {T(other(r, 7 * 60, 19 * 60, a - 5, b + 5))}.")]
    if lie:
        cl.append(C(r.choice([x for x in range(4) if x != who]), f"I used {dev} at {T(r.randrange(a + 5, b, 5))}.", True))
    cl.append(C(None, f"I walked past {dev} at {T(r.randrange(a, b, 5))}."))
    return f"Coworkers argue about who used {dev}.", ev, cl


def floors(r, P, lie):
    lo, hi = r.choice([(1, 4), (2, 6), (0, 3)])
    top = hi + r.choice([2, 3, 4])
    ev = [f"The building has floors 0 to {top}. The service lift stopped only at floors {lo} to {hi}, and that day "
          f"it was the only lift running."]
    cl = [C(None, f"I took the lift to floor {r.randint(lo, hi)}."), C(None, f"I took the stairs to floor {top}.")]
    if lie:
        cl.append(C(None, f"I rode the lift straight up to floor {r.randint(hi + 1, top)}.", True))
    cl.append(C(None, f"I was on floor {r.randint(0, top)} at lunch."))
    return "Office staff argue about who used the service lift.", ev, cl


def recipe_ratio(r, P, lie):
    a, b = r.choice([("flour", "sugar"), ("rice", "water"), ("sand", "cement")])
    k, base = r.choice([2, 3, 4]), r.choice([100, 150, 200, 250])
    ev = [f"Every batch used exactly {k} times as much {a} as {b}, by weight. The only batch made that day used {base} grams of {b}."]
    cl = [C(None, f"The batch had {base * k} grams of {a}."), C(None, f"Altogether the batch used {base * (k + 1)} grams of {a} and {b}.")]
    if lie:
        cl.append(C(None, f"I weighed the {a} for the batch: {base * k + r.choice([-50, 50, base])} grams.", True))
    cl.append(C(None, f"I bought the {a}."))
    return f"Cooks argue about how much {a} went into the batch.", ev, cl


def relative_date(r, P, lie):
    y, mo = 2026, r.randrange(1, 13)
    wd = r.randrange(7)
    n = r.choice([1, 2, 3])
    d = dt.date(y, mo, 1)
    while d.weekday() != wd:
        d += dt.timedelta(days=1)
    d += dt.timedelta(weeks=n - 1)
    days = r.choice([2, 3])
    ev_name = r.choice(["book fair", "street festival", "chess open"])
    ev = [f"The {ev_name} started on the {['first', 'second', 'third'][n - 1]} {d.strftime('%A')} of {d.strftime('%B %Y')} "
          f"and ran for exactly {days} consecutive days."]
    cl = [C(None, f"I went to the {ev_name} on {D(d + dt.timedelta(days=r.randrange(days)))}.")]
    if lie:
        bad = d + dt.timedelta(days=r.choice([-7, -1, days, 7]))
        cl.append(C(None, f"I was at the {ev_name} on {D(bad)}.", True))
    cl.append(C(None, f"The {ev_name} was crowded."))
    return f"Neighbours argue about who went to the {ev_name}.", ev, cl


def weight_limit(r, P, lie):
    cap = r.choice([200, 250, 300])
    w = sorted(r.sample(range(55, 100, 5), 3))
    who = r.sample(range(4), 3)
    ev = [f"The rowing boat could carry at most {cap} kg. On the 10:00 AM trip it carried {P[who[0]]} ({w[0]} kg) and "
          f"{P[who[1]]} ({w[1]} kg) and nobody else's luggage."]
    room = cap - w[0] - w[1]
    cl = [C(who[0], "I was on the 10:00 AM boat trip.")]
    if lie:
        cl.append(C(who[2], f"I was on the 10:00 AM boat trip too, and I weigh {room + r.choice([5, 10, 20])} kg.", True))
    else:
        cl.append(C(who[2], f"I weigh {room + 10} kg, so I waited for the next boat."))
    cl.append(C(None, "The lake was calm that morning."))
    return "Friends argue about who was on the boat trip.", ev, cl


def call_log(r, P, lie):
    who = r.randrange(4)
    a = pick_time(r, 9 * 60, 17 * 60)
    b = a + r.choice([10, 20, 25, 40])
    ev = [f"{P[who]}'s phone log lists every call {P[who]} made or received that day. It shows exactly one call: "
          f"with {P[4]}, from {T(a)} to {T(b)}."]
    cl = [C(None, f"{P[who]} was on the phone at {T(r.randrange(a, b, 5))}."),
          C(who, f"I spoke to {P[4]} on the phone that day.")]
    if lie:
        cl.append(C(r.choice([x for x in range(4) if x != who]), f"I phoned {P[who]} at {T(other(r, 8 * 60, 20 * 60, a, b))} and we talked.", True))
    cl.append(C(None, f"I sent {P[who]} an email at {T(pick_time(r))}."))
    return f"Colleagues argue about {P[who]}'s phone calls.", ev, cl


def lockers(r, P, lie):
    cols = r.sample(["red", "blue", "green", "yellow", "black"], 4)
    who = r.sample(range(4), 4)
    ev = [f"Lockers 1 to 4 each had a different colour: locker 1 was {cols[0]}, locker 2 {cols[1]}, locker 3 {cols[2]} and locker 4 {cols[3]}. "
          f"{P[who[0]]} used locker {1}, and {P[who[1]]} used locker 3."]
    cl = [C(who[0], f"My locker was the {cols[0]} one."), C(who[1], f"I used locker 3.")]
    if lie:
        cl.append(C(who[1], f"My locker was {r.choice([cols[0], cols[1], cols[3]])}.", True))
    cl.append(C(None, "The changing room needs new lights."))
    return "Gym members argue about their lockers.", ev, cl


def transfer_rooms(r, P, lie):
    obj = r.choice(["chairs", "boxes", "plants"])
    a, b = r.randrange(8, 20), r.randrange(2, 10)
    t1 = pick_time(r, 8 * 60, 11 * 60)
    t2 = t1 + r.choice([60, 90, 120])
    m = r.randrange(1, a)
    ev = [f"At {T(t1)} the hall had exactly {a} {obj} and the office had exactly {b}. At {T(t1 + 30)}, {m} {obj} were moved "
          f"from the hall to the office. Nothing else moved in or out of either room until {T(t2)}."]
    cl = [C(None, f"At {T(t1 + 45)} the office had {b + m} {obj}."), C(None, f"There were {a} {obj} in the hall at {T(t1 + 10)}.")]
    if lie:
        cl.append(C(None, f"At {T(t2 - 15)} I counted {a - m + r.choice([-1, 1, m])} {obj} in the hall.", True))
    cl.append(C(None, f"I carried some {obj} later that day."))
    return f"Volunteers argue about how many {obj} were in each room.", ev, cl


def capacity_units(r, P, lie):
    cont, unit, cap = r.choice([("jug", "litres", 2), ("flask", "litres", 1), ("bucket", "litres", 10), ("sack", "kilograms", 25)])
    small = "millilitres" if unit == "litres" else "grams"
    ev = [f"The {cont} could hold at most {cap} {unit}. It was filled once that morning and never refilled."]
    cl = [C(None, f"I poured {cap * 1000 // r.choice([2, 4, 5])} {small} out of the {cont}."),
          C(None, f"The {cont} was full when I first saw it.")]
    if lie:
        cl.append(C(None, f"I emptied the {cont} and got {cap * 1000 + r.choice([250, 500, 1000])} {small} out of it.", True))
    cl.append(C(None, f"I washed the {cont} afterwards."))
    return f"Friends argue about how much was in the {cont}.", ev, cl


def membership(r, P, lie):
    a, b = r.sample(["chess club", "choir", "rowing team", "book club", "drama group"], 2)
    who, out = r.sample(range(4), 2)
    ev = [f"Everyone in the {a} is also in the {b}. {P[who]} is in the {a}. {P[out]} is not in the {b}."]
    cl = [C(who, f"I'm in the {b}."), C(out, f"I'm not in the {a}.")]
    if lie:
        cl.append(r.choice([C(who, f"I've never been in the {b}.", True), C(out, f"I joined the {a} last year and I'm still in it.", True)]))
    cl.append(C(None, f"The {b} meets on Thursdays."))
    return f"Club members argue about who belongs where.", ev, cl


def day_count(r, P, lie):
    y = r.choice([2024, 2025, 2026, 2028])
    d0 = dt.date(y, r.choice([1, 2, 3, 6, 11, 12]), r.randrange(20, 28))
    n = r.randrange(4, 12)
    d1 = d0 + dt.timedelta(days=n - 1)
    what = r.choice(["trip", "conference", "camp", "repair job"])
    ev = [f"The {what} ran every day from {D(d0)} to {D(d1)}, counting both days, with no breaks."]
    cl = [C(None, f"I was there on the last day, {D(d1)}."), C(None, f"The {what} lasted {n} days in total.")]
    if lie:
        cl.append(C(None, r.choice([f"Altogether the {what} lasted {n + r.choice([-1, 1, 2])} days.",
                                    f"I was at the {what} on {D(d1 + dt.timedelta(days=1))}."]), True))
    cl.append(C(None, f"The {what} was well organised."))
    return f"People argue about how long the {what} lasted.", ev, cl


def first_arrival(r, P, lie):
    who = r.randrange(4)
    place = r.choice(["the shop", "the clinic", "the studio"])
    t = pick_time(r, 7 * 60, 10 * 60)
    ev = [f"{P[who]} unlocked {place} at {T(t)} and was the first person inside that day. Nobody was inside {place} before {T(t)}."]
    cl = [C(who, f"I opened {place} at {T(t)}."), C(None, f"I was inside {place} at {T(t + r.choice([10, 20, 45]))}.")]
    if lie:
        cl.append(C(r.choice([x for x in range(4) if x != who]), f"I was already inside {place} at {T(t - r.choice([5, 10, 30]))}.", True))
    cl.append(C(None, f"I waited outside {place} at {T(t - 15)}."))
    return f"Staff argue about who got to {place} first.", ev, cl


def talk_schedule(r, P, lie):
    t0, L, gap, k = r.choice([9, 10, 13]) * 60, r.choice([30, 40, 45, 50]), r.choice([5, 10, 15]), r.choice([3, 4])
    ev = [f"The seminar had exactly {k} talks, one after another. The first started at {T(t0)}. Each talk lasted exactly "
          f"{L} minutes, and there was a {gap}-minute break between consecutive talks."]
    starts = [t0 + i * (L + gap) for i in range(k)]
    i = r.randrange(1, k)
    ordn = ["first", "second", "third", "fourth"]
    cl = [C(None, f"The {ordn[i]} talk began at {T(starts[i])}."), C(None, f"The last talk finished at {T(starts[-1] + L)}.")]
    if lie:
        j = r.randrange(1, k)
        cl.append(C(None, f"I gave the {ordn[j]} talk, which started at {T(starts[j] + r.choice([-gap, gap, L]))}.", True))
    cl.append(C(None, "The talks were interesting."))
    return "Attendees argue about the seminar timings.", ev, cl


def constant_speed(r, P, lie):
    v, h = r.choice([40, 60, 80, 90]), r.choice([0.5, 1, 1.5, 2, 2.5])
    dist, t0 = int(v * h), pick_time(r, 7 * 60, 15 * 60)
    veh = r.choice(["the ferry", "the freight train", "the coach"])
    ev = [f"{veh.capitalize()} left at {T(t0)} and travelled {dist} km at a constant {v} km/h without stopping, then arrived."]
    t1 = t0 + int(h * 60)
    cl = [C(None, f"{veh.capitalize()} arrived at {T(t1)}."), C(None, f"I was on {veh} at {T(t0 + 15)}.")]
    if lie:
        cl.append(C(None, f"I met {veh} when it arrived at {T(t1 + r.choice([-30, -15, 15, 30]))}.", True))
    cl.append(C(None, f"{veh.capitalize()} was comfortable."))
    return f"Travellers argue about when {veh} arrived.", ev, cl


FAMILIES = [capacity_units, membership, day_count, first_arrival, talk_schedule, constant_speed, bus_timetable, battery, timezone, average, queue, loan_period, printer, floors, recipe_ratio,
            relative_date, weight_limit, call_log, lockers, transfer_rooms]


def make_case(r, cid, fams=None):
    P = r.sample(NAMES, 8)
    fams = fams or ([r.choice(FAMILIES)] if r.random() < .8 else r.sample(FAMILIES, 2))
    scen, ev, cl = None, [], []
    for i, f in enumerate(fams):
        s, e, c = f(r, P, lie=(i == 0))
        scen = scen or s
        ev += e
        cl += c
    msgs = []
    for spk, text, lie in cl:
        msgs.append((r.randrange(4) if spk is None else spk, text, lie))
    for _ in range(r.randint(1, 5)):
        msgs.append((r.randrange(4), r.choice(FILLER), False))
    r.shuffle(msgs)
    msgs = msgs[:12] if any(m[2] for m in msgs[:12]) else msgs
    L = "ABCD"
    label = next(L[s] for s, _, lie in msgs if lie)
    chat = "\n".join(f"{i}. {L[s]}: {t}" for i, (s, t, _) in enumerate(msgs, 1))
    return {"id": cid, "scenario": scen, "speakers": "; ".join(f"{L[i]} = {P[i]}" for i in range(4)),
            "evidence": " ".join(ev), "chat": chat, "label": label, "family": "+".join(f.__name__ for f in fams)}


if __name__ == "__main__":
    n, out = int(sys.argv[1]), sys.argv[2]
    r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    rows = [make_case(r, f"SY{i:05d}") for i in range(n)]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows))
