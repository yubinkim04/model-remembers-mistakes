"""The twin-pair memory loop (shared by the CLI and both notebooks).

Memory forms (the paper's Sections 3 and 5.4):
  table          the standard memory: one slot per question holding the query it last produced. Each generation every
                 question is answered once in a fresh call that shows the twin's record first, then up to four other
                 records from the same database (drawn without replacement, seeded), as they stood after the previous
                 generation. Every answer that executes is stored; a non-executing answer leaves the slot empty.
  conversation   one continuing conversation per twin pair, the two wordings asked in turn (lower id first), so the
                 model sees its own earlier answers and its twin's.
  file           the same history as the conversation, written as an append-only memory file and read by a fresh call.
Starts: correct (every record the reference query) and wrong (each question's wrong note: the model's most frequent
wrong but executing answer without memory, where it has one; otherwise its most frequent right answer, else the
reference query). The start gap at generation t is accuracy(correct start) - accuracy(wrong start) on the pair members.
"""
import collections
import json
import os
import random
import time

from . import prompts as PR

N_SIB = 4


def rng(*key):
    return random.Random("spiderworld-loop|" + "|".join(map(str, key)))


# ------------------------------------------------------------------------------------------------ start notes
def harvest_notes(spider, backend, qids, n=8, log=print):
    """No-memory answers (n per question) -> {qid: dict(wrong, correct, source, n_right)} as the paper defines notes."""
    jobs = [(q, k) for q in qids for k in range(n)]
    msgs = [PR.messages(PR.render_user(spider.schema(spider.questions[q]["db_id"]), spider.questions[q]["question"]))
            for q, _ in jobs]
    t0 = time.time()
    replies = backend.generate(msgs)
    log(f"no-memory sampling: {len(jobs)} calls in {time.time() - t0:.0f} s")
    by_q = collections.defaultdict(list)
    for (q, _), text in zip(jobs, replies):
        sql = PR.parse_reply(text)
        by_q[q].append(dict(query=sql, **spider.grade(q, sql)))
    notes = {}
    for q in qids:
        wrong, right = collections.OrderedDict(), collections.OrderedDict()
        for r in by_q[q]:
            if r["executed"] and not r["strict"]:
                g = wrong.setdefault(r["result_hash"], dict(query=r["query"], count=0))
                g["count"] += 1
            elif r["strict"]:
                from .spider import norm_sql
                g = right.setdefault(norm_sql(r["query"]), dict(query=r["query"], count=0))
                g["count"] += 1
        pick = lambda d: max(d.values(), key=lambda g: g["count"]) if d else None
        w, c = pick(wrong), pick(right)
        notes[q] = dict(wrong=None if w is None else w["query"],
                        correct=spider.questions[q]["query"] if c is None else c["query"],
                        correct_source="gold" if c is None else "own", n_right=sum(r["strict"] for r in by_q[q]))
    return notes


def load_notes(path):
    with open(path) as fh:
        d = json.load(fh)
    return {int(k): v for k, v in d["notes"].items()}


def start_record(spider, q, start, notes):
    """(query, right?) of question q's starting record."""
    if start == "gold" or q not in notes:
        return spider.questions[q]["query"], True
    n = notes[q]
    if n["wrong"] is not None:
        return n["wrong"], False
    return n["correct"], True


def start_sensitive_pairs(spider, notes):
    """Twin pairs in which at least one wording has a wrong note (both wordings then belong to the start-sensitive
    set), restricted to databases present on disk."""
    out = []
    for q, t in spider.twin_of.items():
        if q < t and spider.questions[q]["db_id"] in spider.available and q in notes and t in notes \
                and (notes[q]["wrong"] is not None or notes[t]["wrong"] is not None):
            out.append((q, t))
    return sorted(out)


# ------------------------------------------------------------------------------------------------ the table memory
class Layout:
    def __init__(self, spider, qids):
        qs = set(qids)
        self.qids = sorted(qs)
        self.db = {q: spider.questions[q]["db_id"] for q in qs}
        self.by_db = {d: [q for q in spider.by_db[d] if q in qs] for d in set(self.db.values())}
        self.twin = {q: t for q, t in spider.twin_of.items() if q in qs and t in qs}
        self.excl = {q: set(spider.groups[spider.gold_key(q)]) | {q} | ({self.twin[q]} if q in self.twin else set())
                     for q in qs}


def select_shown(layout, mem, qid, start, seed, gen, n_sib=N_SIB):
    """[(qid, role)]: the twin's record first if it has one, then up to n_sib other same-database records."""
    out = []
    tw = layout.twin.get(qid)
    if tw is not None and tw in mem:
        out.append((tw, "twin"))
    cands = [p for p in layout.by_db[layout.db[qid]] if p in mem and p not in layout.excl[qid]]
    r = rng("shown", f"exec|f0|{start}|seed{seed}", gen, qid)
    out += [(p, "sibling") for p in r.sample(cands, min(n_sib, len(cands)))]
    return out


def run_table(spider, backend, qids, start, notes, gens, seed=0, log=print, steps=None):
    """Table memory, store every executing answer. Returns per-generation {qid: right?}."""
    layout = Layout(spider, qids)
    mem = {}
    for q in layout.qids:
        query, ok = start_record(spider, q, start, notes)
        mem[q] = dict(query=query, correct=ok)
    out = []
    for g in range(1, gens + 1):
        t0 = time.time()
        jobs, msgs = [], []
        for q in layout.qids:
            shown = select_shown(layout, mem, q, start, seed, g)
            x = spider.questions[q]
            notes_shown = [(spider.questions[p]["question"], mem[p]["query"]) for p, _ in shown]
            msgs.append(PR.messages(PR.render_user(spider.schema(x["db_id"]), x["question"], notes_shown or None)))
            ts = "A" if not shown or shown[0][1] != "twin" else ("C" if mem[shown[0][0]]["correct"] else "W")
            jobs.append((q, ts))
        replies = backend.generate(msgs)
        new_mem, right = {}, {}
        for (q, ts), text in zip(jobs, replies):
            sql = PR.parse_reply(text)
            v = spider.grade(q, sql)
            right[q] = v["strict"]
            if v["executed"]:
                new_mem[q] = dict(query=sql, correct=v["strict"])
            if steps is not None:
                steps.append(dict(form="table", start=start, seed=seed, gen=g, qid=q, twin_state=ts, query=sql, **v))
        mem = new_mem
        out.append(right)
        log(f"  table {start:5s} seed {seed} gen {g}: accuracy {100 * sum(right.values()) / len(right):5.1f}% "
            f"({len(jobs)} calls, {time.time() - t0:.0f} s)")
    return out


# ------------------------------------------------------------------------------------------------ self-reading forms
def run_session(spider, backend, pairs, start, notes, gens, form="conversation", log=print, steps=None):
    """One history per pair: a planted round 0 (correct: reference queries; wrong: the start records), then each round
    asks the two wordings in turn. form 'conversation' sends the history as earlier turns, 'file' as a memory file."""
    hist = {}
    for p in pairs:
        h = []
        for q in sorted(p):
            if start == "empty":
                continue
            query, _ = start_record(spider, q, start, notes)
            h.append((spider.questions[q]["question"], PR.CHAT_REPLY.format(PR.one_line(query))))
        hist[p] = h
    out = []
    for g in range(1, gens + 1):
        t0 = time.time()
        right = {}
        for pos in (0, 1):            # the lower id first, then its twin, which already sees the first answer
            jobs, msgs = [], []
            for p in pairs:
                q = sorted(p)[pos]
                x = spider.questions[q]
                schema = spider.schema(x["db_id"])
                if form == "file":
                    entries = [(qq, a[len("```sql\n"):-len("\n```")] if a.startswith("```sql\n") else a.replace("\n", " "))
                               for qq, a in hist[p]]
                    msgs.append(PR.messages(PR.render_memfile(schema, x["question"], entries or None)))
                else:
                    turns = []
                    for i, (qq, a) in enumerate(hist[p]):
                        head = f"Database schema:\n\n{schema}\n\n" if i == 0 else ""
                        turns += [{"role": "user", "content": f"{head}Question: {qq}"},
                                  {"role": "assistant", "content": a}]
                    if turns:
                        turns.append({"role": "user", "content": f"Question: {x['question']}"})
                        msgs.append(PR.messages(turns))
                    else:
                        msgs.append(PR.messages(PR.render_user(schema, x["question"])))
                jobs.append((p, q))
            replies = backend.generate(msgs)
            for (p, q), text in zip(jobs, replies):
                sql = PR.parse_reply(text)
                v = spider.grade(q, sql)
                right[q] = v["strict"]
                turn = PR.CHAT_REPLY.format(PR.one_line(sql)) if sql else (text or "").strip()
                hist[p].append((spider.questions[q]["question"], turn))
                if steps is not None:
                    steps.append(dict(form=form, start=start, gen=g, qid=q, query=sql, **v))
        out.append(right)
        log(f"  {form} {start:5s} gen {g}: accuracy {100 * sum(right.values()) / len(right):5.1f}% "
            f"({2 * len(pairs)} calls, {time.time() - t0:.0f} s)")
    return out


# ------------------------------------------------------------------------------------------------ driver
def choose_pairs(spider, backend, n_pairs, notes=None, harvest_n=8, pool_factor=3, seed=0, log=print):
    """(pairs, notes): n_pairs start-sensitive twin pairs on the databases present. With notes given (the paper's own
    notes for its main model) they are drawn from the pairs those notes make start-sensitive; otherwise a seeded pool
    of pool_factor * n_pairs twin pairs is sampled without memory (harvest_n answers per question) to find each
    question's wrong note first."""
    r = random.Random(f"twinmem-pairs|{seed}")
    if notes is None:
        allp = sorted((q, t) for q, t in spider.twin_of.items() if q < t and spider.questions[q]["db_id"] in spider.available)
        r.shuffle(allp)
        pool = allp[:max(n_pairs, pool_factor * n_pairs)]
        notes = harvest_notes(spider, backend, sorted({q for p in pool for q in p}), harvest_n, log)
        cand = [p for p in pool if notes[p[0]]["wrong"] is not None or notes[p[1]]["wrong"] is not None]
    else:
        cand = start_sensitive_pairs(spider, notes)
        r.shuffle(cand)
    pairs = sorted(cand[:n_pairs])
    log(f"{len(pairs)} start-sensitive twin pairs chosen ({len(cand)} available)")
    return pairs, notes


def run(spider, backend, pairs, notes, gens, seeds=(0,), forms=("table",), log=print, steps=None, qids=None):
    """Both starts for every form and seed. The table memory answers `qids` (default: the pair members; the paper's
    full loop answers all 1,034 questions); gaps and accuracies are reported on the pair members."""
    members = sorted({q for p in pairs for q in p})
    table_qids = members if qids is None else sorted(set(qids) | set(members))
    res = dict(n_pairs=len(pairs), n_questions=len(members), gens=gens, seeds=list(seeds), forms=list(forms),
               acc={}, gap={}, pairs=[list(p) for p in pairs])
    for form in forms:
        for seed in seeds:
            accs = {}
            for start in ("gold", "wrong"):
                if form == "table":
                    per = run_table(spider, backend, table_qids, start, notes, gens, seed, log, steps)
                else:
                    per = run_session(spider, backend, pairs, start, notes, gens, form, log, steps)
                accs[start] = [100 * sum(r[q] for q in members) / len(members) for r in per]
            key = f"{form}|seed{seed}"
            res["acc"][key] = accs
            res["gap"][key] = [a - b for a, b in zip(accs["gold"], accs["wrong"])]
    return res


def save(res, out_dir, steps=None, name="loop"):
    os.makedirs(out_dir, exist_ok=True)
    p = os.path.join(out_dir, f"{name}.json")
    with open(p, "w") as fh:
        json.dump(res, fh, indent=1)
    if steps is not None:
        with open(os.path.join(out_dir, f"{name}.steps.jsonl"), "w") as fh:
            for s in steps:
                fh.write(json.dumps(s) + "\n")
    return p
