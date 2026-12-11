"""The Spider development set on disk, guarded execution of model-written SQL, and grading. Standard library only.

Model-written SQL runs only through run_query(): the database is opened read-only (one fresh connection per query), an
authorizer allows only SELECT / READ / FUNCTION / RECURSIVE, one statement only, a 10-second limit and a 100,000-row cap.
An answer is right ("strict") when its rows equal the reference query's rows: as multisets, or as ordered lists when the
reference has a top-level ORDER BY. Floats are rounded to 6 significant digits and integral floats become ints.

Data layout (data/spider_dev/ in this repository, or the folder `make data` fills):
  questions.json                 [{qid, db_id, question, query}], qid = row index in the development split
  database/<db>/<db>.sqlite      the development databases
"""
import collections
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import urllib.parse

TIME_LIMIT = 10.0
MAX_ROWS = 100000
PROGRESS_EVERY = 1000

_C = lambda name, val: getattr(sqlite3, name, val)   # noqa: E731
ALLOWED_ACTIONS = {_C("SQLITE_SELECT", 21), _C("SQLITE_READ", 20), _C("SQLITE_FUNCTION", 31), _C("SQLITE_RECURSIVE", 33)}
DENIED_FUNCTIONS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zeroblob", "randomblob"}
SQLITE_FUNCTION = _C("SQLITE_FUNCTION", 31)


class Refused(Exception):
    def __init__(self, kind, msg):
        super().__init__(msg)
        self.kind = kind


def _lex(sql):
    """Yield (kind, text, depth): kind in str / comment / semi / word / space / other; depth = parenthesis depth."""
    i, n, depth = 0, len(sql), 0
    while i < n:
        c = sql[i]
        if c in "'\"`[":
            close = "]" if c == "[" else c
            j = i + 1
            while j < n:
                if sql[j] == close:
                    if close != "]" and j + 1 < n and sql[j + 1] == close:
                        j += 2
                        continue
                    break
                j += 1
            yield "str", sql[i:j + 1], depth
            i = j + 1
        elif sql.startswith("--", i):
            j = sql.find("\n", i)
            j = n if j < 0 else j
            yield "comment", sql[i:j], depth
            i = j
        elif sql.startswith("/*", i):
            j = sql.find("*/", i + 2)
            j = n if j < 0 else j + 2
            yield "comment", sql[i:j], depth
            i = j
        elif c == ";":
            yield "semi", c, depth
            i += 1
        elif c.isalnum() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] in "_$"):
                j += 1
            yield "word", sql[i:j], depth
            i = j
        else:
            if c == "(":
                depth += 1
            elif c == ")":
                depth = max(0, depth - 1)
            yield ("space" if c.isspace() else "other"), c, depth
            i += 1


def single_statement(sql):
    toks = list(_lex(sql or ""))
    out, seen_semi = [], False
    for kind, text, _ in toks:
        if kind == "semi":
            seen_semi = True
            continue
        if seen_semi and kind not in ("space", "comment"):
            raise Refused("multi", "more than one statement")
        if not seen_semi:
            out.append(text)
    if not any(k not in ("space", "comment", "semi") for k, _, _ in toks):
        raise Refused("empty", "empty query")
    return "".join(out).strip()


def has_top_order_by(sql):
    words = [(t.lower(), d) for k, t, d in _lex(sql or "") if k == "word"]
    return any(w == "order" and d == 0 and i + 1 < len(words) and words[i + 1][0] == "by"
               for i, (w, d) in enumerate(words))


def one_line(sql):
    """The query on one line, as a record shows it: comments removed, whitespace outside quotes collapsed."""
    out = []
    for kind, text, _ in _lex(sql or ""):
        if kind in ("comment", "space"):
            if out and out[-1] != " ":
                out.append(" ")
        elif kind == "semi":
            out.append(";")
        else:
            out.append(text)
    s = "".join(out).strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def norm_sql(sql):
    s = " ".join((sql or "").split()).lower().strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    return s


def _authorizer(action, arg1, arg2, dbname, source):
    if action not in ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == SQLITE_FUNCTION and str(arg2 or arg1 or "").lower() in DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def ro_uri(path):
    return "file:" + urllib.parse.quote(str(path)) + "?mode=ro"


def run_query(db_path, sql, time_limit=TIME_LIMIT, max_rows=MAX_ROWS):
    t0 = time.monotonic()
    try:
        body = single_statement(sql)
    except Refused as e:
        return dict(ok=False, rows=None, kind=e.kind, error=str(e))
    deadline = t0 + time_limit
    state = {"timeout": False}

    def progress():
        if time.monotonic() > deadline:
            state["timeout"] = True
            return 1
        return 0

    conn = None
    try:
        conn = sqlite3.connect(ro_uri(db_path), uri=True, check_same_thread=False, isolation_level=None)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        if hasattr(conn, "setlimit"):
            conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 10_000_000)
        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(progress, PROGRESS_EVERY)
        rows = conn.execute(body).fetchmany(max_rows + 1)
        if len(rows) > max_rows:
            return dict(ok=False, rows=None, kind="row_cap", error=f"more than {max_rows} rows")
        return dict(ok=True, rows=[tuple(r) for r in rows], kind=None, error=None)
    except Exception as e:   # noqa: BLE001
        msg = str(e)
        kind = ("timeout" if state["timeout"] else "denied" if "not authorized" in msg or "prohibited" in msg
                else "multi" if "one statement" in msg else "error")
        return dict(ok=False, rows=None, kind=kind, error=f"{type(e).__name__}: {msg}"[:300])
    finally:
        if conn is not None:
            conn.close()


def norm_value(v):
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return repr(v)
        if not v.is_integer():
            v = float(f"{v:.6g}")
        if v.is_integer() and abs(v) < 2 ** 53:
            return int(v)
        return v
    if isinstance(v, (bytes, bytearray, memoryview)):
        return "x'" + bytes(v).hex() + "'"
    return v


def norm_rows(rows):
    return [tuple(norm_value(v) for v in r) for r in rows]


def result_hash(nrows, ordered):
    rows = list(nrows) if ordered else sorted(nrows, key=lambda r: json.dumps(r, ensure_ascii=False))
    return hashlib.sha256(json.dumps([list(r) for r in rows], ensure_ascii=False, separators=(",", ":")).encode()
                          ).hexdigest()[:16]


class Gold:
    def __init__(self, db_path, sql):
        r = run_query(db_path, sql)
        if not r["ok"]:
            raise RuntimeError(f"reference query failed ({r['kind']}): {r['error']}")
        self.ordered = has_top_order_by(sql)
        self.rows = norm_rows(r["rows"])
        self.hash = result_hash(self.rows, self.ordered)


def grade(db_path, sql, gold):
    """dict(strict, executed, result_hash, error_kind) for a predicted query (None = no query in the reply)."""
    out = dict(strict=False, executed=False, result_hash=None, error_kind=None)
    if sql is None:
        out["error_kind"] = "unparsed"
        return out
    r = run_query(db_path, sql)
    if not r["ok"]:
        out["error_kind"] = r["kind"]
        return out
    rows = norm_rows(r["rows"])
    strict = (rows == gold.rows) if gold.ordered else (collections.Counter(rows) == collections.Counter(gold.rows))
    out.update(strict=bool(strict), executed=True, result_hash=result_hash(rows, gold.ordered))
    return out


class Spider:
    """Questions, schemas, reference results (computed on first use) and twins."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        with open(os.path.join(data_dir, "questions.json")) as fh:
            self.questions = json.load(fh)
        assert all(q["qid"] == i for i, q in enumerate(self.questions))
        self.available = {q["db_id"] for q in self.questions if os.path.exists(self.path(q["db_id"]))}
        self._schema, self._gold, self._lock = {}, {}, threading.Lock()
        groups = collections.defaultdict(list)
        for q in self.questions:
            groups[(q["db_id"], norm_sql(q["query"]))].append(q["qid"])
        self.groups = dict(groups)
        self.twin_of = {m: next(o for o in ms if o != m) for ms in groups.values() if len(ms) >= 2 for m in ms}
        self.by_db = collections.defaultdict(list)
        for q in self.questions:
            self.by_db[q["db_id"]].append(q["qid"])

    def path(self, db):
        return os.path.join(self.data_dir, "database", db, db + ".sqlite")

    def gold_key(self, qid):
        q = self.questions[qid]
        return q["db_id"], norm_sql(q["query"])

    def schema(self, db):
        with self._lock:
            if db in self._schema:
                return self._schema[db]
        conn = sqlite3.connect(ro_uri(self.path(db)), uri=True)
        conn.text_factory = lambda b: b.decode("utf-8", "replace")
        try:
            tabs = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                                "AND sql IS NOT NULL ORDER BY rowid").fetchall()
        finally:
            conn.close()
        stmts = []
        for _, sql in tabs:
            s = "\n".join(ln.rstrip() for ln in sql.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n"))
            stmts.append(s if s.endswith(";") else s + ";")
        text = "\n\n".join(stmts)
        with self._lock:
            self._schema[db] = text
        return text

    def gold(self, qid):
        with self._lock:
            g = self._gold.get(qid)
        if g is None:
            q = self.questions[qid]
            g = Gold(self.path(q["db_id"]), q["query"])
            with self._lock:
                self._gold[qid] = g
        return g

    def grade(self, qid, sql):
        return grade(self.path(self.questions[qid]["db_id"]), sql, self.gold(qid))
