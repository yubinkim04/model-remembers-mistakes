"""The paper-number table: every number of the paper that this repository checks, with its source and its result.

data/paper_numbers.json lists the numbers in the paper's order. Each entry gives the printed text, the printed values
and one source:
  recomputed     recomputed here from the compact per-question tables (twinmem.core.compute)
  formula        a closed-form number of Section 4 or Appendix B, computed here
  compute_table  summed here from data/compute_table.csv (Appendix G)
  scorer         read from a scorer output in data/scores/ (the raw run logs are not in this repository)
  quickstart     asserted inside notebooks/colab_quickstart.ipynb (Appendix H)
  not_reproducible  with a reason
A value passes when it lies within half a unit of the printed last digit (or the entry's own tolerance). "rounding"
marks a value that misses by at most one unit of the last digit (the paper rounded differently); the note says where.
"""
import csv
import json
import math
import os
import re

from .data import DATA, REPO

STATUS_ORDER = ("PASS", "ROUNDING", "MISMATCH", "QUICKSTART", "NOT_REPRODUCIBLE")


def entries():
    with open(os.path.join(DATA, "paper_numbers.json")) as fh:
        return json.load(fh)["numbers"]


# --------------------------------------------------------------------------------------------- sources
_cache = {}


def _load(name):
    if name not in _cache:
        p = os.path.join(DATA, "scores", name)
        with open(p) as fh:
            _cache[name] = json.load(fh) if name.endswith(".json") else fh.read()
    return _cache[name]


def _get(obj, path):
    for k in path:
        obj = obj[k]
    return obj


def _flat(v):
    if isinstance(v, dict):                 # {"value": x, "ci": [lo, hi], ...}
        v = v["value"]
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    return [float(v)]


def formulas():
    m, n = 30, 24
    beta = max(8 * math.exp(-2) * (m - n) / (m * n), math.exp(-n / 2))
    return {
        "retained_rho095_m30": 100 * 0.95 ** 30,
        "retained_rho099_m30": 100 * 0.99 ** 30,
        "plateau_bound_rho09_g60": 100 * 0.9 ** 30,
        "locating_calls_N164": math.ceil(16 / 0.5 ** 2 * math.log(4 * 164 / 0.1)),
        "sizing_bias_bound_n24_m30": 100 * 2 * beta,
        "all_right_24_calls_p095": 0.95 ** 24,
        "calls_per_table_run": 1034 * 60,
    }


def compute_table():
    with open(os.path.join(DATA, "compute_table.csv")) as fh:
        rows = list(csv.DictReader(fh))
    reg = [r for r in rows if r["registered"] == "yes"]
    s = lambda rs, k: sum(float(r[k] or 0) for r in rs)
    q = [r for r in reg if r["model"] == "qwen3.8-27b"]
    probe = [r for r in reg if r["experiment"] == "Frozen-memory probe of the 27B"]
    return {
        "total_files": s(reg, "run_files"), "total_calls": s(reg, "calls"),
        "total_prompt_m": s(reg, "prompt_tokens") / 1e6, "total_output_m": s(reg, "output_tokens") / 1e6,
        "total_prompt_bn": s(reg, "prompt_tokens") / 1e9, "total_output_bn": s(reg, "output_tokens") / 1e9,
        "total_calls_m": s(reg, "calls") / 1e6, "total_hours": s(reg, "wall_hours"),
        "qwen27b_calls": s(q, "calls"), "qwen27b_calls_m": s(q, "calls") / 1e6, "qwen27b_hours": s(q, "wall_hours"),
        "one_round_test_calls": s(probe, "calls"),
    }


def resolve(src, ctx):
    """Raw values (list of floats, already scaled) for one source, or None."""
    k = src["kind"]
    if k == "recomputed":
        vals = []
        for key in src["keys"]:
            vals += _flat(ctx["core"][key])
    elif k == "formula":
        vals = [ctx["formula"][src["name"]]]
    elif k == "compute_table":
        vals = [ctx["compute"][src["name"]]]
    elif k == "scorer":
        d = _load(src["file"])
        vals = _flat(_get(d, src["path"]))
        ci = src.get("ci")
        if ci and len(vals) == 1:           # a list of two paths (low, high) or one path to [low, high]
            for path in (ci if isinstance(ci[0], list) else [ci]):
                vals += _flat(_get(d, path))
        if src.get("minus"):
            vals = [vals[0] - _flat(_get(d, src["minus"]))[0]]
        for extra in src.get("also", []):
            vals += _flat(_get(d, extra))
    elif k == "scorer_txt":
        text = _load(src["file"])
        ms = [m for m in (re.search(src["regex"], ln) for ln in text.split("\n")) if m]
        assert len(ms) == 1, (src["file"], src["regex"], len(ms))
        vals = [float(ms[0].group(g)) for g in src["groups"]]
    elif k == "scorer_range":
        d = _load(src["file"])
        xs = [float(_get(d, p)) for p in src["paths"]]
        vals = [min(xs), max(xs)]
    elif k == "scorer_count":
        hits = [bool(_get(_load(f), p)) for f, p in src["items"]]
        vals = [float(sum(hits)), float(len(hits))]
    else:
        return None
    sc = src.get("scale", 1)
    out = [v * sc for v in vals]
    if sc < 0 and len(out) == 3:          # a negated interval swaps its ends
        out = [out[0], out[2], out[1]]
    return out


def check(e, vals):
    if vals is None:
        return "QUICKSTART" if e["source"]["kind"] == "quickstart" else "NOT_REPRODUCIBLE"
    status = "PASS"
    for i, (p, d) in enumerate(zip(e["values"], e["decimals"])):
        if i >= len(vals):
            break
        unit = 10.0 ** (-d)
        tol = e.get("tolerance", 0.5 * unit)
        err = abs(vals[i] - p)
        if err <= tol + 1e-9:
            continue
        if err <= unit + 1e-9 and e.get("rounding_ok"):
            status = "ROUNDING"
        else:
            return "MISMATCH"
    return status


def fmt(vals, decimals):
    if vals is None:
        return ""
    ds = list(decimals) + [decimals[-1] if decimals else 2] * len(vals)
    s = [f"{v:.{max(d, 0) + 1}f}" for v, d in zip(vals, ds)]
    return s[0] + (f" [{', '.join(s[1:])}]" if len(s) > 1 else "")


def run(core_result=None, out=os.path.join(REPO, "outputs", "paper_numbers.csv"), sections=None, verbose=True):
    """Evaluate every entry (optionally only the given sections); write the CSV; return the rows."""
    if core_result is None:
        from . import core
        core_result = core.compute()
    ctx = dict(core=core_result, formula=formulas(), compute=compute_table())
    rows = []
    for e in entries():
        if sections and e["section"] not in sections:
            continue
        vals = resolve(e["source"], ctx)
        st = check(e, vals)
        rows.append(dict(id=e["id"], section=e["section"], status=st, paper=e["paper"], value=fmt(vals, e["decimals"]),
                         source=e["source"]["kind"],
                         file=e["source"].get("file") or ", ".join(sorted({f for f, _ in e["source"].get("items", [])})), what=e["what"],
                         note=e.get("note", "") or e["source"].get("reason", "")))
    if out and not sections:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if verbose:
        show(rows)
    return rows


def show(rows):
    w = max(len(r["id"]) for r in rows)
    for r in rows:
        print(f"{r['status']:16s} {r['section']:9s} {r['id']:{w}s} paper {r['paper'][:40]:40s} -> {r['value']}")
    print(summary(rows))


def summary(rows):
    c = {}
    for r in rows:
        c[r["status"]] = c.get(r["status"], 0) + 1
    return "summary: " + ", ".join(f"{k} {c[k]}" for k in STATUS_ORDER if k in c)


def assert_section(rows):
    bad = [r for r in rows if r["status"] == "MISMATCH"]
    assert not bad, "mismatches: " + "; ".join(f"{r['id']} paper {r['paper']} got {r['value']}" for r in bad)
