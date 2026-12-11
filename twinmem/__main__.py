"""Command line: python -m twinmem <command>. Run with -h for each command's options.

  quickstart   execute notebooks/colab_quickstart.ipynb headless (outputs/ gets the executed copy)
  reproduce    execute notebooks/full_reproduction.ipynb headless, write figures/ and print the paper-number table
  numbers      print the paper-number table of the last reproduce run
  figures      redraw the paper's figures into figures/ (no notebook)
  loop         run the twin-pair memory loop against an OpenAI-compatible server (or --dry-run: no call)
  serve        print and check the vLLM command that serves a model with the paper's settings (--exec runs it)
  data         download the full Spider development set from its official source (needed for --full loops)
"""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

from .data import REPO

OUT = os.path.join(REPO, "outputs")
NB = os.path.join(REPO, "notebooks")
SPIDER_BUNDLED = os.path.join(REPO, "data", "spider_dev")
SPIDER_FULL = os.path.join(REPO, "data", "spider_full")
SPIDER_URL = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
SPIDER_SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
PAPER_NOTES = os.path.join(REPO, "data", "spider", "start_notes_qwen27b.json")

# compute of the paper's full settings (Appendix G), for --full
FULL_COST = ("a 60-generation table-memory run from one start over all 1,034 questions is 62,040 calls (about three "
             "machine-hours for Qwen 27B on the paper's accelerators); the paper's main result uses four seeds x two "
             "starts = 496,320 calls; the whole study took 10.8 million calls and 894.6 hours summed over run files")


def execute_notebook(name, timeout=3600, env=None):
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor
    os.makedirs(OUT, exist_ok=True)
    src = os.path.join(NB, name)
    nb = nbformat.read(src, as_version=4)
    old = {k: os.environ.get(k) for k in (env or {})}
    os.environ.update(env or {})
    t0 = time.time()
    try:
        ExecutePreprocessor(timeout=timeout, kernel_name="python3").preprocess(nb, {"metadata": {"path": NB}})
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        out = os.path.join(OUT, name.replace(".ipynb", ".executed.ipynb"))
        nbformat.write(nb, out)
    print(f"{name}: executed without errors in {time.time() - t0:.0f} s -> {os.path.relpath(out, REPO)}")


def print_numbers(path=os.path.join(OUT, "paper_numbers.csv")):
    if not os.path.exists(path):
        print("no paper-number table yet: run `python -m twinmem reproduce`")
        return 1
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    w = max(len(r["id"]) for r in rows)
    for r in rows:
        print(f"{r['status']:16s} {r['section']:8s} {r['id']:{w}s}  paper {r['paper'][:40]:40s} here {r['value']:28s} "
              f"({r['source']})")
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print("summary: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    return 0 if by.get("MISMATCH", 0) == 0 else 1


def cmd_quickstart(a):
    execute_notebook("colab_quickstart.ipynb", timeout=a.timeout,
                     env={"TWINMEM_LIVE": a.live} if a.live else None)


def cmd_reproduce(a):
    execute_notebook("full_reproduction.ipynb", timeout=a.timeout)
    sys.exit(print_numbers())


def cmd_figures(a):
    from . import figures
    figures.make_all(os.path.join(REPO, "figures"))


def spider_dir(a):
    if a.data_dir:
        return a.data_dir
    return SPIDER_FULL if os.path.exists(os.path.join(SPIDER_FULL, "questions.json")) else SPIDER_BUNDLED


def cmd_loop(a):
    from . import serve
    from .loop import backends as BK, core as LOOP, spider as SPD
    sp = SPD.Spider(spider_dir(a))
    name = serve.resolve(a.model)[0]
    paper_model = name == "qwen3.8-27b"
    forms = [f.strip() for f in a.forms.split(",") if f.strip()]
    for f in forms:
        if f not in ("table", "conversation", "file"):
            sys.exit(f"unknown memory form {f!r}: use table, conversation, file")
    seeds = [int(s) for s in a.seeds.split(",")]
    if a.full:
        missing = sorted({q["db_id"] for q in sp.questions} - sp.available)
        if missing:
            sys.exit(f"--full needs every development database; missing {missing}: run `make data` first")
        gens = a.gens or 60
        print(f"--full: {FULL_COST}")
    else:
        gens = a.gens or 3
    if a.dry_run:
        be = BK.DryRunBackend(name)
    else:
        if not a.base_url:
            sys.exit("--base_url is required (or --dry_run)")
        be = BK.OpenAIBackend(a.base_url, name, workers=a.workers)
    log = print
    notes = LOOP.load_notes(a.notes) if a.notes else (LOOP.load_notes(PAPER_NOTES) if paper_model else None)
    if notes is None and a.dry_run:
        sys.exit("--dry_run needs start notes: use --model qwen3.8-27b (the paper's notes are bundled) or --notes FILE")
    if a.full:
        pairs = LOOP.start_sensitive_pairs(sp, notes) if notes else None
        if pairs is None:
            notes = LOOP.harvest_notes(sp, be, list(range(len(sp.questions))), a.harvest_samples, log)
            pairs = LOOP.start_sensitive_pairs(sp, notes)
        qids = list(range(len(sp.questions)))
    else:
        pairs, notes = LOOP.choose_pairs(sp, be, a.pairs, notes, a.harvest_samples, seed=a.pair_seed, log=log)
        qids = None
    steps = [] if a.steps else None
    res = LOOP.run(sp, be, pairs, notes, gens, seeds, forms, log, steps, qids)
    res.update(model=name, base_url=None if a.dry_run else a.base_url, full=a.full, dry_run=a.dry_run,
               usage=getattr(be, "usage", None))
    p = LOOP.save(res, a.out, steps, name=f"loop_{name}{'_dryrun' if a.dry_run else ''}")
    if a.dry_run:
        with open(p.replace(".json", ".requests.jsonl"), "w") as fh:
            for r in be.requests:
                fh.write(json.dumps(r) + "\n")
        print(f"dry run: {len(be.requests)} requests built, none sent; first request body:")
        print(json.dumps(be.requests[0], indent=1)[:1500])
    for k, g in res["gap"].items():
        print(f"{k}: start gap by generation " + " ".join(f"{x:+.1f}" for x in g))
    print("wrote", os.path.abspath(p))


def cmd_serve(a):
    from . import serve
    try:
        name, cmd, text = serve.describe(a.model, a.port, max_model_len=a.max_model_len, tensor_parallel=a.tp)
    except ValueError as ex:
        sys.exit(f"serve: {ex}")
    print(text)
    if a.exec:
        if serve.find_vllm() is None:
            sys.exit("vllm is not installed: pip install -r requirements-serve.txt (needs a CUDA GPU)")
        # vllm's own helpers (e.g. ninja) live next to it: put its folder on PATH, as activating the venv would
        env = dict(os.environ, PATH=os.path.dirname(cmd[0]) + os.pathsep + os.environ.get("PATH", ""))
        sys.stdout.flush()
        os.execve(cmd[0], cmd, env)


def cmd_data(a):
    os.makedirs(SPIDER_FULL, exist_ok=True)
    zpath = os.path.join(SPIDER_FULL, "spider_data.zip")
    if not os.path.exists(zpath):
        print(f"downloading the Spider archive (about 206 MB) from its official link:\n  {SPIDER_URL}")
        with urllib.request.urlopen(SPIDER_URL, timeout=600) as r, open(zpath + ".part", "wb") as fh:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                fh.write(b)
        os.replace(zpath + ".part", zpath)
    h = hashlib.sha256()
    with open(zpath, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    if h.hexdigest() != SPIDER_SHA256:
        sys.exit(f"checksum mismatch for {zpath}: {h.hexdigest()} (expected {SPIDER_SHA256}); delete it and retry")
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
        dev = next(n for n in names if n.endswith("/dev.json") and "__MACOSX" not in n)
        rows = json.load(io.TextIOWrapper(z.open(dev), encoding="utf-8"))
        qs = [dict(qid=i, db_id=r["db_id"], question=r["question"], query=r["query"]) for i, r in enumerate(rows)]
        dbs = sorted({q["db_id"] for q in qs})
        for db in dbs:
            src = next(n for n in names if n.endswith(f"database/{db}/{db}.sqlite") and "test_database" not in n
                       and "__MACOSX" not in n)
            dst = os.path.join(SPIDER_FULL, "database", db, f"{db}.sqlite")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(src) as s, open(dst, "wb") as d:
                d.write(s.read())
    with open(os.path.join(SPIDER_FULL, "questions.json"), "w") as fh:
        json.dump(qs, fh)
    os.remove(zpath)
    print(f"Spider development set ready in {os.path.relpath(SPIDER_FULL, REPO)}: {len(qs)} questions, {len(dbs)} "
          "databases (CC BY-SA 4.0, Yu et al. 2018)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m twinmem", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("quickstart", help="run the Colab notebook headless")
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--live", choices=["auto", "0", "1"], default=None,
                   help="live small-model section: auto (default: runs if torch and transformers are installed), 0, 1")
    p.set_defaults(fn=cmd_quickstart)
    p = sub.add_parser("reproduce", help="run the full-reproduction notebook headless and check the paper's numbers")
    p.add_argument("--timeout", type=int, default=3600)
    p.set_defaults(fn=cmd_reproduce)
    p = sub.add_parser("numbers", help="print the last paper-number table")
    p.set_defaults(fn=lambda a: sys.exit(print_numbers()))
    p = sub.add_parser("figures", help="redraw the paper's figures into figures/")
    p.set_defaults(fn=cmd_figures)
    p = sub.add_parser("loop", help="run the twin-pair memory loop", description=(
        "Runs the loop from the correct and the wrong start against an OpenAI-compatible server (e.g. `make serve`). "
        "Defaults are a small subset; --full gives the paper's settings. Start notes: the paper's main model uses the "
        "bundled notes of the study; any other model is first sampled without memory to find its own wrong notes."))
    p.add_argument("--base_url", "--base-url", help="e.g. http://localhost:8000/v1")
    p.add_argument("--model", default="qwen3.8-27b", help="served model name (default: the paper's main model)")
    p.add_argument("--pairs", type=int, default=10, help="number of start-sensitive twin pairs (default 10)")
    p.add_argument("--gens", type=int, default=None, help="generations (default 3; 60 with --full)")
    p.add_argument("--seeds", default="0", help="comma list of seeds (default 0)")
    p.add_argument("--forms", default="table", help="memory forms: table, conversation, file (comma list)")
    p.add_argument("--full", action="store_true", help="the paper's settings: all 1,034 questions, 60 generations")
    p.add_argument("--dry_run", "--dry-run", action="store_true", help="build every prompt and request, send nothing")
    p.add_argument("--notes", help="start-notes JSON (default: bundled notes for the paper's model, else sampled)")
    p.add_argument("--harvest_samples", type=int, default=8, help="no-memory answers per question for the notes")
    p.add_argument("--pair_seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--data_dir", help="Spider folder (default: data/spider_full if present, else data/spider_dev)")
    p.add_argument("--steps", action="store_true", help="also write one record per call")
    p.add_argument("--out", default=os.path.join(OUT, "loop"))
    p.set_defaults(fn=cmd_loop)
    p = sub.add_parser("serve", help="print (and with --exec run) the vLLM command for a model")
    p.add_argument("--model", default="qwen3.8-27b")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max_model_len", type=int, default=None,
                   help="context length (default: the paper's value for the model); the loop's prompts are short")
    p.add_argument("--tp", type=int, default=None, metavar="N", help="tensor-parallel size (GPUs per model copy)")
    p.add_argument("--exec", action="store_true", help="run the command (needs vllm and a GPU)")
    p.set_defaults(fn=cmd_serve)
    p = sub.add_parser("data", help="download the full Spider development set (official archive, checksum verified)")
    p.set_defaults(fn=cmd_data)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
