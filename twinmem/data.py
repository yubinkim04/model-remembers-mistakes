"""Locating and loading the repository's data files."""
import csv
import json
import os

import numpy as np

PKG = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(PKG)
DATA = os.path.join(REPO, "data")
TS_DECODE = np.array(["-", "A", "C", "W"])


def path(*parts):
    return os.path.join(DATA, *parts)


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(ln for ln in fh if not ln.startswith("#")))


def read_json(p):
    with open(p) as fh:
        return json.load(fh)


def questions():
    """qid-indexed arrays: database name, twin qid (-1 none), start-sensitive flag, paired flag."""
    rows = read_csv(path("spider", "questions.csv"))
    db = np.array([r["database"] for r in rows])
    twin = np.array([int(r["twin"]) for r in rows])
    U = np.array([r["start_sensitive"] == "1" for r in rows])
    paired = np.array([r["paired"] == "1" for r in rows])
    return db, twin, U, paired


def main_loops():
    """{(start, seed): (S float (60, N), T char (60, N))} and {seed: H codes (20, N)} for the wrong start."""
    z = np.load(path("spider", "main_loops.npz"))
    runs, H = {}, {}
    for sd in (2, 3, 4, 5, 6):
        for st in ("gold", "wrong"):
            runs[(st, sd)] = (z[f"S_{st}_s{sd}"].astype(float), TS_DECODE[z[f"T_{st}_s{sd}"]])
    for sd in (2, 3, 4, 5):
        H[sd] = z[f"H_wrong_s{sd}"]
    return runs, H


def check_arms():
    return dict(np.load(path("spider", "check_arms.npz")))


def one_round():
    """{qid: {'right': [n, r], 'wrong': [n, r]}} (conditions with n = 0 left out)."""
    out = {}
    for r in read_csv(path("spider", "one_round.csv")):
        d = {}
        if int(r["n_right_twin"]):
            d["right"] = [int(r["n_right_twin"]), int(r["right_right_twin"])]
        if int(r["n_wrong_twin"]):
            d["wrong"] = [int(r["n_wrong_twin"]), int(r["right_wrong_twin"])]
        out[int(r["qid"])] = d
    return out


def answer_spread():
    """{qid: (n_answers, n_right, group sizes)} of the 32 no-memory answers."""
    return {int(r["qid"]): (int(r["n_answers"]), int(r["n_right"]), [int(x) for x in r["result_group_sizes"].split(";")])
            for r in read_csv(path("spider", "answer_spread.csv"))}


def score_file(name):
    """A committed scorer output in data/scores/ (JSON, or text lines for .txt)."""
    p = path("scores", name)
    if name.endswith(".json"):
        return read_json(p)
    with open(p) as fh:
        return fh.read().split("\n")
