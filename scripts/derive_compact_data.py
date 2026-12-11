"""How the compact Spider tables in data/spider/ were derived from the raw run logs (provenance only).

The raw per-call logs of the study (about 2 GB of gzipped JSON lines) are not part of this repository. This script
documents, and can re-create, the compact tables the notebooks read. It must be run from inside the original research
repository, whose analysis modules it imports to read the raw logs exactly as the paper's scorers read them:

    python scripts/derive_compact_data.py --src <research repo>/trackB --out data/spider

Every array is written as the scorers' loaders return it; nothing is recomputed here.

Outputs
  questions.csv      qid, database, twin qid (-1 if none), start-sensitive flag (the 344), paired flag (the 328)
  pairs.csv          the 164 twin pairs of the start-sensitive set, in the order the scorers enumerate them
  main_loops.npz     the plain loop (store every executing answer), correct and wrong start, seeds 2-6, 60 generations:
                       S_<start>_s<seed>  (60, 1034) uint8  1 if the answer was right
                       T_<start>_s<seed>  (60, 1034) uint8  twin record shown: 0 none recorded, 1 absent, 2 right, 3 wrong
                       H_wrong_s<seed>    (20, 1034) int32  result of the answer in generations 1-20 (per-question code;
                                                            -1 = did not execute), seeds 2-5
  check_arms.npz     six-generation arms on seeds 0 and 1: store everything, answer-key check, the model's own check:
                       S_<arm>_<start>_s<seed> (6, 1034) uint8; own-check arm also JC_ (check called) and JY_ (said yes)
                       for the correct, wrong and empty start
  one_round.csv      the one-round test: per question, calls and right answers with a right / a wrong twin record
  answer_spread.csv  32 no-memory answers per paired question: right answers and the sizes of the groups of answers
                     that return the same result
  ranking.json       the one-round ranking frozen before the two new seeds: ranked pairs with their score, the top 22
                     and top 44, and the pairs it could not rank
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

TS_CODE = {"-": 0, "A": 1, "C": 2, "W": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="trackB folder of the research repository")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.src))
    os.chdir(a.src)
    from spiderworld import bistable as BI
    from spiderworld import data as DA
    from spiderworld import diag_transfer as DT
    from spiderworld import score_followups as SF
    from spiderworld import score_judgeloop as SJL
    from spiderworld import score_paper as SPP
    from spiderworld import score_split as SP
    os.makedirs(a.out, exist_ok=True)

    spider = DA.Spider(DA.DATA_DIR)
    N = len(spider.questions)
    arrays = {}
    U, twin = None, {}
    for sd in (2, 3, 4, 5, 6):
        for st in ("gold", "wrong"):
            S, T, tw, u = DT.load_loop(st, sd) if sd != 6 else SPP.load_fresh(st)
            assert U is None or u == U
            U = u
            twin.update(tw)
            arrays[f"S_{st}_s{sd}"] = S.astype(np.uint8)
            arrays[f"T_{st}_s{sd}"] = np.vectorize(TS_CODE.get)(T).astype(np.uint8)
    X = SF.Ctx(SPP.MODEL)
    assert X.U == U
    for fo, sd in (("long60", 2), ("long60", 3), ("tail60", 4), ("tail60", 5)):
        r = SF.load_run_any(os.path.join(SPP.RES, fo, f"loop_{SPP.MODEL}_direct_exec_f0_wrong_seed{sd}.json"),
                            X.nq, X.U, [])
        H = r["A"]["H"][:20]
        codes = np.full(H.shape, -1, np.int32)
        for q in range(N):
            lut = {}
            for g in range(H.shape[0]):
                h = H[g, q]
                if h is not None: codes[g, q] = lut.setdefault(h, len(lut))
        arrays[f"H_wrong_s{sd}"] = codes
    np.savez_compressed(os.path.join(a.out, "main_loops.npz"), **arrays)

    pairs, singles, out_twin = BI.units_of(spider, U)
    assert len(pairs) == 164 and not out_twin
    members = {q for p in pairs for q in p}
    Us = set(U)
    dbs = [x["db_id"] for x in spider.questions]
    with open(os.path.join(a.out, "questions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "database", "twin", "start_sensitive", "paired"])
        for q in range(N):
            t = spider.twin_of.get(q)
            w.writerow([q, dbs[q], -1 if t is None else t, int(q in Us), int(q in members)])
    with open(os.path.join(a.out, "pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["q1", "q2"])
        w.writerows(pairs)

    chk = {}
    arms = dict(exec=SPP.RES, oracle=SPP.RES, llm=os.path.join(SPP.RES, "judgeloop"))
    for arm, folder in arms.items():
        for st in ("gold", "wrong", "empty"):
            for sd in (0, 1):
                p = os.path.join(folder, f"loop_{SPP.MODEL}_direct_{arm}_f0_{st}_seed{sd}.json")
                if arm == "llm":
                    r = SJL.load_jl(X, p)
                    chk[f"JC_{arm}_{st}_s{sd}"] = r["A"]["JC"][:6].astype(np.uint8)
                    chk[f"JY_{arm}_{st}_s{sd}"] = r["A"]["JY"][:6].astype(np.uint8)
                elif st == "empty":
                    continue
                else:
                    r = SF.load_run_any(p, X.nq, X.U, [])
                chk[f"S_{arm}_{st}_s{sd}"] = r["A"]["S"][:6].astype(np.uint8)
    np.savez_compressed(os.path.join(a.out, "check_arms.npz"), **chk)

    pc, _ = DT.probe_counts(SPP.PROBE_PAT)
    with open(os.path.join(a.out, "one_round.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "n_right_twin", "right_right_twin", "n_wrong_twin", "right_wrong_twin"])
        for q in sorted(pc):
            g_ = pc[q].get("twin_gold", [0, 0]); w_ = pc[q].get("twin_wrong", [0, 0])
            w.writerow([q, g_[0], g_[1], w_[0], w_[1]])

    with open(os.path.join(SP.SPLIT, f"plan_{SP.MODEL}.json")) as fh: plan = json.load(fh)
    new, _ = SP.load_new(SP.SPLIT, plan)
    import collections
    with open(os.path.join(a.out, "answer_spread.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "n_answers", "n_right", "result_group_sizes"])
        for q in sorted(plan["qids"]):
            recs = new[q]
            keys = [r["result_hash"] if r["executed"] and r.get("result_hash") is not None else "__fail__" for r in recs]
            sizes = sorted(collections.Counter(keys).values(), reverse=True)
            w.writerow([q, len(recs), sum(bool(r["strict"]) for r in recs), ";".join(map(str, sizes))])

    with open(SPP.FROZEN) as fh: fz = json.load(fh)
    out = dict(ranked=[dict(pair=r["pair"], score=r["product_raw"]) for r in fz["ranked"]],
               top22=fz["FROZEN22"], top44=fz["FROZEN44"], left_out=[x["pair"] for x in fz["left_out"]])
    with open(os.path.join(a.out, "ranking.json"), "w") as fh: json.dump(out, fh, indent=0)


if __name__ == "__main__":
    main()
