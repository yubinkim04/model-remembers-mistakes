"""The main Spider experiment, recomputed from the compact per-question tables in data/spider/.

Model: Qwen 27B, thinking off, store-every-executing-answer memory, twin record plus up to four other records.
Runs: four 60-generation seeds (2-5) from the correct and the wrong start, and a fifth seed (6) whose forecast was
registered before it ran. Everything here is deterministic and needs only numpy.

compute() returns a flat dict {name: value}; a value is a float, an int, or a (point, lo, hi) tuple with a 95%
database-bootstrap interval. The notebooks compare these with the numbers printed in the paper.
"""
import collections

import numpy as np

from . import data as D
from .stats import (DBBoot, chain_gap, ci, est, forecast, loop_counts, rates_from_counts, rates_probe,
                    resampled_probe_rates, resampled_rates, spearman)

G = 60
SEEDS4 = (2, 3, 4, 5)
PARTNER = {2: 3, 3: 2, 4: 5, 5: 4}          # loop rates for target seed t are measured on its partner seed


def settle_round(seq):
    """Last round (2..R) whose result differs from the previous one; 1 if none. -1 (no result) equals nothing."""
    last = 1
    for i in range(1, len(seq)):
        if not (seq[i] >= 0 and seq[i - 1] >= 0 and seq[i] == seq[i - 1]):
            last = i + 1
    return last


def load():
    db, twin_arr, Umask, paired = D.questions()
    dbs = sorted(set(db.tolist()))
    dbidx = np.array([dbs.index(x) for x in db])
    runs, H = D.main_loops()
    U = sorted(np.nonzero(Umask)[0].tolist())
    pairs_scorer = [tuple(map(int, (r["q1"], r["q2"]))) for r in D.read_csv(D.path("spider", "pairs.csv"))]
    pairs = sorted(pairs_scorer)
    members = sorted({q for p in pairs for q in p})
    twin = {q: int(twin_arr[q]) for q in members}
    assert len(pairs) == 164 and len(members) == 328 and members == sorted(np.nonzero(paired)[0].tolist())
    x0 = {}
    for st in ("gold", "wrong"):
        T1 = [runs[(st, s)][1][0] for s in SEEDS4]
        assert all((t == T1[0]).all() for t in T1)
        x0[st] = {q: bool(T1[0][twin[q]] == "C") for q in members}
    rk = D.read_json(D.path("spider", "ranking.json"))
    ranked = [tuple(sorted(r["pair"])) for r in rk["ranked"]]
    f22 = [tuple(sorted(p)) for p in rk["top22"]]
    f44 = [tuple(sorted(p)) for p in rk["top44"]]
    assert ranked[:22] == f22 and ranked[:44] == f44 and len(ranked) == 109
    ix = lambda ps: np.array(sorted({q for p in ps for q in p}), int)
    groups = dict(all=np.asarray(members, int), top22=ix(f22), top44=ix(f44),
                  mid=ix([p for p in f44 if p not in f22]), rest=ix([p for p in pairs if p not in f44]))
    return dict(db=db, dbs=dbs, dbidx=dbidx, twin_arr=twin_arr, runs=runs, H=H, U=U, pairs=pairs,
                pairs_scorer=pairs_scorer, members=members, twin=twin, x0=x0, ranking=rk, ranked=ranked, f22=f22,
                f44=f44, groups=groups)


def classify_pair(S_by, pair, lo=41, hi=60, thr=0.9, seeds=(4, 5)):
    """'BISTABLE' if both members are right in >= thr of generations lo..hi in every correct-start run and both wrong in
    >= thr in every wrong-start run (the remaining classes are not needed here)."""
    a, b = pair
    sh = {}
    for k, S in S_by.items():
        nr = S[lo - 1:hi, a].astype(int) + S[lo - 1:hi, b].astype(int)
        sh[k] = (float(np.mean(nr == 2)), float(np.mean(nr == 0)))
    if all(sh[("gold", s)][0] >= thr for s in seeds) and all(sh[("wrong", s)][1] >= thr for s in seeds):
        return "BISTABLE"
    return "OTHER"


def compute():
    c = load()
    R = {}
    dbidx, runs, members, pairs, x0, grp = c["dbidx"], c["runs"], c["members"], c["pairs"], c["x0"], c["groups"]
    N = len(dbidx)
    pb = DBBoot(dbidx, len(c["dbs"]))
    K = pb.K
    m = np.asarray(members)
    allq = np.arange(N)
    U = c["U"]

    # ---------------------------------------------------------------- setting (Section 3)
    tw = c["twin_arr"]
    R["n_questions"] = N
    R["n_databases"] = len(c["dbs"])
    R["n_twin_pairs"] = int(sum(1 for q in range(N) if tw[q] > q))
    R["n_start_sensitive"] = len(U)
    R["n_paired"] = len(members)
    R["n_pairs"] = len(pairs)
    R["n_wrong_start_records_wrong"] = int(sum(not x0["wrong"][q] for q in members))
    R["n_databases_paired"] = pb.n_db(m)

    # ---------------------------------------------------------------- shape (Section 5.1, Figure 1)
    Sg = {s: runs[("gold", s)][0] for s in SEEDS4 + (6,)}
    Sw = {s: runs[("wrong", s)][0] for s in SEEDS4 + (6,)}
    mg = np.mean([Sg[s] for s in SEEDS4], 0)
    mw = np.mean([Sw[s] for s in SEEDS4], 0)
    for g in (1, 6, 20, 40, 60):
        R[f"gap_g{g}"] = est(100 * pb.mean(m, mg[g - 1] - mw[g - 1]))
        R[f"acc_correct_g{g}"] = est(100 * pb.mean(m, mg[g - 1]))
        R[f"acc_wrong_g{g}"] = est(100 * pb.mean(m, mw[g - 1]))
    spread = D.answer_spread()
    nomem = np.zeros(N)
    nomem[m] = [spread[q][1] / spread[q][0] for q in members]
    R["acc_no_memory"] = est(100 * pb.mean(m, nomem))
    R["gap_curve"] = 100 * (mg[:, m] - mw[:, m]).mean(1)
    R["acc_correct_curve"] = 100 * mg[:, m].mean(1)
    R["acc_wrong_curve"] = 100 * mw[:, m].mean(1)
    R["acc_curves_by_seed"] = {s: (100 * Sg[s][:, m].mean(1), 100 * Sw[s][:, m].mean(1)) for s in SEEDS4}
    R["acc_no_memory_ci"] = ci(100 * pb.mean(m, nomem))
    R["gap_all1034_g60"] = est(100 * pb.mean(allq, mg[59] - mw[59]))

    # ---------------------------------------------------------------- the per-pair formula
    pidx = np.array([[members.index(a), members.index(b)] for a, b in pairs])
    x0g = np.array([x0["gold"][q] for q in members], int)
    x0w = np.array([x0["wrong"][q] for q in members], int)
    Wm = pb.qweights(m)
    obs_seed = {s: 100 * (Wm @ (Sg[s][:, m] - Sw[s][:, m]).T) / Wm.sum(1)[:, None] for s in SEEDS4}   # (K, G)
    obs_mean = np.mean([obs_seed[s] for s in SEEDS4], 0)
    rates = {}
    fboot = {}
    for t in SEEDS4:
        cnt = loop_counts([runs[(st, PARTNER[t])] for st in ("gold", "wrong")], 1, G)
        rates[t] = (cnt, rates_from_counts(cnt, members, "mle")[0])
        A, Bm = resampled_rates(cnt, members, Wm)
        fboot[t] = 100 * chain_gap(A, Bm, pidx, x0g, x0w, Wm)
        Fg, Fw = forecast(pairs, rates[t][1], x0["gold"], x0["wrong"], N)
        assert np.allclose(fboot[t][:, 0], 100 * (Fg[:, m].mean(1) - Fw[:, m].mean(1)), atol=1e-9)
    fmean = np.mean([fboot[t] for t in SEEDS4], 0)
    R["formula_curve"] = fmean[:, 0]
    R["formula_curve_ci"] = np.array([ci(fmean[g]) for g in range(G)])
    R["gap_curve_ci"] = np.array([ci(obs_mean[:, g]) for g in range(G)])
    for g in (1, 6, 20, 60):
        R[f"formula_g{g}"] = est(fmean[g - 1])
    R["formula_minus_observed_g60"] = est(fmean[59] - obs_mean[:, 59])

    # ---------------------------------------------------------------- the one-rate (pooled) baseline
    xbar = (Wm @ (x0g - x0w).astype(float)) / Wm.sum(1)
    base, ab = {}, {}
    for t in SEEDS4:
        A, Bm = resampled_rates(rates[t][0], members, Wm)
        a_b = (Wm * A.T).sum(1) / Wm.sum(1)
        b_b = (Wm * Bm.T).sum(1) / Wm.sum(1)
        base[t] = 100 * (np.power.outer(a_b - b_b, np.arange(1, G + 1)) * xbar[:, None]).T
        ab[t] = (a_b, b_b)
    bmean = np.mean([base[t] for t in SEEDS4], 0)
    R["pooled_a"] = est(np.mean([ab[t][0] for t in SEEDS4], 0))
    R["pooled_b"] = est(np.mean([ab[t][1] for t in SEEDS4], 0))
    R["baseline_curve"] = bmean[:, 0]
    for g in (1, 6, 10):
        R[f"baseline_g{g}"] = float(bmean[g - 1, 0])
    R["baseline_first_gen_below_1"] = int(np.argmax(bmean[:, 0] < 1.0)) + 1

    # ---------------------------------------------------------------- retained share per round trip (post hoc)
    for t in range(2, 59, 2):
        R[f"retained_t{t}"] = est(obs_mean[:, t + 1] / obs_mean[:, t - 1])
    R["retained_curve"] = np.array([obs_mean[0, t + 1] / obs_mean[0, t - 1] for t in range(1, G - 1)])
    R["retained_formula_curve"] = np.array([fmean[t + 1, 0] / fmean[t - 1, 0] for t in range(1, G - 1)])

    # ---------------------------------------------------------------- Table 1: forecasts by rate source
    pc = D.one_round()
    r0, _ = rates_probe(pc, members)
    srcs = [("one_round", None, None), ("six_raw", (1, 6), "mle"), ("sixty_raw", (1, G), "mle"),
            ("sixty_add05", (1, G), "jeff"), ("six_add05", (1, 6), "jeff")]
    for name, win, e in srcs:
        curves, fs, ds = [], [], []
        for t in SEEDS4:
            if win is None:
                rr = r0
                A, Bm = resampled_probe_rates(pc, members, Wm)
            else:
                cnt = loop_counts([runs[(st, PARTNER[t])] for st in ("gold", "wrong")], *win)
                rr = rates_from_counts(cnt, members, e)[0]
                A, Bm = resampled_rates(cnt, members, Wm, e)
            Fg, Fw = forecast(pairs, rr, x0["gold"], x0["wrong"], N)
            curves.append(100 * (Fg[:, m].mean(1) - Fw[:, m].mean(1)))
            f = 100 * chain_gap(A, Bm, pidx, x0g, x0w, Wm)[59]
            fs.append(f)
            ds.append(f - obs_seed[t][:, 59])
        cv = np.mean(curves, 0)
        for g in (1, 6, 20, 60):
            R[f"table1_{name}_g{g}"] = float(cv[g - 1])
        R[f"table1_{name}_minus_observed_g60"] = est(np.mean(ds, 0))
    for g in (1, 6, 20, 60):
        R[f"table1_observed_g{g}"] = float(obs_mean[0, g - 1])

    # ---------------------------------------------------------------- where the gap sits (Section 5.2, Figure 2a)
    g60 = 59
    R["top22_acc_correct_g60"] = est(100 * pb.mean(grp["top22"], mg[g60]))
    R["top22_acc_wrong_g60"] = est(100 * pb.mean(grp["top22"], mw[g60]))
    d_all = mg - mw
    for k in ("top44", "rest"):
        for g in (1, 60):
            R[f"band_{k}_g{g}"] = est(100 * pb.sums(grp[k], d_all[g - 1]) / pb.cnt(m))
        R[f"band_{k}_curve"] = 100 * d_all[:, grp[k]].sum(1) / len(m)
    # the prospective test on the two new seeds (4, 5): all 344 start-sensitive questions, generations 41-60
    Sg45 = [Sg[s] for s in (4, 5)]
    Sw45 = [Sw[s] for s in (4, 5)]
    nU = pb.cnt(U)
    contrib = lambda qs, v: 100 * pb.sums(qs, v) / nU
    dwin = np.mean([a[40:60].mean(0) - b[40:60].mean(0) for a, b in zip(Sg45, Sw45)], 0)
    d60 = np.mean([a[59] - b[59] for a, b in zip(Sg45, Sw45)], 0)
    totw, tot60 = contrib(U, dwin), contrib(U, d60)
    R["prospective_gap_g60"] = est(tot60)
    R["prospective_gap_window"] = est(totw)
    qset = lambda ps: sorted(q for p in ps for q in p)
    for nm, ps in (("top22", c["f22"]), ("top44", c["f44"])):
        pts = contrib(qset(ps), dwin)
        R[f"prospective_{nm}_points"] = est(pts)
        with np.errstate(divide="ignore", invalid="ignore"):
            R[f"prospective_{nm}_share"] = est(100 * pts / totw)
    den = float(np.sum(dwin[np.asarray(U)]))
    P = np.asarray(c["pairs_scorer"], int)
    for k in (22, 44):
        rng = np.random.default_rng(20261203)
        sh = np.array([100 * float(np.sum(dwin[P[rng.choice(len(P), k, replace=False)].ravel()])) / den
                       for _ in range(2000)])
        R[f"prospective_random{k}_mean"] = float(sh.mean())
        R[f"prospective_random{k}_q975"] = float(np.quantile(sh, 0.975))
    S_by = {(st, s): (Sg if st == "gold" else Sw)[s] for st in ("gold", "wrong") for s in (4, 5)}
    R["prospective_top22_bistable"] = sum(classify_pair(S_by, p) == "BISTABLE" for p in c["f22"])

    # ---------------------------------------------------------------- which questions are sensitive (Section 5.2)
    amb = np.zeros(N)
    amb[m] = [float(len(spread[q][2]) > 1 and spread[q][2][1] > 0) for q in members]
    R["n_ambiguous"] = int(amb[m].sum())
    for k in ("top22", "mid", "rest"):
        R[f"ambiguous_share_{k}"] = est(100 * pb.mean(grp[k], amb))
    ent = {}
    for q in members:
        p = np.array(spread[q][2], float) / spread[q][0]
        ent[q] = float(-(p * np.log2(p)).sum())
    rows = [((ent[a] + ent[b]) / 2, r["score"], dbidx[a]) for r in c["ranking"]["ranked"] for a, b in [r["pair"]]]
    ex, ey, edb = (np.array([x[i] for x in rows]) for i in range(3))
    rho = np.full(K, np.nan)
    for k in range(K):
        w = pb.W[k, edb].astype(int)
        if w.sum() >= 3:
            rho[k] = spearman(np.repeat(ex, w), np.repeat(ey, w))
    R["spearman_entropy_vs_score"] = est(rho)

    # ---------------------------------------------------------------- never changing after generation 1 (Section 5.4)
    never = []
    for sd in SEEDS4:
        Hs = c["H"][sd]
        v = np.zeros(N)
        for q in members:
            v[q] = float(settle_round(list(Hs[:20, q])) == 1)
        never.append(v)
    R["never_change_table"] = est(100 * pb.mean(m, np.mean(never, 0)))

    # ---------------------------------------------------------------- self-check and answer-key arms (Section 5.5)
    ca = D.check_arms()
    Um = np.zeros(N, bool)
    Um[U] = True
    n_db = pb.dbsum(Um)
    acc6 = {}
    for arm in ("exec", "oracle", "llm"):
        for st in ("gold", "wrong"):
            acc6[(arm, st)] = 100 * np.mean([pb.ratio(pb.dbsum(Um & ca[f"S_{arm}_{st}_s{sd}"][5].astype(bool)), n_db)
                                             for sd in (0, 1)], 0)
    R["selfcheck_minus_plain_wrong"] = est(acc6[("llm", "wrong")] - acc6[("exec", "wrong")])
    R["selfcheck_minus_plain_correct"] = est(acc6[("llm", "gold")] - acc6[("exec", "gold")])
    for arm, nm in (("exec", "plain"), ("oracle", "answerkey"), ("llm", "selfcheck")):
        R[f"gap6_{nm}"] = est(acc6[(arm, "gold")] - acc6[(arm, "wrong")])
    both = {arm: (acc6[(arm, "gold")] + acc6[(arm, "wrong")]) / 2 for arm in ("exec", "oracle", "llm")}
    R["mean2_selfcheck_minus_plain"] = est(both["llm"] - both["exec"])
    R["mean2_answerkey_minus_plain"] = est(both["oracle"] - both["exec"])
    num = {"right": np.zeros(pb.nd), "wrong": np.zeros(pb.nd)}
    dn = {"right": np.zeros(pb.nd), "wrong": np.zeros(pb.nd)}
    for st in ("gold", "wrong", "empty"):
        for sd in (0, 1):
            JC, JY, S = (ca[f"{k}_llm_{st}_s{sd}"].astype(bool) for k in ("JC", "JY", "S"))
            for g in range(6):
                for nm, sel in (("right", JC[g] & S[g]), ("wrong", JC[g] & ~S[g])):
                    mk = sel & Um
                    dn[nm] += pb.dbsum(mk)
                    num[nm] += pb.dbsum(mk & JY[g])
    for nm in ("right", "wrong"):
        R[f"selfcheck_accepts_{nm}"] = est(100 * pb.ratio(num[nm], dn[nm]))

    # ---------------------------------------------------------------- pairs by round-trip factor (post hoc)
    th = 0.9
    dx = (x0g - x0w).astype(float)
    pos = {q: i for i, q in enumerate(members)}
    vals = []
    for t in SEEDS4:
        rr = rates[t][1]
        fac = {p: (rr[p[0]][0] - rr[p[0]][1]) * (rr[p[1]][0] - rr[p[1]][1]) for p in pairs}
        below = [p for p in pairs if fac[p] < th - 1e-12]
        A, Bm = resampled_rates(rates[t][0], members, Wm)
        d = A - Bm
        fpair = d[pidx[:, 0]] * d[pidx[:, 1]]
        fm = np.zeros_like(d)
        fm[pidx[:, 0]] = fpair
        fm[pidx[:, 1]] = fpair
        sel = np.zeros(len(members))
        sel[[pos[q] for p in below for q in p]] = 1.0
        vals.append(100 * np.einsum("km,mk->k", Wm, (fm ** 30) * (dx * sel)[:, None]) / Wm.sum(1))
    R["below09_contribution_g60"] = est(np.mean(vals, 0))

    # ---------------------------------------------------------------- negative sensitivities (Section 6)
    negs = [sum(r0[q][0] - r0[q][1] < 0 for q in members)]
    negs += [sum(rates[t][1][q][0] - rates[t][1][q][1] < 0 for q in members) for t in SEEDS4]
    R["negative_sensitivities_min"], R["negative_sensitivities_max"] = min(negs), max(negs)

    # ---------------------------------------------------------------- the one-round test's size
    R["n_ranked_pairs"] = len(c["ranked"])
    R["n_unranked_pairs"] = len(c["ranking"]["left_out"])
    R["n_pairs_both_wrong_records"] = R["n_ranked_pairs"]
    R["one_round_calls_per_condition"] = sorted({v[0] for q in members for v in pc.get(q, {}).values()})

    # ---------------------------------------------------------------- the fresh (fifth) seed on all 344 questions
    for g in (6, 20, 60):
        R[f"fresh_seed_gap_g{g}"] = float(100 * (Sg[6][g - 1, U] - Sw[6][g - 1, U]).mean())
    return R
