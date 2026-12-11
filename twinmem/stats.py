"""Statistics shared by the analyses: the database bootstrap, the twin-pair chain and the rate estimators.

Intervals in the paper are 95% percentile intervals over 2,000 resamples of Spider's 20 development databases
(multinomial weights, numpy seed 0; row 0 of every weight matrix is the point estimate, all weights one).
"""
import collections

import numpy as np

B, BSEED = 2000, 0


def boot_weights(n_db, B=B, seed=BSEED):
    """(B + 1, n_db) database weights; row 0 = all ones (the point estimate)."""
    rng = np.random.default_rng(seed)
    return np.vstack([np.ones(n_db), rng.multinomial(n_db, np.full(n_db, 1 / n_db), size=B).astype(float)])


def ci(v):
    """[lo, hi] 95% percentile interval of the resamples (row 0 is the point estimate); undefined resamples left out."""
    v = np.asarray(v, float)[1:]
    return [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]


def est(v):
    """(point, lo, hi) of a bootstrap vector."""
    v = np.asarray(v, float)
    lo, hi = ci(v)
    return float(v[0]), lo, hi


class DBBoot:
    """Database-weighted sums and means over question sets, in every resample."""

    def __init__(self, dbidx, n_db):
        self.W = boot_weights(n_db)
        self.dbidx, self.nd, self.K = np.asarray(dbidx), n_db, self.W.shape[0]

    def sums(self, qs, val):
        qs = np.asarray(qs, int)
        return self.W @ np.bincount(self.dbidx[qs], weights=np.asarray(val, float)[qs], minlength=self.nd)

    def cnt(self, qs):
        qs = np.asarray(qs, int)
        return self.W @ np.bincount(self.dbidx[qs], minlength=self.nd).astype(float)

    def mean(self, qs, val):
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.sums(qs, val) / self.cnt(qs)

    def qweights(self, qs):
        return self.W[:, self.dbidx[np.asarray(qs, int)]]

    def n_db(self, qs):
        return int(len(set(self.dbidx[np.asarray(qs, int)].tolist())))

    def dbsum(self, mask):
        return np.bincount(self.dbidx[mask], minlength=self.nd).astype(float)

    def ratio(self, num, den):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ num) / (self.W @ den)


# ------------------------------------------------------------------------------------------------ rates
def loop_counts(runs, lo, hi):
    """{q: {'C': [n, r], 'W': [n, r]}} over generations lo..hi of (S, T) runs: steps in which q's twin record was right
    (C) or wrong (W), and how many of them q answered right. Steps with no twin record count in neither."""
    out = collections.defaultdict(lambda: {"C": [0, 0], "W": [0, 0]})
    for S, T in runs:
        for g in range(lo - 1, hi):
            for st in ("C", "W"):
                for q in np.nonzero(T[g] == st)[0]:
                    v = out[int(q)][st]
                    v[0] += 1
                    v[1] += int(S[g, q])
    return out


def rates_from_counts(cnt, qs, est="mle"):
    """{q: (a, b)}; 'mle' r / n, 'jeff' (r + 0.5) / (n + 1) (the add-0.5 smoothing); n = 0 -> the rate pooled over qs."""
    pool = {st: sum(cnt[q][st][1] for q in qs if q in cnt) / max(1, sum(cnt[q][st][0] for q in qs if q in cnt))
            for st in ("C", "W")}
    out = {}
    for q in qs:
        ab = []
        for st in ("C", "W"):
            n, r = cnt[q][st] if q in cnt else (0, 0)
            if not n:
                ab.append(pool[st])
            elif est == "mle":
                ab.append(r / n)
            else:
                ab.append((r + .5) / (n + 1))
        out[q] = tuple(ab)
    return out, pool


def rates_probe(pc, qs):
    """{q: (a, b)} from the one-round test; a missing condition -> the mean rate over measured questions."""
    def rate(q, c):
        v = pc.get(q, {}).get(c)
        return v[1] / v[0] if v and v[0] else None
    ma = np.mean([x for x in (rate(q, "right") for q in qs) if x is not None])
    mb = np.mean([x for x in (rate(q, "wrong") for q in qs) if x is not None])
    out, nfb = {}, 0
    for q in qs:
        a, b = rate(q, "right"), rate(q, "wrong")
        if a is None:
            a, nfb = ma, nfb + 1
        if b is None:
            b, nfb = mb, nfb + 1
        out[q] = (a, b)
    return out, nfb


def resampled_rates(cnt, members, Wm, est="mle"):
    """(A, B) of shape (M, K): per-question rates in every resample (the pooled fallback recomputed per resample)."""
    nC = np.array([cnt[q]["C"][0] if q in cnt else 0 for q in members], float)
    rC = np.array([cnt[q]["C"][1] if q in cnt else 0 for q in members], float)
    nW = np.array([cnt[q]["W"][0] if q in cnt else 0 for q in members], float)
    rW = np.array([cnt[q]["W"][1] if q in cnt else 0 for q in members], float)
    poolC = (Wm @ rC) / (Wm @ nC)
    poolW = (Wm @ rW) / (Wm @ nW)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = (lambda r, n: r / np.where(n > 0, n, 1)) if est == "mle" else (lambda r, n: (r + .5) / (n + 1))
        A = np.where(nC[:, None] > 0, rate(rC, nC)[:, None], poolC[None, :])
        Bm = np.where(nW[:, None] > 0, rate(rW, nW)[:, None], poolW[None, :])
    return A, Bm


def resampled_probe_rates(pc, members, Wm):
    """(A, B) (M, K) from the one-round test; a missing condition -> the database-weighted mean over measured ones."""
    out = []
    for c in ("right", "wrong"):
        n = np.array([pc.get(q, {}).get(c, [0, 0])[0] for q in members], float)
        r = np.array([pc.get(q, {}).get(c, [0, 0])[1] for q in members], float)
        meas = n > 0
        rate = np.where(meas, r / np.where(meas, n, 1), 0.0)
        fb = (Wm[:, meas] @ rate[meas]) / Wm[:, meas].sum(1)
        out.append(np.where(meas[:, None], rate[:, None], fb[None, :]))
    return out[0], out[1]


# ------------------------------------------------------------------------------------------------ the pair chain
def pair_chain(a_rates, b_rates, x0, G=60):
    """Expected accuracy (G, 2) of the two members of one pair: exact propagation over the four joint states.
    a_rates, b_rates: (a, b) of member 0 and of member 1; x0: correctness of each member's start record."""
    p = np.zeros(4)
    p[int(x0[0]) * 2 + int(x0[1])] = 1.0
    out = np.zeros((G, 2))
    (a0, b0), (a1, b1) = a_rates, b_rates
    for g in range(G):
        q = np.zeros(4)
        for s in range(4):
            if p[s] == 0:
                continue
            x0_, x1_ = s // 2, s % 2
            p0 = a0 if x1_ else b0          # member 0 reads member 1's record
            p1 = a1 if x0_ else b1
            for n0 in (0, 1):
                for n1 in (0, 1):
                    q[n0 * 2 + n1] += p[s] * (p0 if n0 else 1 - p0) * (p1 if n1 else 1 - p1)
        p = q
        out[g, 0], out[g, 1] = p[2] + p[3], p[1] + p[3]
    return out


def forecast(pairs, rates, x0g, x0w, N, G=60):
    """(correct start (G, N), wrong start (G, N)) expected accuracy of the pair members; NaN elsewhere."""
    Fg, Fw = np.full((G, N), np.nan), np.full((G, N), np.nan)
    for a, b in pairs:
        og = pair_chain(rates[a], rates[b], (x0g[a], x0g[b]), G)
        ow = pair_chain(rates[a], rates[b], (x0w[a], x0w[b]), G)
        Fg[:, a], Fg[:, b] = og[:, 0], og[:, 1]
        Fw[:, a], Fw[:, b] = ow[:, 0], ow[:, 1]
    return Fg, Fw


def chain_gap(A, Bm, pidx, x0g, x0w, Wm, gens=60):
    """The pair chain vectorised over pairs and resamples. A, Bm: (M, K) rates of the M members; pidx: (P, 2) member
    indices; x0g, x0w: (M,) start-record correctness; Wm: (K, M) question weights. Returns (gens, K): weighted mean over
    the members of the forecast correct-start minus wrong-start accuracy."""
    i0, i1 = pidx[:, 0], pidx[:, 1]
    a0, b0, a1, b1 = A[i0], Bm[i0], A[i1], Bm[i1]
    P, K = a0.shape
    den = Wm.sum(1)
    out = np.zeros((gens, K))
    ps = {}
    for nm, x0 in (("g", x0g), ("w", x0w)):
        p = np.zeros((4, P, K))
        p[x0[i0].astype(int) * 2 + x0[i1].astype(int), np.arange(P)] = 1.0
        ps[nm] = p
    acc = {}
    for g in range(gens):
        for nm in ("g", "w"):
            p = ps[nm]
            q = np.zeros_like(p)
            for s in range(4):
                x0_, x1_ = s // 2, s % 2
                p0 = a0 if x1_ else b0
                p1 = a1 if x0_ else b1
                for n0 in (0, 1):
                    for n1 in (0, 1):
                        q[n0 * 2 + n1] += p[s] * (p0 if n0 else 1 - p0) * (p1 if n1 else 1 - p1)
            ps[nm] = q
            m = np.zeros((A.shape[0], K))
            m[i0] = q[2] + q[3]
            m[i1] = q[1] + q[3]
            acc[nm] = m
        out[g] = np.einsum("km,mk->k", Wm, acc["g"] - acc["w"]) / den
    return out


def rankdata(x):
    """Average ranks (1-based), as scipy.stats.rankdata."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
