"""Build the two notebooks of this repository from the cell lists below (run after editing a cell).

    python scripts/build_notebooks.py

Writes notebooks/colab_quickstart.ipynb and notebooks/full_reproduction.ipynb without outputs. `make quickstart` and
`make reproduce` execute them headless. Needs nbformat.
"""
import os
import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(os.path.dirname(HERE), "notebooks")
OWNER_REPO = "yubinkim04/model-remembers-mistakes"
cells = []


def save(name):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    }
    os.makedirs(NB_DIR, exist_ok=True)
    nbf.write(nb, os.path.join(NB_DIR, name))
    print("wrote", os.path.join("notebooks", name))


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


# ---------------------------------------------------------------------------------------------------------------
code(r"""
# Where to get the repository's code and data when this notebook runs on its own (e.g. on Colab).
# Leave empty when the notebook runs inside a checkout of the repository. A file:// path to a local clone also works.
REPO_URL = "https://github.com/yubinkim04/model-remembers-mistakes"
""")

md(r"""
<a href="https://colab.research.google.com/github/""" + OWNER_REPO + r"""/blob/main/notebooks/colab_quickstart.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

# How long does a model remember its own mistakes? Quickstart

Companion notebook of the paper *How Long Does a Model Remember Its Own Mistakes? Self-Written Memory Locks In, Pair by
Pair* (Richard Cui and Yubin Kim). It has three parts:

* **Part 1** simulates the mathematical model of Section 4 with hand-chosen rates. It contains no measurements.
* **Part 2** reads two small anonymised tables from the Spider runs of the paper and rebuilds the per-pair forecast,
  the one-rate baseline, the split by pair and the one-round forecast, checking each against the paper.
* **Part 3** runs the twin-pair memory loop live with a small open model (Qwen2.5-Coder, Apache-2.0) loaded in the
  notebook, using the same prompts, record format and grading as the paper. On a GPU (e.g. a Colab T4) it runs a few
  dozen pairs for a few generations; on a CPU only a token setting, or it is skipped when PyTorch and Transformers
  are missing.

Parts 1 and 2 need only `numpy` and `matplotlib` and run in seconds on a CPU. Part 2 and Part 3 need the
repository's `data/` folder: set `REPO_URL` in the first cell when the notebook runs on its own.

The rest of this markdown cell is the introduction of Part 1.

---

Part 1 simulates the mathematical model of the paper. It does **not** contain the real
experiments or any real measurements. Every number in Part 1 comes from random draws of the model, with rates that
we chose by hand.

The model in one paragraph. There are $N$ pairs of questions; the two questions of a pair are *twins*. In every
generation the agent answers every question once. When it answers question $q$ it reads the record that the twin
$\bar q$ left in the previous generation. If that record is right, the answer is right with probability $a_q$; if
it is wrong, with probability $b_q$. The *sensitivity* is $d_q = a_q - b_q$, and the *round-trip factor* of a pair
is $\rho = d_q d_{\bar q}$. We run the loop from a correct start (all records right) and from a wrong start (all
records wrong). The *gap* is the accuracy of the first run minus the accuracy of the second.

Assumptions and propositions carry the paper's numbers (Section 4, one sequence): Assumption 4.1 (correctness is
all that a record passes on), Proposition 4.2 (twin recursion), Proposition 4.3 (heterogeneous pairs), Proposition
4.4 (locating is cheap, sizing is not), Assumption 4.5 (additive reads) and Proposition 4.6 (a difference survives
only on a closed set of copiers). Item numbers are those of the items inside each proposition.

What Part 1 shows:

| Section | Proposition | What it shows |
|---|---|---|
| 1 | 4.2 | The simulator matches the closed form for single pairs. |
| A | 4.2, 4.3 | The gap fades fast, then holds; a model with one average rate loses it. |
| B | 4.3 (item 2) | The share of the gap kept per round trip grows and approaches the largest factor. |
| C | 4.3 (item 4), 4.4 (item 1) | A short test finds the pairs that carry the gap. |
| D | 4.4 (items 2, 3) | A short test cannot size the gap far ahead. |
| E | 4.6 (item 3) | Reading one's own answer, or more records, keeps more of the gap. |

Part 2 compares the model with measured data: one language model on one benchmark (Spider). It needs
two small CSV files from the repository; without them it is skipped.

Parts 1 and 2 use fixed random seeds and write no files.
""")

code(r"""
import os
import subprocess
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

T_START = time.time()


def find_repo():
    # The repository root: the folder holding twinmem/ (this notebook's parent folder in a checkout), else a clone of
    # REPO_URL next to the notebook. Returns None when neither is available; Parts 2 and 3 are then skipped.
    for d in (os.getcwd(), os.path.dirname(os.getcwd())):
        if os.path.isfile(os.path.join(d, "twinmem", "__init__.py")):
            return d
    if REPO_URL:
        dest = os.path.abspath("model-remembers-mistakes")
        if not os.path.isdir(dest):
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", REPO_URL, dest], check=True)
        return dest
    return None


REPO = find_repo()
if REPO and REPO not in sys.path:
    sys.path.insert(0, REPO)
print("repository:", REPO or "not found (Parts 2 and 3 will be skipped; set REPO_URL in the first cell)")
SEED = 20261205


def make_rng(tag):
    # One independent, reproducible random stream per experiment.
    return np.random.default_rng([SEED, tag])


# Colour-blind-safe palette (Okabe-Ito). The two starts keep their colours in every figure.
COL = {
    "correct": "#0072B2",   # correct start (blue)
    "wrong": "#D55E00",     # wrong start (vermillion)
    "sim": "#000000",       # simulation (black)
    "formula": "#009E73",   # exact formula of the model (green)
    "approx": "#CC79A7",    # simplified model: one rate, or twin-only (purple)
    "test": "#E69F00",      # one-round test (orange)
    "random": "#999999",    # random choice (grey)
    "kappa": "#56B4E9",     # smoothed forecast (sky blue)
}

plt.rcParams.update({
    "figure.figsize": (7.5, 4.0),
    "figure.dpi": 100,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## 1. The simulator

Questions $2k$ and $2k+1$ are the two twins of pair $k$. `simulate_twins` follows Assumption 4.1 exactly:

$$\Pr(X_q^t = 1 \mid \text{generation } t-1) = b_q + d_q\, X_{\bar q}^{t-1}.$$

Updates are synchronous: every answer of generation $t$ reads the records of generation $t-1$. The function runs
$R$ independent replicate runs at once and returns all 0/1 outcomes.

`simulate_matrix` follows Assumption 4.5: each answer may read any earlier record $v$ with weight $M_{qv} \ge 0$, on
top of a baseline $b_q$, with $b_q + \sum_v M_{qv} \le 1$.
""")

code(r"""
def simulate_twins(a, b, start, T, R, rng):
    # Assumption 4.1. a, b: arrays of length 2N; questions 2k and 2k+1 are twins.
    # start: 0/1 array of length 2N (the starting records X^0).
    # Returns a uint8 array X of shape (R, T+1, 2N); X[:, 0] is the start.
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.size % 2 == 0 and ((0 <= a) & (a <= 1) & (0 <= b) & (b <= 1)).all()
    d = a - b
    twin = np.arange(a.size) ^ 1                     # index of the twin
    X = np.empty((R, T + 1, a.size), dtype=np.uint8)
    X[:, 0] = start
    for t in range(1, T + 1):
        p = b + d * X[:, t - 1, twin]                # reads generation t-1 only
        X[:, t] = rng.random(p.shape) < p
    return X


def simulate_matrix(M, b, start, T, R, rng):
    # Assumption 4.5. M[q, v] >= 0 is how much the answer to q depends on the record of v.
    M = np.asarray(M, float)
    b = np.asarray(b, float)
    assert (M >= 0).all() and (b >= 0).all() and (b + M.sum(axis=1) <= 1 + 1e-12).all()
    X = np.empty((R, T + 1, b.size), dtype=np.uint8)
    X[:, 0] = start
    for t in range(1, T + 1):
        p = b + X[:, t - 1].astype(float) @ M.T
        X[:, t] = rng.random(p.shape) < p
    return X


def expected_accuracy(a, b, start, T):
    # Exact expectation p_q^t from p_q^t = b_q + d_q p_twin^(t-1) (Proposition 4.2). Shape (T+1, 2N).
    a, b = np.asarray(a, float), np.asarray(b, float)
    d, twin = a - b, np.arange(a.size) ^ 1
    p = np.empty((T + 1, a.size))
    p[0] = start
    for t in range(1, T + 1):
        p[t] = b + d * p[t - 1, twin]
    return p


def difference_formula(a, b, T):
    # Closed form of Proposition 4.2 for runs started fully apart (D^0 = 1 on every question):
    # D^(2m) = rho^m, D^(2m+1) = d_q rho^m. Shape (T+1, 2N).
    d = np.asarray(a, float) - np.asarray(b, float)
    rho = d * d[np.arange(d.size) ^ 1]
    t = np.arange(T + 1)[:, None]
    m = t // 2
    return np.where(t % 2 == 0, rho ** m, d * rho ** m)
""")

md(r"""
### Self-test against Proposition 4.2

Four pairs, chosen to cover the cases of the proposition: a moderate pair, a pair of near-copiers, a pair with one
**negative** sensitivity ($d = -0.6$, so $\rho = -0.48$ and the difference changes sign), and a pair with one
insensitive twin ($\rho = 0$, so the difference is zero from generation 2 on). We run $R = 20\,000$ replicates
from each start and compare the simulated difference with the closed form at every question and generation.

The Monte Carlo standard error of each simulated difference is
$\sqrt{p_c(1-p_c)/R + p_w(1-p_w)/R}$, where $p_c, p_w$ are the exact probabilities in the two runs. We require
every deviation to be within 4 standard errors, and the mean squared z-score to be close to 1 (which would fail if
the standard error were too generous). Two deliberately wrong formulas must fail the same test.
""")

code(r"""
test_pairs = [((0.90, 0.10), (0.80, 0.20)),   # d = 0.8, 0.6   rho = 0.48
              ((0.99, 0.00), (0.97, 0.02)),   # near-copiers   rho = 0.94
              ((0.20, 0.80), (0.90, 0.10)),   # d = -0.6, 0.8  rho = -0.48
              ((0.50, 0.50), (0.95, 0.15))]   # d = 0, 0.8     rho = 0
a_t = np.array([q[0] for pair in test_pairs for q in pair])
b_t = np.array([q[1] for pair in test_pairs for q in pair])
R_TEST, T_TEST = 20_000, 8

rng = make_rng(1)
Xc = simulate_twins(a_t, b_t, np.ones(a_t.size), T_TEST, R_TEST, rng)
Xw = simulate_twins(a_t, b_t, np.zeros(a_t.size), T_TEST, R_TEST, rng)
D_sim = Xc.mean(axis=0) - Xw.mean(axis=0)               # shape (T+1, 8)

pc = expected_accuracy(a_t, b_t, np.ones(a_t.size), T_TEST)
pw = expected_accuracy(a_t, b_t, np.zeros(a_t.size), T_TEST)
se = np.sqrt((pc * (1 - pc) + pw * (1 - pw)) / R_TEST)


def zscores(D_claimed):
    exact = se == 0                                       # e.g. generation 0: no randomness at all
    assert np.allclose(D_sim[exact], D_claimed[exact])
    return (D_sim[~exact] - D_claimed[~exact]) / se[~exact]


z = zscores(difference_formula(a_t, b_t, T_TEST))
print(f"checks: {z.size} (question, generation) cells with randomness")
print(f"standard error per cell: {se[se > 0].min():.4f} to {se.max():.4f}; tolerance 4 SE = up to {4 * se.max():.4f}")
print(f"largest |z| = {np.abs(z).max():.2f}, mean z^2 = {np.mean(z ** 2):.2f} (expected about 1)")
assert np.abs(z).max() < 4
assert 0.5 < np.mean(z ** 2) < 1.5

# Negative controls: the same test must reject wrong formulas.
z_abs = zscores(difference_formula(np.maximum(a_t, b_t), np.minimum(a_t, b_t), T_TEST))   # uses |d|
d_bar = (a_t - b_t).mean()
z_one = zscores(np.repeat((d_bar ** np.arange(T_TEST + 1))[:, None], a_t.size, axis=1))
print(f"wrong formula 1 (sign of d ignored): largest |z| = {np.abs(z_abs).max():.0f}")
print(f"wrong formula 2 (one average rate):  largest |z| = {np.abs(z_one).max():.0f}")
assert np.abs(z_abs).max() > 20 and np.abs(z_one).max() > 20
print("self-test passed")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## 2. A population of pairs

We draw $N = 164$ pairs of three kinds. **This is a simulated population, chosen by hand to resemble the data in
broad outline; it is not the measured population, and its rates are not fitted to any data.** It has as many pairs
as the measured data (164), and its rates were chosen so that the simulated gap is about 0.45 at generation 1 and
settles between 0.1 and 0.25 by generation 60. Its counts (for example 40 copier pairs, or the top quarter of 41
pairs used in Experiment C) are properties of this simulation, not measurements; the measured pairs are in Part 2.

| Kind | Pairs | Rates of each twin |
|---|---|---|
| copier pair | 40 | $1 - a_q \sim \mathrm{Beta}(0.5, 100)$ and $b_q \sim \mathrm{Beta}(0.5, 100)$: $a$ close to 1, $b$ close to 0 |
| mixed pair | 16 | one twin as in a copier pair, the other as in a weak pair |
| weak pair | 108 | $b_q \sim \mathrm{Beta}(2, 3)$, $d_q = (1 - b_q)\,u_q$ |

In a weak pair both twins share a pair-level value $u \sim \mathrm{Beta}(2, 3)$, and each twin uses
$u_q = \mathrm{clip}(u + 0.1\,z_q,\ 0,\ 1)$ with $z_q$ standard normal. This makes the two twins' sensitivities
positively correlated. All sensitivities are non-negative and $a_q \le 1$ by construction.
""")

code(r"""
N_PAIRS = 164
N_COPIER, N_MIXED = 40, 16            # the remaining 108 pairs are weak
COPIER_ERR = (0.5, 100)               # Beta parameters of 1 - a and of b for a near-copier
WEAK_B, WEAK_U, TWIN_NOISE = (2, 3), (2, 3), 0.10


def draw_population(rng):
    kind = np.array(["copier"] * N_COPIER + ["mixed"] * N_MIXED + ["weak"] * (N_PAIRS - N_COPIER - N_MIXED))
    rng.shuffle(kind)
    a, b = np.empty(2 * N_PAIRS), np.empty(2 * N_PAIRS)

    def copier():
        return 1 - rng.beta(*COPIER_ERR), rng.beta(*COPIER_ERR)

    def weak(u):
        bq = rng.beta(*WEAK_B)
        uq = np.clip(u + TWIN_NOISE * rng.standard_normal(), 0, 1)
        return bq + (1 - bq) * uq, bq

    for k in range(N_PAIRS):
        u = rng.beta(*WEAK_U)
        if kind[k] == "copier":
            rates = [copier(), copier()]
        elif kind[k] == "weak":
            rates = [weak(u), weak(u)]
        else:
            rates = [copier(), weak(u)]
            if rng.random() < 0.5:
                rates.reverse()
        (a[2 * k], b[2 * k]), (a[2 * k + 1], b[2 * k + 1]) = rates
    return a, b, kind


a, b, kind = draw_population(make_rng(2))
d = a - b
rho = d[0::2] * d[1::2]                # round-trip factor of each pair
Q = a.size                             # 328 questions
assert (d >= 0).all() and (a <= 1).all()


def G(m):
    # Expected gap at even generation 2m, eq. (moment): the m-th moment of the round-trip factors.
    return np.mean(rho ** m)


print(f"questions: {Q}, pairs: {N_PAIRS} ({N_COPIER} copier, {N_MIXED} mixed, {N_PAIRS - N_COPIER - N_MIXED} weak)")
print(f"mean a = {a.mean():.3f}, mean b = {b.mean():.3f}, mean d = {d.mean():.3f}")
print(f"correlation of twin sensitivities: {np.corrcoef(d[0::2], d[1::2])[0, 1]:.2f}")
print(f"round-trip factor: median {np.median(rho):.3f}, largest {rho.max():.4f}, "
      f"pairs with rho >= 0.9: {(rho >= 0.9).sum()}")
""")

code(r"""
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.hist(rho, bins=np.linspace(0, 1, 41), color=COL["random"], edgecolor="white")
ax.set_xlabel("round-trip factor $\\rho = d_q d_{\\bar q}$ of a pair")
ax.set_ylabel("number of pairs")
ax.set_title("Most pairs pass little of a difference on; 40 copier pairs sit near 1")
plt.show()
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Experiment A. A fade, then a plateau (Propositions 4.2 and 4.3)

We run the loop for 60 generations from both starts, 2,000 replicates each. The first figure shows the accuracy of
the two runs. The second shows the gap with three curves:

* **simulated**: mean over replicates, with the 5 to 95 percent range across replicates;
* **per-pair formula**: $\frac{1}{N}\sum_k \rho_k^m$ at generation $2m$ (eq. moment), and the mean of
  $d_q \rho^m$ at generation $2m+1$ (Proposition 4.2);
* **one-rate model**: every question gets the population-average $\bar a$ and $\bar b$, so the gap is
  $(\bar a - \bar b)^t$.

The formula follows the simulation. The one-rate model starts at the same value at generation 1, but it predicts
that the gap is gone within about ten generations (Proposition 4.3, item 3).
""")

code(r"""
T = 60
R_MAIN = 2000
rng = make_rng(3)
Xc = simulate_twins(a, b, np.ones(Q), T, R_MAIN, rng)
Xw = simulate_twins(a, b, np.zeros(Q), T, R_MAIN, rng)
acc_c, acc_w = Xc.mean(axis=2), Xw.mean(axis=2)          # accuracy per replicate and generation
gap_runs = acc_c - acc_w                                  # gap of each replicate pair of runs
gap_sim = gap_runs.mean(axis=0)
gap_formula = difference_formula(a, b, T).mean(axis=1)
gap_onerate = (a.mean() - b.mean()) ** np.arange(T + 1)
gens = np.arange(T + 1)

fig, ax = plt.subplots()
for acc, key, label in [(acc_c, "correct", "correct start"), (acc_w, "wrong", "wrong start")]:
    lo, hi = np.percentile(acc, [5, 95], axis=0)
    ax.fill_between(gens, lo, hi, color=COL[key], alpha=0.25, lw=0)
    ax.plot(gens, acc.mean(axis=0), color=COL[key], lw=2, label=label)
ax.set_xlabel("generation")
ax.set_ylabel("accuracy (share of questions)")
ax.set_ylim(0, 1)
ax.legend(loc="upper right")
ax.set_title("The two runs approach each other but stay apart for 60 generations")
plt.show()
""")

code(r"""
fig, ax = plt.subplots()
lo, hi = np.percentile(gap_runs, [5, 95], axis=0)
ax.fill_between(gens, lo, hi, color=COL["sim"], alpha=0.15, lw=0, label="simulated, 5-95% of replicates")
ax.plot(gens, gap_sim, color=COL["sim"], lw=2, label="simulated, mean")
ax.plot(gens, gap_formula, color=COL["formula"], lw=2, ls="--", label="per-pair formula (Prop. 4.2)")
ax.plot(gens, gap_onerate, color=COL["approx"], lw=2, ls=":", label="one-rate model (average a, b)")
ax.set_xlabel("generation")
ax.set_ylabel("gap (share of questions)")
ax.set_ylim(0, 1.02)
ax.legend()
ax.set_title("The gap fades fast, then holds; one average rate loses it in ten generations")
plt.show()

print("generation   simulated   formula   one-rate")
for t in [1, 2, 10, 20, 40, 60]:
    print(f"{t:10d}   {gap_sim[t]:9.3f}   {gap_formula[t]:7.3f}   {gap_onerate[t]:8.1e}")
first = np.argmax(gap_onerate < 0.01)
print(f"one-rate model: gap below 0.01 from generation {first} on")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Experiment B. The fade slows down (Proposition 4.3, item 2)

Let $r(m) = G(m+1)/G(m)$ be the share of the gap kept over one round trip, from generation $2m$ to $2m+2$.
Proposition 4.3 says $r(m)$ never decreases and tends to the largest round-trip factor. The reason is selection:
pairs with small factors lose their share first, so what is left is made of ever stickier pairs. No pair becomes
stickier with age.

The left panel shows $r(m)$ from the simulation (ratio of mean gaps) and from the formula. It rises from about
0.3 to about 0.98 within five round trips and then creeps towards the largest factor, which it reaches only far
beyond generation 60.

The right panel shows the share kept over a *single* generation, $G_{t+1}/G_t$. For one pair, the step into an
odd generation keeps the average of the two sensitivities, $(d_q + d_{\bar q})/2$, and the step back keeps
$d_q d_{\bar q}$ divided by that average, which is smaller unless the twins are equal. So the per-generation share
alternates, and only the round-trip share is guaranteed to grow. In this population the twins of most pairs have
similar sensitivities, so for the whole population the alternation is too small to see (black and green). It is
large for the 16 mixed pairs, where one twin copies and the other does not (blue; simulated points are shown while
the mixed pairs' gap is above 0.1).
""")

code(r"""
M_RT = T // 2
m = np.arange(M_RT)
r_sim = gap_sim[2 * m + 2] / gap_sim[2 * m]
r_formula = np.array([G(k + 1) / G(k) for k in m])
step_sim = gap_sim[1:] / gap_sim[:-1]
step_formula = gap_formula[1:] / gap_formula[:-1]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
ax1.plot(m, r_sim, "o", color=COL["sim"], ms=4, label="simulated")
ax1.plot(m, r_formula, color=COL["formula"], lw=2, label="formula")
ax1.axhline(rho.max(), color=COL["random"], ls=":", lw=1.5)
ax1.text(M_RT - 1, rho.max() + 0.015, f"largest factor {rho.max():.3f}", ha="right", color="0.35", fontsize=9)
ax1.set_xlabel("round trip m (generation 2m to 2m+2)")
ax1.set_ylabel("share of gap kept per round trip")
ax1.set_ylim(0, 1.08)
ax1.legend(loc="lower right")
ax1.set_title("Per round trip: kept share only grows")

mixed_q = np.repeat(kind == "mixed", 2)                  # questions of the 16 mixed pairs
gap_mix_sim = (Xc[:, :, mixed_q].mean(axis=(0, 2)) - Xw[:, :, mixed_q].mean(axis=(0, 2)))
gap_mix_formula = difference_formula(a, b, T)[:, mixed_q].mean(axis=1)
step_mix_sim = gap_mix_sim[1:] / gap_mix_sim[:-1]
step_mix_formula = gap_mix_formula[1:] / gap_mix_formula[:-1]
show = gap_mix_formula[:-1] > 0.1                          # ratios of tiny gaps are mostly noise

ax2.plot(gens[:-1], step_sim, "o", color=COL["sim"], ms=3, label="all pairs, simulated")
ax2.plot(gens[:-1], step_formula, color=COL["formula"], lw=1.2, label="all pairs, formula")
ax2.plot(gens[:-1][show], step_mix_sim[show], "s", color=COL["kappa"], ms=4, label="mixed pairs, simulated")
ax2.plot(gens[:-1], step_mix_formula, color=COL["kappa"], lw=1.2, label="mixed pairs, formula")
ax2.set_xlim(-0.5, 20.5)
ax2.set_ylim(0, 1.08)
ax2.set_xlabel("generation t (step t to t+1)")
ax2.set_ylabel("share of gap kept per generation")
ax2.legend(loc="lower right", fontsize=9)
ax2.set_title("Per generation: kept share can alternate")
fig.tight_layout()
plt.show()

print("r(m) formula at m = 0, 1, 5, 29:", np.round(r_formula[[0, 1, 5, 29]], 3))
print("r(m) formula far out, m = 100, 300:", round(G(101) / G(100), 4), round(G(301) / G(300), 4),
      f"(largest factor {rho.max():.4f})")
print("non-decreasing (formula):", bool(np.all(np.diff(r_formula) >= -1e-12)))
print("single-generation share, all pairs, t = 0..5 (formula):", np.round(step_formula[:6], 3))
print("single-generation share, mixed pairs, t = 0..5 (formula):", np.round(step_mix_formula[:6], 3))
print(f"largest dip of the all-pairs single-generation share (formula): {-np.diff(step_formula).min():.1e}")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Experiment C. A short test finds the pairs that carry the gap (Proposition 4.3, item 4; Proposition 4.4, item 1)

Proposition 4.3, item 4 says that at a long horizon the gap sits on the pairs whose factor is close to one: at
generation 60 ($m = 30$), the pairs with $\rho < 0.9$ contribute at most $0.9^{30} \approx 0.04$ in total.

In practice the factors are unknown. A *one-round test* estimates them: for each question, plant a right record
$n$ times and a wrong record $n$ times, count right answers, and set $\hat d_q = \hat a_q - \hat b_q$ and
$\hat\rho = \hat d_q \hat d_{\bar q}$. We rank the pairs by $\hat\rho$, keep the top quarter (164 // 4 = 41 pairs of
the simulated population; the paper's 44 top-ranked pairs are a count on the measured data, used in Part 2), and ask
what share of the expected generation-60 gap these pairs carry. A pair's share is $\rho_k^{30}$ divided by the sum
over all pairs; we use the expected value because the simulated contribution of a single pair is noisy (the total
agrees with the simulated gap of Experiment A). We repeat the test 200 times for each $n$, and compare with the
top quarter by the true factor and with 41 pairs chosen at random.

Ranking works with few calls here because this population has a wide margin: every copier pair has $\rho > 0.9$
and every other pair $\rho < 0.6$. Proposition 4.4, item 1 needs exactly such a margin. Its guarantee is
conservative (it asks for several hundred calls per rate), and pairs inside a margin can fall on either side.
Ranking *within* the copier pairs, where there is no margin, is harder; the printout below shows this for the top
20 pairs.
""")

code(r"""
N_VALUES = [5, 10, 20, 40, 80]
N_DRAWS = 200
TOP = N_PAIRS // 4

pair_gap60 = rho ** 30 / N_PAIRS             # expected contribution of each pair to the generation-60 gap
print(f"expected gap at generation 60: {pair_gap60.sum():.3f} (simulated in Experiment A: {gap_sim[T]:.3f})")
print(f"contribution of pairs with rho < 0.9: {pair_gap60[rho < 0.9].sum():.1e} "
      f"(Proposition 4.3, item 4 bound: 0.9^30 = {0.9 ** 30:.3f})")
print(f"largest factor outside the copier pairs: {rho[kind != 'copier'].max():.3f}; "
      f"smallest copier-pair factor: {rho[kind == 'copier'].min():.3f}")


def one_round_test(n, rng):
    # Counts of right answers in n calls with a right record (A) and n calls with a wrong record (B).
    return rng.binomial(n, a), rng.binomial(n, b)


def top_share(score, rng, top=TOP):
    # Share of the generation-60 gap carried by the `top` pairs with the highest score (ties broken at random).
    order = np.lexsort((rng.random(score.size), -score))
    return pair_gap60[order[:top]].sum() / pair_gap60.sum()


rng = make_rng(4)
share_oracle = top_share(rho, rng)
share_oracle20 = top_share(rho, rng, 20)
share_test = np.empty((len(N_VALUES), N_DRAWS))
share_test20 = np.empty((len(N_VALUES), N_DRAWS))
share_random = np.empty(N_DRAWS)
for i, n in enumerate(N_VALUES):
    for j in range(N_DRAWS):
        A, B = one_round_test(n, rng)
        dh = (A - B) / n
        share_test[i, j] = top_share(dh[0::2] * dh[1::2], rng)
        share_test20[i, j] = top_share(dh[0::2] * dh[1::2], rng, 20)
for j in range(N_DRAWS):
    share_random[j] = pair_gap60[rng.choice(N_PAIRS, TOP, replace=False)].sum() / pair_gap60.sum()

fig, ax = plt.subplots()
lo, hi = np.percentile(share_test, [5, 95], axis=1)
ax.fill_between(N_VALUES, lo, hi, color=COL["test"], alpha=0.3, lw=0)
ax.plot(N_VALUES, share_test.mean(axis=1), "o-", color=COL["test"], lw=2, label="top quarter by one-round test")
ax.axhline(share_oracle, color=COL["sim"], ls="--", lw=1.5, label="top quarter by true factor")
rlo, rhi = np.percentile(share_random, [5, 95])
ax.axhspan(rlo, rhi, color=COL["random"], alpha=0.25, lw=0)
ax.axhline(share_random.mean(), color=COL["random"], lw=2, label="41 random pairs")
ax.set_xscale("log")
ax.set_xticks(N_VALUES)
ax.set_xticklabels(N_VALUES)
ax.minorticks_off()
ax.set_xlabel("calls per rate in the test (n)")
ax.set_ylabel("share of generation-60 gap")
ax.set_ylim(0, 1.05)
ax.legend(loc="center right")
ax.set_title("Five calls per rate find the quarter of pairs that holds the gap")
plt.show()

for i, n in enumerate(N_VALUES):
    print(f"n = {n:2d}: share {share_test[i].mean():.3f} (5-95%: {lo[i]:.3f} to {hi[i]:.3f})")
print(f"true factor: {share_oracle:.3f}; random: {share_random.mean():.3f} ({rlo:.3f} to {rhi:.3f})")
print(f"top 20 pairs (inside the copiers, no margin): true factor {share_oracle20:.3f}; one-round test "
      + ", ".join(f"n={n}: {share_test20[i].mean():.3f}" for i, n in enumerate(N_VALUES)))
r0, r1, delta = 0.5, 0.9, 0.1
print(f"for comparison, the guarantee of Proposition 4.4, item 1 with r0 = {r0}, r1 = {r1}, delta = {delta} asks for "
      f"n >= {16 / (r1 - r0) ** 2 * np.log(4 * N_PAIRS / delta):.0f} calls per rate")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Experiment D. A short test cannot size the gap far ahead (Proposition 4.4, items 2 and 3)

Now we use the same test to *forecast* the expected gap at generation 60, $G(30) = \frac{1}{N}\sum_k \rho_k^{30}$,
by plugging in the estimates. Three forecasts:

* **raw plug-in**: $\frac{1}{N}\sum_k \hat\rho_k^{30}$;
* **smoothed** with a pseudo-count $\kappa$: $\tilde a = (A + \kappa)/(n + 2\kappa)$, likewise $\tilde b$, then the
  same formula, for $\kappa = 0.5$ and $\kappa = 1$.

The raw forecast counts every copier pair whose $4n$ calls show no exception as keeping its difference forever, so it
over-predicts. Smoothing caps every pair at $|\tilde\rho|^{m} \le \exp(-4m\kappa/(n+2\kappa))$ (dotted lines),
which at small $n$ is close to zero, so it under-predicts. Each forecast is shown as the median and the 5 to 95
percent range over 200 repeated tests.
""")

code(r"""
M_H = 30                                    # generation 60 = 30 round trips
G_true = G(M_H)
rng = make_rng(5)
KAPPAS = [0.5, 1.0]
fc = {"raw": np.empty((len(N_VALUES), N_DRAWS))}
for kap in KAPPAS:
    fc[kap] = np.empty((len(N_VALUES), N_DRAWS))
for i, n in enumerate(N_VALUES):
    for j in range(N_DRAWS):
        A, B = one_round_test(n, rng)
        dh = (A - B) / n
        fc["raw"][i, j] = np.mean((dh[0::2] * dh[1::2]) ** M_H)
        for kap in KAPPAS:
            dt = ((A + kap) - (B + kap)) / (n + 2 * kap)
            fc[kap][i, j] = np.mean((dt[0::2] * dt[1::2]) ** M_H)

fig, ax = plt.subplots()
styles = [("raw", COL["test"], "-", "raw plug-in"),
          (0.5, COL["kappa"], "-", "smoothed, $\\kappa$ = 0.5"),
          (1.0, COL["approx"], "-", "smoothed, $\\kappa$ = 1")]
n_fine = np.geomspace(N_VALUES[0], N_VALUES[-1], 100)
for key, col, ls, label in styles:
    lo, med, hi = np.percentile(fc[key], [5, 50, 95], axis=1)
    ax.fill_between(N_VALUES, lo, hi, color=col, alpha=0.25, lw=0)
    ax.plot(N_VALUES, med, "o" + ls, color=col, lw=2, label=label)
    if key != "raw":
        ax.plot(n_fine, np.exp(-4 * M_H * key / (n_fine + 2 * key)), ":", color=col, lw=1.5)
ax.plot([], [], ":", color="0.4", lw=1.5, label="cap $e^{-4m\\kappa/(n+2\\kappa)}$, same colour")
ax.axhline(G_true, color=COL["sim"], ls="--", lw=1.5, label="true expected gap")
ax.set_xscale("log")
ax.set_xticks(N_VALUES)
ax.set_xticklabels(N_VALUES)
ax.minorticks_off()
ax.set_xlabel("calls per rate in the test (n)")
ax.set_ylabel("forecast gap at generation 60\n(share of questions)")
ax.set_ylim(0, 0.6)
ax.legend(loc="upper right", fontsize=9)
ax.set_title("Plug-in forecasts miss the generation-60 gap in both directions")
plt.show()

print(f"true expected gap at generation 60: {G_true:.3f} (simulated {gap_sim[T]:.3f})")
for i, n in enumerate(N_VALUES):
    row = "  ".join(f"{str(k):>4}: {np.median(fc[k][i]):.3f}" for k in fc)
    bound = "  ".join(f"bound k={k}: {np.exp(-4 * M_H * k / (n + 2 * k)):.1e}" for k in KAPPAS)
    print(f"n = {n:2d}  median forecast  {row}   |  {bound}")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## Experiment E. Who reads whom (Proposition 4.6)

Assumption 4.5 allows each answer to read several records. The difference between the two runs then obeys
$D^t = M^t D^0$, so the expected gap is the mean of $M^t \mathbf{1}$.

**(i) A self term.** Each answer now also reads its own previous answer. We keep the row sums valid by mixing:
with probability $\sigma$ the answer repeats its own previous answer; otherwise it behaves as before. So
$M_{qq} = \sigma$, $M_{q\bar q} = (1-\sigma)\,d_q$ and the baseline becomes $(1-\sigma)\,b_q$. Each $\sigma$ is
simulated with 1,000 replicates per start. The gap at generation 20 grows with $\sigma$, matches the prediction from
powers of $M$, and never falls below $\sigma^{20}$ (Proposition 4.6, item 3: $D_q^t \ge M_{qq}^t D_q^0$). A memory with a self-loop
keeps a difference even where the twin does not pass it back.
""")

code(r"""
T_E = 20
R_E = 1000
twin = np.arange(Q) ^ 1


def self_matrix(sigma):
    M = np.zeros((Q, Q))
    M[np.arange(Q), np.arange(Q)] = sigma
    M[np.arange(Q), twin] = (1 - sigma) * d
    return M, (1 - sigma) * b


def matrix_gap(M, t):
    return np.mean(np.linalg.matrix_power(M, t) @ np.ones(Q))


rng = make_rng(6)
SIGMAS = [0.0, 0.25, 0.5, 0.75, 0.9]
sim20, se20 = [], []
for s in SIGMAS:
    M, b_s = self_matrix(s)
    g = (simulate_matrix(M, b_s, np.ones(Q), T_E, R_E, rng)[:, T_E].mean(axis=1)
         - simulate_matrix(M, b_s, np.zeros(Q), T_E, R_E, rng)[:, T_E].mean(axis=1))
    sim20.append(g.mean())
    se20.append(g.std(ddof=1) / np.sqrt(R_E))
s_fine = np.linspace(0, 0.95, 39)
pred20 = [matrix_gap(self_matrix(s)[0], T_E) for s in s_fine]

fig, ax = plt.subplots()
ax.plot(s_fine, pred20, color=COL["formula"], lw=2, label="prediction from powers of M")
ax.errorbar(SIGMAS, sim20, yerr=2 * np.array(se20), fmt="o", color=COL["sim"], ms=6, capsize=3,
            label="simulated (mean, 2 SE)")
ax.plot(s_fine, s_fine ** T_E, ls=":", color=COL["random"], lw=1.5, label="lower bound $\\sigma^{20}$ (Prop. 4.6, item 3)")
ax.set_xlabel("self-sensitivity $\\sigma$")
ax.set_ylabel("gap at generation 20\n(share of questions)")
ax.set_ylim(0, 1)
ax.legend(loc="upper left")
ax.set_title("Reading its own previous answer keeps more of the gap")
plt.show()

for s, g, e in zip(SIGMAS, sim20, se20):
    p = matrix_gap(self_matrix(s)[0], T_E)
    print(f"sigma = {s:4.2f}: simulated {g:.4f} (SE {e:.4f}), matrix {p:.4f}, z = {(g - p) / e:+.1f}")
""")

md(r"""
**(ii) More reading, more memory.** Now keep the twin read exactly as in Assumption 4.1 and add weak positive reads
of four other questions chosen at random (not the question itself and not its twin). Each question spends a share
$\eta = 0.6$ of its headroom $1 - a_q$ on these reads, split equally, so row sums stay at most one. We simulate this
full matrix (1,000 replicates per start, 60 generations) and compare it with two forecasts: the twin-only forecast of
Proposition 4.2, which ignores the extra reads, and the full-matrix forecast $\mathrm{mean}(M^t\mathbf{1})$. By
Proposition 4.6, item 3 the twin-only forecast can only be too low.
""")

code(r"""
ETA, N_OTHER = 0.6, 4
rng = make_rng(7)
M_full = np.zeros((Q, Q))
M_full[np.arange(Q), twin] = d
for q in range(Q):
    others = rng.choice(np.setdiff1d(np.arange(Q), [q, twin[q]]), N_OTHER, replace=False)
    M_full[q, others] += ETA * (1 - a[q]) / N_OTHER
print(f"largest row sum b + sum M: {(b + M_full.sum(axis=1)).max():.4f}")

Xc_f = simulate_matrix(M_full, b, np.ones(Q), T, R_E, rng)
Xw_f = simulate_matrix(M_full, b, np.zeros(Q), T, R_E, rng)
gap_runs_f = Xc_f.mean(axis=2) - Xw_f.mean(axis=2)
gap_full_formula = np.array([np.mean(np.linalg.matrix_power(M_full, t) @ np.ones(Q)) for t in gens])

fig, ax = plt.subplots()
lo, hi = np.percentile(gap_runs_f, [5, 95], axis=0)
ax.fill_between(gens, lo, hi, color=COL["sim"], alpha=0.15, lw=0, label="simulated, 5-95% of replicates")
ax.plot(gens, gap_runs_f.mean(axis=0), color=COL["sim"], lw=2, label="simulated, mean")
ax.plot(gens, gap_full_formula, color=COL["formula"], lw=2, ls="--", label="full-matrix forecast")
ax.plot(gens, gap_formula, color=COL["approx"], lw=2, ls=":", label="twin-only forecast")
ax.set_xlabel("generation")
ax.set_ylabel("gap (share of questions)")
ax.set_ylim(0, 1.02)
ax.legend()
ax.set_title("Extra positive reads add memory; the twin-only forecast is too low")
plt.show()

for t in [2, 10, 20, 60]:
    print(f"generation {t:2d}: simulated {gap_runs_f[:, t].mean():.3f}, full matrix {gap_full_formula[t]:.3f}, "
          f"twin-only {gap_formula[t]:.3f}")
print(f"spectral radius of M: {np.abs(np.linalg.eigvals(M_full)).max():.4f}")
""")

code(r"""
print(f"Part 1 finished in {time.time() - T_START:.1f} s")
""")

# ---------------------------------------------------------------------------------------------------------------
# PART 2: measured data
# ---------------------------------------------------------------------------------------------------------------
md(r"""
# Part 2: measured data

Everything in Part 2 is a **measurement on one language model (Qwen 27B, open weights) and one benchmark (the
development set of the Spider text-to-SQL benchmark)**. It shows how the model of Part 1 fares on these data; it
does not show that other models or tasks behave the same way.

The setting in brief (`data/spider/README.md` gives every column):

* 164 twin pairs: the same question in two wordings, 328 questions in all. In every generation the agent answers
  every question and is shown the stored answer of the question's twin. Every answer that executes is stored and
  replaces the old one.
* Four 60-generation runs from each start (seeds 2, 3, 4, 5). In the correct start every stored answer is right. In
  the wrong start 273 of the 328 are wrong; the other 55 questions have no wrong answer to plant, so they start the
  same in both runs.
* For each question, the two rates of Assumption 4.1 were counted on the two runs of *another* seed (2 and 3 swap, 4
  and 5 swap): $a$ = share right when the twin's stored answer was right, $b$ = share right when it was wrong.
  A one-round test measured the same two rates once more, with 24 calls per condition, on a frozen memory.

Gaps are given in **percentage points** (Part 1 used shares of questions). The paper's intervals resample
Spider's databases; the anonymised tables carry no database labels, so this notebook shows single runs instead of
intervals.
""")

code(r"""
import csv
import hashlib

T_PART2 = time.time()
PART2_FILES = ["pairs_anon.csv", "gap_by_round.csv"]
# SHA-256 of the files this notebook was checked against (after line endings are normalised to \n).
EXPECTED_SHA256 = {
    "pairs_anon.csv": "5b51e4fb392441a19421d4dd6e07ef9cf0fb8049b0c817d88f538104554b63ef",
    "gap_by_round.csv": "920b07aa110bb73d4928d7701c1d88b94d535bb0c7e2ed136348f34820d39f47",
}


def read_text(name):
    # Returns (text, where it came from), or (None, None) if the repository was not found.
    if REPO is None:
        return None, None
    path = os.path.join(REPO, "data", "spider", name)
    with open(path, encoding="utf-8") as fh:
        return fh.read().replace("\r\n", "\n"), os.path.relpath(path, REPO)


def parse_csv(text):
    # The files start with one comment line beginning with #. Returns a list of rows (dicts of strings).
    return list(csv.DictReader([ln for ln in text.splitlines() if not ln.startswith("#")]))


texts = {}
for name in PART2_FILES:
    text, where = read_text(name)
    if text is None:
        break
    texts[name] = text
    ok = hashlib.sha256(text.encode("utf-8")).hexdigest() == EXPECTED_SHA256[name]
    print(f"{name}: read from {where}" + ("" if ok else "  (WARNING: not the version this notebook was checked on)"))

HAVE_DATA = len(texts) == len(PART2_FILES)
if HAVE_DATA:
    pairs = parse_csv(texts["pairs_anon.csv"])          # one row per twin pair
    gap_rows = parse_csv(texts["gap_by_round.csv"])     # one row per generation
    assert len(pairs) == 164 and len(gap_rows) == 60
    print(f"{len(pairs)} pairs, {len(gap_rows)} generations")
else:
    print("Part 2 skipped: the repository's data/ folder was not found (set REPO_URL in the first cell).")


def run_part2(experiment):
    # Every experiment of Part 2 is a function; it runs only if the data were found.
    if HAVE_DATA:
        experiment()
    else:
        print("Part 2 skipped (no data).")
""")

md(r"""
## Rebuilding the per-pair formula and the averaged-rate baseline

`data/spider/README.md` describes how the paper's forecast is rebuilt; the functions below follow it and are
copied from the script that draws the paper's figures, where they are checked against the paper's scorer.

* `chain` runs the exact Markov chain of one pair over its four joint states (each twin right or wrong). Each twin
  is right with probability $a$ if its twin's answer of the previous generation is right and $b$ if it is wrong. By
  Proposition 4.2 its expected difference between two starts is $D^{2m} = \rho^m D^0$.
* **Per-pair formula**: for each target run (seed $t$), every pair's chain with the rates counted on the partner
  seed's runs (columns `fc<t>_a`, `fc<t>_b`), from the actual start records, correct start minus wrong start,
  averaged over the 328 questions. The paper's forecast is the mean over the four target runs.
* **Averaged-rate baseline**: the same, with every question's $a$ and $b$ replaced by their mean over the 328
  questions, so the gap is $x\,(\bar a - \bar b)^t$, where $x = 273/328$ is the share of questions that start apart.
* **One-round forecast**: the same chain with the one-round test's rates (columns `probe_a`, `probe_b`); for the 55
  questions without a wrong answer to plant, $b$ is the mean over the measured questions.

Each pair's chain is kept separately, so that later sections can split the gap by pair.
""")

code(r"""
SEEDS4 = (2, 3, 4, 5)
N_Q = 328
G60 = 60


def chain(a1, b1, a2, b2, x1, x2, G=60):
    # Expected accuracy of the two wordings: each is right with a if its twin's previous record is right, else b.
    p = {(x1, x2): 1.0}
    out = []
    for _ in range(G):
        q = {}
        for (s1, s2), pr in p.items():
            p1 = a1 if s2 else b1
            p2 = a2 if s1 else b2
            for n1 in (0, 1):
                for n2 in (0, 1):
                    q[(n1, n2)] = q.get((n1, n2), 0.0) + pr * (p1 if n1 else 1 - p1) * (p2 if n2 else 1 - p2)
        p = q
        out.append((p.get((1, 0), 0) + p.get((1, 1), 0), p.get((0, 1), 0) + p.get((1, 1), 0)))
    return np.array(out)


def pair_gaps(pairs, src):
    # Points of the 328-question gap carried by each pair, generations 1-60, with the rates <src>_a, <src>_b.
    # Shape (60, 164); summing over pairs gives the gap.
    out = np.empty((G60, len(pairs)))
    for j, r in enumerate(pairs):
        a1, b1, a2, b2 = (float(r[f"{src}_{c}_{k}"]) for k in (1, 2) for c in ("a", "b"))
        g = chain(a1, b1, a2, b2, 1 - int(r["start_note_wrong_in_gold_start_1"]),
                  1 - int(r["start_note_wrong_in_gold_start_2"]))
        w = chain(a1, b1, a2, b2, 1 - int(r["start_note_wrong_in_wrong_start_1"]),
                  1 - int(r["start_note_wrong_in_wrong_start_2"]))
        out[:, j] = 100 * (g - w).sum(1) / N_Q
    return out


def rebuild_baseline(pairs):
    # Every question's (a, b) replaced by the mean over the 328 of the same fc<t>_ rates; gap(r) = x (a - b)^r;
    # the paper's baseline is the mean over the four target seeds.
    x = np.mean([(1 - int(r[f"start_note_wrong_in_gold_start_{k}"])) - (1 - int(r[f"start_note_wrong_in_wrong_start_{k}"]))
                 for r in pairs for k in (1, 2)])
    rr = np.arange(1, 61)
    by_t, ab = {}, {}
    for t in SEEDS4:
        a = np.mean([float(r[f"fc{t}_a_{k}"]) for r in pairs for k in (1, 2)])
        b = np.mean([float(r[f"fc{t}_b_{k}"]) for r in pairs for k in (1, 2)])
        ab[t] = (a, b)
        by_t[t] = 100 * x * (a - b) ** rr
    return by_t, np.mean([by_t[t] for t in SEEDS4], 0), x, ab


def pcol(name):
    # One column of pairs_anon.csv as a float array (164 pairs).
    return np.array([float(r[name]) for r in pairs])


def gcol(name):
    # One column of gap_by_round.csv as a float array (generations 1-60).
    return np.array([float(r[name]) for r in gap_rows])


if HAVE_DATA:
    t0 = time.time()
    rounds = gcol("round").astype(int)
    assert list(rounds) == list(range(1, 61))
    obs = {"gold": {s: gcol(f"s{s}_gold_all") for s in SEEDS4},
           "wrong": {s: gcol(f"s{s}_wrong_all") for s in SEEDS4},
           "gap": {s: gcol(f"s{s}_gap_all") for s in SEEDS4}}
    obs_gap = gcol("mean4_gap_all")                           # observed four-run mean gap
    assert np.allclose(np.mean([obs["gap"][s] for s in SEEDS4], 0), obs_gap, atol=1e-4)

    pair_fc = {t: pair_gaps(pairs, f"fc{t}") for t in SEEDS4}  # per-pair formula, per target run
    pair_probe = pair_gaps(pairs, "probe")                     # per-pair forecast from the one-round test
    formula_by_t = {t: pair_fc[t].sum(1) for t in SEEDS4}
    formula = np.mean([formula_by_t[t] for t in SEEDS4], 0)
    forecast_probe = pair_probe.sum(1)
    baseline_by_t, baseline, x_start, ab_mean = rebuild_baseline(pairs)
    top44 = pcol("in_top44").astype(bool)
    print(f"rebuilt in {time.time() - t0:.1f} s; x = {x_start:.4f} ({round(x_start * N_Q)} of {N_Q} questions start apart)")
    for t in SEEDS4:
        print(f"averaged rates, target run s{t}: a = {ab_mean[t][0]:.4f}, b = {ab_mean[t][1]:.4f}")
else:
    print("Part 2 skipped (no data).")
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## M1. The gap by generation (Proposition 4.2; Proposition 4.3, item 3)

The left panel shows the accuracy of the two starts (thick: mean of four runs; thin: single runs). The right panel
shows the gap with the per-pair formula and the averaged-rate baseline. If Assumption 4.1 is a fair description, the
per-pair formula (Proposition 4.2, iterated pair by pair) should follow the observed gap; Proposition 4.3, item 3 says
that one averaged rate must lose it. This is a measurement on one model and one benchmark, and the formula's rates
come from other runs of the same loop, so it tests the model's description of the loop, not a forecast from
outside it.
""")

code(r"""
# Checked values. Formula, baseline and the observed gap at generations 1, 20 and 60 are copied from
# trackB/paper/figures/figure_data.json in the paper's repository (figure fig_shape, panel_b: per_pair_formula
# .check_against_printed[*].rebuilt, averaged_rate_baseline.check_against_printed[*].rebuilt,
# observed_error_bars[*].value). That file holds no observed value at generations 6 and 40 and no baseline value at
# generation 40; the observed values at 6 and 40 are the paper scorer's printed values (data/scores/spider/main_experiment.txt,
# section S1), which are rounded to 0.1, and the baseline at 40 is not checked.
EXPECTED = {
    "observed": {1: 45.960366, 6: 30.0, 20: 22.256098, 40: 19.1, 60: 18.064024},
    "formula": {1: 45.526145, 6: 29.735322, 20: 22.131221, 40: 18.683520, 60: 17.186338},
    "baseline": {1: 46.661326, 6: 2.584862, 20: 0.000786, 40: None, 60: 0.0},
}
TOL = 0.05     # points


def m1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for key, label in [("gold", "correct start"), ("wrong", "wrong start")]:
        colour = COL["correct" if key == "gold" else "wrong"]
        for s in SEEDS4:
            ax1.plot(rounds, obs[key][s], color=colour, lw=0.7, alpha=0.4)
        ax1.plot(rounds, np.mean([obs[key][s] for s in SEEDS4], 0), color=colour, lw=2, label=label)
    ax1.set_xlabel("generation")
    ax1.set_ylabel("accuracy (%)")
    ax1.set_ylim(0, 80)
    ax1.legend(loc="upper right")
    ax1.set_title("Accuracy from the two starts (4 runs each)")

    for s in SEEDS4:
        ax2.plot(rounds, obs["gap"][s], color=COL["sim"], lw=0.7, alpha=0.3)
    ax2.plot([], [], color=COL["sim"], lw=0.7, alpha=0.3, label="observed, single runs")
    ax2.plot(rounds, obs_gap, color=COL["sim"], lw=2, label="observed, mean of 4 runs")
    ax2.plot(rounds, formula, color=COL["formula"], lw=2, ls="--", label="per-pair formula (Prop. 4.2)")
    ax2.plot(rounds, baseline, color=COL["approx"], lw=2, ls=":", label="averaged-rate baseline")
    ax2.set_xlabel("generation")
    ax2.set_ylabel("gap, correct minus wrong start (points)")
    ax2.set_ylim(0, 60)
    ax2.legend(loc="upper right")
    ax2.set_title("The per-pair formula follows the gap; one rate loses it")
    fig.tight_layout()
    plt.show()

    print("generation | observed (expected) | formula (expected) | baseline (expected)")
    for g in (1, 6, 20, 40, 60):
        cells, i = [], g - 1
        for name, curve in (("observed", obs_gap), ("formula", formula), ("baseline", baseline)):
            e = EXPECTED[name][g]
            cells.append(f"{curve[i]:7.3f} ({'not checked' if e is None else f'{e:.3f}'})")
            if e is not None:
                assert abs(curve[i] - e) <= TOL, (name, g, curve[i], e)
        print(f"{g:10d} | " + " | ".join(cells))
    print(f"all checked values agree within {TOL} points")
    print("formula minus observed at generations 20 and 60: "
          f"{formula[19] - obs_gap[19]:+.1f} and {formula[59] - obs_gap[59]:+.1f} points")
    print(f"first generation with the baseline below 1 point: {int(np.argmax(baseline < 1)) + 1}")


run_part2(m1)
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## M2. Where the gap sits (Proposition 4.3, item 4)

Before the long runs, the 164 pairs were ranked by the product of their two sensitivities from the one-round test,
and the ranking was frozen. The figure splits the observed gap into the points carried by the 44 top-ranked pairs
(dark) and by the other 120 pairs (light), and draws the per-pair formula's split beside it. Proposition 4.3, item 4
says that at a long horizon only pairs with a factor near one keep a share; if the one-round ranking finds those
pairs, the dark band should keep most of the gap while the light band fades. One model, one benchmark.
""")

code(r"""
C_TOP, C_REST = "#4D4D4D", "#C4C4C4"
# Checked values copied from figure_data.json (figure fig_where, panel_a.checked_against).
EXPECTED_BANDS = {("top44", 1): 25.381098, ("top44", 60): 15.320122, ("rest", 1): 20.579268, ("rest", 60): 2.743902}


def m2():
    band = {"top44": gcol("mean4_gap_top44") * 88 / N_Q, "rest": gcol("mean4_gap_rest") * 240 / N_Q}
    assert np.allclose(band["top44"] + band["rest"], obs_gap, atol=1e-4)
    f_band = {"top44": np.mean([pair_fc[t][:, top44].sum(1) for t in SEEDS4], 0),
              "rest": np.mean([pair_fc[t][:, ~top44].sum(1) for t in SEEDS4], 0)}

    fig, ax = plt.subplots()
    ax.fill_between(rounds, 0, band["top44"], color=C_TOP, lw=0, label="observed: 44 top-ranked pairs")
    ax.fill_between(rounds, band["top44"], obs_gap, color=C_REST, lw=0, label="observed: other 120 pairs")
    ax.plot(rounds, obs_gap, color=COL["sim"], lw=1)
    ax.plot(rounds, f_band["top44"], color=COL["formula"], lw=2, ls="--", label="formula: 44 top-ranked pairs")
    ax.plot(rounds, formula, color=COL["formula"], lw=1.2, ls=(0, (2, 2)), label="formula: all pairs")
    ax.set_xlabel("generation")
    ax.set_ylabel("points of the gap")
    ax.set_ylim(0, 50)
    ax.legend(loc="upper right")
    ax.set_title("A quarter of the pairs, found in one round, keeps most of the gap")
    plt.show()

    print("generation | observed: top 44, other 120, share of top 44 | formula: top 44, other 120, share of top 44")
    for g in (1, 6, 20, 40, 60):
        i = g - 1
        print(f"{g:10d} | {band['top44'][i]:5.1f}  {band['rest'][i]:5.1f}  {band['top44'][i] / obs_gap[i]:5.1%}"
              f"        | {f_band['top44'][i]:5.1f}  {f_band['rest'][i]:5.1f}  {f_band['top44'][i] / formula[i]:5.1%}")
    for (name, g), e in EXPECTED_BANDS.items():
        assert abs(band[name][g - 1] - e) < 1e-3, (name, g)
    print("observed bands agree with the checked values at generations 1 and 60")


run_part2(m2)
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## M3. The share of the gap kept per round trip (Proposition 4.3, item 2)

A round trip is two generations: the difference goes to the twin and back. The figure shows $G(t+2)/G(t)$ for even
$t$, from the observed four-run mean (points) and from the per-pair formula (dashed). For pairs with factors in
$[0, 1]$, Proposition 4.3, item 2 says this share never decreases and tends to the largest factor; a single average
rate would keep it constant. The observed share is a ratio of two noisy numbers, so single points scatter; the
paper gives database-resampled intervals for it, which cannot be computed from the anonymised tables. One model,
one benchmark.
""")

code(r"""
# Checked values copied from figure_data.json (figure fig_where, panel_b: observed.values and
# per_pair_formula.values, the latter rounded to 4 decimals there).
EXPECTED_SHARE = {"observed": {2: 0.876016, 6: 0.964377, 20: 1.010274, 58: 0.963415},
                  "formula": {2: 0.877, 6: 0.9355, 20: 0.976, 58: 0.9936}}


def m3():
    ts = np.arange(2, 59, 2)
    share_obs = obs_gap[ts + 1] / obs_gap[ts - 1]       # index g - 1 holds generation g
    share_form = formula[ts + 1] / formula[ts - 1]

    fig, ax = plt.subplots()
    ax.axhline(1.0, color=COL["random"], lw=1)
    ax.plot(ts, share_obs, "o", color=COL["sim"], ms=5, label="observed (mean of 4 runs)")
    ax.plot(ts, share_form, color=COL["formula"], lw=2, ls="--", label="per-pair formula")
    ax.set_xlabel("generation t")
    ax.set_ylabel("share of the gap kept, G(t+2) / G(t)")
    ax.set_xlim(0, 61)
    ax.set_ylim(0.7, 1.1)
    ax.legend(loc="lower right")
    ax.set_title("The share kept per round trip rises towards 1")
    plt.show()

    for t in (2, 6, 20, 58):
        i = int(np.where(ts == t)[0][0])
        print(f"t = {t:2d}: observed {share_obs[i]:.3f}, formula {share_form[i]:.3f}")
        assert abs(share_obs[i] - EXPECTED_SHARE["observed"][t]) < 1e-4
        assert abs(share_form[i] - EXPECTED_SHARE["formula"][t]) < 1e-3
    print("formula share non-decreasing over t = 2..58:", bool(np.all(np.diff(share_form) >= -1e-12)))
    early, late = share_obs[ts <= 10], share_obs[ts >= 20]
    print(f"observed: mean share for t = 2..10: {early.mean():.3f}; for t = 20..58: {late.mean():.3f} "
          f"({(late >= 1).sum()} of {late.size} of these points at or above 1)")


run_part2(m3)
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## M4. The round-trip factors, and item 4 of Proposition 4.3 on the data

The figure shows the distribution of the round-trip factor $\rho = d_1 d_2$ over the 164 pairs, from the one-round
test's rates (left) and from one set of full-run rates (right: the rates counted on the runs of seed 3, which the
formula uses for target run 2). The dashed line marks 0.9. A factor of exactly 0 means that for one twin the
two rates were equal in the counted calls (for example, it was wrong in all of them).

**The threshold 0.9 was chosen after seeing the data.** The paper's scorer reports this analysis as a post hoc
block (S9 of `data/scores/spider/main_experiment.txt`) at 0.9 and, beside it for robustness, at 0.8 and 0.95; this notebook
shows 0.9 only. As the scorer does, a factor counts as at least the threshold when it is at least the threshold
minus $10^{-12}$ (float tolerance).

Proposition 4.3, item 4 says: if all factors are in $[0, 1]$ and both runs start fully apart, the pairs with
$\rho < 0.9$ contribute at most $(1 - \pi_{0.9})\,0.9^{30}$ to the gap at generation 60, where $\pi_{0.9}$ is the
share of pairs with $\rho \ge 0.9$; in particular less than $e^{-3} \approx 0.05$ (5 points). Below we compute, for
each of the four full-run rate sets, what the formula's generation-60 gap receives from the pairs with
$\rho < 0.9$, and check Proposition 4.2's closed form $D^{60} = \rho^{30} D^0$ pair by pair.

The checked values, from block S9 of the scorer at threshold 0.9 (one model, one benchmark):

* *Pairs (of 164) at or above 0.9* (S9a): 26 with the one-round test's rates; 43, 43, 44 and 42 with the full-run
  rates of target runs 2, 3, 4 and 5. The code below recounts them from `pairs_anon.csv` and asserts that its counts
  equal these.
* *Contribution of the pairs below 0.9 to the formula's gap at generation 60* (S9b): 0.109 points, interval
  $[0.043, 0.196]$ (databases resampled), of a formula gap of 17.19 points (means over the four target runs).
* *Bounds* (S9b, same units, per target run): the **exact** bound $100 \cdot 0.9^{30} \sum_q D^0_q / 328$ over the
  members of the below-threshold pairs, 2.49 to 2.56 points; the **requested** bound (share of pairs below)
  $\cdot\, 0.9^{30} \cdot 83.23$, which is exact only if the pairs below carry the average start difference, 2.58 to
  2.63; and the **conservative** bound (share of pairs below) $\cdot\, 0.9^{30} \cdot 100$, which is item 4's
  $(1 - \pi_{0.9})\,0.9^{30}$, 3.10 to 3.15. The contribution is far below all three.
* *Strong pairs that the one-round ranking misses* (S9c): of the pairs at or above 0.9 by full-run rates, 12 or 13
  (12, 13, 12, 12 for target runs 2 to 5) are outside the one-round test's top 44. On the observed gap, which the
  anonymised tables cannot split this way, the scorer (S9d) finds that these missed pairs carry 3.2 points
  $[1.3, 5.5]$ at generation 60 and all remaining pairs outside the top 44 carry $-0.5$ $[-3.1, 2.2]$.
""")

code(r"""
R_CUT = 0.9       # chosen after seeing the data (post hoc); the scorer's S9 also reports 0.8 and 0.95
FLOAT_TOL = 1e-12  # as in S9: a factor counts as >= R_CUT when it is >= R_CUT - 1e-12
M60 = 30           # generation 60 = 30 round trips
# Checked values copied from the paper scorer's output (data/scores/spider/main_experiment.txt, block S9, threshold 0.9).
S9A_AT_OR_ABOVE = {"probe": 26, "fc2": 43, "fc3": 43, "fc4": 44, "fc5": 42}   # S9a: pairs (of 164) with factor >= 0.9
S9C_OUTSIDE_TOP44 = {"fc2": 12, "fc3": 13, "fc4": 12, "fc5": 12}            # S9c: of those, outside the top 44
S9B_BELOW = {2: 0.118, 3: 0.100, 4: 0.140, 5: 0.078}     # S9b: contribution of pairs below 0.9 (points), per target
S9B_EXACT = {2: 2.507, 3: 2.507, 4: 2.494, 5: 2.559}     # S9b: exact bound per target
S9B_CONSERVATIVE = {2: 3.128, 3: 3.128, 4: 3.102, 5: 3.153}   # S9b: conservative bound per target


def factor(src):
    # Round-trip factor of each pair, (a_1 - b_1)(a_2 - b_2), from the rates the chain uses.
    return (pcol(f"{src}_a_1") - pcol(f"{src}_b_1")) * (pcol(f"{src}_a_2") - pcol(f"{src}_b_2"))


def m4():
    rho = {src: factor(src) for src in ["probe"] + [f"fc{t}" for t in SEEDS4]}
    for src in rho:
        assert np.allclose(rho[src], pcol(f"{src}_prod"), atol=1e-5)     # the table's own product column

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bins = np.round(np.linspace(-0.3, 1.0, 27), 10)     # rounded, so that 0 and 0.9 are exact bin edges
    for ax, src, colour, title in [(axes[0], "probe", COL["test"], "one-round test (24 calls per condition)"),
                                   (axes[1], "fc2", COL["formula"], "full-run rates (runs of seed 3)")]:
        ax.hist(rho[src], bins=bins, color=colour, edgecolor="white")
        ax.axvline(R_CUT, color=COL["sim"], ls="--", lw=1.2)
        n_hi = int((rho[src] >= R_CUT - FLOAT_TOL).sum())
        ax.text(R_CUT - 0.02, 0.97, f"{n_hi} pairs\nat or above 0.9", transform=ax.get_xaxis_transform(),
                ha="right", va="top", fontsize=9)
        ax.set_xlabel("round-trip factor $\\rho = d_1 d_2$")
        ax.set_title(title)
    axes[0].set_ylabel("number of pairs")
    fig.tight_layout()
    plt.show()

    print("rate source | pairs with rho >= 0.9 | rho exactly 0 | rho < 0 (smallest) | of these >= 0.9: outside top 44")
    for src, r in rho.items():
        hi = r >= R_CUT - FLOAT_TOL
        print(f"{src:11s} | {hi.sum():3d} of 164 ({hi.mean():5.1%})   | {(r == 0).sum():13d} | {(r < 0).sum():2d} ({r.min():+.3f})"
              f"       | {(hi & ~top44).sum():2d} of {hi.sum()}")
        assert hi.sum() == S9A_AT_OR_ABOVE[src], (src, hi.sum(), S9A_AT_OR_ABOVE[src])
        if src in S9C_OUTSIDE_TOP44:
            assert (hi & ~top44).sum() == S9C_OUTSIDE_TOP44[src], src
    print("counts at or above 0.9 equal the scorer's S9a, and the counts outside the top 44 equal S9c")

    # Item 4 on the full-run rates.
    d0 = np.array([sum(int(r[f"start_note_wrong_in_wrong_start_{k}"]) - int(r[f"start_note_wrong_in_gold_start_{k}"])
                       for k in (1, 2)) for r in pairs])            # questions of the pair that start apart: 0, 1 or 2
    print()
    print(f"start: {(d0 == 2).sum()} pairs start apart on both questions, {(d0 == 1).sum()} on one, {(d0 == 0).sum()} on none")
    print("target run | formula gap at 60 | from pairs with rho < 0.9 | exact bound | conservative bound | closed form check")
    below_all, bound_all = [], []
    for t in SEEDS4:
        r = rho[f"fc{t}"]
        lo = r < R_CUT - FLOAT_TOL                                     # pairs below the threshold
        assert (np.abs(r[lo]) < R_CUT).all()                           # so |rho|^30 < 0.9^30 for each of them
        contrib = pair_fc[t][G60 - 1]                                  # points per pair at generation 60
        closed = 100 * r ** M60 * d0 / N_Q                            # Proposition 4.2: D^60 = rho^30 D^0
        err = np.abs(contrib - closed).max()
        assert err < 1e-9
        below = contrib[lo].sum()
        exact = 100 * R_CUT ** M60 * d0[lo].sum() / N_Q                # S9's exact bound
        bound = 100 * lo.mean() * R_CUT ** M60                         # S9's conservative bound = (1 - pi) 0.9^30
        assert below <= exact <= bound
        assert abs(below - S9B_BELOW[t]) < 0.0015 and abs(exact - S9B_EXACT[t]) < 0.0015
        assert abs(bound - S9B_CONSERVATIVE[t]) < 0.0015
        below_all.append(below)
        bound_all.append(bound)
        print(f"        s{t} | {contrib.sum():17.2f} | {below:25.3f} | {exact:11.3f} | {bound:18.3f} | max diff {err:.0e}")
    print("contributions and bounds agree with the scorer's S9b (to its 3 decimals)")
    print(f"mean over the four target runs: pairs with rho < 0.9 give {np.mean(below_all):.3f} points of the "
          f"formula's {formula[G60 - 1]:.2f}; the conservative bound (1 - pi) 0.9^30 is {np.mean(bound_all):.1f} points "
          f"(never more than 0.9^30 = {100 * R_CUT ** M60:.1f}), and the paper's e^-3 is {100 * np.exp(-3):.1f} points")
    neg = {t: rho[f"fc{t}"][rho[f"fc{t}"] < 0] for t in SEEDS4}
    print("negative factors, full-run rates: " + "; ".join(f"s{t}: {len(v)} pair{'s' if len(v) > 1 else ''}, |rho| at most {np.abs(v).max():.3f}"
                                                           for t, v in neg.items()))


run_part2(m4)
""")

md(r"""
**Are the conditions of item 4 met?** Not exactly, in two ways, and the printout says how much each matters.

* *Not every question starts apart.* In the wrong start 55 questions have no wrong answer to plant, so 55 pairs
  start apart on one question only. Item 4 assumes $D^0 = 1$ everywhere. Its argument still goes through when
  $0 \le D^0 \le 1$: by Proposition 4.2 each question's difference at generation 60 is $\rho^{30} D^0_q \le \rho^{30}$,
  so a pair that starts apart on fewer questions contributes less, and the bound still holds for pairs with
  $0 \le \rho < 0.9$. (This extension is ours; the paper states item 4 only for runs started fully apart.)
* *A few factors are negative.* With full-run rates, one to three pairs per rate set have $\rho < 0$, all very close
  to zero; with the one-round test's rates six pairs do. Item 4 assumes $\rho \in [0, 1]$. At an even generation
  such a pair contributes $|\rho|^{30} D^0$, which is covered by the same bound whenever $|\rho| < 0.9$, as it is for
  every negative factor here. Items 1 and 2 (a non-increasing gap, a rising kept share) are not covered for these
  pairs, but their contributions vanish after the first round trip.

So the bound holds on the formula with these rates, and the formula's generation-60 gap sits almost entirely on the
pairs with $\rho \ge 0.9$. This is a statement about the model with measured rates, not about the observed gap.
""")

# ---------------------------------------------------------------------------------------------------------------
md(r"""
## M5. Sizing the gap from the one-round test (Proposition 4.4, items 2 and 3)

The one-round test found which pairs keep the gap (M2). Proposition 4.4, item 2 says that a test with few calls per
rate cannot, in general, also give the *size* of the gap many generations ahead, because $\rho^{30}$ turns a small
error in a factor near one into a large one. The figure compares the gap forecast from the one-round test's rates
(24 calls per condition) with the forecast from full-run rates (up to 120 observations per rate) and with the
observed gap. The one-round test has a single rate set, so its forecast is the same for all four target runs. One
model, one benchmark.

The one-round forecast falls short of the observed gap, but this shortfall, if real, is a bias (rates measured by
planting a record in a frozen memory differ from the rates in the loop), not the sampling error that Proposition
4.4 is about; the paper says so in its paragraph on sizing.
""")

code(r"""
# Checked values: the one-round forecast at generation 60 is copied from figures/figure_data.json (figure fig_forecast,
# forecasts["One-round test"].value); at generations 6 and 20 from the paper scorer's printed output
# (data/scores/spider/main_experiment.txt, section E), rounded to 0.1.
EXPECTED_PROBE = {6: 19.9, 20: 15.3, 60: 13.543360}


def m5():
    fig, ax = plt.subplots()
    ax.plot(rounds, obs_gap, color=COL["sim"], lw=2, label="observed, mean of 4 runs")
    ax.plot(rounds, formula, color=COL["formula"], lw=2, ls="--", label="forecast from full-run rates")
    ax.plot(rounds, forecast_probe, color=COL["test"], lw=2, ls="-.", label="forecast from the one-round test")
    ax.set_xlabel("generation")
    ax.set_ylabel("gap (points)")
    ax.set_ylim(0, 60)
    ax.legend(loc="upper right")
    ax.set_title("The one-round test ranks the pairs but under-sizes the gap")
    plt.show()

    print("generation | observed | full-run rates | one-round test")
    for g in (1, 6, 20, 40, 60):
        i = g - 1
        print(f"{g:10d} | {obs_gap[i]:8.2f} | {formula[i]:13.2f} | {forecast_probe[i]:14.2f}")
    for g, e in EXPECTED_PROBE.items():
        assert abs(forecast_probe[g - 1] - e) <= TOL, (g, forecast_probe[g - 1], e)
    print("one-round forecast agrees with the checked values")
    r_probe, r_full = factor("probe"), factor("fc2")
    hi = r_full >= R_CUT
    print(f"pairs with full-run factor >= 0.9 (runs of seed 3): mean factor {r_full[hi].mean():.3f} full-run, "
          f"{r_probe[hi].mean():.3f} one-round; mean of factor^30 {np.mean(r_full[hi] ** 30):.3f} full-run, "
          f"{np.mean(r_probe[hi] ** 30):.3f} one-round")


run_part2(m5)
""")

code(r"""
if HAVE_DATA:
    print(f"Part 2 finished in {time.time() - T_PART2:.1f} s")
""")

# ---------------------------------------------------------------------------------------------------------------
# PART 3: a live loop with a small open model
# ---------------------------------------------------------------------------------------------------------------
md(r"""
# Part 3: the loop, live, with a small open model

This part runs the paper's twin-pair memory loop for real, with a small open-weight model loaded in the notebook
through Hugging Face Transformers. The loop code is the repository's `twinmem.loop` module, the same code that
`python -m twinmem loop` runs against a vLLM server. The prompts, the record format (the twin's record first, then
up to four other records from the same database), the sampling settings (temperature 0.7, top-p 0.8, reply prefilled
with an opening ```` ```sql ```` fence) and the grading (execute the query on the Spider database and compare its result
with the reference query's) are the paper's.

What differs from the paper:

* **The model.** Qwen2.5-Coder-1.5B-Instruct on a GPU, Qwen2.5-Coder-0.5B-Instruct on a CPU (both Apache-2.0, public
  on the Hugging Face Hub, no token needed), instead of the paper's Qwen 27B. A model this small is much weaker, and
  its gap need not resemble the paper's 46 and 18 points: **these numbers are a demonstration of the loop, not a
  replication.**
* **The questions.** A small random set of twin pairs (24 on a GPU, 3 on a CPU) on the 19 bundled Spider databases,
  instead of all 1,034 questions; only the pair members are answered.
* **The start notes.** The model's own wrong notes are found first: each question of a candidate pool is answered a
  few times without memory, and its most frequent wrong but executing answer becomes its wrong note (the paper used
  8 samples; here 4 on a GPU, 2 on a CPU). Pairs where neither wording has a wrong note are dropped.
* **The length.** A few generations (4 on a GPU, 2 on a CPU) instead of 60, and at most 200 new tokens per reply
  (the paper allowed 400).

Set `TWINMEM_LIVE=0` in the environment to skip this part, or `1` to force it. By default (`auto`) it runs when
PyTorch and Transformers are installed (they are on Colab). On a Colab T4 it takes a few minutes, mostly the model
download and the no-memory sampling.
""")

code(r"""
import importlib.util

LIVE = os.environ.get("TWINMEM_LIVE", "auto")      # auto | 0 | 1
have_libs = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
RUN_LIVE = REPO is not None and (LIVE == "1" or (LIVE == "auto" and have_libs))
if not RUN_LIVE:
    why = ("TWINMEM_LIVE=0" if LIVE == "0" else "the repository was not found" if REPO is None
           else "PyTorch and Transformers are not installed (pip install -r requirements-live.txt)")
    print(f"Part 3 skipped: {why}.")
else:
    import torch
    GPU = torch.cuda.is_available()
    LIVE_CFG = (dict(model="Qwen/Qwen2.5-Coder-1.5B-Instruct", pairs=24, gens=4, harvest=4, pool=3, batch=16)
                if GPU else
                dict(model="Qwen/Qwen2.5-Coder-0.5B-Instruct", pairs=3, gens=2, harvest=2, pool=2, batch=4))
    print(("GPU found: " + torch.cuda.get_device_name(0)) if GPU else "no GPU: running the smallest setting on the CPU")
    print(LIVE_CFG)
""")

code(r"""
def part3():
    from twinmem.loop import backends, core as loop, spider
    t0 = time.time()
    sp = spider.Spider(os.path.join(REPO, "data", "spider_dev"))
    be = backends.HFBackend(LIVE_CFG["model"], batch_size=LIVE_CFG["batch"], max_new_tokens=200, seed=0)
    print(f"model loaded in {time.time() - t0:.0f} s")
    pairs, notes = loop.choose_pairs(sp, be, LIVE_CFG["pairs"], None, harvest_n=LIVE_CFG["harvest"],
                                     pool_factor=LIVE_CFG["pool"], seed=0)
    if not pairs:
        print("no start-sensitive pair found (no wrong but executing answer without memory); nothing to run")
        return None
    members = sorted({q for p in pairs for q in p})
    no_mem = 100 * sum(notes[q]["n_right"] for q in members) / (LIVE_CFG["harvest"] * len(members))
    res = loop.run(sp, be, pairs, notes, LIVE_CFG["gens"], seeds=(0,), forms=("table",))
    res["no_memory_accuracy"] = no_mem
    print(f"Part 3 finished in {time.time() - t0:.0f} s ({be.usage['calls']} model calls)")
    return res


LIVE_RES = part3() if RUN_LIVE else None
""")

code(r"""
if LIVE_RES is not None:
    acc, gap = LIVE_RES["acc"]["table|seed0"], LIVE_RES["gap"]["table|seed0"]
    gens = np.arange(1, len(gap) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(gens, acc["gold"], "o-", color=COL["correct"], label="correct start")
    a1.plot(gens, acc["wrong"], "o-", color=COL["wrong"], label="wrong start")
    a1.axhline(LIVE_RES["no_memory_accuracy"], color="0.5", ls="--", label="no memory")
    a1.set_xlabel("generation"); a1.set_ylabel("accuracy (%)"); a1.set_ylim(0, 100); a1.legend()
    a2.plot(gens, gap, "o-", color="black")
    a2.axhline(0, color="0.7", lw=0.8)
    a2.set_xlabel("generation"); a2.set_ylabel("gap, correct minus wrong start (points)")
    for ax in (a1, a2):
        ax.set_xticks(gens)
    fig.suptitle(f"{LIVE_CFG['model'].split('/')[-1]}: {LIVE_RES['n_pairs']} twin pairs ({LIVE_RES['n_questions']} "
                 "questions). A small model: not comparable with the paper's 27B numbers.", fontsize=10)
    plt.tight_layout()
    plt.show()
    print("start gap by generation:", " ".join(f"{g:+.1f}" for g in gap))
    print(f"no-memory accuracy on these questions: {LIVE_RES['no_memory_accuracy']:.1f}%")
""")

code(r"""
print(f"whole notebook finished in {time.time() - T_START:.1f} s")
""")


save("colab_quickstart.ipynb")
cells = []

# ===============================================================================================================
# FULL REPRODUCTION NOTEBOOK
# ===============================================================================================================
md(r"""
# How long does a model remember its own mistakes? Full reproduction

This notebook recreates every number, table and figure of the paper that can be recomputed from the files in this
repository, in the paper's order, and checks each against the value printed in the paper. A value passes when it lies
within half a unit of the printed last digit (`twinmem/registry.py`; the list of numbers is `data/paper_numbers.json`).

Where each number comes from (column `source` of the tables below):

* `recomputed`: recomputed here from compact per-question tables of the Spider runs (`data/spider/`), with the same
  database bootstrap as the paper (2,000 resamples of the 20 databases, seed 0). This covers the main experiment
  (Sections 3, 5.1 to 5.3, Table 1), the prospective ranking, the self-check runs of Section 5.5 and the fresh seed.
* `formula`: closed-form numbers of Section 4 and Appendix B, computed here.
* `compute_table`: Appendix G, summed here from `data/compute_table.csv`.
* `scorer`: read from the scorers' outputs in `data/scores/` (every other experiment: memory forms, other models,
  filters, checking, ablations, mathematics). The raw per-call logs behind them (several GB) are not in this
  repository, so these numbers are checked against the scorer output, not recomputed from raw logs.
* `quickstart`: the numbers of Appendix H, asserted inside `notebooks/colab_quickstart.ipynb`.

The figures are redrawn into `figures/` by `twinmem.figures`, which checks every plotted value against the scorer
outputs. The last sections give the live loop (off by default) and the numbers that cannot be recomputed here.

Run it headless with `make reproduce` (or `python -m twinmem reproduce`); it takes about half a minute on a laptop.
""")

code(r"""
import os
import sys
import time

T0 = time.time()
REPO = next((d for d in (os.getcwd(), os.path.dirname(os.getcwd()))
             if os.path.isfile(os.path.join(d, "twinmem", "__init__.py"))), None)
assert REPO, "run this notebook from inside the repository (its notebooks/ folder or the root)"
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

from twinmem import core, figures, registry

R = core.compute()                       # every recomputed number, with database-bootstrap intervals
print(f"recomputed from the compact tables in {time.time() - T0:.0f} s")
figures.make_all()                        # writes figures/*.pdf, *.png and figure_data.json
ALL, DONE = [], set()


def check(*sections):
    # Evaluate and print the paper numbers of these sections; stop on any mismatch.
    rows = registry.run(core_result=R, sections=set(sections), verbose=False, out=None)
    w = max(len(r["id"]) for r in rows)
    for r in rows:
        print(f"{r['status']:10s} {r['id']:{w}s}  paper {r['paper'][:46]:46s}  here {r['value']:30s} ({r['source']})")
    print(registry.summary(rows))
    registry.assert_section(rows)
    ALL.extend(rows)
    DONE.update(sections)


def show(name, width=760):
    display(Image(os.path.join(REPO, "figures", name + ".png"), width=width))
""")

md(r"""
## Section 3: the setting

Questions with a wrong note, plus their twins, form the start-sensitive set; the paired questions are those whose
twin is also in it. Counts for Qwen 27B on the Spider development set.
""")
code(r"""
check("3")
""")

md(r"""
## Section 4: numbers from the propositions

* Over sixty generations ($m = 30$ round trips) a factor $\rho$ keeps $\rho^{30}$ of a difference (Proposition 4.2).
* Pairs with $\rho < 0.9$ contribute at most $100 \cdot 0.9^{30}$ points at generation 60 (Proposition 4.3, item 4).
* Locating needs $n \ge (16/\Delta^2)\ln(4N/\delta)$ calls per rate (Proposition 4.4, item 1), here with $N = 164$,
  $\delta = 0.1$, $\Delta = 0.5$.
* The population estimator's bias term $100 \cdot 2\beta_{n,m}$ with
  $\beta_{n,m} = \max\{8e^{-2}(m - n)/(mn), e^{-n/2}\}$ at $n = 24$, $m = 30$ (Proposition 4.4, item 3).
""")
code(r"""
check("4.1", "4.2", "4.3")
""")

md(r"""
## Section 5.1: the gap fades, then stays (Figure 1)

Four 60-generation runs from each start (seeds 2 to 5) on the 328 paired questions. The per-pair formula takes each
question's rates from the partner seed's runs (2 and 3 swap, 4 and 5 swap); the baseline uses one pooled rate.
""")
code(r"""
show("fig_shape")
check("5.1")
""")

md(r"""
## Table 1: gap forecasts on the 328 paired questions
""")
code(r"""
rows = [("Observed gap", "observed"), ("One-round test, raw", "one_round"), ("Six loop generations, raw", "six_raw"),
        ("Sixty loop generations, raw", "sixty_raw"), ("Sixty loop generations, add-0.5", "sixty_add05")]
print(f"{'Source of rates':34s}" + "".join(f"{g:>8}" for g in ("Gen. 1", "6", "20", "60")))
for label, key in rows:
    print(f"{label:34s}" + "".join(f"{R[f'table1_{key}_g{g}']:8.1f}" for g in (1, 6, 20, 60)))
check("Table 1")
""")

md(r"""
## Section 5.2: one round locates the surviving gap (Figure 2)

The ranking by the one-round test's round-trip factors was frozen before two new 60-generation seeds were run; its
top 44 pairs and the random-set null are recomputed from the frozen ranking and the new runs.
""")
code(r"""
show("fig_where")
check("5.2")
""")

md(r"""
## Section 5.3: sizing the plateau
""")
code(r"""
check("5.3")
""")

md(r"""
## Section 5.4: memory that shows the model its own answers (Figure 3)

The standard table's numbers are recomputed; the conversation, memory-file, thinking and planting runs are read from
their scorer outputs.
""")
code(r"""
show("fig_memory", width=520)
check("5.4", "Fig 3")
""")

md(r"""
## Section 5.5: filters and fixes (Figures 4 and 5)

The self-check and answer-key numbers are recomputed from the six-generation runs; the filter law, random rejection
and targeted checking are read from their scorer outputs.
""")
code(r"""
show("fig_filterlaw")
show("fig_fixes")
check("5.5", "Fig 4", "Fig 5")
""")

md(r"""
## Section 5.6 and Table 2: competition mathematics (AIME)
""")
code(r"""
check("5.6", "Table 2")
""")

md(r"""
## Section 6 and Appendix B
""")
code(r"""
check("6", "App B")
""")

md(r"""
## Appendix D, Table 5: registered predictions behind the main text

The numbers of Table 5 are checked below. Its verdict column, and the verdict summaries of Table 4, are the scorers'
verdicts as printed when the outputs were first read; they are listed among the numbers that are not recomputed here.
""")
code(r"""
check("Table 5")
""")

md(r"""
## Appendix E, Table 6: ablations
""")
code(r"""
check("Table 6")
""")

md(r"""
## Appendix F: other models
""")
code(r"""
check("App F")
""")

md(r"""
## Appendix G, Table 8: compute

Totals per model and over the registered experiments, from `data/compute_table.csv` (one row per experiment and
model; hours are run time summed over run files, so runs in parallel add up).
""")
code(r"""
import csv
ct = list(csv.DictReader(open(os.path.join(REPO, "data", "compute_table.csv"))))
reg = [r for r in ct if r["registered"] == "yes"]
print(f"{'model':18s} {'files':>6s} {'calls':>11s} {'prompt (M)':>11s} {'output (M)':>11s} {'hours':>7s}")
for m in dict.fromkeys(r["model"] for r in reg):
    b = [r for r in reg if r["model"] == m]
    s = lambda k: sum(float(r[k] or 0) for r in b)
    print(f"{m:18s} {s('run_files'):6.0f} {s('calls'):11,.0f} {s('prompt_tokens') / 1e6:11.1f} "
          f"{s('output_tokens') / 1e6:11.1f} {s('wall_hours'):7.1f}")
check("App G", "Table 8")
""")

md(r"""
## Appendix H: the quickstart notebook

These numbers are asserted inside `notebooks/colab_quickstart.ipynb` (Part 1: simulation; Part 2: the anonymised
tables). `make test` runs that notebook too.
""")
code(r"""
check("App H")
""")

md(r"""
## The live loop (off by default)

The paper's runs can be repeated with `twinmem.loop`, against any OpenAI-compatible server. The cell below prints the
commands; it calls a server only when `RUN_LIVE_LOOP = True`, and then runs exactly what `python -m twinmem loop`
runs (the same module).

* **Serving.** `make serve MODEL=qwen3.8-27b PORT=8000` prints and checks the vLLM command (bfloat16, the context
  length recorded in the run files); `make serve ... EXEC=1` runs it (`pip install -r requirements-serve.txt`, a CUDA
  GPU large enough for the model).
* **Loop.** `make loop BASE_URL=http://localhost:8000/v1 MODEL=qwen3.8-27b` runs a small subset (10 start-sensitive
  pairs, 3 generations, both starts, table memory: 120 calls). Flags: `--pairs`, `--gens`, `--seeds`,
  `--forms table,conversation,file`, `--dry-run` (builds every request, sends nothing).
* **Compute of the paper's settings** (`--full`: all 1,034 questions, 60 generations; needs `make data` for the
  twentieth database): 62,040 calls per start and seed, about three machine-hours for Qwen 27B on the paper's
  accelerators; the main result (four seeds, two starts) is 496,320 calls; the whole study took 10.8 million calls and
  894.6 hours summed over run files (Appendix G).
""")
code(r"""
RUN_LIVE_LOOP = False                     # set True to call the server below
BASE_URL = "http://localhost:8000/v1"
MODEL = "qwen3.8-27b"

from twinmem import serve
print(serve.describe(MODEL, 8000)[2])
args = ["loop", "--base-url", BASE_URL, "--model", MODEL, "--pairs", "10", "--gens", "3"]
print("python -m twinmem " + " ".join(args))
if RUN_LIVE_LOOP:
    from twinmem.__main__ import main
    main(args)
else:
    print("live loop off (RUN_LIVE_LOOP = False): no server was called")
""")

md(r"""
## What cannot be recomputed here
""")
code(r"""
import collections

print("1. Numbers not reproducible from this repository:")
for r in ALL:
    if r["status"] == "NOT_REPRODUCIBLE":
        print(f"   {r['section']:8s} {r['id']}: paper {r['paper']}  -- {r['note']}")
print("\n2. Numbers checked against a scorer output, not recomputed: the raw per-call run logs are not included "
      "(several GB).\n   They pass the check above; by file:")
by = collections.Counter(r["file"] for r in ALL if r["source"].startswith("scorer"))
for f, n in sorted(by.items()):
    print(f"   {n:3d}  data/scores/{f}")
print("\n3. Verdicts: the verdict column of Table 5 and the verdict summaries of Table 4 are the scorers' printed "
      "verdicts\n   (judged on point estimates when the outputs were first read); they are not recomputed.")
print("\n4. Plotted curves of Figures 4 and 5 that the text does not print: checked against the scorer outputs when "
      "the figures\n   are redrawn (twinmem.figures; figures/figure_data.json lists every check).")
print("\n5. Rounding: entries marked ROUNDING miss by at most one unit of the last printed digit:")
for r in ALL:
    if r["status"] == "ROUNDING":
        print(f"   {r['id']}: paper {r['paper']}, here {r['value']} -- {r['note']}")
""")

code(r"""
missing = {e["section"] for e in registry.entries()} - DONE
assert not missing, f"sections not shown: {missing}"
rows = registry.run(core_result=R, verbose=False)          # writes outputs/paper_numbers.csv
print(registry.summary(rows))
registry.assert_section(rows)
print(f"all {len(rows)} paper numbers checked; notebook finished in {time.time() - T0:.0f} s")
""")


save("full_reproduction.ipynb")
