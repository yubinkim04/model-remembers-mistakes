"""The paper's figures, redrawn from the files in data/ (python -m twinmem figures, or make reproduce).

Writes fig_shape.pdf (Figure 1), fig_where.pdf (Figure 2), fig_memory.pdf (Figure 3), fig_fixes.pdf (Figure 5),
fig_filterlaw.pdf (Figure 4) and fig_forecast.pdf (an extra panel of forecasts at generation 60) plus figure_data.json
into figures/.

Every plotted number is read from a file in data/: the anonymised tables (data/spider/pairs_anon.csv,
gap_by_round.csv) and the scorer outputs (data/scores/spider/). Where a scorer's text output prints a value, the script
finds that printed line, parses it and checks it against the JSON value; any disagreement stops it (AssertionError).
The per-pair forecast is rebuilt from pairs_anon.csv as data/spider/README.md describes.
"""
import csv
import json
import os
import re

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# ------------------------------------------------------------------ file locations (relative to the repository root)
SC = "data/scores/spider"
F_PAIRS = "data/spider/pairs_anon.csv"
F_GAP = "data/spider/gap_by_round.csv"
F_SP_JSON = f"{SC}/main_experiment.json"
F_SP_TXT = f"{SC}/main_experiment.txt"
F_AT_JSON = f"{SC}/memory_forms_seed0.json"
F_AT_TXT = f"{SC}/memory_forms_seed0.txt"
F_BH_JSON = f"{SC}/memory_forms_more_seeds.json"
F_BH_TXT = f"{SC}/memory_forms_more_seeds.txt"
F_BB2_JSON = f"{SC}/thinking_on_more_seeds.json"
F_BB2_TXT = f"{SC}/thinking_on_more_seeds.txt"

SEEDS4 = (2, 3, 4, 5)
N_Q = 328
INTERVAL_PAPER = ("95% percentile interval over 2000 resamples of Spider's 20 development databases (database "
                  "bootstrap, seed 0); 15 of the 20 databases hold the 328 paired questions (score_paper txt line {db})")
INTERVAL_SESSION = ("95% interval over 2000 resamples of the 20 databases (session scorers' header); the 328 "
                    "session questions lie in 15 of them (score_paper txt line {db}); pooled intervals treat the three "
                    "seeds as one estimate over the same resamples")

# ------------------------------------------------------------------ style: colour-blind-safe (Okabe-Ito) roles
C_GOLD = "#0072B2"      # correct start (blue)
C_WRONG = "#D55E00"     # wrong start (vermillion)
C_NOMEM = "#6E6E6E"     # no memory (neutral grey)
C_FORM = "#009E73"      # per-pair formula (bluish green), always dashed
C_BASE = "#CC79A7"      # averaged-rate baseline (reddish purple), always dotted
C_OBS = "#000000"       # observed gap (black)
C_TOP = "#4D4D4D"       # top-44 pairs band (dark grey)
C_REST = "#C4C4C4"      # other 120 pairs band (light grey)

COL1, COL2 = 3.25, 6.75  # ICML column widths, inches

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,      # embed TrueType fonts
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


# ------------------------------------------------------------------ reading helpers
class Src:
    def __init__(self, root):
        self.root = root
        self._txt = {}

    def path(self, rel):
        return os.path.join(self.root, rel)

    def json(self, rel):
        with open(self.path(rel)) as fh:
            return json.load(fh)

    def csv(self, rel):
        with open(self.path(rel)) as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        return list(csv.DictReader(lines))

    def lines(self, rel):
        if rel not in self._txt:
            with open(self.path(rel)) as fh:
                self._txt[rel] = fh.read().split("\n")
        return self._txt[rel]

    def section(self, rel, start_pat, stop_pat):
        """(first, last) line numbers of the block from the line matching start_pat to the line before stop_pat."""
        a, _ = self.line(rel, start_pat)
        b, _ = self.line(rel, stop_pat)
        assert b > a, (rel, start_pat, stop_pat)
        return a, b - 1

    def sha256(self, rel):
        import hashlib
        with open(self.path(rel), "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()

    def line(self, rel, pattern, start=1, stop=None, rng=None):
        """The one line (1-based number, as grep -n counts) matching pattern within [start, stop] or rng = (start,
        stop); fails unless exactly one matches."""
        if rng is not None:
            start, stop = rng
        L = self.lines(rel)
        stop = stop or len(L)
        hits = [(i + 1, m) for i, ln in enumerate(L) if start <= i + 1 <= stop and (m := re.search(pattern, ln))]
        assert len(hits) == 1, f"{rel}: pattern {pattern!r} matched {len(hits)} lines in [{start}, {stop}]"
        return hits[0]


NUM = r"([+-]?\d+(?:\.\d+)?)"
IV = rf"{NUM} \[{NUM}, {NUM}\]"


def close(a, b, tol, what):
    assert abs(a - b) <= tol, f"CHECK FAILED: {what}: {a} vs {b} (tolerance {tol})"


# ------------------------------------------------------------------ the per-pair chain (copied from test_paper.py)
def chain(a1, b1, a2, b2, x1, x2, G=60):
    """Expected accuracy of the two wordings: each is right with a if its twin's previous record is right, else b."""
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


def rebuild_formula(pairs):
    """README 'Rebuilding the forecast': per target seed t, exact chain per pair with the fc<t>_ rates from the
    start-note columns, correct start minus wrong start, mean over the 328 questions; then the mean over t."""
    by_t = {}
    for t in SEEDS4:
        tot = np.zeros(60)
        for r in pairs:
            a1, b1, a2, b2 = (float(r[f"fc{t}_{c}_{k}"]) for k in (1, 2) for c in ("a", "b"))
            g = chain(a1, b1, a2, b2, 1 - int(r["start_note_wrong_in_gold_start_1"]),
                      1 - int(r["start_note_wrong_in_gold_start_2"]))
            w = chain(a1, b1, a2, b2, 1 - int(r["start_note_wrong_in_wrong_start_1"]),
                      1 - int(r["start_note_wrong_in_wrong_start_2"]))
            tot += (g - w).sum(1)
        by_t[t] = 100 * tot / N_Q
    return by_t, np.mean([by_t[t] for t in SEEDS4], 0)


def rebuild_baseline(pairs):
    """Scorer section S3: per target seed, every question's (a, b) replaced by the mean over the 328 of the same
    fc<t>_ rates; then gap(r) = x (a - b)^r with x = mean of (gold-start record right - wrong-start record right);
    the paper's baseline is the mean over the four target seeds."""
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


# ------------------------------------------------------------------ main
def make_all(out=None, root=REPO):
    out = out or os.path.join(REPO, "figures")
    os.makedirs(out, exist_ok=True)
    S = Src(root)
    checks = []          # list of strings describing passed assertions
    discrepancies = []
    data = {"generated_by": "twinmem/figures.py",
            "palette": {"correct_start": C_GOLD, "wrong_start": C_WRONG, "no_memory": C_NOMEM,
                        "per_pair_formula": C_FORM, "averaged_rate_baseline": C_BASE, "observed_gap": C_OBS,
                        "top44_band": C_TOP, "rest_band": C_REST,
                        "note": "Okabe-Ito colours; formula always dashed, baseline always dotted (secondary encoding)"},
            "figures": {}}

    pairs = S.csv(F_PAIRS)
    gap = S.csv(F_GAP)
    J = S.json(F_SP_JSON)
    # blocks of the scorer text, found by their headers (no fixed line numbers)
    sec = {"S1": S.section(F_SP_TXT, r"^S1 SHAPE", r"^S2 THE PER-PAIR"),
           "S2": S.section(F_SP_TXT, r"^S2 THE PER-PAIR", r"^S3 THE AVERAGED"),
           "S3": S.section(F_SP_TXT, r"^S3 THE AVERAGED", r"^S4 WHOLE"),
           "S5": S.section(F_SP_TXT, r"^S5 WHERE", r"^S6 WHO"),
           "C": S.section(F_SP_TXT, r"^C\. Retained share", r"^D\. Test sizes"),
           "E": S.section(F_SP_TXT, r"^E\. 'One round", r"^G\. How"),
           "BH_chat": S.section(F_BH_TXT, r"^FORMAT CHAT", r"^FORMAT MD"),
           "BH_md": S.section(F_BH_TXT, r"^FORMAT MD", r"^NOT ESTABLISHED"),
           "BB2_table": S.section(F_BB2_TXT, r"^TABLE: round 20", r"^REPORTED BESIDE")}
    ln_db, _ = S.line(F_SP_TXT, r"Databases holding questions: the 328 paired questions 15\b")
    IVP = INTERVAL_PAPER.format(db=ln_db)
    IVS = INTERVAL_SESSION.format(db=ln_db)
    data["inputs"] = {rel: {"sha256": S.sha256(rel)} for rel in
                      (F_PAIRS, F_GAP, F_SP_JSON, F_SP_TXT, F_AT_JSON, F_AT_TXT, F_BH_JSON, F_BH_TXT, F_BB2_JSON, F_BB2_TXT)}
    assert len(pairs) == 164 and len(gap) == 60
    rounds = np.array([int(r["round"]) for r in gap])
    assert list(rounds) == list(range(1, 61))
    col = lambda c: np.array([float(r[c]) for r in gap])  # noqa: E731

    # ============================================================== observed curves and their checks
    gold = {s: col(f"s{s}_gold_all") for s in SEEDS4}
    wrong = {s: col(f"s{s}_wrong_all") for s in SEEDS4}
    gaps = {s: col(f"s{s}_gap_all") for s in SEEDS4}
    m_gold, m_wrong, m_gap = col("mean4_gold_all"), col("mean4_wrong_all"), col("mean4_gap_all")
    close(np.max(np.abs(np.mean([gold[s] for s in SEEDS4], 0) - m_gold)), 0, 1e-4, "mean4_gold_all = mean of runs")
    close(np.max(np.abs(np.mean([wrong[s] for s in SEEDS4], 0) - m_wrong)), 0, 1e-4, "mean4_wrong_all = mean of runs")
    close(np.max(np.abs(np.mean([gaps[s] for s in SEEDS4], 0) - m_gap)), 0, 1e-4, "mean4_gap_all = mean of runs")
    close(np.max(np.abs(m_gap - np.asarray(J["S1"]["observed_curve"]))), 0, 1e-5,
          "observed four-run gap (CSV) = score_paper JSON S1.observed_curve, all 60 rounds")
    checks.append("observed four-run mean gap from gap_by_round.csv equals score_paper JSON S1.observed_curve at all "
                  "60 rounds (max abs diff < 1e-5) and equals the mean of the s2-s5 columns")
    obs_lines = {}
    for g in (1, 6, 20, 40, 60):
        ln, m = S.line(F_SP_TXT, rf"^\s+gap at round\s+{g}: {IV}; per run s2 {NUM} / s3 {NUM} / s4 {NUM} / s5 {NUM}",
                       rng=sec["S1"])
        v, lo, hi = map(float, m.groups()[:3])
        jj = J["S1"][f"gap_r{g}"]
        close(m_gap[g - 1], v, 0.05 + 1e-9, f"observed gap at round {g} vs printed")
        close(m_gap[g - 1], jj["value"], 1e-5, f"observed gap at round {g} vs JSON")
        close(lo, jj["ci"][0], 0.05 + 1e-9, f"printed lower bound round {g}")
        close(hi, jj["ci"][1], 0.05 + 1e-9, f"printed upper bound round {g}")
        for s, pv in zip(SEEDS4, map(float, m.groups()[3:])):
            close(gaps[s][g - 1], pv, 0.05 + 1e-9, f"run s{s} gap at round {g} vs printed")
        for start, arr in (("correct", m_gold), ("wrong", m_wrong)):
            ln2, m2 = S.line(F_SP_TXT, rf"^\s+accuracy from the {start} start,\s+round\s+{g}: {IV}", rng=sec["S1"])
            close(arr[g - 1], float(m2.group(1)), 0.05 + 1e-9, f"{start}-start accuracy round {g} vs printed")
            close(arr[g - 1], J["S1"][f"{'gold' if start == 'correct' else 'wrong'}_r{g}"]["value"], 1e-5,
                  f"{start}-start accuracy round {g} vs JSON")
        obs_lines[g] = dict(line=ln, value=jj["value"], ci=jj["ci"], printed=m.group(0).strip())
    checks.append("observed gap and both start accuracies at rounds 1, 6, 20, 40, 60 (four-run mean and each run) equal "
                  f"the scorer's printed values (score_paper txt S1 block, lines {sec['S1'][0]}-{sec['S1'][1]}) to rounding, and the JSON values to 1e-5")

    # ============================================================== formula and baseline
    f_by_t, f_mean = rebuild_formula(pairs)
    for t in SEEDS4:
        close(np.max(np.abs(f_by_t[t] - np.asarray(J["S2"]["formula_curve_by_target_seed"][str(t)]))), 0, 0.05,
              f"rebuilt formula, target seed {t}, vs JSON (all rounds)")
    close(np.max(np.abs(f_mean - np.asarray(J["S2"]["formula_curve"]))), 0, 0.05, "rebuilt formula vs JSON (all rounds)")
    form_lines = {}
    for g in (1, 6, 20, 40, 60):
        ln, m = S.line(F_SP_TXT, rf"^\s+formula gap at round\s+{g}: {IV}; per run s2 {NUM} / s3 {NUM} / s4 {NUM} / s5 {NUM}",
                       rng=sec["S2"])
        v = float(m.group(1))
        close(f_mean[g - 1], v, 0.05, f"rebuilt formula gap at round {g} vs printed {v}")
        for t, pv in zip(SEEDS4, map(float, m.groups()[3:])):
            close(f_by_t[t][g - 1], pv, 0.05 + 1e-9, f"rebuilt formula target seed {t} round {g} vs printed")
        form_lines[g] = dict(line=ln, printed=v, rebuilt=float(f_mean[g - 1]))
    maxdiff_form = float(np.max(np.abs(f_mean - np.asarray(J["S2"]["formula_curve"]))))
    checks.append("per-pair formula rebuilt from pairs_anon.csv equals the scorer's printed formula gap at rounds 1, 6, "
                  f"20, 40, 60 within 0.05 points (score_paper txt lines {min(v['line'] for v in form_lines.values())}-{max(v['line'] for v in form_lines.values())}), per target seed too; equals JSON "
                  f"S2.formula_curve at all 60 rounds (max abs diff {maxdiff_form:.2e})")

    b_by_t, b_mean, x0, ab = rebuild_baseline(pairs)
    close(np.max(np.abs(b_mean - np.asarray(J["S3"]["baseline_curve"]))), 0, 1e-3, "rebuilt baseline vs JSON")
    for t in SEEDS4:
        close(ab[t][0], J["S3"]["rates_by_target_seed"][str(t)]["a"], 1e-5, f"baseline a, seed {t}")
        close(ab[t][1], J["S3"]["rates_by_target_seed"][str(t)]["b"], 1e-5, f"baseline b, seed {t}")
    ln_x, mx = S.line(F_SP_TXT, r"^\s+x = ([\d.]+) \((\d+) of 328 wrong start records wrong", rng=sec["S3"])
    close(x0, float(mx.group(1)), 5e-5, "baseline x")
    base_lines = {}
    for g in (1, 6, 10, 20, 60):
        ln, m = S.line(F_SP_TXT, rf"^\s+baseline gap at round\s+{g}: {IV}", rng=sec["S3"])
        close(b_mean[g - 1], float(m.group(1)), 5e-4 + 1e-9, f"rebuilt baseline round {g} vs printed")
        base_lines[g] = dict(line=ln, printed=float(m.group(1)))
    checks.append("averaged-rate baseline rebuilt from pairs_anon.csv (S3 definition) equals JSON S3.baseline_curve "
                  f"(1e-3) and the printed values at rounds 1, 6, 10, 20, 60 (score_paper txt lines {min(v['line'] for v in base_lines.values())}-{max(v['line'] for v in base_lines.values())}); per-seed a, b "
                  f"equal S3.rates_by_target_seed; x equals line {ln_x}")

    # no-memory level
    ln_nm, m_nm = S.line(F_SP_TXT, rf"^\s+no-memory level .*: {IV}", rng=sec["S1"])
    nm = J["S1"]["nomem"]
    close(nm["value"], float(m_nm.group(1)), 0.05 + 1e-9, "no-memory level")

    # ============================================================== fig_shape
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(COL2, 2.35), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.06)
    # (a) accuracy by round
    axa.axhspan(nm["ci"][0], nm["ci"][1], color=C_NOMEM, alpha=0.15, lw=0, zorder=0)
    axa.axhline(nm["value"], color=C_NOMEM, ls=(0, (4, 2)), lw=1.0, zorder=1)
    for s in SEEDS4:
        axa.plot(rounds, gold[s], color=C_GOLD, lw=0.5, alpha=0.35, zorder=2)
        axa.plot(rounds, wrong[s], color=C_WRONG, lw=0.5, alpha=0.35, zorder=2)
    axa.plot(rounds, m_gold, color=C_GOLD, lw=1.6, zorder=3)
    axa.plot(rounds, m_wrong, color=C_WRONG, lw=1.6, zorder=3)
    axa.set_xlim(0, 61)
    axa.set_ylim(0, 80)
    axa.set_xticks([1, 10, 20, 30, 40, 50, 60])
    axa.set_xlabel("Generation")
    axa.set_ylabel("Accuracy (%)")
    axa.text(60, m_gold[-1] + 3.0, "correct start", color=C_GOLD, ha="right", va="bottom", fontsize=7.5)
    axa.text(60, m_wrong[-1] - 4.5, "wrong start", color=C_WRONG, ha="right", va="top", fontsize=7.5)
    axa.text(60, nm["ci"][1] + 0.8, "no memory", color=C_NOMEM, ha="right", va="bottom", fontsize=7.5)
    axa.text(0.0, 1.0, "(a)", transform=axa.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    # (b) gap by round
    for s in SEEDS4:
        axb.plot(rounds, gaps[s], color=C_OBS, lw=0.5, alpha=0.25, zorder=2)
    axb.plot(rounds, m_gap, color=C_OBS, lw=1.6, zorder=4, label="observed (mean of 4 runs)")
    axb.plot(rounds, f_mean, color=C_FORM, lw=1.4, ls=(0, (5, 2)), zorder=5, label="per-pair formula")
    axb.plot(rounds, b_mean, color=C_BASE, lw=1.6, ls=(0, (1, 1.3)), zorder=5, label="averaged-rate baseline")
    for g in (1, 20, 60):
        lo, hi = obs_lines[g]["ci"]
        v = obs_lines[g]["value"]
        axb.errorbar([g], [v], yerr=[[v - lo], [hi - v]], fmt="o", ms=2.8, color=C_OBS, ecolor=C_OBS, elinewidth=0.9,
                     capsize=2.2, capthick=0.9, zorder=6)
    axb.set_xlim(0, 61)
    axb.set_ylim(0, 60)
    axb.set_xticks([1, 10, 20, 30, 40, 50, 60])
    axb.set_xlabel("Generation")
    axb.set_ylabel("Gap, correct minus wrong start (points)")
    axb.legend(loc="upper right", frameon=False, handlelength=2.4, borderaxespad=0.2)
    axb.text(0.0, 1.0, "(b)", transform=axb.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    save(fig, out, "fig_shape.pdf")

    data["figures"]["fig_shape"] = {
        "size_in": [COL2, 2.35],
        "question_set": "328 paired start-sensitive questions (164 twin pairs), Spider dev, qwen3.8-27b, store-everything "
                        "memory (exec, f = 0)",
        "runs": "four 60-round runs per start, seeds 2, 3, 4, 5",
        "panel_a": {
            "correct_start_mean": {"source": F_GAP, "column": "mean4_gold_all", "rounds": "1-60"},
            "wrong_start_mean": {"source": F_GAP, "column": "mean4_wrong_all", "rounds": "1-60"},
            "correct_start_runs": {"source": F_GAP, "columns": [f"s{s}_gold_all" for s in SEEDS4]},
            "wrong_start_runs": {"source": F_GAP, "columns": [f"s{s}_wrong_all" for s in SEEDS4]},
            "no_memory_level": {"value": nm["value"], "interval": nm["ci"], "interval_kind": IVP,
                                "source": F_SP_JSON, "key": "S1.nomem", "printed_at": f"{F_SP_TXT}:{ln_nm}",
                                "what": "mean accuracy of the 32 fresh no-memory samples of section AS on the 328",
                                "n_seeds": "32 samples per question; no runs"},
            "values_at_round_60": {"correct": float(m_gold[59]), "wrong": float(m_wrong[59])},
        },
        "panel_b": {
            "observed_mean": {"source": F_GAP, "column": "mean4_gap_all",
                              "check": "equals score_paper JSON S1.observed_curve"},
            "observed_runs": {"source": F_GAP, "columns": [f"s{s}_gap_all" for s in SEEDS4]},
            "observed_error_bars": {str(g): {"value": obs_lines[g]["value"], "interval": obs_lines[g]["ci"],
                                             "source": F_SP_JSON, "key": f"S1.gap_r{g}",
                                             "printed_at": f"{F_SP_TXT}:{obs_lines[g]['line']}"}
                                    for g in (1, 20, 60)},
            "observed_error_bars_interval_kind": IVP + "; databases only, not run-to-run noise",
            "per_pair_formula": {"source": F_PAIRS,
                                 "columns": "fc<t>_a_<k>, fc<t>_b_<k>, start_note_wrong_in_gold_start_<k>, "
                                            "start_note_wrong_in_wrong_start_<k> for t = 2..5, k = 1, 2",
                                 "method": "README.md 'Rebuilding the forecast'; chain() copied from "
                                           "twinmem/figures.py; mean of the four target seeds",
                                 "check_against_printed": {str(g): {**form_lines[g],
                                                                    "printed_at": f"{F_SP_TXT}:{form_lines[g]['line']}"}
                                                           for g in form_lines},
                                 "max_abs_diff_vs_json_S2_formula_curve": maxdiff_form,
                                 "values": {"r1": float(f_mean[0]), "r20": float(f_mean[19]), "r60": float(f_mean[59])}},
            "averaged_rate_baseline": {"source": F_PAIRS, "definition": f"{F_SP_TXT} section S3 (lines {sec['S3'][0]}-{sec['S3'][1]})",
                                       "method": "per target seed t: a, b = mean over the 328 of fc<t>_a, fc<t>_b; "
                                                 "gap(r) = 100 x (a - b)^r, x from the start-note columns; mean over t",
                                       "x": x0, "rates_by_target_seed": {str(t): {"a": ab[t][0], "b": ab[t][1]}
                                                                         for t in SEEDS4},
                                       "check_against_printed": {str(g): {**base_lines[g],
                                                                          "printed_at": f"{F_SP_TXT}:{base_lines[g]['line']}",
                                                                          "rebuilt": float(b_mean[g - 1])}
                                                                 for g in base_lines},
                                       "also_equals": f"{F_SP_JSON} key S3.baseline_curve"},
        },
    }

    # ============================================================== fig_where
    top = col("mean4_gap_top44") * 88 / N_Q
    rest = col("mean4_gap_rest") * 240 / N_Q
    close(np.max(np.abs(top + rest - m_gap)), 0, 1e-4, "bands add up to the 328-question gap")
    band_lines = {}
    for name, arr, lab in (("top44", top, "top 44 pairs"), ("rest", rest, "other 120 pairs")):
        for g in (1, 60):
            ln, m = S.line(F_SP_TXT, rf"^\s+{lab} at round\s+{g}: {IV} points", rng=sec["S5"])
            jj = J["S5"][f"band_{name}_r{g}"]
            close(arr[g - 1], float(m.group(1)), 0.05 + 1e-9, f"band {name} round {g} vs printed")
            close(arr[g - 1], jj["value"], 1e-4, f"band {name} round {g} vs JSON")
            band_lines[f"{name}_r{g}"] = dict(value=jj["value"], interval=jj["ci"], printed_at=f"{F_SP_TXT}:{ln}",
                                              key=f"S5.band_{name}_r{g}")
    checks.append("bands from gap_by_round.csv (top44 x 88/328, rest x 240/328) add up to the gap and equal the "
                  f"scorer's S5 band values at rounds 1 and 60 (score_paper txt lines {', '.join(v['printed_at'].split(':')[-1] for v in band_lines.values())}; JSON to 1e-4)")

    ts = np.arange(2, 59, 2)
    ratio_obs = np.array([m_gap[t + 1] / m_gap[t - 1] for t in ts])
    ratio_form = np.array([f_mean[t + 1] / f_mean[t - 1] for t in ts])
    c_val, c_lo, c_hi, c_line = [], [], [], {}
    for i, t in enumerate(ts):
        jj = J["C"][str(t)]
        close(ratio_obs[i], jj["value"], 1e-4, f"retained share t{t}, CSV vs JSON C")
        ln, m = S.line(F_SP_TXT, rf"\bt{t} {IV}", rng=sec["C"])
        close(ratio_obs[i], float(m.group(1)), 5e-4 + 1e-9, f"retained share t{t} vs printed")
        c_val.append(jj["value"]); c_lo.append(jj["ci"][0]); c_hi.append(jj["ci"][1]); c_line[str(t)] = ln
    c_val, c_lo, c_hi = map(np.array, (c_val, c_lo, c_hi))
    checks.append("retained share G(t+2)/G(t), t = 2..58 even, recomputed from mean4_gap_all equals score_paper JSON "
                  f"C (1e-4) and the printed section C values (txt lines {min(c_line.values())}-{max(c_line.values())}, to rounding)")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL1, 3.7), sharex=True, constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1.0, 1.0]})
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.04)
    ax1.fill_between(rounds, 0, top, color=C_TOP, lw=0, step=None)
    ax1.fill_between(rounds, top, top + rest, color=C_REST, lw=0)
    ax1.plot(rounds, top + rest, color=C_OBS, lw=0.8)
    ax1.set_ylim(0, 50)
    ax1.set_ylabel("Gap (points)")
    ax1.text(32, top[31] / 2, "44 top-ranked pairs", color="white", ha="center", va="center", fontsize=7.5)
    ax1.text(32, top[31] + rest[31] + 2.0, "other 120 pairs", color="black", ha="center", va="bottom", fontsize=7.5)
    ax1.text(0.0, 1.0, "(a)", transform=ax1.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    ax2.axhline(1.0, color="0.5", lw=0.7, zorder=1)
    ax2.errorbar(ts, c_val, yerr=[c_val - c_lo, c_hi - c_val], fmt="o", ms=2.6, color=C_OBS, ecolor="0.55",
                 elinewidth=0.7, capsize=0, zorder=3, label="observed (mean of 4 runs)")
    ax2.plot(ts, ratio_form, color=C_FORM, lw=1.4, ls=(0, (5, 2)), zorder=4, label="per-pair formula")
    ax2.set_ylim(0.70, 1.16)
    ax2.set_ylabel("Share of gap kept per\nround trip, $G(t+2)/G(t)$")
    ax2.set_xlabel("Generation $t$")
    ax2.set_xlim(0, 61)
    ax2.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax2.legend(loc="lower center", ncol=2, frameon=False, handlelength=2.4, borderaxespad=0.1, columnspacing=1.2)
    ax2.text(0.0, 1.0, "(b)", transform=ax2.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    save(fig, out, "fig_where.pdf")

    data["figures"]["fig_where"] = {
        "size_in": [COL1, 3.7],
        "question_set": "328 paired questions; top 44 = the first 44 pairs of section AA's frozen one-round ranking "
                        "(88 questions), rest = the other 120 pairs (240 questions)",
        "runs": "mean of four runs per start, seeds 2-5",
        "panel_a": {
            "top44_band": {"source": F_GAP, "column": "mean4_gap_top44", "transform": "x 88 / 328 (S5 'bands')"},
            "rest_band": {"source": F_GAP, "column": "mean4_gap_rest", "transform": "x 240 / 328"},
            "outline": {"source": F_GAP, "column": "mean4_gap_all"},
            "checked_against": band_lines,
            "intervals": "none drawn; the printed S5 intervals at rounds 1 and 60 are listed in checked_against",
        },
        "panel_b": {
            "observed": {"source": F_SP_JSON, "key": "C.<t>.value and C.<t>.ci", "t": ts.tolist(),
                         "printed_at": {t: f"{F_SP_TXT}:{ln}" for t, ln in c_line.items()},
                         "recomputed_from": f"{F_GAP} column mean4_gap_all",
                         "interval_kind": IVP + "; resamples databases only, not run-to-run noise "
                                                f"(score_paper txt line {sec['C'][0]})",
                         "values": dict(zip(map(str, ts.tolist()), c_val.tolist()))},
            "per_pair_formula": {"source": F_PAIRS, "method": "ratio of the rebuilt formula curve (fig_shape (b))",
                                 "values": dict(zip(map(str, ts.tolist()), ratio_form.round(4).tolist()))},
        },
    }

    # ============================================================== fig_memory
    AT = S.json(F_AT_JSON)
    BH = S.json(F_BH_JSON)
    BB2 = S.json(F_BB2_JSON)
    r20 = lambda lst: [x for x in lst if x["round"] == 20][0]["gap"]  # noqa: E731

    items = []
    # 1 table of twin records (store-everything loop), four runs
    jj = J["S1"]["gap_r20"]
    items.append(dict(key="table", label="Table of twin records,\nfresh call (4 runs)", value=jj["value"],
                      ci=jj["ci"], seeds={str(s): jj["per_run"][str(s)] for s in SEEDS4}, reads_self=False,
                      src={"value": f"{F_SP_JSON} S1.gap_r20", "printed_at": f"{F_SP_TXT}:{obs_lines[20]['line']}",
                           "per_run": f"{F_SP_JSON} S1.gap_r20.per_run"},
                      n_seeds=4, interval_kind=IVP))
    # 2 conversation, twin's answers only (AT view TWIN), seed 0
    tw = r20(AT["views"]["twin"]["by_round"])
    ln_tw, m = S.line(F_AT_TXT, rf"AT\(i\) TWIN gap on U at round 6 {IV} \(needs >= 15\) and at round 20 {IV}")
    close(tw["value"], float(m.group(4)), 0.05 + 1e-9, "TWIN view gap at round 20")
    close(tw["ci"][0], float(m.group(5)), 0.05 + 1e-9, "TWIN lo"); close(tw["ci"][1], float(m.group(6)), 0.05 + 1e-9, "TWIN hi")
    items.append(dict(key="twin_view", label="Conversation, twin's\nanswers only (1 seed)", value=tw["value"],
                      ci=tw["ci"], seeds={"0": tw["value"]}, reads_self=False,
                      src={"value": f"{F_AT_JSON} views.twin.by_round[round 20].gap", "printed_at": f"{F_AT_TXT}:{ln_tw}"},
                      n_seeds=1, interval_kind=IVS))
    # 3 conversation, own answers only (AT view OWN), seed 0
    ow = r20(AT["views"]["own"]["by_round"])
    ln_ow, m = S.line(F_AT_TXT, rf"AT\(j\) OWN .*gap at round 1 {IV} minus gap at round 20 {IV}")
    close(ow["value"], float(m.group(4)), 0.05 + 1e-9, "OWN view gap at round 20")
    close(ow["ci"][0], float(m.group(5)), 0.05 + 1e-9, "OWN lo"); close(ow["ci"][1], float(m.group(6)), 0.05 + 1e-9, "OWN hi")
    items.append(dict(key="own_view", label="Conversation, own\nanswers only (1 seed)", value=ow["value"],
                      ci=ow["ci"], seeds={"0": ow["value"]}, reads_self=True,
                      src={"value": f"{F_AT_JSON} views.own.by_round[round 20].gap", "printed_at": f"{F_AT_TXT}:{ln_ow}"},
                      n_seeds=1, interval_kind=IVS))
    # 4 continuing conversation, thinking off, pooled seeds 0-2 ; 5 memory file pooled
    bh_lines = {}
    for fmt, rng in (("chat", sec["BH_chat"]), ("md", sec["BH_md"])):
        ln, m = S.line(F_BH_TXT, rf"^\s+20 \|\s+{IV} \|\s+{IV} \|\s+{IV} \|\s+{IV}", rng=rng)
        vals = list(map(float, m.groups()))
        pooled = r20(BH["pooled"][fmt]["gap_by_round"])
        close(pooled["value"], vals[9], 0.05 + 1e-9, f"{fmt} pooled r20")
        close(pooled["ci"][0], vals[10], 0.05 + 1e-9, f"{fmt} pooled lo"); close(pooled["ci"][1], vals[11], 0.05 + 1e-9, f"{fmt} pooled hi")
        per = {}
        for i, sd in enumerate((0, 1, 2)):
            v = r20(BH["cells"][f"{fmt}|seed{sd}"]["gap_by_round"])["value"]
            close(v, vals[3 * i], 0.05 + 1e-9, f"{fmt} seed {sd} r20")
            per[str(sd)] = v
        close(pooled["value"], np.mean(list(per.values())), 0.01, f"{fmt} pooled = mean of seeds")
        bh_lines[fmt] = (ln, pooled, per)
    assert BH["pooled"]["chat"]["seeds"] == [0, 1, 2] and BH["pooled"]["md"]["seeds"] == [0, 1, 2]
    ln, pooled, per = bh_lines["chat"]
    items.append(dict(key="chat_off", label="Continuing conversation\n(3 seeds)", value=pooled["value"],
                      ci=pooled["ci"], seeds=per, reads_self=True,
                      src={"value": f"{F_BH_JSON} pooled.chat.gap_by_round[round 20].gap",
                           "per_seed": f"{F_BH_JSON} cells.chat|seed<k>.gap_by_round[round 20].gap",
                           "printed_at": f"{F_BH_TXT}:{ln}"},
                      n_seeds=3, interval_kind=IVS))
    ln, pooled, per = bh_lines["md"]
    items.append(dict(key="memory_file", label="Memory file,\nfresh call (3 seeds)", value=pooled["value"],
                      ci=pooled["ci"], seeds=per, reads_self=True,
                      src={"value": f"{F_BH_JSON} pooled.md.gap_by_round[round 20].gap",
                           "per_seed": f"{F_BH_JSON} cells.md|seed<k>.gap_by_round[round 20].gap",
                           "printed_at": f"{F_BH_TXT}:{ln}"},
                      n_seeds=3, interval_kind=IVS))
    # 6 thinking on, pooled
    ln_on, m = S.line(F_BB2_TXT, rf"^\s+on\|pooled\s+\|\s+{IV}", rng=sec["BB2_table"])
    on_p = BB2["table"]["on|pooled"]["gap20"]
    close(on_p["value"], float(m.group(1)), 0.05 + 1e-9, "thinking-on pooled r20")
    close(on_p["ci"][0], float(m.group(2)), 0.05 + 1e-9, "on lo"); close(on_p["ci"][1], float(m.group(3)), 0.05 + 1e-9, "on hi")
    per_on, per_on_lines = {}, {}
    for sd in (0, 1, 2):
        v = BB2["cells"][f"on|seed{sd}"]["reported"]["gap_by_round"]["20"]["value"]
        lnx, mx2 = S.line(F_BB2_TXT, rf"^\s+on\|seed{sd}\s+\|\s+{IV}", rng=sec["BB2_table"])
        close(v, float(mx2.group(1)), 0.05 + 1e-9, f"thinking-on seed {sd}")
        per_on[str(sd)] = v; per_on_lines[str(sd)] = lnx
    close(on_p["value"], np.mean(list(per_on.values())), 0.01, "thinking-on pooled = mean of seeds")
    # the thinking-off cells of BB-2 must be BH's chat seeds
    for sd in (0, 1, 2):
        close(BB2["cells"][f"off|seed{sd}"]["reported"]["gap_by_round"]["20"]["value"], bh_lines["chat"][2][str(sd)],
              1e-3, f"BB-2 off seed {sd} = BH chat seed {sd}")
    items.append(dict(key="chat_think_on", label="Continuing conversation,\nthinking on (3 seeds)",
                      value=on_p["value"], ci=on_p["ci"], seeds=per_on, reads_self=True,
                      src={"value": f"{F_BB2_JSON} table.on|pooled.gap20", "printed_at": f"{F_BB2_TXT}:{ln_on}",
                           "per_seed": f"{F_BB2_JSON} cells.on|seed<k>.reported.gap_by_round.20",
                           "per_seed_printed_at": {k: f"{F_BB2_TXT}:{v}" for k, v in per_on_lines.items()}},
                      n_seeds=3, interval_kind=IVS))
    checks.append("fig_memory: every value and interval read from the scorer JSON equals the printed line (to "
                  "rounding); pooled = mean of the three seeds; BB-2's thinking-off seeds equal BH's chat seeds")

    fig, ax = plt.subplots(figsize=(COL1, 2.45), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    ys = np.arange(len(items))[::-1].astype(float)
    ys[2:] -= 0.5                                  # a gap between the two groups
    for y, it in zip(ys, items):
        lo, hi = it["ci"]
        v = it["value"]
        single = it["n_seeds"] == 1
        ax.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt="D" if single else "o", ms=4.2 if single else 4.6,
                    mfc="white" if single else C_OBS, mec=C_OBS, mew=1.0, ecolor=C_OBS, elinewidth=1.0, capsize=2.0,
                    zorder=3)
        if not single:
            sv = np.array(list(it["seeds"].values()))
            jit = np.linspace(-0.13, 0.13, len(sv))
            ax.scatter(sv, y + 0.24 + 0 * jit, s=7, facecolor="none", edgecolor="0.35", linewidth=0.6, zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([it["label"] for it in items], fontsize=7)
    ax.set_xlim(0, 75)
    ax.set_ylim(ys.min() - 0.6, ys.max() + 0.6)
    ax.set_xlabel("Gap at generation 20 (points)")
    ax.tick_params(axis="y", length=0)
    ax.axhline((ys[1] + ys[2]) / 2, color="0.75", lw=0.6)
    ax.text(74, ys[0] + 0.35, "reads only the twin", ha="right", va="center", fontsize=7, style="italic", color="0.3")
    ax.text(74, ys[2] + 0.35, "also reads its own answers", ha="right", va="center", fontsize=7, style="italic",
            color="0.3")
    save(fig, out, "fig_memory.pdf")

    data["figures"]["fig_memory"] = {
        "size_in": [COL1, 2.45],
        "question_set": "328 paired questions (164 twin pairs; the session scorers call them the session questions "
                        "of U); gap = correct minus wrong start at round 20, points",
        "markers": "filled circle = pooled point with 95% interval; small open circles above = individual seeds/runs; "
                   "open diamond = one seed with its own 95% interval",
        "order_top_to_bottom": [it["key"] for it in items],
        "items": [{k: (v if k != "label" else v.replace("\n", " ")) for k, v in it.items()} for it in items],
    }

    # ============================================================== fig_forecast
    E = J["E"]
    fc_items = [("F0 probe24 only", "One-round test", r"one-round probe rates \(F0 probe24 only\)"),
                ("F1e loop g1-6 other seed [mle]", "6 rounds, raw", r"six-round rates, raw r/n"),
                ("F1e loop g1-6 other seed [jeff]", "6 rounds, add-0.5", r"six-round rates, add-0.5"),
                ("F1full loop g1-60 other seed [mle]", "60 rounds, raw", r"sixty-round rates, raw r/n"),
                ("F1full loop g1-60 other seed [jeff]", "60 rounds, add-0.5", r"sixty-round rates, add-0.5")]
    fc_vals, fc_src = [], {}
    for key, lab, pat in fc_items:
        ln, m = S.line(F_SP_TXT, rf"^\s+{pat}.*forecast gap at round 60 {NUM} .*observed {NUM}", rng=sec["E"])
        v = E[key]["g60"]
        close(v, float(m.group(1)), 0.05 + 1e-9, f"E {lab}")
        close(E["observed_g60"], float(m.group(2)), 0.05 + 1e-9, "E observed")
        fc_vals.append(v)
        fc_src[lab] = {"value": v, "source": F_SP_JSON, "key": f"E.{key}.g60", "printed_at": f"{F_SP_TXT}:{ln}",
                       "interval": None}
    close(E["F1full loop g1-60 other seed [mle]"]["g60"], f_mean[59], 0.05, "E sixty-round raw = rebuilt formula")
    close(E["observed_g60"], J["S1"]["gap_r60"]["value"], 1e-9, "E observed = S1 gap_r60")
    checks.append(f"fig_forecast: section E values (JSON) equal the printed lines {min(v['printed_at'].split(':')[-1] for v in fc_src.values())}-{max(v['printed_at'].split(':')[-1] for v in fc_src.values())}; the sixty-round raw forecast "
                  "equals the rebuilt per-pair formula at round 60; E's observed value equals S1.gap_r60")

    o60 = J["S1"]["gap_r60"]
    fig, ax = plt.subplots(figsize=(COL1, 1.7), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    ax.axvspan(o60["ci"][0], o60["ci"][1], color=C_OBS, alpha=0.10, lw=0, zorder=0)
    ax.axvline(o60["value"], color=C_OBS, lw=1.0, zorder=1)
    yy = np.arange(len(fc_items))[::-1]
    for y, (key, lab, _), v in zip(yy, fc_items, fc_vals):
        smooth = "add-0.5" in lab
        ax.plot([0, v], [y, y], color=C_FORM, lw=0.8, alpha=0.6, zorder=2)
        ax.plot([v], [y], "o", ms=4.6, mfc="white" if smooth else C_FORM, mec=C_FORM, mew=1.1, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels([lab for _, lab, _ in fc_items], fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.7, 30)
    ax.set_ylim(-0.6, len(fc_items) - 0.2)
    ax.set_xlabel("Forecast gap at generation 60 (points)")
    ax.text(o60["value"] + 0.4, len(fc_items) - 0.45, "observed", ha="left", va="center", fontsize=7)
    save(fig, out, "fig_forecast.pdf")

    data["figures"]["fig_forecast"] = {
        "size_in": [COL1, 1.7],
        "question_set": "328 paired questions; each forecast is the mean over the four target seeds 2-5",
        "forecasts": fc_src,
        "forecast_intervals": "none: the scorer prints none ('No interval: these are reproductions of printed "
                              f"diagnostic rows', {F_SP_TXT} line {S.line(F_SP_TXT, r'No interval: these are reproductions', rng=sec['E'])[0]})",
        "smoothing": "add-0.5 = diag_transfer's [jeff] estimator (r + 0.5) / (n + 1) (score_paper txt line "
                     f"{S.line(F_SP_TXT, r'Pseudo-count:', rng=sec['E'])[0]}); "
                     "drawn as open circles, raw rates as filled circles",
        "observed": {"value": o60["value"], "interval": o60["ci"], "interval_kind": IVP,
                     "source": F_SP_JSON, "key": "S1.gap_r60", "printed_at": f"{F_SP_TXT}:{obs_lines[60]['line']}",
                     "n_runs": 4},
    }

    # ============================================================== fig_fixes and fig_filterlaw (sixty-generation remedies,
    # filter law); each records its inputs' sha256 and the commit that added them
    make_fig_fixes(S, out, data, checks)
    make_fig_filterlaw(S, out, data, checks)

    # ============================================================== discrepancies and checks
    data["checks_passed"] = checks
    data["discrepancies"] = discrepancies
    text = plain_names(json.dumps(data, indent=1, default=float))
    json.loads(text)
    with open(os.path.join(out, "figure_data.json"), "w") as fh:
        fh.write(text + "\n")
    print(f"all {len(checks)} figure checks passed (listed in figures/figure_data.json)")


# the scorers' internal labels of the experiments, as plain names in figure_data.json
PLAIN = [(r"section AA's frozen", "the frozen"), (r"\bBB-2\b", "thinking-on runs"), (r"\bBO\b", "targeted checking (seed 4)"),
         (r"\bR2\b", "targeted checking (seed 10)"), (r"\bCG\b", "data rows and checking"),
         (r"\bAT\b", "memory forms (seed 0)"), (r"\bBH\b", "memory forms (three seeds)"),
         (r"\bCE\b", "random rejection (seed 4)"), (r"\bCF\b", "random rejection (seed 5, 30%)"),
         (r"\bCD\b", "filter law")]


def plain_names(text):
    for a, b in PLAIN:
        text = re.sub(a, b, text)
    return text


# ------------------------------------------------------------------ sixty-generation remedies and the filter law
SW = "data/scores/spider"
F_BO_JSON, F_BO_TXT = f"{SW}/targeted_checking_seed4.json", f"{SW}/targeted_checking_seed4.txt"
F_R2_JSON = f"{SW}/targeted_checking_seed10.json"
F_R2_TXT = f"{SW}/targeted_checking_seed10.txt"
F_CG_JSON, F_CG_TXT = f"{SW}/data_rows_and_checking_seed10.json", f"{SW}/data_rows_and_checking_seed10.txt"
F_CE_JSON, F_CE_TXT = f"{SW}/random_rejection_seed4.json", f"{SW}/random_rejection_seed4.txt"
F_CF_JSON, F_CF_TXT = f"{SW}/random_rejection_seed5_and_30pct.json", f"{SW}/random_rejection_seed5_and_30pct.txt"
F_CD_JSON = f"{SW}/filter_law.json"
F_CD_TXT = f"{SW}/filter_law.txt"
INTERVAL_U = ("95% percentile interval over 2000 resamples of Spider's 20 development databases (database bootstrap, "
              "bistable.Boot); pooled values are the mean of the two seeds taken in each resample with the same "
              "database draws; databases only, not run-to-run noise")
C_R90S4 = "#E69F00"     # 10% rejected, seed 4 (orange)
C_R90S5 = "#56B4E9"     # 10% rejected, seed 5 (sky blue)
C_R70S4 = "#CC79A7"     # 30% rejected, seed 4 (reddish purple)
C_REF = "#9A9A9A"       # unfiltered reference gap (light grey)


def src_entry(S, rel):
    return {"sha256": S.sha256(rel)}


def vci(d):
    return {"value": float(d["value"]), "interval": [float(d["ci"][0]), float(d["ci"][1])]}


def make_fig_fixes(S, out, data, checks):
    BO, R2, CG = S.json(F_BO_JSON), S.json(F_R2_JSON), S.json(F_CG_JSON)
    for rel in (F_BO_JSON, F_BO_TXT, F_R2_JSON, F_R2_TXT, F_CG_JSON, F_CG_TXT):
        data["inputs"][rel] = src_entry(S, rel)
    assert BO["late"] == [41, 60] and R2["late"] == [41, 60] and CG["late"] == [41, 60]
    T = CG["tables"]
    blk = {"4": S.section(F_CG_TXT, r"^   seed 4:$", r"^   seed 10:$"),
           "10": S.section(F_CG_TXT, r"^   seed 10:$", r"^   pooled, seeds 4 and 10:$"),
           "pooled": S.section(F_CG_TXT, r"^   pooled, seeds 4 and 10:$", r"^3\. Late accuracy")}
    tab = {"4": T["seed4"], "10": T["seed10"], "pooled": T["pooled"]}
    vals, printed = {}, {}
    for arm in ("PLAIN", "ROWS", "CHECK", "CHECK+ROWS"):
        for sd in ("4", "10", "pooled"):
            U = tab[sd][arm]["U"]
            ln, m = S.line(F_CG_TXT, rf"\({re.escape(arm)}\s*\): gold {IV}; wrong {IV}; gap {IV}$", rng=blk[sd])
            g = list(map(float, m.groups()))
            for i, k in enumerate(("gold", "wrong", "gap")):
                close(U[k]["value"], g[3 * i], 0.05 + 1e-9, f"CG {arm} {sd} {k} vs printed")
                close(U[k]["ci"][0], g[3 * i + 1], 0.05 + 1e-9, f"CG {arm} {sd} {k} lo")
                close(U[k]["ci"][1], g[3 * i + 2], 0.05 + 1e-9, f"CG {arm} {sd} {k} hi")
            vals[(arm, sd)] = {k: vci(U[k]) for k in ("gold", "wrong", "gap")}
            printed[(arm, sd)] = f"{F_CG_TXT}:{ln}"
        # seed 4 equals BO's own scorer; pooled equals the mean of the seeds
        for k in ("gold", "wrong"):
            close(vals[(arm, "4")][k]["value"], BO["late_accuracy"][f"{arm}|{k}"]["value"], 1e-3, f"CG = BO {arm} {k}")
        close(vals[(arm, "4")]["gap"]["value"], BO["late_gap"][arm]["value"], 1e-3, f"CG = BO {arm} gap")
        for k in ("gold", "wrong", "gap"):
            close(vals[(arm, "pooled")][k]["value"],
                  (vals[(arm, "4")][k]["value"] + vals[(arm, "10")][k]["value"]) / 2, 0.01, f"pooled {arm} {k}")
        if arm in ("PLAIN", "CHECK"):
            for k in ("gold", "wrong"):
                close(vals[(arm, "10")][k]["value"], R2["late_accuracy"][f"seed10|{arm}|{k}"]["value"], 1e-3,
                      f"CG = R2 seed 10 {arm} {k}")
            close(vals[(arm, "10")]["gap"]["value"], R2["late_gap"][f"seed10|{arm}"]["value"], 1e-3,
                  f"CG = R2 seed 10 {arm} gap")
    # random checking: both starts on seed 4 (BO); wrong start only on seed 10 (R2)
    rnd4 = {"gold": vci(BO["late_accuracy"]["RANDOM|gold"]), "wrong": vci(BO["late_accuracy"]["RANDOM|wrong"]),
            "gap": vci(BO["late_gap"]["RANDOM"])}
    rnd_pr = {}
    for k in ("gold", "wrong", "gap"):
        ln, m = S.line(F_BO_TXT, rf"^\s+RANDOM\s+{k}\s*:.*late {IV}$")
        close(rnd4[k]["value"], float(m.group(1)), 0.05 + 1e-9, f"BO RANDOM {k} vs printed")
        close(rnd4[k]["interval"][0], float(m.group(2)), 0.05 + 1e-9, f"BO RANDOM {k} lo")
        close(rnd4[k]["interval"][1], float(m.group(3)), 0.05 + 1e-9, f"BO RANDOM {k} hi")
        rnd_pr[k] = f"{F_BO_TXT}:{ln}"
    rnd10w = vci(R2["late_accuracy"]["seed10|RANDOM|wrong"])
    ln_r10, m = S.line(F_R2_TXT, rf"^\s+RANDOM\s+wrong:.*late {IV}$")
    close(rnd10w["value"], float(m.group(1)), 0.05 + 1e-9, "R2 RANDOM wrong seed 10 vs printed")
    close(rnd10w["value"], T["seed10"]["RANDOM"]["U"]["wrong"]["value"], 1e-3, "R2 = CG RANDOM wrong seed 10")
    assert "gold" not in T["seed10"]["RANDOM"]["U"] and "seed10|RANDOM|gold" not in R2["late_accuracy"]
    checks.append("fig_fixes: every late value (gold, wrong, gap and 95% interval) read from the CG JSON tables equals "
                  "the printed 2 x 2 lines of score_cg txt; seed-4 values equal BO's JSON, seed-10 PLAIN and CHECK equal "
                  "R2's JSON (1e-3); pooled = mean of seeds 4 and 10 (0.01); RANDOM's seed-4 values equal BO's printed "
                  "late values and its seed-10 wrong start equals R2's printed value and CG's table; no seed-10 RANDOM "
                  "gold start exists")

    # reference values given with the task (rounded to 0.1); differences are recorded, not fatal
    REF = {("PLAIN", "4"): (47.1, 28.7, 18.4), ("ROWS", "4"): (51.0, 41.3, 9.7), ("CHECK", "4"): (53.0, 46.2, 6.8),
           ("CHECK+ROWS", "4"): (55.6, 50.2, 5.4), ("PLAIN", "10"): (46.5, 28.6, 17.9),
           ("CHECK", "10"): (51.0, 47.0, 4.0), ("ROWS", "10"): (None, None, 8.6), ("CHECK+ROWS", "10"): (None, 50.8, 4.2),
           ("PLAIN", "pooled"): (46.8, 28.6, 18.1), ("ROWS", "pooled"): (49.1, 40.0, 9.1),
           ("CHECK", "pooled"): (52.0, 46.6, 5.4), ("CHECK+ROWS", "pooled"): (55.3, 50.5, 4.8)}
    ref_diff = []
    for key, trip in REF.items():
        for k, r in zip(("gold", "wrong", "gap"), trip):
            if r is not None and abs(round(vals[key][k]["value"], 1) - r) > 1e-9:
                ref_diff.append(f"{key[0]} seed {key[1]} {k}: file {vals[key][k]['value']:.4f}, reference {r}")
    for k, r in zip(("gold", "wrong", "gap"), (50.3, 35.9, 14.5)):
        if abs(round(rnd4[k]["value"], 1) - r) > 1e-9:
            ref_diff.append(f"RANDOM seed 4 {k}: file {rnd4[k]['value']:.4f}, reference {r}")
    if abs(round(rnd10w["value"], 1) - 35.0) > 1e-9:
        ref_diff.append(f"RANDOM seed 10 wrong: file {rnd10w['value']:.4f}, reference 35.0")

    LAB = {"PLAIN": "plain loop", "RANDOM": "random checking\n(seed 4 only)", "ROWS": "data rows",
           "CHECK": "targeted checking", "CHECK+ROWS": "checking +\ndata rows"}
    items = []
    for arm in ("PLAIN", "ROWS", "CHECK", "CHECK+ROWS"):
        p = vals[(arm, "pooled")]
        items.append(dict(arm=arm, label=LAB[arm], n_seeds=2, gap=p["gap"], gold=p["gold"], wrong=p["wrong"],
                          seed_gaps={"4": vals[(arm, "4")]["gap"]["value"], "10": vals[(arm, "10")]["gap"]["value"]},
                          per_seed={sd: vals[(arm, sd)] for sd in ("4", "10")},
                          src={"pooled": f"{F_CG_JSON} tables.pooled.{arm}.U", "per_seed": f"{F_CG_JSON} tables.seed<k>.{arm}.U",
                               "printed_at": {sd: printed[(arm, sd)] for sd in ("4", "10", "pooled")}}))
    items.append(dict(arm="RANDOM", label=LAB["RANDOM"], n_seeds=1, gap=rnd4["gap"], gold=rnd4["gold"],
                      wrong=rnd4["wrong"], seed_gaps={"4": rnd4["gap"]["value"]},
                      per_seed={"4": rnd4, "10": {"wrong": rnd10w}},
                      src={"seed4": f"{F_BO_JSON} late_accuracy.RANDOM|gold, late_accuracy.RANDOM|wrong, late_gap.RANDOM",
                           "seed10_wrong": f"{F_R2_JSON} late_accuracy.seed10|RANDOM|wrong",
                           "printed_at": {**{f"seed4 {k}": v for k, v in rnd_pr.items()},
                                          "seed10 wrong": f"{F_R2_TXT}:{ln_r10}"}}))
    items.sort(key=lambda it: -it["gap"]["value"])

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(COL1, 3.75), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.06)
    ys = np.arange(len(items))[::-1].astype(float)
    for y, it in zip(ys, items):
        v = it["gap"]["value"]
        lo, hi = it["gap"]["interval"]
        single = it["n_seeds"] == 1
        axa.errorbar([v], [y], xerr=[[v - lo], [hi - v]], fmt="D" if single else "o", ms=4.2 if single else 4.6,
                     mfc="white" if single else C_OBS, mec=C_OBS, mew=1.0, ecolor=C_OBS, elinewidth=1.0, capsize=2.0,
                     zorder=3)
        if not single:
            sv = np.array(list(it["seed_gaps"].values()))
            axa.scatter(sv, np.full(len(sv), y + 0.26), s=8, facecolor="none", edgecolor="0.35", linewidth=0.6,
                        zorder=2)
    axa.set_xlim(0, 26)
    axa.set_xlabel("Late gap, correct minus wrong start (points)")
    axa.text(0.0, 1.0, "(a)", transform=axa.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    for y, it in zip(ys, items):
        single = it["n_seeds"] == 1
        g, w = it["gold"]["value"], it["wrong"]["value"]
        axb.plot([w, g], [y, y], color="0.6", lw=1.2, zorder=1, solid_capstyle="butt")
        axb.plot([g], [y], "o", ms=4.6, mfc="white" if single else C_GOLD, mec=C_GOLD, mew=1.1, zorder=3)
        axb.plot([w], [y], "o", ms=4.6, mfc="white" if single else C_WRONG, mec=C_WRONG, mew=1.1, zorder=3)
    top = items[0]
    axb.text(top["gold"]["value"], ys[0] + 0.42, "correct start", color=C_GOLD, ha="center", va="bottom", fontsize=7)
    axb.text(top["wrong"]["value"], ys[0] + 0.42, "wrong start", color=C_WRONG, ha="center", va="bottom", fontsize=7)
    axb.set_xlim(25, 60)
    axb.set_xlabel("Late accuracy (%)")
    axb.text(0.0, 1.0, "(b)", transform=axb.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    for ax in (axa, axb):
        ax.set_yticks(ys)
        ax.set_yticklabels([it["label"] for it in items], fontsize=7)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(ys.min() - 0.6, ys.max() + 0.75)
    save(fig, out, "fig_fixes.pdf")

    data["figures"]["fig_fixes"] = {
        "size_in": [COL1, 3.75],
        "question_set": "U, the 344 start-sensitive questions; Spider dev, qwen3.8-27b, exec, f = 0, direct, twin "
                        "retrieval, replace memory; 60 generations",
        "late_window": "generations 41-60 (mean over the window)",
        "arms": {"PLAIN": "plain loop", "RANDOM": "random checking: 88 random questions of U checked against the "
                                                  "answer key before storing",
                 "ROWS": "data rows: three rows of each table in the prompt (schema_rows 3)",
                 "CHECK": "targeted checking: the 88 top-ranked questions checked against the answer key",
                 "CHECK+ROWS": "targeted checking and data rows"},
        "markers": "panel (a): filled circle = mean of seeds 4 and 10 with its pooled 95% interval; small open circles "
                   "above = each seed; open diamond = random checking, seed 4 only (no seed-10 gold-start run), with "
                   "its seed-4 interval. Panel (b): blue = correct start, vermillion = wrong start, pooled over seeds 4 "
                   "and 10; open markers = random checking, seed 4 only; no intervals drawn in (b)",
        "interval_kind": INTERVAL_U,
        "order_top_to_bottom": [it["arm"] for it in items],
        "items": [{k: (v if k != "label" else v.replace("\n", " ")) for k, v in it.items()} for it in items],
        "random_checking_seed10_wrong_start_not_plotted": {**rnd10w, "source": F_R2_JSON,
                                                           "key": "late_accuracy.seed10|RANDOM|wrong",
                                                           "printed_at": f"{F_R2_TXT}:{ln_r10}"},
        "sources": {rel: S.sha256(rel) for rel in (F_BO_JSON, F_BO_TXT, F_R2_JSON, F_R2_TXT, F_CG_JSON, F_CG_TXT)},
        "differences_from_task_reference_values": ref_diff or "none (every reference value matches the file to 0.1)",
    }


def make_fig_filterlaw(S, out, data, checks):
    CE, CF, CD = S.json(F_CE_JSON), S.json(F_CF_JSON), S.json(F_CD_JSON)
    for rel in (F_CE_JSON, F_CE_TXT, F_CF_JSON, F_CF_TXT, F_CD_JSON, F_CD_TXT):
        data["inputs"][rel] = src_entry(S, rel)
    nL = len(S.lines(F_CF_TXT))
    blocks = {"ce": (F_CE_TXT, S.section(F_CE_TXT, r"^1\. By generation", r"^2\. Accuracy on U")),
              "cf_seed": (F_CF_TXT, S.section(F_CF_TXT, r"^REPORTED BESIDE, NO PREDICTION: CF-seed",
                                              r"^REPORTED BESIDE, NO PREDICTION: CF-rate")),
              "cf_rate": (F_CF_TXT, (S.line(F_CF_TXT, r"^REPORTED BESIDE, NO PREDICTION: CF-rate")[0], nL))}
    runs = [("ce", "10% rejected, seed 4", CE["by_generation"], CE["gamma"], CE["seed"], C_R90S4, "o",
             f"{F_CE_JSON} by_generation"),
            ("cf_seed", "10% rejected, seed 5", CF["comparisons"]["seed"]["by_generation"],
             CF["comparisons"]["seed"]["gamma"], CF["comparisons"]["seed"]["seed"], C_R90S5, "^",
             f"{F_CF_JSON} comparisons.seed.by_generation"),
            ("cf_rate", "30% rejected, seed 4", CF["comparisons"]["rate"]["by_generation"],
             CF["comparisons"]["rate"]["gamma"], CF["comparisons"]["rate"]["seed"], C_R70S4, "s",
             f"{F_CF_JSON} comparisons.rate.by_generation")]
    assert (CE["judge"], CF["comparisons"]["seed"]["judge"], CF["comparisons"]["rate"]["judge"]) == \
        ("rand0.9_0.9", "rand0.9_0.9", "rand0.7_0.7")
    curves = {}
    for key, lab, bg, gam, seed, _, _, src in runs:
        assert [r["gen"] for r in bg] == list(range(1, 21))
        G = np.array([r["G"]["value"] for r in bg])
        F = np.array([r["F"]["value"] for r in bg])
        R = np.array([r["G_ref"]["value"] for r in bg])
        close(np.max(np.abs(np.array([r["gamma_pow"] for r in bg]) - gam ** np.arange(20))), 0, 1e-4, f"{key} gamma^(t-1)")
        close(np.max(np.abs(F - gam ** np.arange(20) * R)), 0, 2e-3, f"{key} F = gamma^(t-1) G_ref")
        rel, rng = blocks[key]
        lines = {}
        for t in range(1, 21):
            ln, m = S.line(rel, rf"^\s+g\s*{t}: G {IV}\s+F {IV}\s+G - F {IV}\s+G_ref {NUM};", rng=rng)
            p = list(map(float, m.groups()))
            close(G[t - 1], p[0], 0.05 + 1e-9, f"{key} G g{t} vs printed")
            close(F[t - 1], p[3], 0.05 + 1e-9, f"{key} F g{t} vs printed")
            close(R[t - 1], p[9], 0.05 + 1e-9, f"{key} G_ref g{t} vs printed")
            lines[t] = ln
        curves[key] = dict(label=lab, gamma=gam, rejected_share=round(1 - gam, 2), seed=seed, G=G, F=F, Gref=R,
                           G_ci=[r["G"]["ci"] for r in bg], F_ci=[r["F"]["ci"] for r in bg], source=src,
                           printed_at=f"{rel}:{lines[1]}-{lines[20]}")
    close(np.max(np.abs(curves["ce"]["Gref"] - curves["cf_rate"]["Gref"])), 0, 1e-6, "seed-4 reference same in CE and CF")
    checks.append("fig_filterlaw (a): G_t, F_t and G_ref,t at generations 1-20 for the three runs (JSON by_generation) "
                  "equal the printed 'By generation' lines of score_ce / score_cf txt; F_t = gamma^(t-1) G_ref,t "
                  "(2e-3); the seed-4 reference is identical in CE and CF-rate")

    # panel (b): CD's six primary six-generation arms and the three self-check arms, window g4-6
    arms = {a["name"]: a for a in CD["arms"]}
    PB = [("E1 rand0.95_0.76", "qwen3.8-27b", "95/76", "random"), ("I rand1_0.9", "qwen3.8-27b", "100/90", "random"),
          ("D/B sigma2", "qwen3.8-27b", "100/50", "random"), ("I rand1_0.25", "qwen3.8-27b", "100/25", "random"),
          ("I rand1_0.1", "qwen3.8-27b", "100/10", "random"), ("D/B oracle", "qwen3.8-27b", "answer key", "key"),
          ("Q llm", "qwen3.8-27b", "self-check", "self"), ("Q llmr", "qwen3.8-27b", "self-check, 2nd prompt", "self"),
          ("Haiku Q llm", "claude-haiku-5-5-cli-low", "self-check, Haiku", "self")]
    REFB = {"E1 rand0.95_0.76": (19.7, 17.5), "I rand1_0.9": (26.5, 25.2), "I rand1_0.25": (11.0, 9.9),
            "I rand1_0.1": (10.5, 8.7), "D/B sigma2": (14.9, 13.4), "D/B oracle": (10.5, 8.3), "Q llm": (18.6, 6.8),
            "Q llmr": (20.5, 9.0), "Haiku Q llm": (16.6, 8.6)}
    pts, ref_diff = [], []
    for name, model, lab, kind in PB:
        a = arms[name]
        assert a["model"] == model and a["gens"] == 6 and list(a["windows"]) == ["g4-6"], name
        assert a["tier"] == ("PRIMARY" if kind != "self" else "SECONDARY"), name
        B = a["windows"]["g4-6"]["B"]
        ln_h, _ = S.line(F_CD_TXT, rf"^\s+{re.escape(name)} \[{re.escape(model)}, 6 gens")
        ln, m = S.line(F_CD_TXT, rf"^\s+g4-6 CD\(B\): observed {IV}, forecast {IV}, G_ref {NUM}; d {IV}",
                       start=ln_h + 1, stop=ln_h + 4)
        p = list(map(float, m.groups()))
        close(B["obs"], p[0], 0.05 + 1e-9, f"{name} observed vs printed")
        close(B["F"], p[3], 0.05 + 1e-9, f"{name} forecast vs printed")
        for i, k in ((1, "obs_ci"), (4, "F_ci")):
            close(B[k][0], p[i], 0.05 + 1e-9, f"{name} {k} lo"); close(B[k][1], p[i + 1], 0.05 + 1e-9, f"{name} {k} hi")
        ro, rf = REFB[name]
        if abs(round(B["obs"], 1) - ro) > 1e-9 or abs(round(B["F"], 1) - rf) > 1e-9:
            ref_diff.append(f"{name}: file observed {B['obs']:.2f} forecast {B['F']:.2f}, reference {ro} / {rf}")
        pts.append(dict(arm=name, label=lab.replace("\n", " "), kind=kind, model=model, x_keep_right=a.get("x"),
                        y_keep_wrong=a.get("y"), seeds=a["seeds"], window="generations 4-6",
                        observed={"value": B["obs"], "interval": B["obs_ci"]},
                        forecast={"value": B["F"], "interval": B["F_ci"]}, G_ref=B["Gref"], verdict=B["verdict"],
                        observed_minus_forecast={"value": B["d"], "interval": B["ci"]},
                        source=f"{F_CD_JSON} arms[name={name!r}].windows.g4-6.B", printed_at=f"{F_CD_TXT}:{ln}",
                        _lab=lab))
    checks.append("fig_filterlaw (b): observed and forecast gap (window g4-6) and both 95% intervals for the six "
                  "primary arms and three self-check arms equal the printed CD(B) lines of score_filterlaw_cd txt")

    # ---------------------------------------------------------------- plot
    fig, (axa, axb) = plt.subplots(2, 1, figsize=(COL1, 5.0), constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1.0, 1.15]})
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, hspace=0.06)
    t = np.arange(1, 21)
    axa.plot(t, curves["ce"]["Gref"], color=C_REF, lw=0.9, zorder=1)
    axa.plot(t, curves["cf_seed"]["Gref"], color=C_REF, lw=0.9, ls=(0, (1, 1.2)), zorder=1)
    axa.text(20.3, curves["ce"]["Gref"][-1] + 2.0, "no filter", color="0.45", ha="right", va="bottom", fontsize=7)
    from matplotlib.lines import Line2D
    handles = []
    for key, lab, *_rest in runs:
        c, mk = _rest[3], _rest[4]
        cv = curves[key]
        axa.plot(t, cv["F"], color=c, lw=1.3, ls=(0, (4, 1.6)), zorder=3)
        axa.plot(t, cv["G"], mk, ms=3.0, mfc=c, mec="white", mew=0.3, color=c, zorder=4, ls="none")
        handles.append(Line2D([], [], color=c, lw=1.3, ls=(0, (4, 1.6)), marker=mk, ms=3.6, mfc=c, mec="white",
                              mew=0.3, label=lab))
    axa.legend(handles=handles, loc="upper right", frameon=False, handlelength=2.6, borderaxespad=0.1,
               title="markers observed, dashed forecast", title_fontsize=7)
    axa.set_xlim(0.3, 20.7)
    axa.set_ylim(0, 50)
    axa.set_xticks([1, 5, 10, 15, 20])
    axa.set_xlabel("Generation $t$")
    axa.set_ylabel("Gap, correct minus\nwrong start (points)")
    axa.text(0.0, 1.0, "(a)", transform=axa.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")

    lim = (0, 31)
    axb.plot(lim, lim, color="0.6", lw=0.7, zorder=0)
    axb.text(29.5, 30.6, "$y = x$", color="0.45", fontsize=7, ha="right", va="top")
    OFF = {"95/76": (5, -5, "left"), "100/90": (-5, 3, "right"), "100/50": (5, -5, "left"),
           "100/25": (5, -4, "left"), "100/10": (-5, 5, "right"), "answer key": (3, -10, "left"),
           "self-check": (-5, 0, "right"), "self-check, 2nd prompt": (5, 4, "left"),
           "self-check, Haiku": (-5, -2, "right")}
    for p in pts:
        x, y = p["forecast"]["value"], p["observed"]["value"]
        selfc = p["kind"] == "self"
        col = C_WRONG if selfc else C_OBS
        axb.plot([x], [y], "s" if selfc else "o", ms=4.4, mfc="white" if selfc else col, mec=col, mew=1.0, zorder=3)
        dx, dy, ha = OFF[p["_lab"]]
        axb.annotate(p["_lab"], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=col,
                     ha=ha, va="center")
    axb.set_xlim(*lim)
    axb.set_ylim(*lim)
    axb.set_aspect("equal")
    axb.set_xlabel("Forecast gap, generations 4–6 (points)")
    axb.set_ylabel("Observed gap, generations 4–6 (points)")
    axb.legend(handles=[Line2D([], [], ls="none", marker="o", ms=4.4, mfc=C_OBS, mec=C_OBS,
                               label="filter by correctness only\n(% of right / wrong kept)"),
                        Line2D([], [], ls="none", marker="s", ms=4.4, mfc="white", mec=C_WRONG,
                               label="model checks its own answer")],
               loc="lower right", frameon=False, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.5)
    axb.text(0.0, 1.0, "(b)", transform=axb.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")
    save(fig, out, "fig_filterlaw.pdf")

    data["palette"]["filter_10pct_seed4"] = C_R90S4
    data["palette"]["filter_10pct_seed5"] = C_R90S5
    data["palette"]["filter_30pct_seed4"] = C_R70S4
    data["palette"]["unfiltered_reference"] = C_REF
    data["figures"]["fig_filterlaw"] = {
        "size_in": [COL1, 5.0],
        "question_set": "U (344 start-sensitive questions) for qwen3.8-27b; the Haiku self-check arm is on Haiku's own "
                        "U (320 questions)",
        "law": "F_t = gamma^(t-1) x G_ref,t, gamma = share of answers kept, G_ref = the unfiltered loop's gap on the "
               "same seed (tail60); in (b) the general forecast of the CD scorer (per-question acceptance of right and "
               "wrong answers) over the window of generations 4-6",
        "panel_a": {key: {"label": cv["label"], "gamma": cv["gamma"], "rejected_share": cv["rejected_share"],
                          "seed": cv["seed"], "source": cv["source"], "printed_at": cv["printed_at"],
                          "observed_G": cv["G"].round(4).tolist(), "observed_G_interval": cv["G_ci"],
                          "forecast_F": cv["F"].round(4).tolist(), "forecast_F_interval": cv["F_ci"],
                          "unfiltered_reference_G_ref": cv["Gref"].round(4).tolist()}
                    for key, cv in curves.items()},
        "panel_a_drawn": "markers = observed G_t, dashed lines = forecast F_t, grey = G_ref (solid seed 4, dotted "
                         "seed 5); intervals not drawn (listed here; " + INTERVAL_U.split(";")[0] + ")",
        "panel_b": [{k: v for k, v in p.items() if k != "_lab"} for p in pts],
        "panel_b_drawn": "filled circles = the six primary arms (filters that depend on correctness only), labelled "
                         "with the percent of right / wrong answers kept; open squares = self-check judges (the loop's "
                         "own model judges its answer; 'Haiku' = Haiku's own loop and judge); no intervals drawn: the "
                         "95% intervals of observed and forecast are listed per point (" + INTERVAL_U.split(";")[0]
                         + ", shared by probe, reference and filtered loop, so the two are correlated and the "
                         "scorer's interval of observed minus forecast, d_interval, is the one to quote)",
        "panel_b_window_note": "the CD scorer's six-generation window is generations 4-6 (mean), not generation 6 alone",
        "sources": {rel: S.sha256(rel) for rel in (F_CE_JSON, F_CE_TXT, F_CF_JSON, F_CF_TXT, F_CD_JSON, F_CD_TXT)},
        "differences_from_task_reference_values": ref_diff or "none (every reference value matches the file to 0.1)",
    }


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(path[:-4] + ".png", dpi=150)      # for display in the notebooks
    plt.close(fig)
    print("wrote", os.path.relpath(path, REPO))


if __name__ == "__main__":
    make_all()
