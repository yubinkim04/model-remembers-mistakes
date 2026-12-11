# Spider data of the paper (Qwen 27B, store-every-answer memory)

Everything here is derived from the study's runs; the raw per-call logs (about 2 GB) are not included.
`scripts/derive_compact_data.py` documents how each file was derived. Question text, queries and databases are those
of the Spider development set (CC BY-SA 4.0; Yu et al., 2018), bundled under `data/spider_dev/`.

| file | what | read by |
|---|---|---|
| `questions.csv` | the 1,034 development questions: database, twin, start-sensitive (344) and paired (328) flags | `twinmem.core` |
| `pairs.csv` | the 164 twin pairs of the paired set | `twinmem.core` |
| `main_loops.npz` | the main 60-generation runs (seeds 2-6, both starts): right or wrong per question and generation, the twin record shown, and the result group of each answer | `twinmem.core` |
| `check_arms.npz` | six-generation runs on seeds 0 and 1: store everything, an answer-key check, the model's own check | `twinmem.core` |
| `one_round.csv` | the one-round test: calls and right answers after a right and after a wrong twin record | `twinmem.core` |
| `answer_spread.csv` | 32 no-memory answers per paired question: right answers and result-group sizes | `twinmem.core` |
| `ranking.json` | the one-round ranking frozen before the two new seeds (top 22, top 44, unranked pairs) | `twinmem.core` |
| `start_notes_qwen27b.json` | each question's start notes: its most frequent wrong but executing answer without memory, and its correct note | `twinmem.loop` |
| `pairs_anon.csv`, `gap_by_round.csv` | two anonymised tables (no ids, text or queries), described below | quickstart notebook, `twinmem.figures` |

The rest of this file describes the two anonymised tables. Both start with one comment line beginning with `#`; with
pandas, read them with `comment="#"`.

## Setting in brief

- **Questions.** Spider has 1,034 development questions. 164 pairs of questions are twins: the same question in two
  wordings. Both wordings of each pair are start-sensitive (set U), so 328 questions in all.
- **Loop.** In each round the model answers every question. Beside each question it is shown a stored note for the
  question's twin: the twin's stored answer. Store-everything memory replaces each question's note with its newest
  answer.
- **Starts.** In the correct (gold) start every question begins with a right note. In the wrong start the notes begin
  as wrong answers where a wrong answer exists. Some questions have no wrong answer, so their wrong-start note is still
  right.
- **Runs.** There are four 60-round runs per start (seeds 2, 3, 4, 5) and one later run per start (seed 6). The seed-6
  run is the "fifth run" whose forecast was registered before it ran.
- **Gap.** Accuracy from the correct start minus accuracy from the wrong start, in percentage points.

## pairs_anon.csv: one row per pair (164 rows)

### Order

- Rows 1-109 follow the frozen one-round ranking of the prospective ranking.
- Rows 110-164 are the 55 pairs the ranking left out, because a member had no measurement with a wrong twin note.
  Their order is shuffled with a fixed seed and means nothing.
- Inside a pair, the two wordings are called 1 and 2. Which is which was also shuffled with a fixed seed.
- **Ties.** Many pairs share a ranking product. For example, 21 of the top 22 have a product of 1.
  - Inside each group of rows with the same `ranking_product`, `in_top22` and `in_top44`, the row order was shuffled
    with a fixed seed.
  - A shuffle that came out in increasing or decreasing original question order was drawn again.
  - So inside a tie group, the row order means nothing, and `pair` is the row number, not the exact rank.
  - Between tie groups, the ranking's order is kept, and the top-22 and top-44 flags are exactly the ranking's.

### Pair columns

| column | meaning |
|---|---|
| `pair` | Row number, 1-164. For ranked pairs (rows 1-109) it is the frozen rank up to the shuffle inside tie groups. It is not an identifier. |
| `ranked` | 1 if the pair is in the frozen ranking, 0 if the ranking left it out. |
| `in_top22`, `in_top44` | 1 if the pair is among the first 22 or first 44 pairs of the ranking. |
| `ranking_product` | The ranking's score: max(d_1, 0) x max(d_2, 0) from the one-round probe counts below. Empty for pairs the ranking left out. |

### Per-wording columns (suffix `_1` or `_2`)

The twin is the other wording of the same pair. A note is "right" if it is a correct answer.

**One-round probe.** A frozen memory is shown once with the twin's note replaced by a right or a wrong one. There are
24 samples per condition.

| column | meaning |
|---|---|
| `probe_C_r`, `probe_C_n` | Right answers (r) out of calls (n) when the twin's note was right. |
| `probe_W_r`, `probe_W_n` | The same when the twin's note was wrong. n = 0 means not measured, because the twin has no wrong answer to plant. |
| `probe_a`, `probe_b` | The rates a = P(right given a right twin note) and b = P(right given a wrong twin note), as the formula's probe-only version uses them. They equal r / n. When n = 0, they are the mean rate over the measured questions of the 328. |
| `probe_d` | `probe_a - probe_b`, the sensitivity of this wording to its twin's note. |

**Start notes.**

| column | meaning |
|---|---|
| `start_note_wrong_in_gold_start` | 1 if this wording's own note is wrong at the start of the correct-start runs. It is 0 for all 328. |
| `start_note_wrong_in_wrong_start` | 1 if this wording's own note is wrong at the start of the wrong-start runs. It is 1 for 273 of the 328. The twin reads this note in round 1. |

**Rates the per-pair formula uses (`fc2_` to `fc5_`).** `fc<t>_` holds the rates behind the forecast for the run with
seed t. They were measured on the partner seed's two runs: 3 for t = 2, 2 for t = 3, 5 for t = 4, 4 for t = 5.
Each set uses the correct-start and the wrong-start run, all 60 rounds.

| column | meaning |
|---|---|
| `fc<t>_C_r`, `fc<t>_C_n` | Rounds in which this wording was shown a right twin note (n), and in which of those it answered right (r). Both runs are pooled, so n is at most 120. |
| `fc<t>_W_r`, `fc<t>_W_n` | The same for a wrong twin note. In some rounds no twin note is shown, so `C_n + W_n` can be below 120. |
| `fc<t>_a`, `fc<t>_b` | The rates the formula uses: r / n. When n = 0, the rate pooled over all 328 questions of that set (the sum of r over the sum of n). |
| `fc<t>_d` | `fc<t>_a - fc<t>_b`. |

### Columns after the two wordings

| column | meaning |
|---|---|
| `fc<t>_measured_on_seed` | The seed whose two runs gave the `fc<t>_` rates (the same in every row). |
| `<source>_prod` | d_1 x d_2 for the rate source `probe` or `fc<t>`. The formula applies no treatment to negative d: it uses a and b as they are, so this raw product is also the product as the formula uses it. |
| `<source>_prod_clip0` | max(d_1, 0) x max(d_2, 0). This is the clipping that the prospective ranking applies. The formula does not apply it. For ranked pairs, `probe_prod_clip0` equals `ranking_product`. |

### Rebuilding the forecast

For each target seed t:

1. Run the exact Markov chain over each pair's four joint states (wording 1 right or wrong, wording 2 right or
   wrong).
2. In each round, each wording is right with probability `fc<t>_a` if its twin's note from the previous round is
   right, and `fc<t>_b` if it is wrong.
3. Start from the start-note columns. Run the correct start and the wrong start separately.
4. The forecast gap at round r is the mean over the 328 questions of P(right, correct start) - P(right, wrong start).

The paper's forecast is the mean of the four target seeds' gaps.

## gap_by_round.csv: one row per round (60 rows)

- All values are percent correct, or gaps in points (correct start minus wrong start).
- `s6` is the fresh fifth run. Its pre-registered scoring used the 344 questions of U. Here it is given on the
  328 paired questions like the others.

| column | meaning |
|---|---|
| `round` | 1 to 60. |
| `s<seed>_gold_<set>` | Accuracy of the correct-start run of that seed (2, 3, 4, 5 or 6) in that round. |
| `s<seed>_wrong_<set>` | The same for the wrong-start run. |
| `s<seed>_gap_<set>` | gold minus wrong. |
| `mean4_gold_<set>`, `mean4_wrong_<set>`, `mean4_gap_<set>` | Mean of seeds 2-5. `mean4_gap_all` is the observed curve the paper reports: 46.0, 22.3 and 18.1 at rounds 1, 20 and 60. |

`<set>` is the group of questions:

- `all`: the 328 paired questions;
- `top44`: the 88 questions of the top 44 ranked pairs;
- `rest`: the 240 questions of the other 120 pairs.

The points of the 328-question gap carried by the top 44 pairs are `gap_top44 x 88 / 328`. For the other 120 pairs
they are `gap_rest x 240 / 328`.
