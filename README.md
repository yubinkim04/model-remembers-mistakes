# How Long Does a Model Remember Its Own Mistakes?

Code and data for *How Long Does a Model Remember Its Own Mistakes? Self-Written Memory Locks In, Pair by Pair*
(Richard Cui and Yubin Kim, course project final paper, December 2026).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yubinkim04/model-remembers-mistakes/blob/main/notebooks/colab_quickstart.ipynb)

## What the paper shows

A language model with fixed weights answers the same questions again and again, each time reading notes it wrote
itself the time before. On Spider text-to-SQL questions that come in two wordings ("twins"), each wording reads the
query its twin wrote one generation earlier. Starting this loop from correct queries instead of the model's own
mistakes gives a 46-point accuracy gap after one generation and still 18 points after sixty: the memory does not forget
how it began. A simple model explains the shape: a difference survives only on pairs where both twins copy what they
read, so the gap drops fast and then sits on a plateau carried by a minority of pairs. A cheap one-round test finds
those pairs in advance (82% of the late gap in 44 of 164 pairs), but cannot say how large the plateau will be. Memory
that shows the model its own earlier answers (a conversation or a memory file) keeps the starting gap almost whole;
checking a quarter of the questions against an answer key, chosen without labels, cuts the late gap from 18 to 5
points without losing right answers.

## Quickstart

**Colab.** Open `notebooks/colab_quickstart.ipynb` with the badge above, set `REPO_URL` in its first cell to this
repository's URL, and run all cells. Part 1 simulates the model of Section 4, Part 2 rebuilds the forecasts from two
anonymised tables, and Part 3 runs the twin-pair loop live with a small open model (on a T4 GPU in a few minutes; on
a CPU only a token setting).

**Terminal** (Python 3.12; uses `uv` if present, else `venv` and `pip`):

```bash
make setup        # .venv with the pinned requirements (numpy, matplotlib, the notebook runner)
make quickstart   # runs the quickstart notebook headless (Part 3 runs only if torch + transformers are installed)
make reproduce    # runs the full-reproduction notebook: figures/ and a pass/fail table of every paper number
make test         # both
```

`make reproduce` checks 391 numbers of the paper (each within half a unit of its printed last digit) and writes
`outputs/paper_numbers.csv`; the run takes about half a minute. Everything also runs as `python -m twinmem <command>`
(`quickstart`, `reproduce`, `numbers`, `figures`, `loop`, `serve`, `data`; `-h` for options).

## Layout

```
notebooks/colab_quickstart.ipynb    simulation, reanalysis of two anonymised tables, live small-model loop
notebooks/full_reproduction.ipynb   every recomputable number, table and figure, in the paper's order
twinmem/core.py, stats.py, data.py  the paper's analysis, recomputed from the compact tables in data/spider/
twinmem/registry.py                 the paper-number table: sources, tolerances, pass/fail
twinmem/figures.py                  the paper's figures, redrawn into figures/
twinmem/loop/                       the live loop: Spider grading, prompts, model backends, the loop itself
twinmem/serve.py, __main__.py       vLLM command and the command line
data/spider/                        compact per-question tables of the Spider runs (see data/spider/README.md)
data/spider_dev/                    Spider development questions and 19 of its 20 databases (CC BY-SA 4.0)
data/scores/                        scorer outputs of the other experiments (Spider and AIME)
data/paper_numbers.json             every checked number: printed text, source, plain description
data/compute_table.csv              compute per experiment and model (Appendix G)
scripts/                            how the compact tables were derived; the notebook builder
figures/                            the paper's figures (PDF), redrawn by make reproduce
```

## Where each part of the paper lives

| Paper | Notebook section | Data |
|---|---|---|
| Section 3 (setting) | full: Section 3 | `data/spider/questions.csv`, `pairs.csv` |
| Section 4, Appendices A and B (theory) | full: Section 4, Appendix B; quickstart: Part 1 | none (closed forms, simulation) |
| Section 5.1, Figure 1, Table 1 | full: Section 5.1, Table 1; quickstart: Part 2 | `data/spider/main_loops.npz`, `one_round.csv`, `pairs_anon.csv`, `gap_by_round.csv`; `data/scores/spider/fresh_seed_forecast.json` |
| Section 5.2, Figure 2 | full: Section 5.2 | `data/spider/ranking.json`, `answer_spread.csv`, `main_loops.npz`; `data/scores/spider/prospective_ranking.json`, `followup_loops.json`, `randomised_flips.json` |
| Section 5.3 | full: Section 5.3 | `data/spider/one_round.csv`; `data/scores/spider/sizing_estimators.json`, `planted_vs_loop_rates.json` |
| Section 5.4, Figure 3 | full: Section 5.4 | `data/scores/spider/memory_forms_*.json`, `thinking_on_*.json`, `conversation_planting_test.json` |
| Section 5.5, Figures 4 and 5 | full: Section 5.5 | `data/spider/check_arms.npz`; `data/scores/spider/filter_law.json`, `random_rejection_*.json`, `targeted_checking_*.json`, `data_rows_and_checking_seed10.json`, `checking_budget_timing.json` |
| Section 5.6, Table 2 (AIME) | full: Section 5.6 | `data/scores/math/*.json` |
| Section 6 | full: Section 6 | `data/spider/main_loops.npz` |
| Appendix D, Table 5 | full: Appendix D | the scorer outputs above, `self_check_loop.json`, `split_answers.json` |
| Appendix E, Table 6 | full: Appendix E | `data/scores/spider/` (dose response, filters, keep-last, similar records, data rows, ...) |
| Appendix F, Table 7 | full: Appendix F | `data/scores/spider/other_model_*.json`, `haiku_*.json` |
| Appendix G, Table 8 | full: Appendix G | `data/compute_table.csv` |
| Appendix H | quickstart: Parts 1 and 2 | `data/spider/pairs_anon.csv`, `gap_by_round.csv` |

`data/paper_numbers.json` names the file and key of every single number. Numbers marked `scorer` are checked against
the scorer outputs: the raw per-call logs (several GB) are not in this repository. One number cannot be checked here
(the one-time memory audit in Table 6: its scorer output is not included); the full notebook lists it with the other
exceptions. The scorer outputs keep the study's internal labels as JSON keys; `data/paper_numbers.json` gives a plain
description of every number read from them.

## Running the loop yourself

The loop in `twinmem/loop/` is the paper's: table memory with the twin's record first and up to four other records
from the same database, every executing answer stored, a correct and a wrong start, grading by executing the query
against the Spider database. It also has the conversation and memory-file forms of Section 5.4.

vLLM pins its own torch, so install it in a separate venv and keep the default `.venv` for setup, quickstart and
test (on a machine with a CUDA GPU):

```bash
make setup                                             # .venv: setup, quickstart, reproduce, test, loop
uv venv -p 3.12 .venv-serve && VIRTUAL_ENV=.venv-serve uv pip install -r requirements-serve.txt   # vLLM only
make serve VENV=.venv-serve MODEL=qwen3.8-27b PORT=8000 TP=2 MAX_LEN=16384   # prints the command; EXEC=1 runs it
make loop BASE_URL=http://localhost:8000/v1 MODEL=qwen3.8-27b ARGS="--pairs 10 --gens 3"
python -m twinmem loop --dry-run --forms table,conversation,file   # builds every request, sends nothing
```

* **Served name.** `make serve` prints the served model name, which `make loop` takes as `MODEL`. For a bare Hugging
  Face id it is the lower-cased basename: `make serve MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct` serves
  `MODEL=qwen2.5-coder-1.5b-instruct`.
* **The paper's model.** Qwen 27B (`qwen3.8-27b`) needs about 55 GB in bf16: use 2 × 80 GB GPUs (e.g. A100/H100)
  with `TP=2`. A shorter `MAX_LEN` (e.g. 16384) is fine for the loop, whose prompts are short; the default is the
  paper's 262144. The command pins the paper's checkpoint revision and server flags; the paper's server also set
  `--kv-cache-dtype bfloat16` (on TPUs), which is left out here because that value is not confirmed for CUDA builds
  of vLLM.
* **Sampling.** The loop sends only temperature 0.7 and top-p 0.8 (and the 400-token cap), as in the paper; the
  server's default generation config supplies the rest, as it did for the paper's runs.
* **uv cache.** `uv` caches under `~/.cache/uv`; set `UV_CACHE_DIR` on shared machines or small quotas.
* **Tested on** 1 × L40S (CUDA 13.2 driver, vLLM 0.35.0): the Colab notebook with its GPU live part (about 2 min),
  and serve plus loop with the 1.5B model; 2 × A100 80GB (vLLM 0.35.0, torch 2.14): serving the 27B with `TP=2`
  and `MAX_LEN=16384`, the loop with 10 pairs and 2 generations, and `make test` passing. These GPU runs used the serve command before the revision pin, `--seed 0`,
  `--max-num-seqs 64` and `--no-enable-prefix-caching` were added.

Defaults are small (10 start-sensitive pairs, 3 generations, both starts: 120 calls). For the paper's main model the
study's start notes are bundled; any other model is first sampled without memory to find its own wrong notes.
`--full` uses the paper's settings: all 1,034 questions for 60 generations, 62,040 calls per start and seed (about
three machine-hours for the 27B model on the study's accelerators); it needs `make data`, which downloads the official
Spider archive (206 MB, checksum verified) for the twentieth database (`wta_1`, 100 MB, not bundled). The paper's main
result used four seeds and two starts (496,320 calls); the whole study took 10.8 million calls and 894.6 hours summed
over run files. Requests use temperature 0.7, top-p 0.8, at most 400 new tokens, thinking off through the chat
template, and a reply prefilled with an opening `` ```sql `` fence. An API key, if your server needs one, is read
from the `OPENAI_API_KEY` environment variable.

The quickstart's live part uses Qwen2.5-Coder-1.5B-Instruct on a GPU and Qwen2.5-Coder-0.5B-Instruct on a CPU (both
Apache-2.0, downloaded from the Hugging Face Hub without a token; `pip install -r requirements-live.txt` outside
Colab). Their numbers are a demonstration of the loop and are not comparable with the paper's.

## Data and licences

* **Spider** (Yu et al., 2018, *Spider: A Large-Scale Human-Labeled Dataset for Complex and Cross-Domain Semantic
  Parsing and Text-to-SQL Task*, EMNLP), CC BY-SA 4.0. `data/spider_dev/` holds the 1,034 development questions with
  their reference queries and 19 of the 20 development databases, unchanged; the tables in `data/spider/` are derived
  from runs on them and are shared under the same licence. `make data` downloads the full archive from the dataset's
  official link.
* **AIME** problems (Section 5.6) came from `HuggingFaceH4/aime_2024` (AIME 2024; no licence stated) and
  `MathArena/aime_2025` (AIME 2025; CC BY-NC-SA 4.0), and the variants with changed numbers from VAR-MATH
  (github.com/nigelyaoj/VAR-MATH; no licence stated; the 2025 variants were regenerated with a re-implementation of
  its generator). This repository contains no problem text, only the scorers' summary numbers.
* **Models.** Qwen 27B, 9B and 35B, Gemma 4 31B, Claude Haiku and Claude Sonnet were run by the authors; their outputs
  appear here only as scorer summaries.
* **Code**: MIT licence (`LICENSE`).

A companion weight-space track of the same project lives elsewhere and is not part of this repository.
