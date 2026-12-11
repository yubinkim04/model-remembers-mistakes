# Thin wrapper around `python -m twinmem`. VENV can point anywhere (default .venv in this folder).
VENV    ?= .venv
PY      := $(VENV)/bin/python
PYTHON  ?= python3.12
MODEL   ?= qwen3.8-27b
PORT    ?= 8000
BASE_URL ?= http://localhost:$(PORT)/v1
ARGS    ?=
TP      ?=
MAX_LEN ?=

.PHONY: setup setup-live quickstart reproduce figures loop serve data test clean

setup:                       ## venv with the pinned requirements (numpy, matplotlib, notebook runner)
	@test -x $(PY) || (command -v uv >/dev/null && uv venv -q -p $(PYTHON) $(VENV) || $(PYTHON) -m venv $(VENV))
	@if command -v uv >/dev/null; then VIRTUAL_ENV=$(VENV) uv pip install -q -r requirements.txt; \
	 else $(PY) -m pip install -q -r requirements.txt; fi
	@$(PY) -m ipykernel install --sys-prefix --name python3 >/dev/null
	@echo "ready: $(PY)"

setup-live: setup            ## add torch and transformers for the quickstart's live section
	@if command -v uv >/dev/null; then VIRTUAL_ENV=$(VENV) uv pip install -q -r requirements-live.txt; \
	 else $(PY) -m pip install -q -r requirements-live.txt; fi

quickstart:                  ## run notebooks/colab_quickstart.ipynb headless (LIVE=0|1|auto)
	$(PY) -m twinmem quickstart $(if $(LIVE),--live $(LIVE),)

reproduce:                   ## run notebooks/full_reproduction.ipynb headless; figures/ and the pass/fail table
	$(PY) -m twinmem reproduce

figures:
	$(PY) -m twinmem figures

loop:                        ## live loop against an OpenAI-compatible server: make loop BASE_URL=... MODEL=... ARGS="--pairs 20"
	$(PY) -m twinmem loop --base-url $(BASE_URL) --model $(MODEL) $(ARGS)

serve:                       ## print and check the vLLM command (EXEC=1 runs it; TP=2 GPUs, MAX_LEN=16384 context)
	$(PY) -m twinmem serve --model $(MODEL) --port $(PORT)$(if $(TP), --tp $(TP))$(if $(MAX_LEN), --max_model_len $(MAX_LEN))$(if $(EXEC), --exec) $(ARGS)

data:                        ## full Spider development set from its official archive (for loop --full)
	$(PY) -m twinmem data

test: quickstart reproduce   ## both notebooks headless

clean:
	rm -rf outputs figures/*.png
