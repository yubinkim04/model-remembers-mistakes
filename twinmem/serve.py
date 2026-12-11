"""The vLLM command that serves a model the way the paper's runs saw it (OpenAI-compatible API).

The paper's open models were served with vLLM, one copy per machine, under the served names below; the run files record
the checkpoint (`root`) and the context length (`max_model_len`). The paper's main-model server was

  vllm serve Qwen/Qwen3.8-27B --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
      --tokenizer-revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 --served-model-name qwen3.8-27b
      --max-model-len 262144 --seed 0 --kv-cache-dtype bfloat16 --max-num-seqs 64 --no-enable-prefix-caching

on TPUs with tensor parallel 4. Thinking is switched off per request through the chat template (chat_template_kwargs
enable_thinking false), and the loop's client sends only temperature 0.7, top-p 0.8 and at most 400 new tokens, with the
reply prefilled with an opening ```sql fence. Every other sampling field comes from the server's default generation
config (`--generation-config auto`: the checkpoint's generation_config.json, e.g. top_k and repetition_penalty), as it
did for the paper's runs. bfloat16 is the checkpoints' own precision. `--kv-cache-dtype bfloat16` is left out here: the
paper's server ran on TPUs, and that value is not confirmed for CUDA builds of vLLM (with bfloat16 weights the default
KV cache is bfloat16 anyway).
"""
import os
import shlex
import shutil
import sys

PAPER_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"

MODELS = {
    # served name: (Hugging Face checkpoint, max_model_len recorded in the run files, pinned revision)
    # The revisions are the ones the study's serving files pinned for each checkpoint.
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", 262144, PAPER_REV),                                          # "Qwen 27B"
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", 262144, "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),            # "Qwen 9B"
    "qwen3.6-35b-a3b": ("Qwen/Qwen3.6-35B-A3B", 262144, "995ad96eacd98c81ed38be0c5b274b04031597b0"),  # "Qwen 35B"
    "gemma-4-31b-it": ("google/gemma-4-31B-it", 16384, "842da3794eaa0b77d5f08bae87a17459d91ff475"),   # "Gemma 4 31B"
}
# Further flags of the paper's main-model server. --generation-config is deliberately not passed, to match the paper:
# vLLM's default (auto) fills the fields the client does not send from the checkpoint's generation_config.json.
PAPER_FLAGS = {
    "qwen3.8-27b": ["--seed", "0", "--max-num-seqs", "64", "--no-enable-prefix-caching"],
}
ALIASES = {v[0].lower(): k for k, v in MODELS.items()}


def resolve(model):
    """(served name, checkpoint, max_model_len) for a served name or a checkpoint id; unknown ids pass through."""
    m = model.strip()
    if m in MODELS:
        return m, MODELS[m][0], MODELS[m][1]
    if m.lower() in ALIASES:
        k = ALIASES[m.lower()]
        return k, MODELS[k][0], MODELS[k][1]
    return m.split("/")[-1].lower(), m, None


def find_vllm():
    """Path of the vllm executable: next to this Python first (a venv used without activating it), then on PATH."""
    here = os.path.join(os.path.dirname(sys.executable), "vllm")
    if os.path.isfile(here) and os.access(here, os.X_OK):
        return here
    return shutil.which("vllm")


def command(model, port=8000, max_model_len=None, tensor_parallel=None, extra=()):
    """(served name, argv). max_model_len defaults to the paper's value for the model; pass one to override it."""
    name, ckpt, mml = resolve(model)
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be an integer in 1..65535, not {port!r}")
    cmd = [find_vllm() or "vllm", "serve", ckpt]
    if name in MODELS:
        cmd += ["--revision", MODELS[name][2], "--tokenizer-revision", MODELS[name][2]]
    cmd += ["--served-model-name", name, "--port", str(port), "--dtype", "bfloat16"]
    mml = max_model_len or mml
    if mml:
        cmd += ["--max-model-len", str(int(mml))]
    if tensor_parallel:
        cmd += ["--tensor-parallel-size", str(int(tensor_parallel))]
    cmd += PAPER_FLAGS.get(name, [])
    cmd += list(extra)
    return name, cmd


def describe(model, port=8000, **kw):
    name, cmd = command(model, port, **kw)
    lines = [shlex.join(cmd),
             f"# served model name: {name}",
             f"# then: make loop BASE_URL=http://localhost:{port}/v1 MODEL={name}"]
    if resolve(model)[2] is None:
        lines.insert(0, f"# note: {model} is not one of the paper's models; serving it with default settings")
    if find_vllm() is None:
        lines.append("# vllm is not installed here: pip install -r requirements-serve.txt (needs a CUDA GPU)")
    return name, cmd, "\n".join(lines)
