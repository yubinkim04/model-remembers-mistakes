"""The vLLM command that serves a model the way the paper's runs saw it (OpenAI-compatible API).

The paper's open models were served with vLLM, one copy per machine, under the served names below; the run files record
the checkpoint (`root`) and the context length (`max_model_len`). Thinking is switched off per request through the chat
template (chat_template_kwargs enable_thinking false), and the sampling settings (temperature 0.7, top-p 0.8, at most
400 new tokens, the reply prefilled with an opening ```sql fence) are sent per request by the loop's client, so the
server needs no sampling flags. bfloat16 is the checkpoints' own precision.
"""
import shlex
import shutil

MODELS = {
    # served name: (Hugging Face checkpoint, max_model_len recorded in the run files)
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", 262144),          # the paper's main model ("Qwen 27B")
    "qwen3.5-9b": ("Qwen/Qwen3.5-9B", 262144),            # "Qwen 9B"
    "qwen3.6-35b-a3b": ("Qwen/Qwen3.6-35B-A3B", 262144),  # "Qwen 35B"
    "gemma-4-31b-it": ("google/gemma-4-31B-it", 16384),   # "Gemma 4 31B"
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


def command(model, port=8000, max_model_len=None, tensor_parallel=None, extra=()):
    name, ckpt, mml = resolve(model)
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise ValueError(f"port must be an integer in 1..65535, not {port!r}")
    cmd = ["vllm", "serve", ckpt, "--served-model-name", name, "--port", str(port), "--dtype", "bfloat16"]
    mml = max_model_len or mml
    if mml:
        cmd += ["--max-model-len", str(int(mml))]
    if tensor_parallel:
        cmd += ["--tensor-parallel-size", str(int(tensor_parallel))]
    cmd += list(extra)
    return name, cmd


def describe(model, port=8000, **kw):
    name, cmd = command(model, port, **kw)
    lines = [shlex.join(cmd),
             f"# then: make loop BASE_URL=http://localhost:{port}/v1 MODEL={name}"]
    if resolve(model)[2] is None:
        lines.insert(0, f"# note: {model} is not one of the paper's models; serving it with default settings")
    if shutil.which("vllm") is None:
        lines.append("# vllm is not installed here: pip install -r requirements-serve.txt (needs a CUDA GPU)")
    return name, cmd, "\n".join(lines)
