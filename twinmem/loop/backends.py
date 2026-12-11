"""Model backends. Each takes a list of message lists (each ending with the prefilled assistant turn) and returns one
reply text per list, with the prefill put back in front so that parse_reply sees the whole fenced block.

  OpenAIBackend   any OpenAI-compatible /v1/chat/completions server (vLLM serving the model): the prefill is sent as
                  a final assistant turn with continue_final_message, thinking off through the chat template.
  HFBackend       a Hugging Face transformers model loaded in this process (the Colab notebook's small model).
  DryRunBackend   makes no call: records every request it would send and answers with an empty reply.
"""
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .prompts import PREFILL

TEMPERATURE, TOP_P, MAX_TOKENS = 0.7, 0.8, 400      # the paper's sampling settings (direct style)


def split_prefill(msgs):
    if msgs and msgs[-1]["role"] == "assistant":
        return msgs[:-1], msgs[-1]["content"]
    return msgs, ""


class OpenAIBackend:
    def __init__(self, base_url, model, temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_TOKENS, workers=8,
                 timeout=600, retries=5, api_key_env="OPENAI_API_KEY"):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.workers, self.timeout, self.retries = model, workers, timeout, retries
        self.body = dict(model=model, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
                         continue_final_message=True, add_generation_prompt=False,
                         chat_template_kwargs={"enable_thinking": False})
        self.key = os.environ.get(api_key_env)      # read from the environment only; never stored or printed
        self.usage = dict(calls=0, prompt_tokens=0, completion_tokens=0)

    def request_body(self, msgs):
        return dict(self.body, messages=msgs)

    def _one(self, msgs):
        _, prefill = split_prefill(msgs)
        data = json.dumps(self.request_body(msgs)).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read().decode())
                u = out.get("usage") or {}
                self.usage["calls"] += 1
                self.usage["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
                self.usage["completion_tokens"] += int(u.get("completion_tokens") or 0)
                return prefill + (out["choices"][0]["message"].get("content") or "")
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError) as e:
                if attempt == self.retries:
                    raise RuntimeError(f"request to {self.url} failed: {e}") from e
                time.sleep(min(60, 2 ** attempt))

    def generate(self, batch):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, batch))


class DryRunBackend:
    """No model call: keeps the request bodies an OpenAI-compatible server would receive and replies with nothing."""

    def __init__(self, model="dry-run", **kw):
        self.model = model
        self.inner = OpenAIBackend("http://localhost:0/v1", model, **kw)
        self.requests = []

    def generate(self, batch):
        self.requests += [self.inner.request_body(m) for m in batch]
        return [split_prefill(m)[1] for m in batch]


class HFBackend:
    """A causal LM from the Hugging Face Hub (public weights, no token), batched sampling with the paper's settings."""

    def __init__(self, model_id, device=None, temperature=TEMPERATURE, top_p=TOP_P, max_new_tokens=MAX_TOKENS,
                 batch_size=8, dtype=None, seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        if dtype is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        import transformers
        dkw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **{dkw: dtype}).to(device).eval()
        self.model_id, self.temperature, self.top_p = model_id, temperature, top_p
        self.max_new_tokens, self.batch_size = max_new_tokens, batch_size
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.usage = dict(calls=0, prompt_tokens=0, completion_tokens=0)

    def text_of(self, msgs):
        conv, prefill = split_prefill(msgs)
        try:
            t = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            t = self.tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        return t + prefill, prefill

    def generate(self, batch):
        torch = self.torch
        out = []
        for i in range(0, len(batch), self.batch_size):
            texts, prefills = zip(*[self.text_of(m) for m in batch[i:i + self.batch_size]])
            enc = self.tok(list(texts), return_tensors="pt", padding=True).to(self.device)
            torch.manual_seed(int(torch.randint(0, 2 ** 31 - 1, (1,), generator=self.gen)))
            kw = dict(do_sample=True, temperature=self.temperature, top_p=self.top_p,
                      max_new_tokens=self.max_new_tokens, pad_token_id=self.tok.pad_token_id)
            with torch.no_grad():
                try:     # stop at the closing fence: the reply is parsed up to there anyway
                    ids = self.model.generate(**enc, **kw, stop_strings=["```"], tokenizer=self.tok)
                except (TypeError, ValueError):
                    ids = self.model.generate(**enc, **kw)
            new = ids[:, enc["input_ids"].shape[1]:]
            for p, row in zip(prefills, new):
                out.append(p + self.tok.decode(row, skip_special_tokens=True))
            self.usage["calls"] += len(texts)
            self.usage["prompt_tokens"] += int(enc["attention_mask"].sum())
            self.usage["completion_tokens"] += int((new != self.tok.pad_token_id).sum())
        return out
