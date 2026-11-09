"""Minimal OpenAI-compatible chat client for the free NVIDIA endpoint. Standard library only.

Every call is a POST to /chat/completions with the page's bearer key (NVIDIA_API_KEY).
Model ids on this endpoint get renamed to dated variants and dead ids return 404, so
chat() resolves the requested prefix against /v1/models once and caches it. Reasoning
models (super-120b, nano-omni) put their text in reasoning_content and leave content
empty when max_tokens is small; chat() asks them to skip thinking and falls back to the
reasoning text if content is still empty. Retries 429/5xx/529 with backoff, four tries.

Limits: no streaming, no tool calls. Rate limit on the free tier is 40 requests/min;
callers throttle themselves (see run.py). Latency measured 2026-11-09: lightning-30b
1.2 s and super-120b 3.8 s on a 4,900-token paper prompt.

Run: python llm.py            (prints the resolved default model and READY)
"""
import json
import os
import time
import urllib.error
import urllib.request

BASE = os.environ.get("PEERPANEL_LLM_BASE", "https://integrate.api.nvidia.com/v1").rstrip("/")
KEY = os.environ.get("PEERPANEL_LLM_KEY") or os.environ.get("NVIDIA_API_KEY", "")
FAST = "nvidia/nemotron-3.5-lightning-30b-a3b"      # no reasoning, ~1 s; the default reviewer model
STRONG = "nvidia/nemotron-3.5-super-vl-120b-a12b"   # reasoning model, ~4 s; area chair / ablation
NO_THINK = {"thinking": {"type": "disabled"}}
_ids = None


def _request(path, payload=None, timeout=120):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(f"{BASE}{path}", data=data, method="POST" if data else "GET",
                                 headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep((8 if e.code == 429 else 2) * 2 ** attempt)   # 429: 8, 16, 32, 64, 128 s
                continue
            raise RuntimeError(f"LLM HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < 5:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"LLM transport: {e}") from None


def resolve(prefix):
    """Exact id if listed, else the newest id starting with prefix; raises if none."""
    global _ids
    if _ids is None:
        _ids = sorted(m["id"] for m in _request("/models")["data"])
    if prefix in _ids:
        return prefix
    hits = [i for i in _ids if i.startswith(prefix)]
    if not hits:
        raise RuntimeError(f"no model matches prefix {prefix!r} on {BASE}")
    return hits[-1]


def chat(messages, model=FAST, temperature=0.0, max_tokens=2000, timeout=120):
    """Return (reply_text, usage_dict) for one chat completion; usage has prompt/completion tokens."""
    if not KEY:
        raise RuntimeError("set NVIDIA_API_KEY")
    body = {"model": resolve(model), "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    try:
        out = _request("/chat/completions", {**body, **NO_THINK}, timeout)
    except RuntimeError as e:
        if "HTTP 400" not in str(e):
            raise
        out = _request("/chat/completions", body, timeout)                 # model rejects the thinking field
    msg = out["choices"][0]["message"]
    text = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    usage = out.get("usage") or {}
    return text, {"prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0)}


if __name__ == "__main__":
    print("fast:", resolve(FAST), "strong:", resolve(STRONG))
    print(chat([{"role": "user", "content": "Reply with the single word READY."}], max_tokens=5))
