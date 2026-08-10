"""Thin async wrapper over OpenRouter's OpenAI-compatible API.

Every completion is streamed, with a *stall* timeout: if no new token arrives
within LLMCONCIL_STALL_TIMEOUT seconds (the first one included), the call is
aborted. That kills genuinely stuck requests while letting a long but progressing
high-reasoning generation run as long as it keeps emitting tokens.
"""

from __future__ import annotations

import asyncio
import os

import httpx
from openai import AsyncOpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Web search: delegate to the provider's own search rather than to OpenRouter's
# default engine. For a Google model, "native" *is* Grounding with Google Search,
# which is what the AI Studio path does, so enabling search gives the same
# mechanism on both backends. The default engine ("auto") silently falls back to
# Exa, a different mechanism with its own per-request bill, so it is pinned here.
WEB_PLUGIN = {"id": "web", "engine": "native"}


class StreamStall(Exception):
    """Raised when a streamed completion makes no progress within the stall window."""


def stall_timeout() -> float:
    return float(os.environ.get("LLMCONCIL_STALL_TIMEOUT", "180"))


def provider_routing() -> dict | None:
    """OpenRouter provider routing — prefer the fastest provider by default.

    Some models are served by several providers at very different throughputs;
    sorting by throughput routes to the fastest one, keeping full reasoning but
    serving it faster. Set LLMCONCIL_PROVIDER_SORT to "price" / "latency" /
    "none" to change or disable.
    """
    sort = os.environ.get("LLMCONCIL_PROVIDER_SORT", "throughput")
    return {"sort": sort} if sort and sort != "none" else None


def make_client() -> AsyncOpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    s = stall_timeout()
    # The read timeout mirrors the token-stall window as a socket-level backstop.
    return AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        timeout=httpx.Timeout(s, connect=30.0),
        # The SDK backs off exponentially on transient 429/5xx; give it a few tries.
        max_retries=3,
        default_headers={
            "HTTP-Referer": "https://github.com/azeur365/llmconcil",
            "X-Title": "LLMconcil",
        },
    )


async def complete(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
    *,
    temperature: float | None = None,
    response_format: dict | None = None,
    reasoning_effort: str | None = "high",
    search: bool = False,
) -> dict:
    """One streamed completion. Returns the standard backend result dict.

    Raises StreamStall if the stream makes no progress within the stall window.
    """
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format
    # `usage.include` makes OpenRouter report what it actually charged for this
    # call, so cost is read off the response instead of estimated from a price
    # table that goes stale every time a provider moves.
    extra_body: dict = {"usage": {"include": True}}
    if reasoning_effort:
        # OpenRouter normalises this across providers; models that lack it ignore it.
        extra_body["reasoning"] = {"effort": reasoning_effort}
    if search:
        extra_body["plugins"] = [WEB_PLUGIN]
    pr = provider_routing()
    if pr:
        extra_body["provider"] = pr
    kwargs["extra_body"] = extra_body

    out = await run_stream(client, model, kwargs)
    out["backend"] = "openrouter"
    return out


def _collect_sources(delta, sources: list[dict], seen: set[str]) -> None:
    """Accumulate web-search citations (deduped by URL) from one stream delta."""
    for ann in getattr(delta, "annotations", None) or []:
        cite = ann.get("url_citation") if isinstance(ann, dict) else getattr(ann, "url_citation", None)
        if not cite:
            continue
        url = cite.get("url") if isinstance(cite, dict) else getattr(cite, "url", None)
        if not url or url in seen:
            continue
        seen.add(url)
        title = cite.get("title") if isinstance(cite, dict) else getattr(cite, "title", None)
        sources.append({"url": url, "title": title or ""})


async def run_stream(client: AsyncOpenAI, model: str, kwargs: dict) -> dict:
    """Drive one streamed completion with a token-stall timeout.

    Returns {content, prompt_tokens, completion_tokens, cost_usd, sources}.
    Raises StreamStall if no progress is made within the stall window; anything
    else (a RateLimitError, say) propagates to the caller.
    """
    s = stall_timeout()
    # Bound create() at the asyncio level: SSE heartbeats can defeat the socket
    # read timeout, so guard against a provider that never starts streaming.
    try:
        stream = await asyncio.wait_for(client.chat.completions.create(**kwargs), timeout=s)
    except asyncio.TimeoutError:
        raise StreamStall(f"{model}: no response start within {s:.0f}s")
    parts: list[str] = []
    sources: list[dict] = []
    seen_urls: set[str] = set()
    prompt_tokens = completion_tokens = 0
    cost: float | None = None
    aiter = stream.__aiter__()
    loop = asyncio.get_running_loop()
    deadline = loop.time() + s  # extended on real progress only, never on keepalives
    try:
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise StreamStall(f"{model}: no generation progress within {s:.0f}s")
            try:
                chunk = await asyncio.wait_for(aiter.__anext__(), timeout=remaining)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError:
                raise StreamStall(f"{model}: no generation progress within {s:.0f}s")
            progressed = False
            if chunk.choices:
                delta = chunk.choices[0].delta
                piece = getattr(delta, "content", None) if delta else None
                if piece:
                    parts.append(piece)
                    progressed = True
                elif delta and getattr(delta, "reasoning", None):
                    progressed = True  # streamed reasoning tokens are real thinking
                if delta:
                    _collect_sources(delta, sources, seen_urls)
            usage = getattr(chunk, "usage", None)
            if usage:
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or prompt_tokens
                completion_tokens = getattr(usage, "completion_tokens", 0) or completion_tokens
                # `cost` is an OpenRouter extension; the SDK keeps unknown fields.
                reported = getattr(usage, "cost", None)
                if reported is not None:
                    cost = float(reported)
            if progressed:
                deadline = loop.time() + s
    finally:
        # Never let a failing close mask the real exception (a StreamStall, say).
        try:
            await stream.close()
        except Exception:
            pass

    return {
        "content": "".join(parts).strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost,
        "sources": sources,
    }


# --- Model catalogue -------------------------------------------------------

_modalities: dict[str, set[str]] | None = None
_modalities_lock = asyncio.Lock()


async def input_modalities() -> dict[str, set[str]]:
    """Map each OpenRouter slug to the input modalities it accepts.

    Fetched at most once per process, and only when something actually needs it
    (an attached image): the catalogue does not change under a running server.
    The endpoint is public, so this deliberately does not send the API key.
    """
    global _modalities
    async with _modalities_lock:
        if _modalities is None:
            async with httpx.AsyncClient(timeout=30.0) as c:
                r = await c.get(f"{OPENROUTER_BASE_URL}/models")
                r.raise_for_status()
                _modalities = {
                    m["id"]: set(m.get("architecture", {}).get("input_modalities") or [])
                    for m in r.json().get("data", [])
                }
    return _modalities
