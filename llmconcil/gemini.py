"""Google AI Studio backend, via the native `google-genai` SDK.

This is an optional shortcut, not a separate way to run the council: a Gemini
model reaches the panel through OpenRouter like everything else, and only gets
routed here when an AI Studio key is configured. A key attached to a Gemini
subscription draws on credit OpenRouter cannot spend. See `backends.complete`
for the routing itself.

The key has to come from a project with billing enabled. AI Studio's free tier
does not serve the Pro models this tool is pointed at, so there is no free path
to fall back to and no attempt to guess one. What Google charges for these calls
is invisible from here, which is why they are reported as unpriced rather than
folded into the OpenRouter total as zero.
"""

from __future__ import annotations

import asyncio
import base64
import os

from google import genai
from google.genai import types

from .openrouter import StreamStall, stall_timeout

# Gemini 3 thinking levels are "low" / "high"; medium maps down rather than up.
_THINKING_LEVELS = {"high": "high", "medium": "low", "low": "low"}

_SLUG_PREFIX = "google/"


class Unavailable(Exception):
    """No AI Studio tier could serve the request. Carries the reason per tier."""


def aistudio_model(model: str) -> str | None:
    """The AI Studio model id behind an OpenRouter slug, or None if not a Gemini one.

    `google/gemini-3.1-pro-preview` and the bare `gemini-3.1-pro-preview` both map
    to `gemini-3.1-pro-preview`; anything else returns None and stays on OpenRouter.
    """
    name = model.removeprefix(_SLUG_PREFIX)
    return name if name.startswith("gemini-") and "/" not in name else None


def make_client() -> genai.Client | None:
    """Build the AI Studio client, or None when no key is configured."""
    key = os.environ.get("GEMINI_API_KEY")
    return genai.Client(api_key=key) if key else None


async def close_client(client: genai.Client | None) -> None:
    """Best-effort close of the SDK's underlying async httpx transport."""
    api = getattr(client, "_api_client", None)
    hx = getattr(api, "_async_httpx_client", None)
    if hx is not None:
        try:
            await hx.aclose()
        except Exception:
            pass


def _parts(content) -> list[types.Part]:
    """Map one OpenAI-style message content to genai parts.

    `content` is either a plain string or a list of parts (text plus image_url
    with a base64 data URI), which is what the multimodal path builds.
    """
    if not isinstance(content, list):
        return [types.Part(text=content or "")]
    parts: list[types.Part] = []
    for p in content:
        if p.get("type") == "image_url":
            url = p["image_url"]["url"]
            header, b64 = url.split(",", 1)  # data:image/png;base64,<data>
            mime = header.split(";", 1)[0].removeprefix("data:")
            parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type=mime))
        else:
            parts.append(types.Part(text=p.get("text") or ""))
    return parts


def _split_messages(messages: list[dict]) -> tuple[str | None, list[types.Content]]:
    """Map OpenAI-style messages to (system_instruction, genai contents)."""
    system: str | None = None
    contents: list[types.Content] = []
    for m in messages:
        content = m.get("content") or ""
        if m.get("role") == "system":
            text = content if isinstance(content, str) else ""
            system = f"{system}\n\n{text}" if system else text
        else:
            role = "model" if m.get("role") == "assistant" else "user"
            contents.append(types.Content(role=role, parts=_parts(content)))
    return system, contents


def _build_config(system_instruction, *, temperature, reasoning_effort, search):
    cfg: dict = {}
    if search:
        # Grounding with Google Search, the same mechanism OpenRouter reaches
        # with engine="native", so a seat configured with `search = true` behaves
        # the same whichever backend serves it.
        cfg["tools"] = [types.Tool(google_search=types.GoogleSearch())]
    if system_instruction:
        cfg["system_instruction"] = system_instruction
    if temperature is not None:
        cfg["temperature"] = temperature
    if reasoning_effort:  # None => let Gemini pick its own default
        cfg["thinking_config"] = types.ThinkingConfig(
            thinking_level=_THINKING_LEVELS.get(reasoning_effort, "high")
        )
    return types.GenerateContentConfig(**cfg)


def _chunk_text(chunk) -> str:
    """Visible answer text from a stream chunk, excluding thought-summary parts."""
    out: list[str] = []
    for cand in getattr(chunk, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            txt = getattr(part, "text", None)
            if txt:
                out.append(txt)
    return "".join(out)


def _collect_sources(chunk, sources: list[dict], seen: set[str]) -> None:
    """Accumulate grounding citations (deduped by URL) from one chunk."""
    for cand in getattr(chunk, "candidates", None) or []:
        gm = getattr(cand, "grounding_metadata", None)
        for gc in getattr(gm, "grounding_chunks", None) or []:
            web = getattr(gc, "web", None)
            uri = getattr(web, "uri", None)
            if uri and uri not in seen:
                seen.add(uri)
                sources.append({"url": uri, "title": getattr(web, "title", None) or ""})


def _has_text(chunk) -> bool:
    """True if the chunk carries any non-empty text part — visible answer OR thought.

    This is what counts as real progress for the stall guard. Empty keepalive
    frames carry no text and must not count, or a stuck stream that keeps
    emitting them would defeat the timeout and run forever.
    """
    for cand in getattr(chunk, "candidates", None) or []:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "text", None):
                return True
    return False


async def _stream(client: genai.Client, model: str, contents, config) -> dict:
    """One streamed native completion, under the same stall timeout as OpenRouter."""
    s = stall_timeout()
    try:
        stream = await asyncio.wait_for(
            client.aio.models.generate_content_stream(model=model, contents=contents, config=config),
            timeout=s,
        )
    except asyncio.TimeoutError:
        raise StreamStall(f"{model}: no response start within {s:.0f}s")
    parts: list[str] = []
    sources: list[dict] = []
    seen_urls: set[str] = set()
    prompt_tokens = completion_tokens = 0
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
            if _has_text(chunk):
                deadline = loop.time() + s
            parts.append(_chunk_text(chunk))
            _collect_sources(chunk, sources, seen_urls)
            um = getattr(chunk, "usage_metadata", None)
            if um:
                prompt_tokens = getattr(um, "prompt_token_count", None) or prompt_tokens
                completion_tokens = getattr(um, "candidates_token_count", None) or completion_tokens
    finally:
        aclose = getattr(stream, "aclose", None)
        if aclose:
            # Never let a failing close mask the real exception (a 429, say).
            try:
                await aclose()
            except Exception:
                pass

    return {
        "content": "".join(parts).strip(),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "sources": sources,
    }


async def complete(
    client: genai.Client,
    model: str,
    messages: list[dict],
    *,
    temperature: float | None = None,
    reasoning_effort: str | None = "high",
    search: bool = False,
) -> dict:
    """Complete via AI Studio. `model` is a bare id, as returned by `aistudio_model`.

    Raises Unavailable if the call doesn't land, which is the caller's signal to
    fall back to OpenRouter.
    """
    system_instruction, contents = _split_messages(messages)
    config = _build_config(
        system_instruction,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        search=search,
    )
    try:
        out = await _stream(client, model, contents, config)
    except Exception as e:
        # Every failure here is recoverable, because this backend is only ever a
        # billing shortcut and OpenRouter serves the same model. A 429 means the
        # quota is spent, a 503 means Google is busy, and neither is worth losing
        # a panellist over. Catching broadly is the point: when this was narrowed
        # to 429, a 503 killed the panellist outright.
        raise Unavailable(f"{type(e).__name__}: {e}") from e
    out["backend"] = "aistudio"
    # Google bills this one, and the SDK doesn't say what it cost. Reporting it as
    # unpriced keeps it out of the OpenRouter total instead of claiming it was free.
    out["cost_usd"] = None
    return out
