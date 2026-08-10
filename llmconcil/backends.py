"""Which service actually serves a given model.

OpenRouter serves the council. Google AI Studio is an opt-in shortcut for Gemini
models only, and only changes who bills the call, never what comes back.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import gemini, openrouter


@dataclass
class Clients:
    openrouter: object
    gemini: object | None


def make() -> Clients:
    return Clients(openrouter=openrouter.make_client(), gemini=gemini.make_client())


async def complete(
    clients: Clients,
    model: str,
    messages: list[dict],
    *,
    temperature: float | None = None,
    response_format: dict | None = None,
    reasoning_effort: str | None = "high",
    search: bool = False,
) -> dict:
    """Run one completion on whichever backend should serve `model`.

    A Gemini model goes to AI Studio when a key is configured, because a key
    attached to a Gemini subscription draws on credit OpenRouter cannot spend.
    Everything else goes to OpenRouter, and so does Gemini when no key is set or
    the call doesn't land. The two paths return the same dict, so the council
    behaves identically either way.

    A call that needs a `response_format` always goes to OpenRouter: structured
    output is the judge's contract, and it is not worth reproducing (nor combining
    with grounding) on the genai SDK for a billing optimisation.

    `search` only ever reaches AI Studio. A seat that asks for grounding and ends
    up on OpenRouter answers without it, which loses the citations but keeps the
    guarantee that nothing here can silently swap Google's grounding for a
    metered third-party search engine.
    """
    fallback: str | None = None
    target = gemini.aistudio_model(model)
    if target and response_format is None and clients.gemini is not None:
        try:
            return await gemini.complete(
                clients.gemini, target, messages,
                temperature=temperature, reasoning_effort=reasoning_effort, search=search,
            )
        except gemini.Unavailable as e:
            # AI Studio could not serve it. Pay for it on OpenRouter rather than
            # lose the answer, but keep the reason so a key that never works is
            # visible instead of silently costing money.
            fallback = str(e)
    out = await openrouter.complete(
        clients.openrouter, model, messages,
        temperature=temperature, response_format=response_format,
        reasoning_effort=reasoning_effort,
    )
    if fallback:
        out["aistudio_fallback"] = fallback
    return out


async def close(clients: Clients) -> None:
    await clients.openrouter.close()
    await gemini.close_client(clients.gemini)
