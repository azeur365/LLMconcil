"""Core orchestration: fan out to the panel in parallel, then judge."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

from . import backends, council, openrouter
from .context import build_context_block, count_tokens, max_context_tokens
from .schema import ANALYSIS_JSON_SCHEMA, EMPTY_ANALYSIS

# Above this many tokens the file context is NOT re-sent to the judge: it is
# already reflected in the panel answers, and re-sending it risks overflowing the
# judge's window and pays for the same tokens twice.
DEFAULT_JUDGE_CONTEXT_MAX = 32_000


def judge_context_max() -> int:
    return int(os.environ.get("LLMCONCIL_JUDGE_CONTEXT_MAX", DEFAULT_JUDGE_CONTEXT_MAX))


PANEL_SYSTEM = (
    "You are one expert on a panel answering a user's task independently. "
    "Give your best, well-reasoned answer. If context files are provided, ground "
    "your answer in them. Be concrete and flag your uncertainties."
)

JUDGE_SYSTEM = (
    "You are the judge of an expert panel. You are given a task and each panelist's "
    "answer. Do NOT write a final answer and do NOT merge the answers. Instead, "
    "compare them and return ONLY the structured analysis defined by the schema: "
    "consensus (what all/most agree on — higher confidence), contradictions (where "
    "they disagree, with each model's stance), partial_coverage (points only some "
    "raised), unique_insights (valuable points from a single model), and blind_spots "
    "(relevant aspects none addressed). Attribute points to models by their id. "
    "Respond with a single JSON object only — no prose, no markdown fences."
)


def _parse_judge_json(content: str) -> dict:
    """Parse the judge's reply into a dict, tolerating fences and stray prose.

    Tries the stripped-fence text first, then the first balanced {...} object
    anywhere in the reply. Raises ValueError if neither parses.
    """
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        if text.rstrip().endswith("```"):
            text = text.rstrip()[: -len("```")]
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : i + 1])
    raise ValueError("judge response is not valid JSON")


def _user_block(context_block: str, prompt: str) -> str:
    if context_block:
        return f"{context_block}\n\n<task>\n{prompt}\n</task>"
    return prompt


def _content(text: str, images: list[dict]):
    """Message content: a plain string, or OpenAI-style parts when images ride along."""
    if not images:
        return text
    return [{"type": "text", "text": text}] + [
        {"type": "image_url", "image_url": {"url": img["data_uri"]}} for img in images
    ]


def _with_sources(content: str, sources: list[dict]) -> str:
    """Append web-search citations to an answer, whichever backend produced them."""
    if not sources:
        return content
    lines = [
        f"[{i}] {s['title']} — {s['url']}" if s["title"] else f"[{i}] {s['url']}"
        for i, s in enumerate(sources, 1)
    ]
    return f"{content}\n\nSources:\n" + "\n".join(lines)


async def _panelist(clients, seat, context_block, prompt, temperature, reasoning_effort, images):
    messages = [
        {"role": "system", "content": PANEL_SYSTEM},
        {"role": "user", "content": _content(_user_block(context_block, prompt), images)},
    ]
    out = await backends.complete(
        clients, seat.model, messages,
        temperature=temperature, reasoning_effort=reasoning_effort, search=seat.search,
    )
    out["model"] = seat.model
    return out


def _judge_user(context_block: str, prompt: str, answers: list[dict]) -> str:
    parts = [_user_block(context_block, prompt), "\n--- PANEL ANSWERS ---"]
    for a in answers:
        parts.append(f"\n## Model: {a['model']}\n{a['content']}")
    # Embed the schema and the literal word "json" so providers that downgrade
    # json_schema to json_object still produce the right shape.
    parts.append(
        "\n--- OUTPUT ---\nReturn ONLY a single JSON object, with exactly these keys: "
        "consensus, contradictions, partial_coverage, unique_insights, blind_spots. "
        "It must conform to this JSON schema:\n"
        + json.dumps(ANALYSIS_JSON_SCHEMA["schema"])
    )
    return "\n".join(parts)


async def _vision_capable(models: list[str]) -> set[str] | None:
    """Which of `models` accept image input, or None if the catalogue is unreachable.

    None means "don't filter": a catalogue outage should degrade to letting every
    panellist try (a text-only model then fails on its own, visibly, in
    `failed_models`) rather than silently emptying the panel.
    """
    try:
        catalogue = await openrouter.input_modalities()
    except Exception:
        return None
    return {m for m in models if "image" in catalogue.get(m, set())}


class _Ledger:
    """Running cost of a deliberation, in USD as billed by OpenRouter.

    A call OpenRouter did not bill (anything AI Studio served) has no known cost
    here; its model is listed in `excludes` rather than counted as free.
    """

    def __init__(self) -> None:
        self.total = 0.0
        self.excludes: list[str] = []

    def add(self, model: str, result: dict) -> None:
        cost = result.get("cost_usd")
        if cost is None:
            if model not in self.excludes:
                self.excludes.append(model)
        else:
            self.total += cost


async def run_fusion(
    *,
    prompt: str,
    context: list[dict] | None,
    panel: list[str] | None,
    judge: str | None,
    temperature: float | None,
    reasoning_effort: str | None,
    root: Path,
) -> dict:
    started = time.monotonic()
    seats, judge_seat = council.resolve(panel, judge)
    cap = max_context_tokens()

    # build_context_block raises ContextBudgetError on overflow or bad refs; the
    # server turns that into a clean tool error for Claude.
    context_block, files_meta, images = build_context_block(context, root, cap)

    # With an image attached, text-only models cannot take part: drop them rather
    # than let them 400.
    skipped_no_vision: list[str] = []
    judge_sees_images = False
    if images:
        capable = await _vision_capable([s.model for s in seats] + [judge_seat.model])
        if capable is not None:
            keep = [s for s in seats if s.model in capable]
            skipped_no_vision = [s.model for s in seats if s.model not in capable]
            if not keep:
                raise ValueError(
                    "this call carries an image but no panel model accepts images "
                    f"(panel: {', '.join(s.model for s in seats)})"
                )
            seats = keep
            judge_sees_images = judge_seat.model in capable
        else:
            judge_sees_images = True

    clients = backends.make()
    ledger = _Ledger()
    try:
        # 1) Panel in parallel; an individual failure doesn't sink the call.
        results = await asyncio.gather(
            *(
                _panelist(clients, s, context_block, prompt, temperature, reasoning_effort, images)
                for s in seats
            ),
            return_exceptions=True,
        )

        responses: list[dict] = []
        failed: list[dict] = []
        served_by: dict[str, str] = {}
        aistudio_fallbacks: dict[str, str] = {}
        for seat, res in zip(seats, results):
            if isinstance(res, Exception):
                failed.append({"model": seat.model, "reason": f"{type(res).__name__}: {res}"})
                continue
            # A blank answer is useless to the judge — treat it as a failure.
            if not res["content"].strip():
                failed.append({"model": seat.model, "reason": "empty response"})
                continue
            responses.append({
                "model": res["model"],
                "content": _with_sources(res["content"], res.get("sources") or []),
            })
            ledger.add(seat.model, res)
            served_by[seat.model] = res.get("backend", "openrouter")
            if res.get("aistudio_fallback"):
                aistudio_fallbacks[seat.model] = res["aistudio_fallback"]

        meta = {
            "panel": [s.model for s in seats],
            "judge": judge_seat.model,
            "context_files": files_meta,
            "served_by": served_by,
            "aistudio_fallbacks": aistudio_fallbacks,
            "skipped_no_vision": skipped_no_vision,
        }

        def _finish(status, analysis, failure_reason):
            meta["latency_ms"] = int((time.monotonic() - started) * 1000)
            meta["cost_usd"] = round(ledger.total, 4)
            meta["cost_excludes"] = ledger.excludes
            return {
                "status": status,
                "analysis": analysis,
                "responses": responses,
                "failed_models": failed,
                "failure_reason": failure_reason,
                "meta": meta,
            }

        if not responses:
            return _finish("error", dict(EMPTY_ANALYSIS), "all_panels_failed")

        # 2) Judge → structured analysis, with the JSON schema forced.
        # The file context reaches the judge only when it is small enough to be
        # worth the tokens; otherwise the panel answers already carry it.
        judge_saw_context = bool(context_block) and count_tokens(context_block) <= judge_context_max()
        meta["judge_saw_context"] = judge_saw_context
        # The judge always gets the image when it can see one: comparing answers
        # *about* a picture without the picture is judging blind, and blind_spots
        # in particular would be meaningless. Unlike the text context, this is not
        # subject to the size cutoff above.
        judge_images = images if judge_sees_images else []
        meta["judge_saw_images"] = bool(judge_images)
        judge_text = _judge_user(context_block if judge_saw_context else "", prompt, responses)
        judge_messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": _content(judge_text, judge_images)},
        ]
        try:
            judged = await backends.complete(
                clients, judge_seat.model, judge_messages,
                # Judge JSON stays deterministic regardless of the panel's temperature.
                temperature=0, reasoning_effort=reasoning_effort, search=judge_seat.search,
                response_format={"type": "json_schema", "json_schema": ANALYSIS_JSON_SCHEMA},
            )
        except Exception as e:  # judge unreachable — still return the panel answers
            failed.append({"model": judge_seat.model, "reason": f"judge: {type(e).__name__}: {e}"})
            return _finish("error", dict(EMPTY_ANALYSIS), "unexpected_error")

        ledger.add(judge_seat.model, judged)
        served_by[judge_seat.model] = judged.get("backend", "openrouter")
        try:
            analysis = _parse_judge_json(judged["content"]) if judged["content"] else dict(EMPTY_ANALYSIS)
        except ValueError as e:
            failed.append({"model": judge_seat.model, "reason": f"judge: {e}"})
            return _finish("error", dict(EMPTY_ANALYSIS), "unexpected_error")
        return _finish("ok", analysis, None)
    finally:
        # Close the httpx pools so asyncio.run() can tear the loop down cleanly.
        await backends.close(clients)
