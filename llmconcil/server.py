"""LLMconcil MCP server — exposes the council as a single tool to Claude Code."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from . import fusion
from .context import ContextBudgetError, ContextError
from .council import CouncilError

# Load LLMconcil's own .env (keys) regardless of the cwd Claude Code launches us
# from. override=False so anything already in the environment still wins.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

mcp = FastMCP("llmconcil")


@mcp.tool()
async def fusion_deliberate(
    prompt: Annotated[str, Field(description="The question or task for the council.")],
    context: Annotated[
        list[dict[str, Any]] | None,
        Field(
            default=None,
            description=(
                "Optional context, as a list of items. Each item is EITHER a file "
                "reference {\"path\": \"/abs/file.py\", \"lines\": \"40-85\"} (the "
                "server reads it from disk; `lines` accepts \"40-85\", \"40-85,120-160\" "
                "or \"42\"; omit `lines` for the whole file) OR an inline snippet "
                "{\"text\": \"...\"} OR an image {\"image\": \"/abs/shot.png\"} "
                "(png/jpg/gif/webp). Add \"label\" to any of them for a human hint.\n\n"
                "Attaching an image drops the panelists that cannot see images "
                "(reported in meta.skipped_no_vision); the judge sees the image too.\n\n"
                "IMPORTANT — curate, don't dump. Send ONLY what the council truly "
                "needs to reason about this task: the specific function(s) in "
                "question plus their direct dependencies, the relevant config, the "
                "failing test. Prefer tight `lines` ranges over whole files. Do NOT "
                "attach entire files 'just in case' — irrelevant context costs money "
                "(it is sent to every panel model) and dilutes the analysis. There is "
                "a 200k-token budget; over it the call is rejected and you must narrow."
            ),
        ),
    ] = None,
    panel: Annotated[
        list[str] | None,
        Field(
            default=None,
            description=(
                "Override the panel for this call with 1–8 OpenRouter model slugs. "
                "Defaults to the panel in council.toml; an override runs those models "
                "with default options, so no web search."
            ),
        ),
    ] = None,
    judge: Annotated[
        str | None,
        Field(default=None, description="Override the judge for this call with an OpenRouter model slug."),
    ] = None,
    temperature: Annotated[
        float | None,
        Field(default=None, ge=0.0, le=2.0, description="Sampling temperature (provider default if unset)."),
    ] = None,
    reasoning_effort: Annotated[
        Literal["low", "medium", "high"] | None,
        Field(default="high", description="Reasoning effort for panel + judge. Defaults to high."),
    ] = "high",
) -> dict:
    """Consult a council of diverse LLMs and get back a STRUCTURED COMPARISON to reason from.

    A panel of models answers `prompt` in parallel (a Gemini panellist configured
    with `search` grounds its answer in Google Search results), then a judge
    compares their answers and returns structured analysis: `consensus`
    (treat as higher-confidence), `contradictions`, `partial_coverage`,
    `unique_insights`, and `blind_spots`. The judge does NOT write the final answer
    and does NOT merge — YOU (the calling model) write the final answer, grounding
    it in the consensus, weighing contradictions, and folding in unique insights.

    WHEN TO USE: research questions, expert critique, design/architecture trade-offs,
    "compare X vs Y", or any decision where being wrong is costly enough to justify
    a few extra completions. Skip it for simple, tactical, single-answer prompts.

    Returns the analysis plus the raw panel `responses`, any `failed_models`, and
    `meta` (models used, latency, billed cost). Pass relevant code via `context`.
    """
    root = Path(os.environ.get("LLMCONCIL_ROOT", os.getcwd()))
    try:
        return await fusion.run_fusion(
            prompt=prompt,
            context=context,
            panel=panel,
            judge=judge,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            root=root,
        )
    except ContextBudgetError as e:
        # Over-budget context: ask Claude to narrow its selection.
        return {
            "status": "error",
            "error": str(e),
            "failure_reason": "context_rejected",
        }
    except ContextError as e:
        # Bad path / unreadable / malformed context item.
        return {
            "status": "error",
            "error": str(e),
            "failure_reason": "context_error",
        }
    except CouncilError as e:
        # Missing or malformed council.toml — a setup problem, not a bad call.
        return {
            "status": "error",
            "error": str(e),
            "failure_reason": "council_error",
        }
    except Exception as e:
        # Any other failure (ValueError, RuntimeError, ...) must not crash the server.
        return {
            "status": "error",
            "error": f"{type(e).__name__}: {e}",
            "failure_reason": "unexpected_error",
        }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
