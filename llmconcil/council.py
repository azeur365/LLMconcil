"""The council line-up: who sits on the panel, and who judges.

Read from `council.toml` (point `LLMCONCIL_COUNCIL` elsewhere to override). The
file is re-read on every deliberation instead of being cached at import. It is a
few hundred bytes next to a call that takes tens of seconds, and re-reading means
editing the line-up takes effect without restarting the MCP server.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "council.toml"

# Every panellist answers the same prompt in full, so the panel size is what the
# call costs and how long it takes. Eight is already a lot of duplicated work.
MAX_PANEL = 8


class CouncilError(Exception):
    """`council.toml` is missing, malformed, or describes an unusable council."""


@dataclass(frozen=True)
class Seat:
    """One model on the council, with the options it was configured with."""

    model: str
    search: bool = False


def _canonical(model: str) -> str:
    """Normalise a model id to its OpenRouter slug.

    Bare `gemini-…` ids are accepted and rewritten to `google/…`, so a single id
    works whether the call ends up on OpenRouter or gets routed to Google AI
    Studio. Everything else is passed through untouched.
    """
    if "/" not in model and model.startswith("gemini-"):
        return f"google/{model}"
    return model


def _seat(entry: object, where: str) -> Seat:
    if not isinstance(entry, dict):
        raise CouncilError(f"{where} must be a table, got {type(entry).__name__}")
    model = entry.get("model")
    if not isinstance(model, str) or not model.strip():
        raise CouncilError(f"{where} needs a non-empty `model` (an OpenRouter slug)")
    search = entry.get("search", False)
    if not isinstance(search, bool):
        raise CouncilError(f"{where}.search must be true or false, got {search!r}")
    return Seat(model=_canonical(model.strip()), search=search)


def path() -> Path:
    raw = os.environ.get("LLMCONCIL_COUNCIL")
    return Path(raw).expanduser() if raw else DEFAULT_PATH


def load() -> tuple[list[Seat], Seat]:
    """Parse `council.toml` into (panel, judge)."""
    p = path()
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CouncilError(
            f"no council file at {p} — restore the one shipped with the repo, "
            f"or point LLMCONCIL_COUNCIL at your own"
        ) from None
    except tomllib.TOMLDecodeError as e:
        raise CouncilError(f"{p} is not valid TOML: {e}") from None

    entries = raw.get("panel") or []
    if not isinstance(entries, list):
        raise CouncilError(f"{p}: `panel` must be a list of [[panel]] tables")
    panel = [_seat(e, f"panel[{i}]") for i, e in enumerate(entries)]
    if not panel:
        raise CouncilError(f"{p} declares no panel — add at least one [[panel]] entry")
    if len(panel) > MAX_PANEL:
        raise CouncilError(
            f"{p} declares {len(panel)} panellists, the maximum is {MAX_PANEL}"
        )
    if "judge" not in raw:
        raise CouncilError(f"{p} declares no [judge]")
    return panel, _seat(raw["judge"], "judge")


def resolve(panel: list[str] | None, judge: str | None) -> tuple[list[Seat], Seat]:
    """The council for one call: `council.toml`, with optional per-call overrides.

    An override names bare slugs and therefore carries no per-model options: a
    model named that way runs with defaults, so without web search.
    """
    file_panel, file_judge = load()
    if panel is not None:
        if not 1 <= len(panel) <= MAX_PANEL:
            raise CouncilError(f"panel must name 1–{MAX_PANEL} models, got {len(panel)}")
        file_panel = [Seat(model=_canonical(m)) for m in panel]
    if judge is not None:
        file_judge = Seat(model=_canonical(judge))
    return file_panel, file_judge
