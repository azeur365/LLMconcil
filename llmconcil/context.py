"""Build the <context> block from file references and/or inline snippets.

The cap is a *curation budget*, not just a safety rail: when Claude sends more
than the budget, we refuse with a message that names the offending files and
their sizes, so Claude narrows its selection instead of dumping whole files.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path

# Token counter — tiktoken if available, else a coarse chars/4 fallback.
try:
    import tiktoken

    _enc = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except Exception:  # pragma: no cover - fallback when tiktoken is unavailable
    def count_tokens(text: str) -> int:
        return max(1, len(text) // 4)


DEFAULT_MAX_CONTEXT_TOKENS = 200_000

# Hard cap on a single file's on-disk size, to avoid reading a huge file into
# memory (OOM risk). Files above this are rejected before any read.
MAX_FILE_BYTES = 5 * 1024 * 1024

# Image formats the vision models accept, mapped to their MIME type.
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp",
}

# Images can't be tokenized by tiktoken, but they must still consume part of the
# curation budget or a caller could bypass it entirely by sending images. This is
# a flat, deliberately rough estimate — enough to bound the count, not to bill it.
IMAGE_TOKEN_ESTIMATE = 1_500

# Map a few common extensions to a markdown fence language for readability.
_FENCE = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx",
    ".jsx": "jsx", ".go": "go", ".rs": "rust", ".java": "java", ".rb": "ruby",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cs": "csharp", ".php": "php",
    ".sh": "bash", ".sql": "sql", ".json": "json", ".yaml": "yaml",
    ".yml": "yaml", ".toml": "toml", ".md": "markdown", ".html": "html",
    ".css": "css",
}


class ContextBudgetError(Exception):
    """Raised when the assembled context exceeds the curation budget."""


class ContextError(Exception):
    """Raised for read/path/parse problems with a context item (not budget)."""


def max_context_tokens() -> int:
    raw = os.environ.get("LLMCONCIL_MAX_CONTEXT_TOKENS")
    if raw is None:
        return DEFAULT_MAX_CONTEXT_TOKENS
    return int(raw)


def _parse_ranges(spec: str, n_lines: int) -> list[tuple[int, int]]:
    """Parse "40-85,120-160" or "42" (1-based, inclusive) into (start, end) pairs."""
    ranges: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                start, end = int(a), int(b)
            else:
                start = end = int(part)
        except ValueError:
            raise ContextError(
                f"invalid lines range {part!r}: use numbers like '40-85', "
                f"'40-85,120-160', or '42'"
            )
        start = max(1, start)
        end = min(n_lines, end)
        if start <= end:
            ranges.append((start, end))
    return ranges


def _resolve_path(path_str: str, root: Path) -> Path:
    """Resolve a context path and confine it to `root` (shared by text and image refs)."""
    path = Path(path_str)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    root = root.resolve()
    if root != path and root not in path.parents:
        raise ContextError(f"path escapes the allowed root ({root}): {path}")
    if not path.is_file():
        raise ContextError(f"file not found: {path}")
    return path


def _read_image(ref: dict, root: Path) -> dict:
    """Resolve an {"image": path} ref into a data-URI part.

    Images deliberately skip the NUL-byte binary check in `_read_ref`: being
    binary is the whole point here.
    """
    path = _resolve_path(str(ref["image"]), root)
    mime = _IMAGE_MIME.get(path.suffix.lower())
    if mime is None:
        raise ContextError(
            f"unsupported image format {path.suffix!r}: {path}. "
            f"Supported: {', '.join(sorted(_IMAGE_MIME))}"
        )
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ContextError(
            f"image is too large ({size} bytes > {MAX_FILE_BYTES}-byte cap): {path}"
        )
    raw = path.read_bytes()
    label = ref.get("label") or path.name
    return {
        "label": label,
        "mime": mime,
        "data_uri": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}",
        "source": str(path),
        "bytes": size,
        "tokens": IMAGE_TOKEN_ESTIMATE,
    }


def _read_ref(ref: dict, root: Path) -> tuple[str, str, dict]:
    """Resolve one ContextRef into (label, body_text, meta)."""
    # Inline snippet form.
    if "text" in ref and ref.get("text") is not None:
        label = ref.get("label") or "inline snippet"
        body = str(ref["text"])
        return label, body, {"source": "inline", "label": label}

    # File reference form.
    path_str = ref.get("path")
    if not path_str:
        raise ContextError("each context item needs a 'path' or 'text'")
    path = _resolve_path(path_str, root)

    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise ContextError(
            f"file is too large ({size} bytes > {MAX_FILE_BYTES}-byte cap): {path}. "
            f"Send a `lines` range instead of the whole file."
        )
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ContextError(f"file looks binary (contains NUL bytes): {path}")

    all_lines = raw.decode("utf-8", errors="replace").splitlines()
    lines_spec = ref.get("lines")
    if lines_spec:
        selected: list[str] = []
        shown: list[str] = []
        for start, end in _parse_ranges(str(lines_spec), len(all_lines)):
            selected.extend(all_lines[start - 1 : end])
            shown.append(f"{start}-{end}")
        body = "\n".join(selected)
        lines_label = ",".join(shown)
    else:
        body = "\n".join(all_lines)
        lines_label = f"1-{len(all_lines)}"

    label = ref.get("label") or path.name
    meta = {"source": str(path), "lines": lines_label, "label": label}
    return label, body, meta


def build_context_block(
    refs: list[dict] | None, root: Path, cap_tokens: int
) -> tuple[str, list[dict], list[dict]]:
    """Assemble the <context> block and enforce the curation budget.

    Returns (block_text, files_meta, images). Images are returned separately
    because they travel as their own message parts, not as text; the block only
    *names* them so the models can refer to them by label. Raises
    ContextBudgetError on overflow, or ContextError on read/path/parse problems.
    """
    if not refs:
        return "", [], []

    sections: list[str] = []
    files_meta: list[dict] = []
    images: list[dict] = []
    for ref in refs:
        if ref.get("image"):
            img = _read_image(ref, root)
            images.append(img)
            files_meta.append({k: img[k] for k in ("source", "label", "tokens", "bytes")})
            continue
        label, body, meta = _read_ref(ref, root)
        lang = ""
        src = meta.get("source", "")
        if src != "inline":
            lang = _FENCE.get(Path(src).suffix.lower(), "")
        header_loc = meta.get("lines")
        header = f"### {label}"
        if src != "inline":
            header += f"  ({src}" + (f":{header_loc}" if header_loc else "") + ")"
        sections.append(f"{header}\n```{lang}\n{body}\n```")
        tok = count_tokens(body)
        meta["tokens"] = tok
        files_meta.append(meta)

    if images:
        listing = "\n".join(f"- {img['label']} ({img['mime']})" for img in images)
        sections.append(f"### attached images\nThese are sent as image parts:\n{listing}")

    block = "<context>\n" + "\n\n".join(sections) + "\n</context>" if sections else ""
    total = count_tokens(block) + sum(img["tokens"] for img in images)

    if cap_tokens > 0 and total > cap_tokens:
        breakdown = ", ".join(
            f"{m['label']} ~{m['tokens']}t" for m in files_meta
        )
        raise ContextBudgetError(
            f"context is ~{total} tokens, over the {cap_tokens}-token budget "
            f"({breakdown}). LLMconcil works best on *curated* context: send only "
            f"the relevant slices (the function in question + its direct "
            f"dependencies), using `lines` ranges rather than whole files. "
            f"Narrow the selection and call again."
        )

    for m in files_meta:
        m["budget_tokens"] = cap_tokens
    return block, files_meta, images
