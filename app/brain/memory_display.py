"""Format memory records for the 'what do you remember' reply.

The display is produced by code, not by the LLM. The LLM cannot
influence the shape or content of this list.
"""

from __future__ import annotations

_KIND_SUFFIXES = (" fact", " preference", " note", " event",
                  " conversation", " document")


def _clean_content(raw: str) -> str:
    """Normalise a content string for display.

    - strips a trailing kind suffix (" fact", " preference", …)
    - Title Cases the label ("City: chennai" → "City: Chennai")
    - preserves everything after the colon as-is
    """
    s = (raw or "").strip()
    for suffix in _KIND_SUFFIXES:
        if s.lower().endswith(suffix):
            s = s[: -len(suffix)].rstrip()
            break
    if ":" in s:
        label, value = s.split(":", 1)
        label = label.strip().title()
        value = value.strip()
        if label == "City":
            value = value.title()
        return f"{label}: {value}"
    return s


def _label_of(content: str) -> str:
    if ":" in content:
        return content.split(":", 1)[0].strip().lower()
    return content.lower()[:40]


def format_memory_list(
    records: list,
    *,
    max_items: int = 50,
    show_replacements: bool = True,
) -> str:
    """Return a clean, deduped, human-readable memory listing."""
    if not records:
        return "I don't have any stored memories about you yet."

    # Latest-wins per label
    ordered: dict[str, tuple] = {}
    replaced: list[tuple[str, str]] = []
    for r in records:
        content = _clean_content(getattr(r, "content", str(r)))
        label = _label_of(content)
        if label in ordered:
            prev_content = ordered[label][1]
            if prev_content != content:
                replaced.append((prev_content, content))
        ordered[label] = (r, content)

    items = list(ordered.values())[:max_items]
    lines = [
        f"Here's what I remember about you "
        f"({len(items)} item{'s' if len(items) != 1 else ''}):"
    ]
    for _r, content in items:
        lines.append(f"- {content}")

    if show_replacements and replaced:
        lines.append("")
        lines.append(
            f"(Replaced {len(replaced)} older value"
            f"{'s' if len(replaced) != 1 else ''} for the same field.)"
        )

    return "\n".join(lines)


__all__ = ["format_memory_list"]