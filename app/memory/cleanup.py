"""One-time migration: legacy raw-sentence memory rows → atomic facts.

Idempotent. Writes a backup of the legacy rows before deleting them.
Called from Brain._handle_memory_command on the first 'list' request
per process.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.config.logging_setup import get_logger
from app.memory.manager import MemoryManager
from app.memory.models import MemoryKind

logger = get_logger("memory.cleanup")

_GREETING = re.compile(r"^(?:hi|hello|hey|hai|vanakkam)[,!\s]+", re.I)

_NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Z][A-Za-z'.-]*)", re.I),
    re.compile(r"\bi(?:'m| am) called\s+([A-Z][A-Za-z'.-]*)", re.I),
    re.compile(r"\bcall me\s+([A-Z][A-Za-z'.-]*)", re.I),
]
_LIKES_PATTERNS = [
    re.compile(
        r"\bi (?:like|love|prefer|enjoy|hate|dislike)\s+"
        r"(.+?)(?:[,.]|\s+preference|\s+fact|$)",
        re.I,
    ),
]
_ROLE_PATTERNS = [
    re.compile(
        r"\bi(?:'m|\s*am)\s+(?:a\s+|an\s+|the\s+)?"
        r"(.+?)(?:[,.]|\s+preference|\s+fact|$)",
        re.I,
    ),
]


def _normalize_value(v: str) -> str:
    """Trim, strip leading articles, and title-case all-caps acronyms.

    'the Creator of AZMUTH' -> 'Creator of Azmuth'
    'AZMUTH'                -> 'Azmuth'
    'dark mode'             -> 'dark mode'
    'Sakthi'                -> 'Sakthi'
    """
    v = v.strip().rstrip(".,;")
    # Strip leading article (defensively — the regex already strips it)
    low = v.lower()
    for prefix in ("the ", "a ", "an "):
        if low.startswith(prefix):
            v = v[len(prefix):]
            break
    parts = []
    for w in v.split():
        if w.isupper() and len(w) >= 2:
            parts.append(w.title())
        else:
            parts.append(w)
    return " ".join(parts)

def _extract(raw: str) -> list[tuple[str, str]]:
    text = _GREETING.sub("", (raw or "").strip())
    out: list[tuple[str, str]] = []
    for pat in _NAME_PATTERNS:
        m = pat.search(text)
        if m:
            out.append(("Name", _normalize_value(m.group(1)).title()))
            break
    for pat in _LIKES_PATTERNS:
        m = pat.search(text)
        if m:
            v = _normalize_value(m.group(1))
            if v and len(v) < 100:
                out.append(("Likes", v))
            break
    for pat in _ROLE_PATTERNS:
        m = pat.search(text)
        if m:
            v = _normalize_value(m.group(1))
            if v and len(v) < 100:
                out.append(("Role", v))
            break
    return out


def is_legacy_row(content: str) -> bool:
    """True for raw-sentence rows worth migrating."""
    if not content:
        return False
    if ":" in content and not _GREETING.match(content):
        return False
    return bool(re.search(
        r"\bmy name is\b|\bi (?:like|love|prefer|am)\b",
        content, re.I,
    ))


def migrate_legacy_memories(
    memory: MemoryManager,
    *,
    user_id: str = "creator",
    backup_path: Path | None = None,
) -> dict:
    """Migrate legacy raw-sentence rows to atomic facts."""
    records = memory.list_for_user(user_id, limit=1000)
    legacy = sorted(
        [r for r in records if is_legacy_row(r.content)],
        key=lambda r: r.created_at,
    )
    if not legacy:
        return {"migrated": 0, "created": 0, "deleted": 0,
                "skipped": len(records), "backup": None, "replaced": []}

    backup_path = backup_path or Path("data/memory/legacy_backup.json")
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_text(
        json.dumps(
            [{"id": r.id, "content": r.content, "kind": r.kind.value,
              "created_at": r.created_at.isoformat()} for r in legacy],
            indent=2,
        ),
        encoding="utf-8",
    )

    created = 0
    deleted = 0
    replaced: list[tuple[str, str]] = []

    for r in legacy:
        facts = _extract(r.content)
        try:
            memory.delete(r.id)
            deleted += 1
        except Exception:
            logger.exception("delete failed", extra={"id": r.id})
            continue
        for label, value in facts:
            new_content = f"{label}: {value}"
            try:
                existing = memory.search(
                    f"{label}:", user_id=user_id, limit=20,
                )
            except Exception:
                existing = []
            for old in existing:
                if old.content.startswith(f"{label}:"):
                    replaced.append((old.content, new_content))
                    try:
                        memory.delete(old.id)
                        deleted += 1
                    except Exception:
                        pass
            try:
                memory.store(
                    new_content, user_id=user_id,
                    kind=MemoryKind.PREFERENCE, importance=0.85,
                )
                created += 1
            except Exception:
                logger.exception(
                    "store failed", extra={"content": new_content},
                )

    logger.info(
        "memory migration complete",
        extra={"event": "MEMORY_MIGRATION",
               "migrated": len(legacy),
               "created_count": created, "deleted_count": deleted,
               "backup": str(backup_path)},
    )
    return {
        "migrated": len(legacy),
        "created": created,
        "deleted": deleted,
        "skipped": len(records) - len(legacy),
        "backup": str(backup_path),
        "replaced": replaced,
    }


__all__ = ["is_legacy_row", "migrate_legacy_memories"]