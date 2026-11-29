"""Item 1: memory display and legacy-row migration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.brain.memory_display import format_memory_list, _clean_content
from app.config.settings import load_settings
from app.memory.backends.sqlite_backend import SqliteMemoryBackend
from app.memory.cleanup import (
    is_legacy_row, migrate_legacy_memories,
)
from app.memory.manager import MemoryManager
from app.memory.models import MemoryKind


@pytest.fixture
def memory(tmp_path: Path) -> MemoryManager:
    m = MemoryManager(
        load_settings(environ={}, create_directories=False),
        SqliteMemoryBackend(tmp_path / "mem.db"),
    )
    return m


def _seed_legacy(memory: MemoryManager, rows: list[tuple[str, str]]) -> None:
    """Write raw-sentence rows as a legacy user might have accumulated."""
    for content, kind in rows:
        memory.store(content, user_id="creator",
                     kind=MemoryKind(kind), importance=0.5)


# ── Display formatter ─────────────────────────────────────────────────

def test_format_strips_kind_suffix():
    class R:
        def __init__(self, content, kind):
            self.content, self.kind = content, kind
    from app.memory.models import MemoryKind as MK
    records = [R("Name: Sakthivel", MK.FACT)]
    text = format_memory_list(records)
    assert "Name: Sakthivel" in text
    # Kind suffix must NOT be in the display
    assert " fact" not in text
    assert "preference" not in text


def test_format_dedupes_by_label_latest_wins():
    class R:
        def __init__(self, content):
            from app.memory.models import MemoryKind as MK
            self.content, self.kind = content, MK.PREFERENCE
    records = [
        R("Name: Sakthi"),       # older
        R("Name: Sakthivel"),    # newer
    ]
    text = format_memory_list(records)
    # Only the latest should be shown
    assert "Name: Sakthivel" in text
    assert "- Name: Sakthi\n" not in text
    # Replacement note
    assert "Replaced 1 older" in text


def test_format_normalizes_city_casing():
    class R:
        def __init__(self, content):
            from app.memory.models import MemoryKind as MK
            self.content, self.kind = content, MK.PREFERENCE
    text = format_memory_list([R("City: chennai")])
    assert "City: Chennai" in text


# ── Legacy detection ──────────────────────────────────────────────────

def test_is_legacy_row_recognizes_raw_sentences():
    assert is_legacy_row("Hi, my name is Sakthi and I like dark mode preference")
    assert is_legacy_row("My name is Sakthivel, and iam the Creator of AZMUTH preference")
    assert not is_legacy_row("Name: Sakthivel")
    assert not is_legacy_row("City: Chennai")


# ── Migration ─────────────────────────────────────────────────────────

def test_migration_extracts_atomic_facts(memory, tmp_path: Path):
    _seed_legacy(memory, [
        ("Hi, my name is Sakthi and I like dark mode preference",
         "preference"),
        ("My name is Sakthivel, and iam the Creator of AZMUTH preference",
         "preference"),
    ])
    backup = tmp_path / "legacy_backup.json"
    stats = migrate_legacy_memories(
        memory, user_id="creator", backup_path=backup,
    )
    assert stats["migrated"] == 2
    assert stats["created"] >= 3  # at least name + likes + role
    assert backup.is_file()

    # Post-migration: name should be Sakthivel (latest explicit wins)
    records = memory.list_for_user("creator")
    contents = {r.content for r in records}
    assert "Name: Sakthivel" in contents
    assert "Likes: dark mode" in contents
    assert "Role: Creator Of Azmuth" in contents or "Role: Creator of Azmuth" in contents
    # Legacy row gone
    assert not any("Hi, my name" in c for c in contents)
    # No raw kind suffix
    assert not any(c.endswith(" preference") or c.endswith(" fact")
                   for c in contents)


def test_migration_is_idempotent(memory, tmp_path: Path):
    _seed_legacy(memory, [
        ("Hi, my name is Sakthi preference", "preference"),
    ])
    backup = tmp_path / "b.json"
    s1 = migrate_legacy_memories(memory, user_id="creator", backup_path=backup)
    s2 = migrate_legacy_memories(memory, user_id="creator", backup_path=backup)
    assert s1["migrated"] == 1
    assert s2["migrated"] == 0  # already cleaned


def test_migration_handles_name_conflict(memory, tmp_path: Path):
    _seed_legacy(memory, [
        ("Hi, my name is Sakthi preference", "preference"),
        ("My name is Sakthivel preference", "preference"),
    ])
    stats = migrate_legacy_memories(
        memory, user_id="creator", backup_path=tmp_path / "b.json",
    )
    # Name conflict — one replacement recorded
    assert len(stats["replaced"]) >= 1
    records = memory.list_for_user("creator")
    name_rows = [r for r in records if r.content.startswith("Name:")]
    assert len(name_rows) == 1
    assert name_rows[0].content == "Name: Sakthivel"