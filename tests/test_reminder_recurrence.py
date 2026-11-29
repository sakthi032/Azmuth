"""Item 2: reminder validation, migration, display, recurrence."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from app.tasks.persistent_scheduler import PersistentScheduler
from app.tasks.time_parser import IST, parse_recurrence

NOW = datetime(2026, 11, 28, 10, 0, tzinfo=IST)


def test_parse_recurrence_every_day_at_8():
    r = parse_recurrence("remind me every day at 8 to take medicine")
    assert r is not None
    assert r.cron == "0 8 * * *"
    assert "every day" in r.label.lower()


def test_parse_recurrence_every_day_at_8pm():
    r = parse_recurrence("every day at 8pm")
    assert r is not None
    assert r.cron == "0 20 * * *"


def test_parse_recurrence_rejects_plain_time():
    assert parse_recurrence("at 8 pm") is None
    assert parse_recurrence("in 2 hours") is None


@pytest.fixture
def scheduler(tmp_path: Path) -> PersistentScheduler:
    return PersistentScheduler(db_path=tmp_path / "s.db")


def test_add_task_validates_bad_once_value(scheduler):
    with pytest.raises(ValueError, match="cannot interpret"):
        scheduler.add_task(
            prompt="x", schedule_type="once", schedule_value="not-a-date",
        )


def test_add_task_normalizes_once_to_iso(scheduler):
    scheduler.add_task(
        prompt="x", schedule_type="once", schedule_value="in 2 hours",
    )
    rows = scheduler.list_tasks()
    assert len(rows) == 1
    # schedule_value is now ISO, not "2"
    from datetime import datetime
    datetime.fromisoformat(rows[0]["schedule_value"])


def test_migrate_legacy_reminder_rows(tmp_path: Path):
    s = PersistentScheduler(db_path=tmp_path / "s.db")
    # Insert a bad legacy row by hand
    from datetime import datetime, timezone
    with s._con:
        s._con.execute(
            "INSERT INTO scheduled_tasks "
            "(id, prompt, schedule_type, schedule_value, agent, "
            " status, next_run, last_run, metadata, created_at) "
            "VALUES (?,?,?,?,?, 'active',?,NULL,'{}',?)",
            (
                "legacy-1", "old task", "once", "explicit",
                "default", time.time() + 3600, time.time(),
            ),
        )
    stats = s.migrate_legacy_reminder_rows()
    assert stats["fixed"] == 1
    rows = s.list_tasks()
    # Now ISO
    from datetime import datetime
    datetime.fromisoformat(rows[0]["schedule_value"])


def test_list_reminders_formatted_shows_ist_and_tomorrow(
    scheduler: PersistentScheduler, monkeypatch
):
    """Display must show 'Tomorrow, 8:00 AM', not raw fields or UTC."""
    from app.tasks import persistent_scheduler as mod
    # Freeze now
    monkeypatch.setattr(
        mod, "_utcnow_ts",
        lambda: NOW.timestamp(),
    )
    # Create tomorrow 8 AM IST
    tomorrow_8_ist = NOW + timedelta(days=1)
    tomorrow_8_ist = tomorrow_8_ist.replace(hour=8, minute=0)
    scheduler.schedule_reminder_at(
        message="take medicine",
        target_dt_utc=tomorrow_8_ist.astimezone(timezone.utc),
    )
    text = scheduler.list_reminders_formatted()
    assert "take medicine" in text
    assert "Tomorrow" in text
    assert "8:00 AM" in text
    # No raw DB fields
    assert "schedule_type" not in text
    assert "schedule_value" not in text
    # No UTC
    assert "UTC" not in text


def test_clear_completed_reminders(scheduler):
    scheduler.add_task(
        prompt="x", schedule_type="once",
        schedule_value=(datetime.now(tz=timezone.utc) + timedelta(seconds=1)).isoformat(),
    )
    rows = scheduler.list_tasks()
    assert len(rows) == 1
    scheduler.cancel_task(rows[0]["id"])
    assert len(scheduler.list_tasks(status="completed")) == 1
    removed = scheduler.clear_completed_reminders()
    assert removed == 1
    assert len(scheduler.list_tasks(status="completed")) == 0