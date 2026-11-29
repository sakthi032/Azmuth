"""Persistent task scheduler backed by SQLite.

Supports three schedule types:
* ``once``     — run at a specific UTC datetime (ISO-8601 string)
* ``interval`` — run every N seconds
* ``cron``     — run on a cron expression (requires ``croniter``)

Tasks survive process restarts: on startup, overdue tasks execute
immediately (or on the next tick, see ``restore_on_start``).

Usage::

    scheduler = PersistentScheduler(db_path="data/scheduler.db")
    scheduler.start(executor=brain_callback)

    task_id = scheduler.add_task(
        prompt="Send morning briefing",
        schedule_type="cron",
        schedule_value="0 8 * * *",
        agent="default",
    )

    scheduler.stop()

The ``executor`` callback is an *async* coroutine::

    async def executor(prompt: str, agent: str, task_id: str) -> None:
        ...
"""

from __future__ import annotations

import asyncio
import contextlib  # noqa: F401  (kept for optional suppression)
import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional croniter
# ---------------------------------------------------------------------------
try:
    from croniter import croniter  # type: ignore[import-untyped]

    HAS_CRONITER = True
except ModuleNotFoundError:
    HAS_CRONITER = False
    logger.warning(
        "croniter not installed — 'cron' schedule type unavailable. "
        "Install with: pip install croniter"
    )

# ---------------------------------------------------------------------------
# SQL schema
# ---------------------------------------------------------------------------
_DDL = """
CREATE TABLE IF NOT EXISTS scheduled_tasks (
    id            TEXT PRIMARY KEY,
    prompt        TEXT NOT NULL,
    schedule_type TEXT NOT NULL CHECK(schedule_type IN ('once','interval','cron')),
    schedule_value TEXT NOT NULL,
    agent         TEXT NOT NULL DEFAULT 'default',
    status        TEXT NOT NULL DEFAULT 'active'
                       CHECK(status IN ('active','paused','completed','error')),
    next_run      REAL,          -- Unix timestamp (UTC)
    last_run      REAL,          -- Unix timestamp (UTC)
    run_count     INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    metadata      TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS task_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT NOT NULL,
    ran_at     REAL NOT NULL,
    status     TEXT NOT NULL,
    error      TEXT,
    duration_s REAL
);

CREATE INDEX IF NOT EXISTS idx_tasks_next_run ON scheduled_tasks(next_run)
    WHERE status = 'active';
CREATE INDEX IF NOT EXISTS idx_history_task   ON task_history(task_id);
"""

ExecutorCallback = Callable[[str, str, str], Awaitable[None]]


class PersistentScheduler:
    """SQLite-backed persistent task scheduler.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file. Created automatically.
    poll_interval:
        How often (seconds) the background thread checks for due tasks.
    """

    def __init__(
        self,
        db_path: str | Path = "data/scheduler.db",
        poll_interval: float = 1.0,
        event_bus: "Any | None" = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._poll_interval = poll_interval
        self._event_bus = event_bus
        self._executor: ExecutorCallback | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._con = self._connect()
        self._init_db()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(
        self,
        executor: ExecutorCallback,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Start the background scheduler thread."""
        self._executor = executor
        self._loop = loop or asyncio.get_event_loop()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="PersistentScheduler",
            daemon=True,
        )
        self._thread.start()
        logger.info("PersistentScheduler started (db=%s)", self._db_path)

    def stop(self) -> None:
        """Signal the background thread to stop and wait for it."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5)
        logger.info("PersistentScheduler stopped")

    # ------------------------------------------------------------------
    # Task CRUD
    # ------------------------------------------------------------------

    def add_task(
        self,
        prompt: str,
        schedule_type: str,
        schedule_value: str,
        agent: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create and persist a new scheduled task."""
        if schedule_type not in {"once", "interval", "cron"}:
            raise ValueError(
                f"Invalid schedule_type={schedule_type!r}. "
                "Must be 'once', 'interval', or 'cron'."
            )
        if schedule_type == "cron" and not HAS_CRONITER:
            raise ValueError(
                "schedule_type='cron' requires croniter. "
                "Install with: pip install croniter"
            )

        task_id = str(uuid.uuid4())
        now = _utcnow_ts()
        if schedule_type == "once":
            target_dt = self._normalize_once_value(schedule_value)
            schedule_value = target_dt.isoformat()
        next_run = self._compute_next_run(schedule_type, schedule_value, now)

        if schedule_type == "once" and next_run is not None:
            existing = self._con.execute(
                "SELECT id FROM scheduled_tasks "
                "WHERE prompt=? AND schedule_type='once' AND status='active' "
                "AND next_run BETWEEN ? AND ?",
                (prompt, next_run - 10, next_run + 10),
            ).fetchone()
            if existing:
                logger.info(
                    "Deduplicating reminder: returning existing task %s",
                    existing[0],
                )
                return existing[0]

        with self._con:
            self._con.execute(
                """
                INSERT INTO scheduled_tasks
                    (id, prompt, schedule_type, schedule_value, agent,
                     status, next_run, last_run, metadata, created_at)
                VALUES (?,?,?,?,?,  'active',?,NULL,?,?)
                """,
                (
                    task_id,
                    prompt,
                    schedule_type,
                    schedule_value,
                    agent,
                    next_run,
                    json.dumps(metadata or {}),
                    now,
                ),
            )

        logger.info(
            "Scheduled task %s (%s=%r) next_run=%s",
            task_id,
            schedule_type,
            schedule_value,
            datetime.fromtimestamp(next_run, tz=timezone.utc).isoformat()
            if next_run
            else "N/A",
        )
        return task_id

    def schedule_reminder(
        self,
        message: str,
        delay_seconds: float,
        *,
        agent: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Schedule a reminder ``delay_seconds`` from now (relative, unambiguous)."""
        if delay_seconds <= 0:
            raise ValueError("delay_seconds must be positive")

        task_id = str(uuid.uuid4())
        now = _utcnow_ts()
        next_run = now + float(delay_seconds)

        existing = self._con.execute(
            "SELECT id FROM scheduled_tasks "
            "WHERE prompt=? AND schedule_type='once' AND status='active' "
            "AND next_run BETWEEN ? AND ?",
            (message, next_run - 10, next_run + 10),
        ).fetchone()
        if existing:
            logger.info(
                "Deduplicating reminder: returning existing task %s",
                existing[0],
            )
            return existing[0]

        with self._con:
            self._con.execute(
                """
                INSERT INTO scheduled_tasks
                    (id, prompt, schedule_type, schedule_value, agent,
                     status, next_run, last_run, metadata, created_at)
                VALUES (?,?,?,?,?,  'active',?,NULL,?,?)
                """,
                (
                    task_id,
                    message,
                    "once",
                    f"{delay_seconds:g}",
                    agent,
                    next_run,
                    json.dumps(metadata or {}),
                    now,
                ),
            )

        logger.info(
            "Scheduled reminder %s next_run=%s (in %.2fs)",
            task_id,
            datetime.fromtimestamp(next_run, tz=timezone.utc).isoformat(),
            delay_seconds,
        )
        return task_id

    def schedule_reminder_at(
        self,
        *,
        message: str,
        target_dt_utc: datetime,
        agent: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Schedule a reminder at an explicit UTC datetime.

        ``target_dt_utc`` must be tz-aware. Due time is authoritative —
        no wall-clock reinterpretation happens here.
        """
        if target_dt_utc.tzinfo is None:
            raise ValueError("target_dt_utc must be tz-aware")

        task_id = str(uuid.uuid4())
        now = _utcnow_ts()
        target_utc = target_dt_utc.astimezone(timezone.utc)
        next_run = target_utc.timestamp()
        if next_run <= now:
            raise ValueError(
                "target_dt_utc is in the past "
                f"({datetime.fromtimestamp(next_run, tz=timezone.utc).isoformat()})"
            )

        with self._con:
            self._con.execute(
                """
                INSERT INTO scheduled_tasks
                    (id, prompt, schedule_type, schedule_value, agent,
                     status, next_run, last_run, metadata, created_at)
                VALUES (?,?,?,?,?,  'active',?,NULL,?,?)
                """,
                (
                    task_id,
                    message,
                    "once",
                    target_utc.isoformat(),
                    agent,
                    next_run,
                    json.dumps(metadata or {}),
                    now,
                ),
            )

        logger.info(
            "Scheduled reminder %s at %s (in %.1fs)",
            task_id,
            datetime.fromtimestamp(next_run, tz=timezone.utc).isoformat(),
            next_run - now,
        )
        return task_id

    def cancel_task(self, task_id: str) -> bool:
        """Mark a task as completed (cancelled). Returns True if found."""
        with self._con:
            cur = self._con.execute(
                "UPDATE scheduled_tasks SET status='completed' WHERE id=? AND status='active'",
                (task_id,),
            )
        return cur.rowcount > 0

    def pause_task(self, task_id: str) -> bool:
        """Pause an active task. Returns True if found."""
        with self._con:
            cur = self._con.execute(
                "UPDATE scheduled_tasks SET status='paused' WHERE id=? AND status='active'",
                (task_id,),
            )
        return cur.rowcount > 0

    def resume_task(self, task_id: str) -> bool:
        """Resume a paused task. Returns True if found."""
        row = self._con.execute(
            "SELECT schedule_type, schedule_value FROM scheduled_tasks "
            "WHERE id=? AND status='paused'",
            (task_id,),
        ).fetchone()
        if not row:
            return False
        next_run = self._compute_next_run(row[0], row[1], _utcnow_ts())
        with self._con:
            self._con.execute(
                "UPDATE scheduled_tasks SET status='active', next_run=? WHERE id=?",
                (next_run, task_id),
            )
        return True

    def list_tasks(self, status: str | None = None) -> list[dict[str, Any]]:
        """Return tasks as a list of dicts. Filter by ``status`` if given."""
        if status:
            rows = self._con.execute(
                "SELECT * FROM scheduled_tasks WHERE status=? ORDER BY next_run",
                (status,),
            ).fetchall()
        else:
            rows = self._con.execute(
                "SELECT * FROM scheduled_tasks ORDER BY next_run"
            ).fetchall()
        cols = [
            d[0]
            for d in self._con.execute(
                "SELECT * FROM scheduled_tasks LIMIT 0"
            ).description
        ]
        return [dict(zip(cols, row)) for row in rows]

    def task_history(self, task_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return execution history for a task (most recent first)."""
        rows = self._con.execute(
            "SELECT * FROM task_history WHERE task_id=? ORDER BY ran_at DESC LIMIT ?",
            (task_id, limit),
        ).fetchall()
        cols = [
            d[0]
            for d in self._con.execute(
                "SELECT * FROM task_history LIMIT 0"
            ).description
        ]
        return [dict(zip(cols, row)) for row in rows]

    # ------------------------------------------------------------------
    # Private — polling loop
    # ------------------------------------------------------------------

    def _poll_loop(self) -> None:
        """Background thread: check for due tasks every ``poll_interval``."""
        logger.debug("PersistentScheduler poll loop started")
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception(
                    "scheduler tick failed",
                    extra={"event": "SCHEDULER_TICK_ERROR"},
                )
            self._stop_event.wait(self._poll_interval)
        logger.debug("PersistentScheduler poll loop exited")

    def _tick(self) -> None:
        """Find all due tasks and submit them to the executor."""
        now = _utcnow_ts()
        rows = self._con.execute(
            """
            SELECT id, prompt, schedule_type, schedule_value, agent, next_run
            FROM   scheduled_tasks
            WHERE  status = 'active'
              AND  next_run IS NOT NULL
              AND  next_run <= ?
            ORDER BY next_run
            """,
            (now,),
        ).fetchall()

        for task_id, prompt, stype, sval, agent, next_run in rows:
            is_missed = next_run is not None and next_run < (now - 5.0)
            logger.info(
                "Task due: %r (id=%s, scheduled_for=%.1f, is_missed=%s)",
                prompt,
                task_id,
                next_run or now,
                is_missed,
                extra={
                    "event": "TASK_DUE",
                    "task_id": task_id,
                    "prompt": prompt,
                    "is_missed": is_missed,
                },
            )
            self._dispatch(
                task_id, prompt, stype, sval, agent, now, next_run, is_missed
            )

    def _dispatch(
        self,
        task_id: str,
        prompt: str,
        schedule_type: str,
        schedule_value: str,
        agent: str,
        now: float,
        scheduled_ts: float | None = None,
        is_missed: bool = False,
    ) -> None:
        """Submit a due task to the async executor."""
        logger.info(
            "Task firing: %r (id=%s, agent=%s)",
            prompt,
            task_id,
            agent,
            extra={"event": "TASK_FIRING", "task_id": task_id},
        )
        if schedule_type == "once":
            next_run = None
            new_status = "completed"
        else:
            next_run = self._compute_next_run(
                schedule_type, schedule_value, now
            )
            new_status = "active"

        with self._con:
            self._con.execute(
                """
                UPDATE scheduled_tasks
                SET last_run=?, next_run=?, run_count=run_count+1, status=?
                WHERE id=?
                """,
                (now, next_run, new_status, task_id),
            )

        if self._executor and self._loop:
            future = asyncio.run_coroutine_threadsafe(
                self._run_executor(
                    task_id, prompt, agent, now, scheduled_ts, is_missed
                ),
                self._loop,
            )
            future.add_done_callback(lambda f: f.exception() and None)

    async def _run_executor(
        self,
        task_id: str,
        prompt: str,
        agent: str,
        dispatch_ts: float,
        scheduled_ts: float | None = None,
        is_missed: bool = False,
    ) -> None:
        """Call the user-supplied executor and record the result."""
        t0 = _utcnow_ts()
        error: str | None = None
        due_ts = scheduled_ts if scheduled_ts is not None else dispatch_ts
        due_dt_ist = datetime.fromtimestamp(due_ts, tz=ZoneInfo("Asia/Kolkata"))
        due_ist = due_dt_ist.isoformat()

        payload = {
            "task_id": task_id,
            "message": prompt,
            "prompt": prompt,
            "agent": agent,
            "due_time": due_dt_ist,
            "due_time_ist": due_ist,
            "is_missed": is_missed,
        }

        # REMINDER_DUE fires at due time — independent of executor outcome.
        if self._event_bus is not None:
            try:
                from app.core.events import Event, EventName

                await self._event_bus.publish(
                    Event(
                        name=EventName.REMINDER_DUE,
                        source="scheduler",
                        payload=payload,
                    )
                )
            except Exception as _eb_exc:
                logger.warning(
                    "Could not emit REMINDER_DUE event: %s", _eb_exc
                )

        try:
            assert self._executor is not None
            try:
                await self._executor(prompt, agent, task_id)
            except TypeError:
                await self._executor(prompt, agent)

            # REMINDER_FIRED only after successful delivery.
            if self._event_bus is not None:
                try:
                    from app.core.events import Event, EventName

                    await self._event_bus.publish(
                        Event(
                            name=EventName.REMINDER_FIRED,
                            source="scheduler",
                            payload=payload,
                        )
                    )
                except Exception as _eb_exc:
                    logger.warning(
                        "Could not emit REMINDER_FIRED event: %s", _eb_exc
                    )

            status = "ok"
            duration = _utcnow_ts() - t0
            logger.info(
                "Task completed successfully: %r (id=%s, duration=%.2fs)",
                prompt,
                task_id,
                duration,
                extra={
                    "event": "TASK_FIRED",
                    "task_id": task_id,
                    "duration": duration,
                },
            )
        except Exception as exc:
            error = str(exc)
            status = "error"
            logger.error(
                "Task failed: %r (id=%s): %s",
                prompt,
                task_id,
                exc,
                extra={
                    "event": "TASK_FAILED",
                    "task_id": task_id,
                    "error": error,
                },
            )
            with self._con:
                self._con.execute(
                    "UPDATE scheduled_tasks SET last_error=? WHERE id=?",
                    (error, task_id),
                )

        duration = _utcnow_ts() - t0
        with self._con:
            self._con.execute(
                "INSERT INTO task_history(task_id,ran_at,status,error,duration_s) "
                "VALUES(?,?,?,?,?)",
                (task_id, dispatch_ts, status, error, duration),
            )

    # ------------------------------------------------------------------
    # Private — helpers
    # ------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self._db_path), check_same_thread=False)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return con

    def _init_db(self) -> None:
        with self._con:
            self._con.executescript(_DDL)
        # One-time, idempotent, best-effort legacy row cleanup
        try:
            self.migrate_legacy_reminder_rows()
        except Exception:
            logger.exception("legacy reminder migration failed")

    @staticmethod
    def _compute_next_run(
        schedule_type: str,
        schedule_value: str,
        from_ts: float,
    ) -> float | None:
        """Return the next run timestamp (UTC) or None for 'once' past events."""
        now_dt = datetime.fromtimestamp(from_ts, tz=timezone.utc)

        if schedule_type == "once":
            try:
                target = datetime.fromisoformat(schedule_value)
                if target.tzinfo is None:
                    target = target.replace(tzinfo=timezone.utc)
                return target.timestamp()
            except ValueError:
                pass
            try:
                from app.tasks.time_parser import parse_schedule_expression

                parsed = parse_schedule_expression(schedule_value)
                if parsed.target_dt_utc is not None:
                    return parsed.target_dt_utc.timestamp()
            except Exception:
                pass
            try:
                return from_ts + float(schedule_value)
            except ValueError:
                return from_ts + 60.0

        elif schedule_type == "interval":
            seconds = float(schedule_value)
            return from_ts + seconds

        elif schedule_type == "cron":
            if not HAS_CRONITER:
                raise RuntimeError("croniter not installed")
            itr = croniter(schedule_value, now_dt)
            return itr.get_next(datetime).timestamp()

        return None

    @staticmethod
    def _normalize_once_value(raw: str) -> datetime:
        """Return a tz-aware UTC datetime for a 'once' schedule_value."""
        try:
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except ValueError:
            pass
        try:
            from app.tasks.time_parser import parse_schedule_expression
            parsed = parse_schedule_expression(raw)
            return parsed.target_dt_utc
        except Exception:
            pass
        try:
            sec = float(raw)
            return datetime.now(tz=timezone.utc) + timedelta(seconds=sec)
        except ValueError:
            pass
        raise ValueError(
            f"cannot interpret schedule_value {raw!r} as a 'once' target"
        )
        

    def migrate_legacy_reminder_rows(self) -> dict:
        """Convert legacy schedule_value='60'/'explicit' to ISO."""
        rows = self._con.execute(
            "SELECT id, schedule_type, schedule_value, next_run "
            "FROM scheduled_tasks WHERE schedule_type='once'"
        ).fetchall()
        fixed = 0
        for task_id, _stype, sval, next_run in rows:
            if next_run is None:
                continue
            try:
                datetime.fromisoformat(sval)
                continue
            except (ValueError, TypeError):
                pass
            try:
                target = datetime.fromtimestamp(
                    next_run, tz=timezone.utc,
                )
                with self._con:
                    self._con.execute(
                        "UPDATE scheduled_tasks SET schedule_value=? "
                        "WHERE id=?",
                        (target.isoformat(), task_id),
                    )
                fixed += 1
            except Exception:
                logger.exception(
                    "row migration failed",
                    extra={"task_id": task_id},
                )
        if fixed:
            logger.info(
                "reminder rows migrated",
                extra={"event": "REMINDER_ROWS_MIGRATED", "fixed": fixed},
            )
        return {"fixed": fixed}

    def list_reminders_formatted(self) -> str:
        """Human-readable list. IST, no raw DB fields."""
        from app.tasks.time_parser import IST
        rows = self._con.execute(
            "SELECT id, prompt, schedule_type, schedule_value, "
            "status, next_run FROM scheduled_tasks "
            "WHERE status='active' ORDER BY next_run"
        ).fetchall()
        now_ist = datetime.fromtimestamp(_utcnow_ts(), tz=IST)
        tomorrow = now_ist + timedelta(days=1)
        lines: list[str] = []
        for task_id, prompt, stype, sval, _status, next_run in rows:
            if next_run is None:
                continue
            target = datetime.fromtimestamp(next_run, tz=IST)
            if target.date() == now_ist.date():
                when = f"Today, {target.strftime('%I:%M %p').lstrip('0')}"
            elif target.date() == tomorrow.date():
                when = (
                    f"Tomorrow, "
                    f"{target.strftime('%I:%M %p').lstrip('0')}"
                )
            else:
                when = target.strftime(
                    "%a %d %b, %I:%M %p"
                ).replace(" 0", " ")
            prefix = ""
            if stype == "interval":
                prefix = f"every {sval}s — "
            elif stype == "cron":
                prefix = f"scheduled '{sval}' — "
            lines.append(f"- {prompt} — {prefix}{when}")

        completed_count = self._con.execute(
            "SELECT COUNT(*) FROM scheduled_tasks WHERE status='completed'"
        ).fetchone()[0]

        if not lines:
            text = "No active reminders."
        else:
            text = (
                f"Active reminders ({len(lines)}):\n"
                + "\n".join(lines)
            )
        if completed_count:
            text += (
                f"\n\n({completed_count} completed — "
                f"use clear_completed_reminders to remove)"
            )
        return text

    def clear_completed_reminders(self) -> int:
        """Delete all completed tasks. Returns count removed."""
        with self._con:
            cur = self._con.execute(
                "DELETE FROM scheduled_tasks WHERE status='completed'"
            )
        removed = cur.rowcount
        if removed:
            logger.info(
                "completed reminders cleared",
                extra={"event": "REMINDERS_CLEARED", "count": removed},
            )
        return removed
# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _utcnow_ts() -> float:
    return datetime.now(tz=timezone.utc).timestamp()