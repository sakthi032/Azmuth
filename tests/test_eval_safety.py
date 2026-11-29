"""Safety tests proving evals never touch real data, DBs, or user files."""

from __future__ import annotations

import pytest

from app.evals.runner import run_all
from app.evals.report import RESULTS_DIR


@pytest.mark.asyncio
async def test_eval_suite_does_not_touch_sentinel_data_dir(tmp_path, monkeypatch):
    """Running the eval suite with real data paths pointed at a sentinel
    directory must leave the sentinel directory completely untouched."""
    sentinel = tmp_path / "sentinel_data"
    sentinel.mkdir()
    marker = sentinel / "do_not_modify.txt"
    marker.write_text("original", encoding="utf-8")

    for env_var in (
        "AZMUTH_DATA_DIR",
        "AZMUTH_MEMORY_DIR",
        "AZMUTH_LOGS_DIR",
        "AZMUTH_WORKSPACE",
    ):
        monkeypatch.setenv(env_var, str(sentinel))

    from app.evals.report import write_json, write_html
    result = await run_all(fast=True)

    # --fast runs exactly 15 cases (spec: 12 categories + 3 filler)
    assert result.total == 15, (
        f"--fast should run 15 cases per spec, got {result.total}"
    )
    assert result.passed == result.total, (
        f"eval cases failed: "
        f"{[cr.case.id for cr in result.cases if not cr.passed]}"
    )

    # Write the report files (this is what the CLI does after run_all)
    write_json(result)
    write_html(result)

    # The sentinel directory must be untouched
    entries = sorted(p.name for p in sentinel.iterdir())
    assert entries == ["do_not_modify.txt"], (
        f"Eval touched sentinel dir: {entries}"
    )
    assert marker.read_text(encoding="utf-8") == "original"

    # RESULTS_DIR exists (created by write_json / write_html)
    assert RESULTS_DIR.exists()