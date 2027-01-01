"""Tests for pregame window detection and skip_started line locking."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from scripts.check_pregame_window import find_pregame_window_games
from scripts.config import CHICAGO_TZ
from scripts.fetch_slate import (
    ConsensusLine,
    InjuryEntry,
    ScheduleGame,
    run_morning_slate,
)
from scripts.store import get_connection, upsert_game


class _DummyPregameSource:
    def __init__(self, schedule, injuries, lines):
        self._schedule = schedule
        self._injuries = injuries
        self._lines = lines

    def fetch_schedule(self, date_cst: str):
        return self._schedule

    def fetch_injury_report(self, date_cst: str):
        return self._injuries

    def fetch_consensus_totals(self, date_cst: str):
        return self._lines

    def fetch_settlements(self, date_cst: str):
        return []


def test_find_pregame_window_games(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "SAS @ CHA",
            "tipoff_cst": "2026-12-31 12:00 CST",
            "consensus_total": 207.5,
            "range_low": 189.0,
            "range_high": 226.0,
        },
    )
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "NYK @ PHX",
            "tipoff_cst": "2026-12-31 20:00 CST",
            "consensus_total": 212.5,
            "range_low": 194.0,
            "range_high": 231.0,
        },
    )
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "LAL @ NOP",
            "tipoff_cst": "2026-12-31 22:00 CST",
            "consensus_total": 226.5,
            "range_low": 208.0,
            "range_high": 245.0,
        },
    )
    conn.close()

    now = datetime(2026, 12, 31, 19, 40, tzinfo=CHICAGO_TZ)
    window, upcoming, target_date = find_pregame_window_games(db_path=db_path, slate_date="2026-12-31", now_cst=now)
    assert target_date == "2026-12-31"
    assert window == ["NYK @ PHX"]
    assert upcoming == ["NYK @ PHX", "LAL @ NOP"]


def test_run_morning_slate_skip_started_locks_inplay_game(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "SAS @ CHA",
            "tipoff_cst": "2026-12-31 12:00 CST",
            "consensus_total": 207.5,
            "range_low": 189.0,
            "range_high": 226.0,
            "injury_flag": "NORMAL",
        },
    )
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "NYK @ PHX",
            "tipoff_cst": "2026-12-31 20:00 CST",
            "consensus_total": 212.5,
            "range_low": 194.0,
            "range_high": 231.0,
            "injury_flag": "NORMAL",
        },
    )
    conn.close()

    src = _DummyPregameSource(
        schedule=[
            ScheduleGame(date="2026-12-31", matchup="SAS @ CHA", tipoff_cst="2026-12-31 12:00 CST"),
            ScheduleGame(date="2026-12-31", matchup="NYK @ PHX", tipoff_cst="2026-12-31 20:00 CST"),
        ],
        injuries={
            "SAS @ CHA": InjuryEntry(matchup="SAS @ CHA", injury_flag="EXTREME_CORE_OUT", notes="late"),
            "NYK @ PHX": InjuryEntry(matchup="NYK @ PHX", injury_flag="NORMAL", notes="clean"),
        },
        lines={
            # Simulate live in-play line for started game (must NOT overwrite)
            "SAS @ CHA": ConsensusLine(matchup="SAS @ CHA", consensus_total=239.5, odds_source="Kalshi"),
            # Simulate pregame line move for upcoming game (MUST update)
            "NYK @ PHX": ConsensusLine(matchup="NYK @ PHX", consensus_total=215.5, odds_source="Kalshi"),
        },
    )
    now = datetime(2026, 12, 31, 19, 40, tzinfo=CHICAGO_TZ)
    updated = run_morning_slate(src, "2026-12-31", db_path=db_path, skip_started=True, now_cst=now)
    assert updated == 1

    conn = get_connection(db_path)
    try:
        sas = conn.execute(
            "SELECT consensus_total, injury_flag, open_total, line_move FROM games WHERE matchup='SAS @ CHA'"
        ).fetchone()
        nyk = conn.execute(
            "SELECT consensus_total, injury_flag, open_total, line_move FROM games WHERE matchup='NYK @ PHX'"
        ).fetchone()
    finally:
        conn.close()

    assert sas["consensus_total"] == 207.5
    assert sas["injury_flag"] == "NORMAL"
    assert sas["open_total"] == 207.5
    assert sas["line_move"] == 0.0
    assert nyk["consensus_total"] == 215.5
    assert nyk["injury_flag"] == "NORMAL"
    assert nyk["open_total"] == 212.5
    assert nyk["line_move"] == 3.0
