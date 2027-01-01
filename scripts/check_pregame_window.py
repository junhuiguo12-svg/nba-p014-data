"""Check whether any NBA game in today's slate is approaching tipoff (T-35m to T-5m CST).

Pure stdlib script used by GitHub Actions pregame_refresh.yml so it can exit in ~3s
without installing heavy ML dependencies when no game is in the pregame window.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from scripts.config import CHICAGO_TZ, DB_PATH

WINDOW_MIN_MINUTES = 5
WINDOW_MAX_MINUTES = 35


def parse_tipoff_cst(tipoff_str: str | None) -> datetime | None:
    raw = str(tipoff_str or "").strip()
    if not raw:
        return None
    cleaned = raw.replace(" CST", "").replace(" CDT", "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=CHICAGO_TZ)
        except ValueError:
            continue
    return None


def find_pregame_window_games(
    db_path: Path = DB_PATH,
    slate_date: str | None = None,
    now_cst: datetime | None = None,
    min_minutes: int = WINDOW_MIN_MINUTES,
    max_minutes: int = WINDOW_MAX_MINUTES,
) -> tuple[list[str], list[str], str]:
    """Return (window_matchups, upcoming_matchups, slate_date)."""
    now = now_cst or datetime.now(CHICAGO_TZ)
    target_date = slate_date or now.strftime("%Y-%m-%d")
    if not db_path.exists():
        return [], [], target_date

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT matchup, tipoff_cst, actual_total FROM games WHERE date = ? ORDER BY tipoff_cst, matchup",
            (target_date,),
        ).fetchall()
    finally:
        conn.close()

    window_matchups: list[str] = []
    upcoming_matchups: list[str] = []
    for matchup, tipoff_cst, actual_total in rows:
        if actual_total is not None:
            continue
        tip_dt = parse_tipoff_cst(tipoff_cst)
        if tip_dt is None:
            continue
        delta_min = (tip_dt - now).total_seconds() / 60.0
        if delta_min > 0:
            upcoming_matchups.append(str(matchup))
        if min_minutes <= delta_min <= max_minutes:
            window_matchups.append(str(matchup))
    return window_matchups, upcoming_matchups, target_date


def _write_gh_output(
    *, ready: bool, slate_date: str, upcoming_count: int, window_matchups: list[str]
) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(f"ready={'true' if ready else 'false'}\n")
            fh.write(f"slate_date={slate_date}\n")
            fh.write(f"upcoming_count={upcoming_count}\n")
            fh.write(f"window_matchups={','.join(window_matchups)}\n")


def main() -> None:
    override_date = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else None
    force = len(sys.argv) > 2 and sys.argv[2].strip().lower() == "true"

    window, upcoming, slate_date = find_pregame_window_games(slate_date=override_date)
    ready = bool(window) or (force and bool(upcoming))
    if window:
        print(f"READY: {slate_date} pregame window games -> {', '.join(window)} (total upcoming: {len(upcoming)})")
    elif ready:
        print(f"READY (forced): {slate_date} upcoming games -> {', '.join(upcoming)}")
    else:
        print(f"SKIP: {slate_date} no games in T-{WINDOW_MAX_MINUTES}m..T-{WINDOW_MIN_MINUTES}m window (upcoming: {len(upcoming)}).")
    _write_gh_output(
        ready=ready,
        slate_date=slate_date,
        upcoming_count=len(upcoming),
        window_matchups=window or (upcoming if ready else []),
    )


if __name__ == "__main__":
    main()
