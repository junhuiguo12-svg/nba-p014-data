"""Check whether an NBA slate (America/Chicago) has all games Final and hasn't been summarized yet.

Used by GitHub Actions postgame_summary.yml to trigger settlement + PNG update
once all games conclude (after a 10-minute grace period).
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from scripts.config import CHICAGO_TZ

MARKER_PATH = Path("data/last_settled_date.txt")


def target_slate_date(now_cst: datetime | None = None) -> str:
    """Return active evening slate date in CST (hours 00-05 map to yesterday)."""
    now = now_cst or datetime.now(CHICAGO_TZ)
    dt = now - timedelta(days=1) if now.hour < 6 else now
    return dt.strftime("%Y-%m-%d")


def check_espn_slate_final(date_cst: str) -> tuple[bool, int, int, str]:
    """Return (all_final, final_count, total_count, detail_msg)."""
    compact = date_cst.replace("-", "")
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={compact}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    events = data.get("events", [])
    total = len(events)
    if total == 0:
        return False, 0, 0, f"no games scheduled for {date_cst}"

    final_count = sum(
        1 for ev in events if ev.get("status", {}).get("type", {}).get("state") == "post"
    )
    all_final = final_count == total
    return all_final, final_count, total, f"{final_count}/{total} games final for {date_cst}"


def main() -> None:
    override = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].strip() else None
    slate_date = override or target_slate_date()

    already_settled = (
        MARKER_PATH.read_text(encoding="utf-8").strip() if MARKER_PATH.exists() else ""
    )
    if not override and already_settled == slate_date:
        print(f"SKIP: {slate_date} already summarized ({MARKER_PATH}).")
        _write_gh_output(ready=False, slate_date=slate_date)
        return

    try:
        all_final, final_n, total_n, msg = check_espn_slate_final(slate_date)
    except Exception as exc:
        print(f"WARN: failed to query ESPN scoreboard: {exc}")
        _write_gh_output(ready=False, slate_date=slate_date)
        return

    print(f"STATUS: {msg}")
    _write_gh_output(ready=all_final, slate_date=slate_date)


def _write_gh_output(*, ready: bool, slate_date: str) -> None:
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a", encoding="utf-8") as fh:
            fh.write(f"ready={'true' if ready else 'false'}\n")
            fh.write(f"slate_date={slate_date}\n")


if __name__ == "__main__":
    main()
