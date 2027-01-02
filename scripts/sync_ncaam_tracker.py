"""Sync latest ncaam_totals_latest.json into FALLBACK_DATA of ncaam_tracker.html.

Ensures sandboxed/offline HTML previews always display the latest slate date
immediately while GitHub Pages continues to fetch the live Raw JSON on load.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PATTERN = re.compile(r"(const FALLBACK_DATA = )\{.*?\};", re.DOTALL)


def sync_fallback_data(json_path: Path, html_path: Path) -> bool:
    if not json_path.exists() or not html_path.exists():
        return False
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    compact = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    html = html_path.read_text(encoding="utf-8")
    if not PATTERN.search(html):
        return False
    new_html = PATTERN.sub(lambda m: m.group(1) + compact + ";", html, count=1)
    if new_html == html:
        return False
    html_path.write_text(new_html, encoding="utf-8")
    return True


if __name__ == "__main__":
    j_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("reports/ncaam_totals_latest.json")
    h_paths = [Path(p) for p in sys.argv[2:]] if len(sys.argv) > 2 else [Path("ncaam_tracker.html")]
    for hp in h_paths:
        changed = sync_fallback_data(j_path, hp)
        print(f"{'UPDATED' if changed else 'UNCHANGED'}: {hp}")
