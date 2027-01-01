"""Publish NBA P-014 report artifacts to the public GitHub data repository.

Only publishes static summary outputs (no DB, no secrets, pure-statistics mode):
  - prob_predictions.json
  - nba_p014_report.html
  - nba_p014_dashboard.png
"""

from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from scripts.config import CHICAGO_TZ, DATA_DIR, DEFAULT_DASHBOARD_PNG_PATH, DEFAULT_REPORT_PATH
from scripts.prob_pipeline import DEFAULT_PROB_JSON

DEFAULT_REPO_URL = "https://github.com/junhuiguo12-svg/nba-p014-data.git"
DEFAULT_PUBLISH_DIR = DATA_DIR / "publish_repo"
DEFAULT_BRANCH = "main"

RAW_BASE_URL = "https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main"


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def _ensure_repo(repo_url: str, publish_dir: Path, branch: str) -> tuple[bool, str]:
    if (publish_dir / ".git").exists():
        pull = _run_git(["pull", "--rebase", "origin", branch], publish_dir)
        if pull.returncode != 0:
            # Non-fatal if remote branch has no conflicts or is fresh; log and continue
            return True, f"git pull warning: {pull.stderr.strip() or pull.stdout.strip()}"
        return True, "repo synced"

    publish_dir.parent.mkdir(parents=True, exist_ok=True)
    clone = subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", branch, repo_url, str(publish_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if clone.returncode != 0:
        return False, f"git clone failed: {clone.stderr.strip() or clone.stdout.strip()}"
    return True, "repo cloned"


def publish_reports_to_github(
    date: str | None = None,
    phase: str = "morning",
    repo_url: str = DEFAULT_REPO_URL,
    publish_dir: Path = DEFAULT_PUBLISH_DIR,
    branch: str = DEFAULT_BRANCH,
    prob_json: Path = DEFAULT_PROB_JSON,
    report_html: Path = DEFAULT_REPORT_PATH,
    dashboard_png: Path = DEFAULT_DASHBOARD_PNG_PATH,
    db_path: Path | None = None,
) -> tuple[bool, str]:
    """Copy latest report files into publish_dir and commit/push to GitHub if changed."""
    from scripts.config import DB_PATH

    target_db = Path(db_path) if db_path is not None else DB_PATH
    png_path = Path(dashboard_png)
    prob_path = Path(prob_json)
    if target_db.exists():
        png_stale = (
            not png_path.exists()
            or target_db.stat().st_mtime > png_path.stat().st_mtime
            or (prob_path.exists() and prob_path.stat().st_mtime > png_path.stat().st_mtime)
        )
        if png_stale and (db_path is not None or png_path == DEFAULT_DASHBOARD_PNG_PATH):
            from scripts.report import generate_dashboard_png

            generate_dashboard_png(db_path=target_db, output_path=png_path, date=date)

    ok, msg = _ensure_repo(repo_url, publish_dir, branch)
    if not ok:
        return False, msg

    files_to_copy = [
        (prob_path, "prob_predictions.json"),
        (Path(report_html), "nba_p014_report.html"),
        (png_path, "nba_p014_dashboard.png"),
    ]
    copied: list[str] = []
    for src, dst_name in files_to_copy:
        if src.exists():
            shutil.copy2(src, publish_dir / dst_name)
            copied.append(dst_name)

    if not copied:
        return False, "no report files found to publish"

    add = _run_git(["add", *copied], publish_dir)
    if add.returncode != 0:
        return False, f"git add failed: {add.stderr.strip()}"

    diff = _run_git(["diff", "--cached", "--quiet"], publish_dir)
    if diff.returncode == 0:
        return True, f"无内容变化，跳过推送 ({', '.join(copied)})"

    now_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST")
    label = f"{date} " if date else ""
    commit_msg = f"Update {label}{phase} reports ({now_cst})"
    commit = _run_git(["commit", "-m", commit_msg], publish_dir)
    if commit.returncode != 0:
        return False, f"git commit failed: {commit.stderr.strip() or commit.stdout.strip()}"

    push = _run_git(["push", "origin", branch], publish_dir)
    if push.returncode != 0:
        return False, f"git push failed: {push.stderr.strip() or push.stdout.strip()}"

    return True, f"已推送 {', '.join(copied)} -> {RAW_BASE_URL}/prob_predictions.json"


if __name__ == "__main__":
    ok, message = publish_reports_to_github(phase="manual")
    print(f"[{'OK' if ok else 'ERROR'}] {message}")
    raise SystemExit(0 if ok else 1)
