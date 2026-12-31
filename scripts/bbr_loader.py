"""Basketball-Reference schedule loader (polite: robots.txt crawl-delay 3s, on-disk cache)."""
from __future__ import annotations

import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

CACHE = Path("data/bbr_cache")
UA = "Mozilla/5.0 (personal research script; low-frequency)"
MONTHS = ["october", "november", "december", "january", "february", "march", "april", "may", "june"]
DELAY = 3.2


def _get(url: str, cache_name: str) -> str | None:
    path = CACHE / cache_name
    if path.exists():
        return path.read_text(encoding="utf-8")
    time.sleep(DELAY)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "ignore")
    except Exception as exc:  # 404 for months without games
        print(f"skip {url}: {exc}", file=sys.stderr)
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return html


def load_season_schedule(end_year: int) -> pd.DataFrame:
    frames = []
    for m in MONTHS:
        url = f"https://www.basketball-reference.com/leagues/NBA_{end_year}_games-{m}.html"
        html = _get(url, f"{end_year}_{m}.html")
        if not html or 'id="schedule"' not in html:
            continue
        df = pd.read_html(io.StringIO(html), attrs={"id": "schedule"})[0]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"Visitor/Neutral": "away_name", "Home/Neutral": "home_name"})
    pts = [c for c in df.columns if c == "PTS"]
    df.columns = ["date", "start", "away_name", "away_pts", "home_name", "home_pts", *df.columns[6:]]
    df = df[pd.to_numeric(df["home_pts"], errors="coerce").notna()].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["home_pts"] = df["home_pts"].astype(int)
    df["away_pts"] = df["away_pts"].astype(int)
    df["season"] = end_year
    return df[["date", "season", "away_name", "away_pts", "home_name", "home_pts"]].dropna(subset=["date"])


if __name__ == "__main__":
    years = [int(y) for y in sys.argv[1:]] or [2024, 2025, 2026]
    out = pd.concat([load_season_schedule(y) for y in years], ignore_index=True)
    out = out.sort_values("date").reset_index(drop=True)
    out.to_csv("data/bbr_games.csv", index=False)
    print(out.groupby("season").size())


def to_raw_games(path: str = "data/bbr_games.csv") -> pd.DataFrame:
    """Adapt schedule scores to build_feature_matrix input.

    Schedule pages carry no pace / shooting splits, so: pace is a constant, off/def rating are
    proxied by points scored / allowed per game, and 3PAr / FTr are left NaN (imputed).
    """
    d = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    n = len(d)
    return pd.DataFrame(
        {
            "game_id": range(n),
            "date": d["date"],
            "season": d["season"],
            "home_team": d["home_name"],
            "away_team": d["away_name"],
            "home_pts": d["home_pts"],
            "away_pts": d["away_pts"],
            "home_pace": 100.0,
            "away_pace": 100.0,
            "home_off_rtg": d["home_pts"].astype(float),
            "home_def_rtg": d["away_pts"].astype(float),
            "away_off_rtg": d["away_pts"].astype(float),
            "away_def_rtg": d["home_pts"].astype(float),
            "home_3par": float("nan"),
            "away_3par": float("nan"),
            "home_ftr": float("nan"),
            "away_ftr": float("nan"),
        }
    )
