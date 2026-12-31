"""Load real NBA historical game logs, closing betting lines, and player PPG from public DuckDB (llimllib/nba_data).

Outputs the schema required by scripts.features.build_feature_matrix plus optional closing-line columns:
  game_id, date, season, home_team, away_team, home_pts, away_pts,
  home_pace, away_pace, home_off_rtg, home_def_rtg, away_off_rtg, away_def_rtg,
  home_3par, away_3par, home_ftr, away_ftr, close_total, open_total, close_spread_abs
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import duckdb
import pandas as pd

DUCKDB_URL = "https://basketball-data.billmill.org/nba/nba.duckdb"
DEFAULT_OUT = Path("data/nba_real_games.csv")
PLAYER_PPG_JSON = Path("data/player_ppg.json")


def _fold_ascii(text: str) -> str:
    """Fold Unicode accents (e.g. 'Dončić' -> 'Doncic') and lowercase."""
    norm = unicodedata.normalize("NFKD", str(text or ""))
    return norm.encode("ascii", "ignore").decode("ascii").lower().strip()


def _clean_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _fold_ascii(text))


def fetch_player_ppg_lookup(
    min_season: int = 2026,
    out_path: Path | str = PLAYER_PPG_JSON,
) -> dict[str, float]:
    """Fetch per-player season PPG from DuckDB and save normalized lookup keys to JSON.

    Stores both 'last,first' (matching NBA injury PDFs) and 'first last' keys.
    """
    con = duckdb.connect()
    con.execute(f"LOAD httpfs; ATTACH '{DUCKDB_URL}' AS nba;")
    query = f"""
    SELECT p.name, s.season, s.gp, s.pts
    FROM nba.player_season_stats_per_game s
    INNER JOIN nba.players p ON s.player_id = p.player_id
    WHERE s.season >= {int(min_season)}
      AND s.gp >= 3
      AND s.pts IS NOT NULL
    ORDER BY s.season DESC, s.gp DESC
    """
    df = con.execute(query).df()
    con.close()

    lookup: dict[str, float] = {}
    for _, row in df.iterrows():
        raw_name = str(row["name"] or "").strip()
        if not raw_name:
            continue
        ppg = round(float(row["pts"]), 2)
        folded = _fold_ascii(raw_name)
        parts = [p for p in folded.split() if p]
        if not parts:
            continue

        # Normalized "first last" key
        full_key = " ".join(parts)
        if full_key not in lookup:
            lookup[full_key] = ppg

        # Normalized "last,first" key (injury report format, e.g. "doncic,luka")
        if len(parts) >= 2:
            # Handle suffixes like Jr., Sr., II, III, IV
            suffixes = {"jr.", "jr", "sr.", "sr", "ii", "iii", "iv", "v"}
            if parts[-1] in suffixes and len(parts) >= 3:
                last_tok = _clean_token(parts[-2] + parts[-1])
                last_only = _clean_token(parts[-2])
                first_tok = _clean_token(parts[0])
                lookup.setdefault(f"{last_tok},{first_tok}", ppg)
                lookup.setdefault(f"{last_only},{first_tok}", ppg)
            else:
                last_tok = _clean_token(parts[-1])
                first_tok = _clean_token(parts[0])
                lookup.setdefault(f"{last_tok},{first_tok}", ppg)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lookup, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return lookup


TEAM_LEADERS_JSON = Path("data/team_leaders.json")


def refresh_team_leaders_lookup(
    out_path: Path | str = TEAM_LEADERS_JSON,
    min_gp: int = 5,
    top_n: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch each NBA team's current-season top PPG leaders from DuckDB and save JSON."""
    con = duckdb.connect(":memory:")
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute(f"ATTACH '{DUCKDB_URL}' AS nba (READ_ONLY);")

    q = f"""
    WITH ranked AS (
        SELECT
            ts.nba_abbrev AS team,
            p.name AS player_name,
            pg.pts,
            pg.gp,
            ROW_NUMBER() OVER (PARTITION BY ts.nba_abbrev ORDER BY pg.pts DESC) AS rn
        FROM nba.player_season_stats_per_game pg
        JOIN nba.players p ON pg.player_id = p.player_id
        JOIN nba.team_seasons ts ON pg.team_id = ts.team_id AND pg.season = ts.season
        WHERE pg.season = (
            SELECT MAX(season) FROM nba.player_season_stats_per_game WHERE season_type = 'regular_season'
        )
          AND pg.season_type = 'regular_season'
          AND pg.gp >= {int(min_gp)}
          AND pg.pts IS NOT NULL
    )
    SELECT team, player_name, ROUND(pts, 2) AS ppg, gp, rn
    FROM ranked
    WHERE rn <= {int(top_n)}
    ORDER BY team, rn
    """
    df = con.execute(q).fetchdf()
    leaders: dict[str, list[dict[str, Any]]] = {}
    for team, g in df.groupby("team"):
        leaders[str(team)] = [
            {"name": str(r.player_name), "ppg": float(r.ppg), "rank": int(r.rn)}
            for r in g.itertuples()
        ]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(leaders, ensure_ascii=False, indent=2), encoding="utf-8")
    return leaders


def fetch_real_games(
    min_season: int = 2024,
    game_types: tuple[str, ...] = ("regular_season",),
    out_path: Path | str = DEFAULT_OUT,
) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute(f"LOAD httpfs; ATTACH '{DUCKDB_URL}' AS nba;")

    # Inspect team_seasons abbreviation column dynamically
    ts_cols = [c[0] for c in con.execute("DESCRIBE nba.team_seasons").fetchall()]
    abbr_col = next((c for c in ("team_abbrev", "nba_abbrev", "abbrev", "team_abbreviation") if c in ts_cols), None)
    if abbr_col is None:
        raise RuntimeError(f"Could not find team abbreviation column in team_seasons: {ts_cols}")

    types_sql = ", ".join(f"'{t}'" for t in game_types)
    query = f"""
    WITH team_map AS (
        SELECT DISTINCT season, team_id, {abbr_col} AS abbr
        FROM nba.team_seasons
        WHERE season >= {int(min_season)}
    ),
    lines_agg AS (
        SELECT
            season,
            game_id,
            AVG(close_total) AS close_total,
            AVG(open_total) AS open_total,
            AVG(ABS(close_spread)) AS close_spread_abs
        FROM nba.betting_lines
        WHERE season >= {int(min_season)}
        GROUP BY season, game_id
    ),
    logs AS (
        SELECT
            l.game_id,
            l.game_date AS date,
            l.season,
            g.game_type,
            l.home,
            COALESCE(tm.abbr, l.team_id) AS team_abbr,
            l.pts,
            COALESCE(l.pace, l.e_pace) AS pace,
            COALESCE(l.off_rating, l.e_off_rating) AS off_rtg,
            COALESCE(l.def_rating, l.e_def_rating) AS def_rtg,
            CASE WHEN l.fga > 0 THEN CAST(l.fg3a AS DOUBLE) / l.fga ELSE NULL END AS three_par,
            CASE WHEN l.fga > 0 THEN CAST(l.fta AS DOUBLE) / l.fga ELSE NULL END AS ftr
        FROM nba.team_game_logs l
        INNER JOIN nba.games g
            ON l.game_id = g.game_id AND l.season = g.season
        LEFT JOIN team_map tm
            ON l.team_id = tm.team_id AND l.season = tm.season
        WHERE l.season >= {int(min_season)}
          AND lower(g.game_type) IN ({types_sql})
    )
    SELECT
        h.game_id,
        h.date,
        h.season,
        h.game_type,
        h.team_abbr AS home_team,
        a.team_abbr AS away_team,
        h.pts AS home_pts,
        a.pts AS away_pts,
        h.pace AS home_pace,
        a.pace AS away_pace,
        h.off_rtg AS home_off_rtg,
        h.def_rtg AS home_def_rtg,
        a.off_rtg AS away_off_rtg,
        a.def_rtg AS away_def_rtg,
        h.three_par AS home_3par,
        a.three_par AS away_3par,
        h.ftr AS home_ftr,
        a.ftr AS away_ftr,
        la.close_total,
        la.open_total,
        la.close_spread_abs
    FROM logs h
    INNER JOIN logs a
        ON h.game_id = a.game_id AND h.season = a.season
    LEFT JOIN lines_agg la
        ON h.game_id = la.game_id AND h.season = la.season
    WHERE h.home = TRUE AND a.home = FALSE
    ORDER BY h.date, h.game_id
    """
    df = con.execute(query).df()
    con.close()
    df["date"] = pd.to_datetime(df["date"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    min_s = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    df = fetch_real_games(min_season=min_s)
    ppg_map = fetch_player_ppg_lookup(min_season=max(min_s, 2026))
    print(f"Saved {len(df)} games to {DEFAULT_OUT} (with close_total non-null: {int(df['close_total'].notna().sum())})")
    print(f"Saved {len(ppg_map)} player PPG keys to {PLAYER_PPG_JSON}")
    print(df.groupby("season")["date"].agg(["min", "max", "count"]))
    print("\nMissing values:")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\nSample:")
    print(df.tail(3).to_string(index=False))
