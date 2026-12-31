"""Load real NBA historical game logs from the public DuckDB catalog (llimllib/nba_data).

Outputs the exact schema required by scripts.features.build_feature_matrix:
  game_id, date, season, home_team, away_team, home_pts, away_pts,
  home_pace, away_pace, home_off_rtg, home_def_rtg, away_off_rtg, away_def_rtg,
  home_3par, away_3par, home_ftr, away_ftr
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import pandas as pd

DUCKDB_URL = "https://basketball-data.billmill.org/nba/nba.duckdb"
DEFAULT_OUT = Path("data/nba_real_games.csv")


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
        a.ftr AS away_ftr
    FROM logs h
    INNER JOIN logs a
        ON h.game_id = a.game_id AND h.season = a.season
    WHERE h.home = TRUE AND a.home = FALSE
    ORDER BY h.date, h.game_id
    """
    df = con.execute(query).df()
    df["date"] = pd.to_datetime(df["date"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    min_s = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    df = fetch_real_games(min_season=min_s)
    print(f"Saved {len(df)} games to {DEFAULT_OUT}")
    print(df.groupby("season")["date"].agg(["min", "max", "count"]))
    print("\nMissing values:")
    print(df.isna().sum()[df.isna().sum() > 0])
    print("\nSample:")
    print(df.tail(3).to_string(index=False))
