"""Leakage-free NBA feature engineering (Pace, OffRtg/DefRtg EWMA, 3PAr, FTr, Schedule, Time Decay)."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd

TEAM_METRICS = ("pace", "off_rtg", "def_rtg", "three_par", "ftr")

MODEL_FEATURE_COLUMNS = [
    # Pace & efficiency EWMA (5-game & 10-game)
    "home_pace_ewm5",
    "away_pace_ewm5",
    "home_pace_ewm10",
    "away_pace_ewm10",
    "expected_pace_5",
    "expected_pace_10",
    "home_off_rtg_ewm5",
    "home_def_rtg_ewm5",
    "away_off_rtg_ewm5",
    "away_def_rtg_ewm5",
    "home_off_rtg_ewm10",
    "home_def_rtg_ewm10",
    "away_off_rtg_ewm10",
    "away_def_rtg_ewm10",
    "expected_total_rtg_5",
    "expected_total_rtg_10",
    # Volatility drivers: 3PAr & FTr
    "home_three_par_ewm5",
    "away_three_par_ewm5",
    "home_three_par_ewm10",
    "away_three_par_ewm10",
    "combined_3par_5",
    "combined_3par_10",
    "home_ftr_ewm5",
    "away_ftr_ewm5",
    "home_ftr_ewm10",
    "away_ftr_ewm10",
    "combined_ftr_5",
    "combined_ftr_10",
    # Schedule & home/away context
    "home_is_b2b",
    "away_is_b2b",
    "any_b2b",
    "home_rest_days",
    "away_rest_days",
    "rest_advantage",
    "is_home_advantage",
]


def _build_team_game_logs(games_df: pd.DataFrame) -> pd.DataFrame:
    """Unpivot game rows into team-level chronological logs."""
    home = pd.DataFrame(
        {
            "game_id": games_df["game_id"],
            "date": pd.to_datetime(games_df["date"]),
            "season": games_df["season"],
            "team": games_df["home_team"],
            "is_home": 1,
            "pace": games_df["home_pace"].astype(float),
            "off_rtg": games_df["home_off_rtg"].astype(float),
            "def_rtg": games_df["home_def_rtg"].astype(float),
            "three_par": games_df["home_3par"].astype(float),
            "ftr": games_df["home_ftr"].astype(float),
        }
    )
    away = pd.DataFrame(
        {
            "game_id": games_df["game_id"],
            "date": pd.to_datetime(games_df["date"]),
            "season": games_df["season"],
            "team": games_df["away_team"],
            "is_home": 0,
            "pace": games_df["away_pace"].astype(float),
            "off_rtg": games_df["away_off_rtg"].astype(float),
            "def_rtg": games_df["away_def_rtg"].astype(float),
            "three_par": games_df["away_3par"].astype(float),
            "ftr": games_df["away_ftr"].astype(float),
        }
    )
    logs = pd.concat([home, away], ignore_index=True)
    logs = logs.sort_values(["team", "date", "game_id"]).reset_index(drop=True)

    # Rest days & Back-to-Back (strictly based on previous game date)
    prev_date = logs.groupby("team")["date"].shift(1)
    rest_days = (logs["date"] - prev_date).dt.days.fillna(4.0).clip(lower=1.0, upper=7.0)
    logs["rest_days"] = rest_days
    logs["is_b2b"] = (rest_days == 1.0).astype(int)

    # Strictly shifted EWMA (span=5 and span=10) to guarantee zero data leakage
    for col in TEAM_METRICS:
        shifted = logs.groupby("team")[col].shift(1)
        logs[f"{col}_ewm5"] = shifted.groupby(logs["team"]).transform(
            lambda s: s.ewm(span=5, min_periods=1).mean()
        )
        logs[f"{col}_ewm10"] = shifted.groupby(logs["team"]).transform(
            lambda s: s.ewm(span=10, min_periods=1).mean()
        )

    return logs


def build_feature_matrix(games_df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly chronological, leakage-free pre-game features for each NBA game.

    Required input columns:
      game_id, date, season, home_team, away_team, home_pts, away_pts,
      home_pace, away_pace, home_off_rtg, home_def_rtg, away_off_rtg, away_def_rtg,
      home_3par, away_3par, home_ftr, away_ftr
    """
    df = games_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "game_id"]).reset_index(drop=True)
    if "actual_total" not in df.columns:
        df["actual_total"] = df["home_pts"].astype(float) + df["away_pts"].astype(float)

    logs = _build_team_game_logs(df)

    keep_cols = ["game_id", "rest_days", "is_b2b"] + [
        f"{m}_ewm{w}" for m in TEAM_METRICS for w in (5, 10)
    ]
    home_feats = logs[logs["is_home"] == 1][keep_cols].rename(
        columns={c: f"home_{c}" for c in keep_cols if c != "game_id"}
    )
    away_feats = logs[logs["is_home"] == 0][keep_cols].rename(
        columns={c: f"away_{c}" for c in keep_cols if c != "game_id"}
    )

    out = df.merge(home_feats, on="game_id", how="left").merge(away_feats, on="game_id", how="left")

    # Derived pace & efficiency matchup expectations
    out["expected_pace_5"] = 0.5 * (out["home_pace_ewm5"] + out["away_pace_ewm5"])
    out["expected_pace_10"] = 0.5 * (out["home_pace_ewm10"] + out["away_pace_ewm10"])

    out["expected_total_rtg_5"] = (
        out["expected_pace_5"]
        * (
            0.5 * (out["home_off_rtg_ewm5"] + out["away_def_rtg_ewm5"])
            + 0.5 * (out["away_off_rtg_ewm5"] + out["home_def_rtg_ewm5"])
        )
        / 100.0
    )
    out["expected_total_rtg_10"] = (
        out["expected_pace_10"]
        * (
            0.5 * (out["home_off_rtg_ewm10"] + out["away_def_rtg_ewm10"])
            + 0.5 * (out["away_off_rtg_ewm10"] + out["home_def_rtg_ewm10"])
        )
        / 100.0
    )

    # Volatility drivers
    out["combined_3par_5"] = 0.5 * (out["home_three_par_ewm5"] + out["away_three_par_ewm5"])
    out["combined_3par_10"] = 0.5 * (out["home_three_par_ewm10"] + out["away_three_par_ewm10"])
    out["combined_ftr_5"] = 0.5 * (out["home_ftr_ewm5"] + out["away_ftr_ewm5"])
    out["combined_ftr_10"] = 0.5 * (out["home_ftr_ewm10"] + out["away_ftr_ewm10"])

    # Schedule & home/away context
    out["any_b2b"] = ((out["home_is_b2b"] == 1) | (out["away_is_b2b"] == 1)).astype(int)
    out["rest_advantage"] = out["home_rest_days"] - out["away_rest_days"]
    out["is_home_advantage"] = 1.0

    # Fill cold-start season-opening NaNs using expanding league-prior median (still strictly past/fallback)
    for col in MODEL_FEATURE_COLUMNS:
        if out[col].isna().any():
            expanding_med = out[col].shift(1).expanding(min_periods=1).median()
            out[col] = out[col].fillna(expanding_med)
            if out[col].isna().any():
                out[col] = out[col].fillna(out[col].median() if out[col].notna().any() else 0.0)

    return out


def compute_time_decay_weights(
    seasons: Iterable[int],
    half_life_seasons: float = 2.0,
    min_weight: float = 0.15,
) -> np.ndarray:
    """Assign exponentially higher weights to the most recent 2-3 seasons to fight Concept Drift."""
    arr = np.asarray(list(seasons), dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)
    max_season = float(np.max(arr))
    decay = math.log(2.0) / max(half_life_seasons, 0.25)
    weights = np.exp(-decay * np.maximum(0.0, max_season - arr))
    return np.clip(weights, min_weight, 1.0)


def generate_synthetic_nba_dataset(
    seasons: tuple[int, ...] = (2022, 2023, 2024, 2025, 2026),
    games_per_season: int = 160,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic multi-season NBA dataset with era drift, B2B fatigue, and fat-tail OT noise."""
    rng = np.random.default_rng(seed)
    teams = [
        "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
        "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
        "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
    ]
    rows = []
    gid = 1
    for s_idx, season in enumerate(seasons):
        # Simulate gradual modern era Concept Drift (faster pace & higher 3PAr)
        era_pace_shift = s_idx * 0.7
        era_off_shift = s_idx * 0.9
        era_3par_shift = s_idx * 0.012

        team_pace = {t: rng.normal(99.0 + era_pace_shift, 2.2) for t in teams}
        team_off = {t: rng.normal(113.0 + era_off_shift, 3.2) for t in teams}
        team_def = {t: rng.normal(113.0 + era_off_shift, 3.0) for t in teams}
        team_3par = {t: np.clip(rng.normal(0.39 + era_3par_shift, 0.04), 0.25, 0.55) for t in teams}
        team_ftr = {t: np.clip(rng.normal(0.24, 0.03), 0.14, 0.36) for t in teams}
        last_played: dict[str, int] = {}

        base_date = pd.Timestamp(f"{season - 1}-10-22")
        for g_idx in range(games_per_season):
            day_offset = int(g_idx * 0.9)
            game_date = base_date + pd.Timedelta(days=day_offset)
            away, home = rng.choice(teams, size=2, replace=False)

            home_b2b = int(last_played.get(home, -99) == day_offset - 1)
            away_b2b = int(last_played.get(away, -99) == day_offset - 1)
            last_played[home] = day_offset
            last_played[away] = day_offset

            h_pace = float(rng.normal(team_pace[home], 2.5))
            a_pace = float(rng.normal(team_pace[away], 2.5))
            game_pace = 0.5 * (h_pace + a_pace) - 0.8 * (home_b2b + away_b2b)

            h_3par = float(np.clip(rng.normal(team_3par[home], 0.03), 0.20, 0.60))
            a_3par = float(np.clip(rng.normal(team_3par[away], 0.03), 0.20, 0.60))
            h_ftr = float(np.clip(rng.normal(team_ftr[home], 0.025), 0.10, 0.45))
            a_ftr = float(np.clip(rng.normal(team_ftr[away], 0.025), 0.10, 0.45))

            # Heteroskedastic volatility driven by 3PAr and FTr + Student-t fat tails (OT)
            sigma = 11.0 + 18.0 * (0.5 * (h_3par + a_3par) - 0.35) + 8.0 * (0.5 * (h_ftr + a_ftr) - 0.22)
            sigma = float(np.clip(sigma, 9.0, 20.0))

            h_off = 0.5 * (team_off[home] + team_def[away]) + 1.2 - 1.5 * home_b2b
            a_off = 0.5 * (team_off[away] + team_def[home]) - 1.2 - 1.5 * away_b2b
            expected_total = game_pace * (h_off + a_off) / 100.0

            # Student-t(df=6) noise for realistic overtime/blowout fat tails
            t_noise = float(rng.standard_t(df=6) * (sigma * 0.82))
            actual_total = max(155, int(round(expected_total + t_noise)))
            home_pts = int(round(actual_total * (h_off / (h_off + a_off))))
            away_pts = actual_total - home_pts

            rows.append(
                {
                    "game_id": f"{season}_{gid:04d}",
                    "date": game_date.strftime("%Y-%m-%d"),
                    "season": season,
                    "home_team": home,
                    "away_team": away,
                    "home_pts": home_pts,
                    "away_pts": away_pts,
                    "actual_total": actual_total,
                    "home_pace": round(h_pace, 2),
                    "away_pace": round(a_pace, 2),
                    "home_off_rtg": round(home_pts / max(game_pace, 80.0) * 100.0, 2),
                    "home_def_rtg": round(away_pts / max(game_pace, 80.0) * 100.0, 2),
                    "away_off_rtg": round(away_pts / max(game_pace, 80.0) * 100.0, 2),
                    "away_def_rtg": round(home_pts / max(game_pace, 80.0) * 100.0, 2),
                    "home_3par": round(h_3par, 4),
                    "away_3par": round(a_3par, 4),
                    "home_ftr": round(h_ftr, 4),
                    "away_ftr": round(a_ftr, 4),
                }
            )
            gid += 1

    return pd.DataFrame(rows)
