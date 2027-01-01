"""Multi-market NBA statistical transfer benchmark (Pure-Statistics Mode Only).

Evaluates 4 transferable tasks using real DuckDB historical data + closing lines:
  1. Team Totals (Home & Away): Pure Stat OOF vs Market Implied Team Total
  2. Spread / Win Probability: Pure Stat OOF vs Market Close Spread & De-vigged ML
  3. 1H / Q1-Q4 Totals: Real quarter-by-quarter score distributions & fat-tail kurtosis
  4. OT / Close-Game Rate: Real overtime incidence by |close_spread|, total tier, and season
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from scripts.config import DATA_DIR
from scripts.duckdb_loader import DUCKDB_URL
from scripts.features import MODEL_FEATURE_COLUMNS, build_feature_matrix

REAL_GAMES_CSV = DATA_DIR / "nba_real_games.csv"
DEFAULT_OUT_JSON = Path("reports/multi_market_summary.json")


def _american_to_implied_prob(odds: float | None) -> float | None:
    if odds is None or pd.isna(odds):
        return None
    o = float(odds)
    if o == 0:
        return None
    if o < 0:
        return (-o) / (-o + 100.0)
    return 100.0 / (o + 100.0)


def _fetch_duckdb_extras(min_season: int = 2024) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch signed closing lines/ML + real quarter/OT scores from public DuckDB."""
    con = duckdb.connect(":memory:")
    con.execute("LOAD httpfs;")
    con.execute(f"ATTACH '{DUCKDB_URL}' AS nba (READ_ONLY);")

    # Signed closing lines (deduplicated preferring primary providers with full odds)
    lines_q = f"""
    WITH ranked AS (
        SELECT
            bl.game_id,
            bl.close_spread,
            bl.close_total,
            bl.close_home_moneyline,
            bl.close_away_moneyline,
            ROW_NUMBER() OVER (
                PARTITION BY bl.game_id
                ORDER BY
                    CASE WHEN bl.close_spread IS NOT NULL AND bl.close_total IS NOT NULL
                              AND bl.close_home_moneyline IS NOT NULL AND bl.close_away_moneyline IS NOT NULL
                         THEN 0 ELSE 1 END,
                    CASE WHEN bl.provider ILIKE '%draft%' THEN 0
                         WHEN bl.provider ILIKE '%espn%' THEN 1
                         ELSE 2 END
            ) AS rn
        FROM nba.betting_lines bl
        INNER JOIN nba.games g ON bl.game_id = g.game_id
        WHERE g.season >= {int(min_season)}
          AND g.game_type = 'regular_season'
    )
    SELECT game_id, close_spread, close_total, close_home_moneyline, close_away_moneyline
    FROM ranked WHERE rn = 1
    """
    lines_df = con.execute(lines_q).df()

    # Quarter-by-quarter / half / OT scoring from game_events (2025-2027 verified games)
    quarters_q = """
    WITH per_period AS (
        SELECT
            ge.game_id,
            ge.season,
            ge.period,
            MAX(COALESCE(ge.home_score, 0)) AS h_end,
            MAX(COALESCE(ge.away_score, 0)) AS a_end
        FROM nba.game_events ge
        INNER JOIN nba.games g ON ge.game_id = g.game_id
        WHERE g.game_type = 'regular_season'
          AND ge.season >= 2025
          AND ge.matches_box_score = true
        GROUP BY ge.game_id, ge.season, ge.period
    ),
    piv AS (
        SELECT
            game_id,
            season,
            MAX(CASE WHEN period = 1 THEN h_end + a_end END) AS c1,
            MAX(CASE WHEN period = 2 THEN h_end + a_end END) AS c2,
            MAX(CASE WHEN period = 3 THEN h_end + a_end END) AS c3,
            MAX(CASE WHEN period = 4 THEN h_end + a_end END) AS c4,
            MAX(h_end + a_end) AS c_final,
            MAX(period) AS max_period
        FROM per_period
        GROUP BY game_id, season
    )
    SELECT
        game_id,
        season,
        c1 AS q1_total,
        c2 - c1 AS q2_total,
        c3 - c2 AS q3_total,
        c4 - c3 AS q4_total,
        c2 AS h1_total,
        c4 - c2 AS h2_reg_total,
        c4 AS reg_total,
        c_final AS full_total,
        c_final - c4 AS ot_pts,
        CASE WHEN max_period > 4 THEN 1 ELSE 0 END AS is_ot
    FROM piv
    WHERE c1 IS NOT NULL AND c2 IS NOT NULL AND c3 IS NOT NULL AND c4 IS NOT NULL
      AND c1 > 0 AND c2 > c1 AND c3 > c2 AND c4 > c3
    """
    quarters_df = con.execute(quarters_q).df()
    con.close()
    return lines_df, quarters_df


def _metric_block(actual: pd.Series, pred: pd.Series) -> dict[str, float]:
    err = actual.to_numpy(dtype=float) - pred.to_numpy(dtype=float)
    ae = np.abs(err)
    return {
        "n": int(len(err)),
        "mae": round(float(ae.mean()), 3),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
        "sd": round(float(err.std(ddof=1)), 2),
        "mean_err": round(float(err.mean()), 2),
        "q70_hw": round(float(np.quantile(ae, 0.70)), 2),
    }


def run_multi_market_stats(
    hist_csv: Path = REAL_GAMES_CSV,
    out_json: Path = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Run all 4 real-data statistical transfer studies and persist JSON summary."""
    df = pd.read_csv(hist_csv)
    df["date"] = pd.to_datetime(df["date"])
    df["game_id"] = df["game_id"].astype(str).str.strip().str.zfill(10)

    lines_df, quarters_df = _fetch_duckdb_extras(min_season=2024)
    lines_df["game_id"] = lines_df["game_id"].astype(str).str.strip().str.zfill(10)
    quarters_df["game_id"] = quarters_df["game_id"].astype(str).str.strip().str.zfill(10)

    feat = build_feature_matrix(df).sort_values(["date", "game_id"]).reset_index(drop=True)
    feat["game_id"] = feat["game_id"].astype(str).str.strip().str.zfill(10)
    drop_cols = [c for c in ("close_total", "open_total", "close_spread_abs") if c in feat.columns]
    m = feat.drop(columns=drop_cols).merge(
        lines_df.rename(columns={"close_total": "duck_close_total"}),
        on="game_id",
        how="inner",
    ).dropna(subset=["home_pts", "away_pts", "duck_close_total", "close_spread"]).copy()
    m = m.sort_values(["date", "game_id"]).reset_index(drop=True)

    # Targets & market implied benchmarks
    m["home_win"] = (m["home_pts"] > m["away_pts"]).astype(int)
    m["margin"] = m["home_pts"] - m["away_pts"]
    m["mkt_margin"] = -m["close_spread"].astype(float)
    m["mkt_home_pts"] = (m["duck_close_total"].astype(float) - m["close_spread"].astype(float)) / 2.0
    m["mkt_away_pts"] = (m["duck_close_total"].astype(float) + m["close_spread"].astype(float)) / 2.0

    # De-vigged market home win probability from close moneyline
    p_h_raw = m["close_home_moneyline"].apply(_american_to_implied_prob)
    p_a_raw = m["close_away_moneyline"].apply(_american_to_implied_prob)
    m["mkt_home_prob"] = np.where(
        p_h_raw.notna() & p_a_raw.notna(),
        p_h_raw / (p_h_raw + p_a_raw),
        np.nan,
    )

    # Extra team net rating features
    m["home_net_10"] = m["home_off_rtg_ewm10"] - m["home_def_rtg_ewm10"]
    m["away_net_10"] = m["away_off_rtg_ewm10"] - m["away_def_rtg_ewm10"]
    m["net_diff_10"] = m["home_net_10"] - m["away_net_10"]
    m["home_net_5"] = m["home_off_rtg_ewm5"] - m["home_def_rtg_ewm5"]
    m["away_net_5"] = m["away_off_rtg_ewm5"] - m["away_def_rtg_ewm5"]
    m["net_diff_5"] = m["home_net_5"] - m["away_net_5"]
    feat_cols = list(MODEL_FEATURE_COLUMNS) + [
        "home_net_10", "away_net_10", "net_diff_10",
        "home_net_5", "away_net_5", "net_diff_5",
    ]

    # 5-fold chronological OOF
    tscv = TimeSeriesSplit(n_splits=5)
    n = len(m)
    p_home = np.full(n, np.nan)
    p_away = np.full(n, np.nan)
    p_margin = np.full(n, np.nan)
    p_win = np.full(n, np.nan)

    for tr, va in tscv.split(m):
        tr_df, va_df = m.iloc[tr], m.iloc[va]
        med = tr_df[feat_cols].median()
        Xtr = tr_df[feat_cols].fillna(med).to_numpy(dtype=float)
        Xva = va_df[feat_cols].fillna(med).to_numpy(dtype=float)
        mu_s = Xtr.mean(axis=0)
        sd_s = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
        Xtr_s, Xva_s = (Xtr - mu_s) / sd_s, (Xva - mu_s) / sd_s

        p_home[va] = Ridge(alpha=120.0).fit(Xtr_s, tr_df["home_pts"].to_numpy()).predict(Xva_s)
        p_away[va] = Ridge(alpha=120.0).fit(Xtr_s, tr_df["away_pts"].to_numpy()).predict(Xva_s)
        p_margin[va] = Ridge(alpha=150.0).fit(Xtr_s, tr_df["margin"].to_numpy()).predict(Xva_s)
        p_win[va] = LogisticRegression(C=0.2, max_iter=500).fit(
            Xtr_s, tr_df["home_win"].to_numpy()
        ).predict_proba(Xva_s)[:, 1]

    mv = m.iloc[~np.isnan(p_home)].copy()
    mv["p_home"] = p_home[~np.isnan(p_home)]
    mv["p_away"] = p_away[~np.isnan(p_away)]
    mv["p_margin"] = p_margin[~np.isnan(p_margin)]
    mv["p_win"] = p_win[~np.isnan(p_win)]

    # 1. Team Totals
    team_totals = {
        "home_stat": _metric_block(mv["home_pts"], mv["p_home"]),
        "home_market": _metric_block(mv["home_pts"], mv["mkt_home_pts"]),
        "away_stat": _metric_block(mv["away_pts"], mv["p_away"]),
        "away_market": _metric_block(mv["away_pts"], mv["mkt_away_pts"]),
        "sum_stat": _metric_block(mv["home_pts"] + mv["away_pts"], mv["p_home"] + mv["p_away"]),
        "sum_market": _metric_block(mv["home_pts"] + mv["away_pts"], mv["duck_close_total"]),
    }

    # 2. Spread & Win Probability
    ml_v = mv.dropna(subset=["mkt_home_prob"]).copy()
    calib_bins = [0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0]
    ml_v["mkt_bin"] = pd.cut(ml_v["mkt_home_prob"], bins=calib_bins)
    ml_calib = []
    for b, g in ml_v.groupby("mkt_bin", observed=False):
        if len(g) == 0:
            continue
        ml_calib.append({
            "bin": str(b),
            "n": int(len(g)),
            "mkt_prob_mean": round(float(g["mkt_home_prob"].mean() * 100), 1),
            "actual_win_rate": round(float(g["home_win"].mean() * 100), 1),
        })

    # Blended win prob check (0.85 market + 0.15 stat)
    p_blend = 0.85 * ml_v["mkt_home_prob"] + 0.15 * ml_v["p_win"]
    spread_ml = {
        "margin_stat": _metric_block(mv["margin"], mv["p_margin"]),
        "margin_market": _metric_block(mv["margin"], mv["mkt_margin"]),
        "home_win_rate": round(float(mv["home_win"].mean() * 100), 2),
        "winner_acc_stat": round(float(((mv["p_margin"] > 0) == (mv["margin"] > 0)).mean() * 100), 2),
        "winner_acc_market": round(float(((mv["mkt_margin"] > 0) == (mv["margin"] > 0)).mean() * 100), 2),
        "prob_stat": {
            "n": int(len(mv)),
            "brier": round(float(brier_score_loss(mv["home_win"], mv["p_win"])), 4),
            "logloss": round(float(log_loss(mv["home_win"], mv["p_win"])), 4),
            "auc": round(float(roc_auc_score(mv["home_win"], mv["p_win"])), 4),
            "acc": round(float(((mv["p_win"] >= 0.5) == (mv["home_win"] == 1)).mean() * 100), 2),
        },
        "prob_market": {
            "n": int(len(ml_v)),
            "brier": round(float(brier_score_loss(ml_v["home_win"], ml_v["mkt_home_prob"])), 4),
            "logloss": round(float(log_loss(ml_v["home_win"], ml_v["mkt_home_prob"])), 4),
            "auc": round(float(roc_auc_score(ml_v["home_win"], ml_v["mkt_home_prob"])), 4),
            "acc": round(float(((ml_v["mkt_home_prob"] >= 0.5) == (ml_v["home_win"] == 1)).mean() * 100), 2),
        },
        "prob_blend_85_15": {
            "n": int(len(ml_v)),
            "brier": round(float(brier_score_loss(ml_v["home_win"], p_blend)), 4),
            "logloss": round(float(log_loss(ml_v["home_win"], p_blend)), 4),
            "auc": round(float(roc_auc_score(ml_v["home_win"], p_blend)), 4),
        },
        "market_calibration": ml_calib,
    }

    # 3. Quarter / Half total distributions
    period_stats = []
    for col, label in [
        ("q1_total", "Q1 (第一节)"),
        ("q2_total", "Q2 (第二节)"),
        ("q3_total", "Q3 (第三节)"),
        ("q4_total", "Q4 (第四节常规)"),
        ("h1_total", "1H (上半场)"),
        ("h2_reg_total", "2H (下半场常规)"),
        ("reg_total", "48分钟常规全场"),
        ("full_total", "全场(含加时)"),
    ]:
        s = quarters_df[col].dropna().astype(float)
        mu = float(s.mean())
        sd = float(s.std(ddof=1))
        period_stats.append({
            "period": label,
            "n": int(len(s)),
            "mean": round(mu, 2),
            "sd": round(sd, 2),
            "q70_hw": round(float(np.quantile(np.abs(s - mu), 0.70)), 2),
            "cv_pct": round(sd / mu * 100, 2),
            "skew": round(float(skew(s)), 3),
            "excess_kurtosis": round(float(kurtosis(s, fisher=True)), 3),
        })

    # 4. OT / Close-Game incidence (2025-2027 joined with closing spread & features)
    ot_m = quarters_df[["game_id", "season", "is_ot", "ot_pts"]].merge(
        m[["game_id", "close_spread", "duck_close_total", "expected_pace_10", "combined_3par_10", "any_b2b"]],
        on="game_id",
        how="inner",
    )
    ot_m["abs_spread"] = ot_m["close_spread"].abs()
    ot_bins = [-0.1, 2.5, 5.5, 8.5, 12.5, 100.0]
    ot_labels = ["0–2.5 (极焦灼)", "3.0–5.5 (小分差)", "6.0–8.5 (中分差)", "9.0–12.5 (大让分)", "13+ (悬殊盘)"]
    ot_m["sp_tier"] = pd.cut(ot_m["abs_spread"], bins=ot_bins, labels=ot_labels)
    ot_by_spread = []
    for t, g in ot_m.groupby("sp_tier", observed=False):
        if len(g) == 0:
            continue
        ot_by_spread.append({
            "spread_tier": str(t),
            "n": int(len(g)),
            "ot_games": int(g["is_ot"].sum()),
            "ot_rate_pct": round(float(g["is_ot"].mean() * 100), 2),
        })

    # OT simple baseline by spread + pace + 3par
    ot_pts_only = ot_m[ot_m["is_ot"] == 1]["ot_pts"].astype(float)
    ot_by_total = []
    for t, g in ot_m.groupby(pd.cut(ot_m["duck_close_total"], [0, 218, 226, 234, 300], labels=["<=218", "218.5-226", "226.5-234", ">234"]), observed=False):
        if len(g) == 0:
            continue
        ot_by_total.append({
            "total_tier": str(t),
            "n": int(len(g)),
            "ot_rate_pct": round(float(g["is_ot"].mean() * 100), 2),
        })

    summary = {
        "stats_only_mode": True,
        "oof_games": int(len(mv)),
        "quarters_games": int(len(quarters_df)),
        "ot_games_total": int(ot_m["is_ot"].sum()),
        "ot_rate_pct": round(float(ot_m["is_ot"].mean() * 100), 2),
        "ot_extra_pts_mean": round(float(ot_pts_only.mean()), 2) if len(ot_pts_only) else 0.0,
        "ot_extra_pts_sd": round(float(ot_pts_only.std(ddof=1)), 2) if len(ot_pts_only) > 1 else 0.0,
        "team_totals": team_totals,
        "spread_and_moneyline": spread_ml,
        "period_distributions": period_stats,
        "ot_by_spread": ot_by_spread,
        "ot_by_total_tier": ot_by_total,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_multi_market_stats()
    print(json.dumps(res, ensure_ascii=False, indent=2))
