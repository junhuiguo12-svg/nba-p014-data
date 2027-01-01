"""NCAA Men's Basketball (NCAAM) scoring factor discovery & ML model backtest.

Strictly leakage-free (pure-statistics mode only):
  - Daily prior-day Bart Torvik ratings (ASOF JOIN game_date - 1 day)
  - Strictly shifted per-team boxscore EWMA features (span=5, 10, 20) from team_box
  - Evaluates correlations vs actual_total (n~13k) and vs (actual_total - close_total) (n~2k)
  - Benchmarks Torvik Ridge vs Factor Ridge vs LightGBM vs Ensemble on 5-fold TimeSeriesSplit OOF
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

NCAAM_DUCKDB_URL = "https://basketball-data.billmill.org/ncaam/ncaam.duckdb"
DEFAULT_OUT_JSON = Path("reports/ncaam_factor_report.json")


def _load_raw_data(min_season: int = 2025) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = duckdb.connect(":memory:")
    con.execute("LOAD httpfs;")
    con.execute(f"ATTACH '{NCAAM_DUCKDB_URL}' AS ncaam (READ_ONLY);")

    games_q = f"""
    WITH ts AS (
        SELECT season, team_id, torvik_team
        FROM ncaam.team_seasons
        WHERE season >= {min_season} AND is_d1 = true AND torvik_team IS NOT NULL
    ),
    bl AS (
        SELECT
            game_id, close_total, open_total, ABS(close_spread) AS close_spread_abs,
            ROW_NUMBER() OVER (
                PARTITION BY game_id
                ORDER BY CASE WHEN close_total IS NOT NULL THEN 0 ELSE 1 END,
                         CASE WHEN provider ILIKE '%draft%' THEN 0 ELSE 1 END
            ) AS rn
        FROM ncaam.betting_lines
    ),
    g AS (
        SELECT
            gm.game_id, gm.season, gm.game_date,
            gm.home_team_id, gm.away_team_id,
            gm.home_pts, gm.away_pts,
            (gm.home_pts + gm.away_pts) AS actual_total,
            CAST(COALESCE(gm.neutral_site, false) AS INT) AS neutral_site,
            CAST(COALESCE(gm.conference_game, false) AS INT) AS conference_game,
            th.torvik_team AS home_torvik, ta.torvik_team AS away_torvik,
            b.close_total, b.open_total, b.close_spread_abs
        FROM ncaam.games gm
        INNER JOIN ts th ON gm.season = th.season AND gm.home_team_id = th.team_id
        INNER JOIN ts ta ON gm.season = ta.season AND gm.away_team_id = ta.team_id
        LEFT JOIN bl b ON gm.game_id = b.game_id AND b.rn = 1
        WHERE gm.season >= {min_season} AND gm.season_type = 'regular_season'
          AND gm.home_pts IS NOT NULL AND gm.away_pts IS NOT NULL
          AND (gm.home_pts + gm.away_pts) BETWEEN 85 AND 230
    ),
    tv AS (
        SELECT season, date, team, adj_oe, adj_de, adj_tempo, barthag, sos
        FROM ncaam.torvik_ratings_daily
        WHERE season >= {min_season}
          AND adj_oe IS NOT NULL AND adj_de IS NOT NULL AND adj_tempo IS NOT NULL
    ),
    hj AS (
        SELECT
            g.*,
            tvh.adj_oe AS home_adj_oe, tvh.adj_de AS home_adj_de,
            tvh.adj_tempo AS home_adj_tempo, tvh.barthag AS home_barthag,
            tvh.sos AS home_sos
        FROM g
        ASOF LEFT JOIN tv tvh
          ON g.season = tvh.season AND g.home_torvik = tvh.team AND (g.game_date - INTERVAL 1 DAY) >= tvh.date
    )
    SELECT
        hj.*,
        tva.adj_oe AS away_adj_oe, tva.adj_de AS away_adj_de,
        tva.adj_tempo AS away_adj_tempo, tva.barthag AS away_barthag,
        tva.sos AS away_sos
    FROM hj
    ASOF LEFT JOIN tv tva
      ON hj.season = tva.season AND hj.away_torvik = tva.team AND (hj.game_date - INTERVAL 1 DAY) >= tva.date
    WHERE hj.home_adj_oe IS NOT NULL AND tva.adj_oe IS NOT NULL
    ORDER BY hj.game_date, hj.game_id
    """
    games_df = con.execute(games_q).df()

    box_q = f"""
    SELECT
        season, game_id, team_id, opp_team_id, game_date, home,
        pts, opp_pts, fga, fgm, fg3a, fg3m, fta, ftm,
        oreb, dreb, tov, pf, fast_break_pts, pts_off_tov, pts_paint
    FROM ncaam.team_box
    WHERE season >= {min_season}
      AND season_type = 'regular_season'
      AND fga IS NOT NULL AND fga > 0
    ORDER BY team_id, game_date, game_id
    """
    box_df = con.execute(box_q).df()
    con.close()
    return games_df, box_df


def _build_shifted_box_features(box_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly shifted (zero-leakage) per-team boxscore EWMA features."""
    b = box_df.copy()
    b["game_date"] = pd.to_datetime(b["game_date"])
    b = b.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)

    # Exact NCAA possession estimate
    poss = (b["fga"] - b["oreb"] + b["tov"] + 0.475 * b["fta"]).clip(lower=45.0)
    b["poss"] = poss
    b["off_eff"] = (b["pts"] / poss) * 100.0
    b["def_eff"] = (b["opp_pts"] / poss) * 100.0
    b["game_tot_pts"] = b["pts"] + b["opp_pts"]
    b["fg3a_rate"] = b["fg3a"] / b["fga"].clip(lower=1)
    b["fg3_pct"] = np.where(b["fg3a"] > 0, b["fg3m"] / b["fg3a"].clip(lower=1), np.nan)
    b["efg_pct"] = (b["fgm"] + 0.5 * b["fg3m"]) / b["fga"].clip(lower=1)
    b["ft_rate"] = b["fta"] / b["fga"].clip(lower=1)
    b["ft_pct"] = np.where(b["fta"] > 0, b["ftm"] / b["fta"].clip(lower=1), np.nan)
    b["oreb_rate"] = b["oreb"] / poss
    b["tov_rate"] = b["tov"] / poss
    b["pf_rate"] = b["pf"] / poss
    b["fb_rate"] = (b["fast_break_pts"] / poss) * 100.0
    b["paint_rate"] = (b["pts_paint"] / poss) * 100.0

    # Rest days & Back-to-Back
    prev_dt = b.groupby("team_id")["game_date"].shift(1)
    rest = (b["game_date"] - prev_dt).dt.days.fillna(5.0).clip(lower=1.0, upper=10.0)
    b["rest_days"] = rest
    b["is_b2b"] = (rest == 1.0).astype(int)

    raw_metrics = [
        "poss", "off_eff", "def_eff", "game_tot_pts",
        "fg3a_rate", "fg3_pct", "efg_pct", "ft_rate", "ft_pct",
        "oreb_rate", "tov_rate", "pf_rate", "fb_rate", "paint_rate",
    ]
    out = b[["game_id", "team_id", "rest_days", "is_b2b"]].copy()
    for col in raw_metrics:
        shifted = b.groupby("team_id")[col].shift(1)
        ewm10 = shifted.groupby(b["team_id"]).transform(lambda s: s.ewm(span=10, min_periods=2).mean())
        ewm5 = shifted.groupby(b["team_id"]).transform(lambda s: s.ewm(span=5, min_periods=2).mean())
        out[f"{col}_ewm10"] = ewm10
        if col in ("poss", "fg3_pct", "efg_pct", "game_tot_pts"):
            out[f"{col}_ewm5"] = ewm5
    # 3P% hot streak (ewm5 - ewm10) to test mean-reversion
    out["fg3_streak"] = out["fg3_pct_ewm5"] - out["fg3_pct_ewm10"]
    return out


def _assemble_dataset(games_df: pd.DataFrame, box_feat: pd.DataFrame) -> pd.DataFrame:
    df = games_df.copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    h_f = box_feat.add_prefix("h_").rename(columns={"h_game_id": "game_id", "h_team_id": "home_team_id"})
    a_f = box_feat.add_prefix("a_").rename(columns={"a_game_id": "game_id", "a_team_id": "away_team_id"})

    m = df.merge(h_f, on=["game_id", "home_team_id"], how="left")
    m = m.merge(a_f, on=["game_id", "away_team_id"], how="left")

    # Combined matchup-level Torvik features
    m["tv_exp_tempo"] = (m["home_adj_tempo"] + m["away_adj_tempo"]) / 2.0
    m["tv_oe_sum"] = m["home_adj_oe"] + m["away_adj_oe"]
    m["tv_de_sum"] = m["home_adj_de"] + m["away_adj_de"]
    h_eff = m["home_adj_oe"] + m["away_adj_de"] - 106.0
    a_eff = m["away_adj_oe"] + m["home_adj_de"] - 106.0
    m["tv_proj_total"] = m["tv_exp_tempo"] * (h_eff + a_eff) / 100.0
    m["tv_barthag_gap"] = (m["home_barthag"] - m["away_barthag"]).abs()
    m["tv_sos_avg"] = (m["home_sos"] + m["away_sos"]) / 2.0

    # Combined matchup-level strictly shifted boxscore features
    m["box_exp_poss10"] = (m["h_poss_ewm10"] + m["a_poss_ewm10"]) / 2.0
    m["box_exp_poss5"] = (m["h_poss_ewm5"] + m["a_poss_ewm5"]) / 2.0
    m["box_avg_tot10"] = (m["h_game_tot_pts_ewm10"] + m["a_game_tot_pts_ewm10"]) / 2.0
    m["box_avg_tot5"] = (m["h_game_tot_pts_ewm5"] + m["a_game_tot_pts_ewm5"]) / 2.0
    m["box_off_eff10"] = (m["h_off_eff_ewm10"] + m["a_off_eff_ewm10"]) / 2.0
    m["box_def_eff10"] = (m["h_def_eff_ewm10"] + m["a_def_eff_ewm10"]) / 2.0
    m["box_efg10"] = (m["h_efg_pct_ewm10"] + m["a_efg_pct_ewm10"]) / 2.0
    m["box_fg3a_rate10"] = (m["h_fg3a_rate_ewm10"] + m["a_fg3a_rate_ewm10"]) / 2.0
    m["box_fg3_pct10"] = (m["h_fg3_pct_ewm10"] + m["a_fg3_pct_ewm10"]) / 2.0
    m["box_fg3_streak"] = (m["h_fg3_streak"] + m["a_fg3_streak"]) / 2.0
    m["box_ft_rate10"] = (m["h_ft_rate_ewm10"] + m["a_ft_rate_ewm10"]) / 2.0
    m["box_ft_pct10"] = (m["h_ft_pct_ewm10"] + m["a_ft_pct_ewm10"]) / 2.0
    m["box_oreb_rate10"] = (m["h_oreb_rate_ewm10"] + m["a_oreb_rate_ewm10"]) / 2.0
    m["box_tov_rate10"] = (m["h_tov_rate_ewm10"] + m["a_tov_rate_ewm10"]) / 2.0
    m["box_pf_rate10"] = (m["h_pf_rate_ewm10"] + m["a_pf_rate_ewm10"]) / 2.0
    m["box_fb_rate10"] = (m["h_fb_rate_ewm10"] + m["a_fb_rate_ewm10"]) / 2.0
    m["box_paint_rate10"] = (m["h_paint_rate_ewm10"] + m["a_paint_rate_ewm10"]) / 2.0
    m["box_any_b2b"] = ((m["h_is_b2b"] == 1) | (m["a_is_b2b"] == 1)).astype(int)
    m["box_rest_avg"] = (m["h_rest_days"] + m["a_rest_days"]) / 2.0
    m["month_idx"] = m["game_date"].dt.month
    m["is_conf"] = m["conference_game"].astype(int)
    m["is_neutral"] = m["neutral_site"].astype(int)

    # Sort strictly chronologically for TimeSeriesSplit
    return m.sort_values(["game_date", "game_id"]).reset_index(drop=True)


TORVIK_BASE_COLS = [
    "tv_exp_tempo", "home_adj_oe", "home_adj_de", "away_adj_oe", "away_adj_de",
    "tv_proj_total", "tv_barthag_gap", "is_neutral", "is_conf",
]

FACTOR_ALL_COLS = [
    # Torvik tempo-adjusted ratings
    "tv_exp_tempo", "tv_oe_sum", "tv_de_sum", "tv_proj_total", "tv_barthag_gap", "tv_sos_avg",
    # Shifted boxscore pace & scoring history
    "box_exp_poss10", "box_exp_poss5", "box_avg_tot10", "box_avg_tot5",
    "box_off_eff10", "box_def_eff10",
    # Four Factors + Shooting profile + Regression
    "box_efg10", "box_fg3a_rate10", "box_fg3_pct10", "box_fg3_streak",
    "box_ft_rate10", "box_ft_pct10", "box_oreb_rate10", "box_tov_rate10",
    # Fouls, transition, paint scoring
    "box_pf_rate10", "box_fb_rate10", "box_paint_rate10",
    # Schedule & context
    "box_any_b2b", "box_rest_avg", "is_neutral", "is_conf", "month_idx",
]

FACTOR_LABELS = {
    "tv_proj_total": "Torvik 综合预测总分",
    "tv_exp_tempo": "Torvik 预期回合节奏",
    "tv_oe_sum": "Torvik 双方进攻效率之和",
    "tv_de_sum": "Torvik 双方防守效率之和",
    "tv_barthag_gap": "双方实力悬殊度 (|Barthag差|)",
    "tv_sos_avg": "赛程强度均值 (SOS)",
    "box_exp_poss10": "近10场实测回合数",
    "box_exp_poss5": "近5场实测回合数",
    "box_avg_tot10": "近10场场均总分",
    "box_avg_tot5": "近5场场均总分",
    "box_off_eff10": "近10场进攻效率 (Pts/100)",
    "box_def_eff10": "近10场失分效率 (Pts/100)",
    "box_efg10": "近10场有效命中率 (eFG%)",
    "box_fg3a_rate10": "近10场三分出手占比 (3PAr)",
    "box_fg3_pct10": "近10场三分命中率 (3P%)",
    "box_fg3_streak": "近期三分手感热冷 (EWMA5−10)",
    "box_ft_rate10": "近10场罚球率 (FTr)",
    "box_ft_pct10": "近10场罚球命中率 (FT%)",
    "box_oreb_rate10": "近10场前场篮板率 (OReb%)",
    "box_tov_rate10": "近10场失误率 (TOV%)",
    "box_pf_rate10": "近10场犯规率 (PF/Poss)",
    "box_fb_rate10": "近10场快攻得分 (FB/100)",
    "box_paint_rate10": "近10场内线得分 (Paint/100)",
    "box_any_b2b": "背靠背 (任意一队 B2B)",
    "box_rest_avg": "双方平均休息天数",
    "is_neutral": "中立场地",
    "is_conf": "联盟内比赛",
    "month_idx": "月份趋势 (Nov–Apr)",
}


def _eval_preds(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    ae = np.abs(err)
    return {
        "n": int(len(err)),
        "mae": round(float(ae.mean()), 3),
        "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
        "sd": round(float(err.std(ddof=1)), 2),
        "mean_err": round(float(err.mean()), 2),
        "q70_hw": round(float(np.quantile(ae, 0.70)), 2),
    }


def _eval_ou_vs_close(sub: pd.DataFrame, pred_col: str) -> dict[str, Any]:
    s = sub.dropna(subset=[pred_col, "close_total"]).copy()
    s = s[s["actual_total"] != s["close_total"]].copy()
    diff = s[pred_col] - s["close_total"]
    actual_over = (s["actual_total"] > s["close_total"]).astype(int)
    pred_over = (diff > 0).astype(int)
    err_sd = float((s["actual_total"] - s[pred_col]).std(ddof=1))
    scale = err_sd * math.sqrt(4.0 / 6.0)
    p_over = student_t.sf((s["close_total"] - s[pred_col]) / scale, df=6.0)
    acc_all = float((pred_over == actual_over).mean() * 100)
    big = s[diff.abs() >= 6.0]
    acc_big6 = float(((diff.loc[big.index] > 0) == (actual_over.loc[big.index] == 1)).mean() * 100) if len(big) else None
    return {
        "n": int(len(s)),
        "ou_acc_pct": round(acc_all, 2),
        "ou_acc_diff6_pct": round(acc_big6, 2) if acc_big6 is not None else None,
        "n_diff6": int(len(big)),
        "auc": round(float(roc_auc_score(actual_over, p_over)), 4),
        "brier": round(float(brier_score_loss(actual_over, p_over)), 4),
        "corr_with_resid": round(float(diff.corr(s["actual_total"] - s["close_total"])), 4),
    }


def run_ncaam_factor_study(out_json: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    games_df, box_df = _load_raw_data(min_season=2025)
    box_feat = _build_shifted_box_features(box_df)
    df = _assemble_dataset(games_df, box_feat)

    # Require shifted boxscore features to be populated (skip team's first ~2 games)
    valid_df = df.dropna(subset=["tv_proj_total", "box_exp_poss10", "box_efg10", "box_pf_rate10"]).reset_index(drop=True)

    # 1. Factor discovery: univariate r vs actual_total, standardized multivariate beta, and r vs (actual - close)
    X_all_raw = valid_df[FACTOR_ALL_COLS].copy()
    med_all = X_all_raw.median()
    X_imp = X_all_raw.fillna(med_all).to_numpy(dtype=float)
    mu_a = X_imp.mean(axis=0)
    sd_a = np.where(X_imp.std(axis=0) > 1e-8, X_imp.std(axis=0), 1.0)
    X_std = (X_imp - mu_a) / sd_a
    y_all = valid_df["actual_total"].to_numpy(dtype=float)
    multi_reg = Ridge(alpha=50.0).fit(X_std, y_all)

    mkt_sub = valid_df.dropna(subset=["close_total"]).copy()
    mkt_sub["resid_close"] = mkt_sub["actual_total"] - mkt_sub["close_total"]

    factors_table = []
    for idx, col in enumerate(FACTOR_ALL_COLS):
        s = valid_df[col].fillna(med_all[col]).astype(float)
        r_tot = float(s.corr(valid_df["actual_total"]))
        sm = mkt_sub[col].fillna(med_all[col]).astype(float)
        r_res = float(sm.corr(mkt_sub["resid_close"])) if len(mkt_sub) > 50 else 0.0
        factors_table.append({
            "feature": col,
            "label": FACTOR_LABELS.get(col, col),
            "corr_total": round(r_tot, 4),
            "r2_total_pct": round((r_tot ** 2) * 100, 2),
            "std_beta_pts": round(float(multi_reg.coef_[idx]), 3),
            "corr_mkt_resid": round(r_res, 4),
        })
    factors_table.sort(key=lambda x: abs(x["corr_total"]), reverse=True)

    # 2. Strictly chronological 5-fold TimeSeriesSplit OOF backtest
    tscv = TimeSeriesSplit(n_splits=5)
    n = len(valid_df)
    p_base = np.full(n, np.nan)
    p_ridge = np.full(n, np.nan)
    p_lgb = np.full(n, np.nan)

    for tr, va in tscv.split(valid_df):
        tr_df, va_df = valid_df.iloc[tr], valid_df.iloc[va]
        y_tr = tr_df["actual_total"].to_numpy(dtype=float)

        # Baseline Torvik-only Ridge
        tb_med = tr_df[TORVIK_BASE_COLS].median()
        Xb_tr = tr_df[TORVIK_BASE_COLS].fillna(tb_med).to_numpy(dtype=float)
        Xb_va = va_df[TORVIK_BASE_COLS].fillna(tb_med).to_numpy(dtype=float)
        mb, sb = Xb_tr.mean(0), np.where(Xb_tr.std(0) > 1e-8, Xb_tr.std(0), 1.0)
        p_base[va] = Ridge(alpha=50.0).fit((Xb_tr - mb) / sb, y_tr).predict((Xb_va - mb) / sb)

        # Upgraded Factor Ridge
        f_med = tr_df[FACTOR_ALL_COLS].median()
        Xf_tr = tr_df[FACTOR_ALL_COLS].fillna(f_med).to_numpy(dtype=float)
        Xf_va = va_df[FACTOR_ALL_COLS].fillna(f_med).to_numpy(dtype=float)
        mf, sf = Xf_tr.mean(0), np.where(Xf_tr.std(0) > 1e-8, Xf_tr.std(0), 1.0)
        p_ridge[va] = Ridge(alpha=150.0).fit((Xf_tr - mf) / sf, y_tr).predict((Xf_va - mf) / sf)

        # Upgraded LightGBM (regularized against overfitting)
        lgb = LGBMRegressor(
            n_estimators=220,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=60,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=5.0,
            reg_lambda=10.0,
            random_state=42,
            verbose=-1,
        )
        lgb.fit(tr_df[FACTOR_ALL_COLS].fillna(f_med), y_tr)
        p_lgb[va] = lgb.predict(va_df[FACTOR_ALL_COLS].fillna(f_med))

    ov = valid_df.iloc[~np.isnan(p_base)].copy()
    ov["p_base"] = p_base[~np.isnan(p_base)]
    ov["p_ridge"] = p_ridge[~np.isnan(p_ridge)]
    ov["p_lgb"] = p_lgb[~np.isnan(p_lgb)]
    # Check ensemble weights
    best_w, best_mae = 0.0, 999.0
    for w_lgb in [0.0, 0.15, 0.25, 0.35, 0.50]:
        pe = (1.0 - w_lgb) * ov["p_ridge"] + w_lgb * ov["p_lgb"]
        mae_w = float(np.abs(ov["actual_total"] - pe).mean())
        if mae_w < best_mae:
            best_mae, best_w = mae_w, w_lgb
    ov["p_ens"] = (1.0 - best_w) * ov["p_ridge"] + best_w * ov["p_lgb"]

    oof_models = {
        "torvik_baseline_ridge": _eval_preds(ov["actual_total"], ov["p_base"]),
        "factor_ridge": _eval_preds(ov["actual_total"], ov["p_ridge"]),
        "factor_lightgbm": _eval_preds(ov["actual_total"], ov["p_lgb"]),
        f"ensemble_ridge_lgb_{int((1-best_w)*100)}_{int(best_w*100)}": _eval_preds(ov["actual_total"], ov["p_ens"]),
    }

    # 3. Compare vs 2027 real closing lines + test conservative Residual Model
    ov_mkt = ov.dropna(subset=["close_total"]).copy().sort_values(["game_date", "game_id"]).reset_index(drop=True)
    ov_mkt["p_blend_80_20"] = 0.80 * ov_mkt["close_total"] + 0.20 * ov_mkt["p_ens"]

    # Market residual model (predict actual - close strictly chronologically on 2027 lines)
    resid_pred = np.full(len(ov_mkt), np.nan)
    tscv_m = TimeSeriesSplit(n_splits=4)
    for tr, va in tscv_m.split(ov_mkt):
        tr_m, va_m = ov_mkt.iloc[tr], ov_mkt.iloc[va]
        med_m = tr_m[FACTOR_ALL_COLS].median()
        Xm_tr = tr_m[FACTOR_ALL_COLS].fillna(med_m).to_numpy(float)
        Xm_va = va_m[FACTOR_ALL_COLS].fillna(med_m).to_numpy(float)
        mm, sm = Xm_tr.mean(0), np.where(Xm_tr.std(0) > 1e-8, Xm_tr.std(0), 1.0)
        y_res = (tr_m["actual_total"] - tr_m["close_total"]).to_numpy(float)
        r_adj = Ridge(alpha=500.0).fit((Xm_tr - mm) / sm, y_res).predict((Xm_va - mm) / sm)
        resid_pred[va] = va_m["close_total"].to_numpy(float) + np.clip(r_adj, -4.0, 4.0)
    ov_mkt["p_resid"] = resid_pred

    mkt_compare = {
        "close_baseline": _eval_preds(ov_mkt["actual_total"], ov_mkt["close_total"]),
        "torvik_baseline_ridge": _eval_preds(ov_mkt["actual_total"], ov_mkt["p_base"]),
        "factor_ensemble": _eval_preds(ov_mkt["actual_total"], ov_mkt["p_ens"]),
        "blend_80_close_20_ensemble": _eval_preds(ov_mkt["actual_total"], ov_mkt["p_blend_80_20"]),
        "residual_model": _eval_preds(
            ov_mkt.dropna(subset=["p_resid"])["actual_total"],
            ov_mkt.dropna(subset=["p_resid"])["p_resid"],
        ),
    }

    ou_compare = {
        "torvik_baseline_ridge": _eval_ou_vs_close(ov_mkt, "p_base"),
        "factor_ridge": _eval_ou_vs_close(ov_mkt, "p_ridge"),
        "factor_lightgbm": _eval_ou_vs_close(ov_mkt, "p_lgb"),
        "factor_ensemble": _eval_ou_vs_close(ov_mkt, "p_ens"),
        "residual_model": _eval_ou_vs_close(ov_mkt, "p_resid"),
    }

    # 4. Regime q70 half-widths on 2027 close-anchored ensemble
    ov_mkt["ae_80"] = (ov_mkt["actual_total"] - ov_mkt["p_blend_80_20"]).abs()
    regime_q70 = []
    for label, mask in [
        ("慢节奏 (Tempo < 67)", ov_mkt["tv_exp_tempo"] < 67.0),
        ("中节奏 (Tempo 67–71)", (ov_mkt["tv_exp_tempo"] >= 67.0) & (ov_mkt["tv_exp_tempo"] <= 71.0)),
        ("快节奏 (Tempo > 71)", ov_mkt["tv_exp_tempo"] > 71.0),
        ("高犯规局 (PF/Poss Top 33%)", ov_mkt["box_pf_rate10"] >= ov_mkt["box_pf_rate10"].quantile(0.67)),
        ("高三分占比 (3PAr Top 33%)", ov_mkt["box_fg3a_rate10"] >= ov_mkt["box_fg3a_rate10"].quantile(0.67)),
        ("背靠背 (any B2B)", ov_mkt["box_any_b2b"] == 1),
        ("大让分 (|Spread| ≥ 14)", ov_mkt["close_spread_abs"] >= 14.0),
    ]:
        sub = ov_mkt[mask]
        if len(sub) >= 20:
            regime_q70.append({
                "regime": label,
                "n": int(len(sub)),
                "mae": round(float(sub["ae_80"].mean()), 2),
                "q70_hw": round(float(sub["ae_80"].quantile(0.70)), 2),
            })

    report = {
        "stats_only_mode": True,
        "dataset": {
            "total_games_valid": int(len(valid_df)),
            "oof_games_all": int(len(ov)),
            "market_games_2027": int(len(ov_mkt)),
            "date_range": f"{valid_df['game_date'].min().date()} ~ {valid_df['game_date'].max().date()}",
        },
        "best_lgb_weight": best_w,
        "factors_ranked": factors_table,
        "oof_models_all": oof_models,
        "market_2027_compare": mkt_compare,
        "ou_accuracy_2027": ou_compare,
        "regime_q70_widths": regime_q70,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_ncaam_factor_study()
    print(json.dumps(res, ensure_ascii=False, indent=2))
