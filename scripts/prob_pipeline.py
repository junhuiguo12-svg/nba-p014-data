"""Daily bridge connecting ProbabilisticNBATotalModel to the NBA P-014 SQLite pipeline.

Pure-statistics mode only: for statistical learning and calibration.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_DASHBOARD_PNG_PATH,
    DEFAULT_HALF_WIDTH,
    Z_70_PERCENT,
)
from scripts.features import build_feature_matrix
from scripts.prob_model import DEFAULT_SCORE_BUCKETS, ProbabilisticNBATotalModel, student_t_range_prob
from scripts.store import fetch_games, get_connection

REAL_GAMES_CSV = DATA_DIR / "nba_real_games.csv"
DEFAULT_PROB_JSON = Path("reports/prob_predictions.json")

# Empirical 2-feature total center formula fitted on 4,169 real regular-season games (2023-24..2026-27)
FORMULA_INTERCEPT = -131.66
FORMULA_COEF_PACE10 = 1.728
FORMULA_COEF_RTG10 = 0.828

_EXTRA_PROB_COLUMNS: tuple[tuple[str, str], ...] = (
    ("pace10", "REAL"),
    ("formula_center", "REAL"),
    ("formula_half_width", "REAL"),
    ("exp70_low", "REAL"),
    ("exp70_high", "REAL"),
    ("injury_flag", "TEXT"),
    ("diff_note", "TEXT"),
    ("actual_total", "REAL"),
    ("formula_residual", "REAL"),
    ("formula_is_hit", "INTEGER"),
    ("stat_center", "REAL"),
    ("open_total", "REAL"),
    ("line_move", "REAL"),
    ("close_spread_abs", "REAL"),
    ("confidence_tier", "TEXT"),
    ("is_b2b", "INTEGER"),
)

NORMAL_MARKET_WEIGHT = 0.80
EXTREME_MARKET_WEIGHT = 0.85
SPREAD_B2B_HW_BOOST = 1.8
BIG_LINE_MOVE_THRESHOLD = 3.0


def pace10_half_width(
    pace10: float,
    *,
    is_b2b: bool = False,
    close_spread_abs: float | None = None,
) -> float:
    """Empirical 70% interval half-width (OOF-calibrated at 80% market anchor).

    Adds +1.8 pts when both |Spread| >= 8 and B2B hold (OOF q70: 18.18 -> 20.01).
    """
    if pace10 < 99.0:
        hw = 17.8
    elif pace10 <= 100.6:
        hw = 18.6
    else:
        hw = 18.8
    if is_b2b and close_spread_abs is not None and abs(float(close_spread_abs)) >= 8.0:
        hw += SPREAD_B2B_HW_BOOST
    return round(hw, 1)


def compute_confidence_tier(
    *,
    injury_flag: str,
    pace10: float,
    is_b2b: bool = False,
    close_spread_abs: float | None = None,
    line_move: float | None = None,
) -> str:
    """Classify prediction stability tier from large-sample OOF volatility drivers."""
    spread_b2b = bool(is_b2b and close_spread_abs is not None and abs(float(close_spread_abs)) >= 8.0)
    if injury_flag == "EXTREME_CORE_OUT" or spread_b2b or pace10 > 100.6:
        return "LOW"
    big_move = line_move is not None and abs(float(line_move)) >= BIG_LINE_MOVE_THRESHOLD
    if injury_flag == "NORMAL" and not is_b2b and pace10 <= 100.6 and not big_move:
        return "HIGH"
    return "MEDIUM"


def _fit_recent_formula_coefs(
    hist_feat: pd.DataFrame,
    max_games: int = 1800,
) -> tuple[float, float, float]:
    """Fit time-decayed 2-feature (Pace10, TotalRtg10) formula on recent ~1.5 seasons to remove season drift."""
    from sklearn.linear_model import Ridge

    cols = ["expected_pace_10", "expected_total_rtg_10", "actual_total"]
    if any(c not in hist_feat.columns for c in cols):
        return FORMULA_INTERCEPT, FORMULA_COEF_PACE10, FORMULA_COEF_RTG10

    sub = hist_feat[cols].dropna().tail(max_games)
    if len(sub) < 100:
        return FORMULA_INTERCEPT, FORMULA_COEF_PACE10, FORMULA_COEF_RTG10

    X = sub[["expected_pace_10", "expected_total_rtg_10"]].to_numpy(dtype=float)
    y = sub["actual_total"].to_numpy(dtype=float)
    weights = np.exp(np.linspace(-1.0, 0.0, len(sub)))
    reg = Ridge(alpha=10.0)
    reg.fit(X, y, sample_weight=weights)
    return float(reg.intercept_), float(reg.coef_[0]), float(reg.coef_[1])


def compute_formula_range(
    pace10: float,
    total_rtg10: float,
    *,
    mu: float | None = None,
    consensus_total: float | None = None,
    injury_flag: str = "NORMAL",
    is_b2b: bool = False,
    close_spread_abs: float | None = None,
    intercept: float = FORMULA_INTERCEPT,
    coef_pace10: float = FORMULA_COEF_PACE10,
    coef_rtg10: float = FORMULA_COEF_RTG10,
) -> tuple[float, float, float, float]:
    """Return (formula_center, formula_half_width, exp70_low, exp70_high).

    - Pure statistical blended center: 50% Ridge+LGB mu + 50% 2-feature formula
    - NORMAL with consensus_total: 80% market anchor + 20% stat center (OOF MAE 14.707 -> 14.256)
    - EXTREME_CORE_OUT with consensus_total: 85% market anchor + 15% stat center
    """
    raw_center = intercept + coef_pace10 * pace10 + coef_rtg10 * total_rtg10
    blended = (0.5 * float(mu) + 0.5 * raw_center) if mu is not None else raw_center

    if consensus_total is not None:
        w_mkt = EXTREME_MARKET_WEIGHT if injury_flag == "EXTREME_CORE_OUT" else NORMAL_MARKET_WEIGHT
        center = w_mkt * float(consensus_total) + (1.0 - w_mkt) * blended
    else:
        center = blended

    hw = pace10_half_width(pace10, is_b2b=is_b2b, close_spread_abs=close_spread_abs)
    center_r = round(float(center), 1)
    hw_r = round(float(hw), 1)
    return center_r, hw_r, round(center_r - hw_r, 1), round(center_r + hw_r, 1)


def compute_diff_note(
    formula_center: float,
    consensus_total: float | None,
    injury_flag: str,
    pace10: float,
    *,
    stat_center: float | None = None,
    line_move: float | None = None,
    is_b2b: bool = False,
    close_spread_abs: float | None = None,
) -> str:
    """Generate concise Chinese interpretation including market-anchor basis and volatility flags."""
    is_extreme = injury_flag == "EXTREME_CORE_OUT"
    extras: list[str] = []
    if line_move is not None and abs(float(line_move)) >= BIG_LINE_MOVE_THRESHOLD:
        extras.append(f"大幅变盘{float(line_move):+.1f}")
    if is_b2b and close_spread_abs is not None and abs(float(close_spread_abs)) >= 8.0:
        extras.append("B2B+大让分放宽+1.8")
    tail = f"｜{'、'.join(extras)}" if extras else ""

    if consensus_total is None:
        if is_extreme:
            return f"极端缺核但暂无市场盘口，暂按融合平滑中心显示{tail}"
        return f"健康盘融合平滑；暂无市场盘口，仅显示 Pace10 经验区间{tail}"

    basis = "极端缺核已按85%权重锚定盘口" if is_extreme else "健康盘已按80%权重锚定盘口"
    compare_val = float(stat_center) if stat_center is not None else float(formula_center)
    diff = compare_val - float(consensus_total)
    abs_diff = abs(diff)
    if abs_diff <= 1.5:
        return f"{basis}，纯统计与盘口基本吻合{tail}"
    if diff > 0:
        if is_extreme:
            return f"{basis}，纯统计高于盘口 +{diff:.1f}{tail}"
        pace_tag = "偏高节奏" if pace10 >= 99.5 else "偏高总分"
        return f"{basis}，纯统计高于盘口 +{diff:.1f}（{pace_tag}）{tail}"
    if is_extreme:
        return f"{basis}，纯统计低于盘口 {diff:.1f}，需防低分{tail}"
    return f"{basis}，纯统计低于盘口 {diff:.1f}（偏慢节奏）{tail}"


def _ensure_prob_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prob_predictions (
            game_id TEXT NOT NULL,
            date TEXT NOT NULL,
            matchup TEXT NOT NULL,
            mu_ridge REAL,
            mu_lgb REAL,
            mu REAL,
            sigma REAL,
            q10 REAL,
            q90 REAL,
            p_lt_215 REAL,
            p_215_225 REAL,
            p_225_235 REAL,
            p_gt_235 REAL,
            best_bucket TEXT,
            best_p_model REAL,
            best_p_market REAL,
            best_edge REAL,
            best_frac_kelly REAL,
            consensus_total REAL,
            recommendation TEXT,
            pace10 REAL,
            formula_center REAL,
            formula_half_width REAL,
            exp70_low REAL,
            exp70_high REAL,
            injury_flag TEXT,
            diff_note TEXT,
            PRIMARY KEY (game_id)
        )
        """
    )
    existing = {row[1] for row in conn.execute("PRAGMA table_info(prob_predictions)").fetchall()}
    for col_name, col_type in _EXTRA_PROB_COLUMNS:
        if col_name not in existing:
            conn.execute(f"ALTER TABLE prob_predictions ADD COLUMN {col_name} {col_type}")
    conn.commit()


def _parse_matchup_teams(matchup: str) -> tuple[str | None, str | None]:
    """Parse 'AWY @ HOM' into (away, home)."""
    text = str(matchup or "").strip()
    if " @ " in text:
        away, home = text.split(" @ ", 1)
        return away.strip().upper(), home.strip().upper()
    return None, None


def _build_upcoming_row(
    hist_raw: pd.DataFrame,
    game_id: str,
    game_date: str,
    away_team: str,
    home_team: str,
) -> pd.DataFrame:
    """Append a placeholder row for an upcoming game so build_feature_matrix uses strictly prior games."""
    prior = hist_raw[pd.to_datetime(hist_raw["date"]) < pd.to_datetime(game_date)].copy()
    if prior.empty:
        return pd.DataFrame()
    latest_season = int(prior["season"].max())
    placeholder = pd.DataFrame(
        [
            {
                "game_id": f"UPCOMING_{game_id}",
                "date": pd.to_datetime(game_date),
                "season": latest_season,
                "home_team": home_team,
                "away_team": away_team,
                "home_pts": 115.0,
                "away_pts": 115.0,
                "home_pace": float(prior["home_pace"].median()),
                "away_pace": float(prior["away_pace"].median()),
                "home_off_rtg": float(prior["home_off_rtg"].median()),
                "home_def_rtg": float(prior["home_def_rtg"].median()),
                "away_off_rtg": float(prior["away_off_rtg"].median()),
                "away_def_rtg": float(prior["away_def_rtg"].median()),
                "home_3par": float(prior["home_3par"].median()),
                "away_3par": float(prior["away_3par"].median()),
                "home_ftr": float(prior["home_ftr"].median()),
                "away_ftr": float(prior["away_ftr"].median()),
            }
        ]
    )
    return pd.concat([prior, placeholder], ignore_index=True)


def _reference_market_probs(consensus_total: float | None, df: float = 6.0) -> dict[str, float]:
    """Compute reference bucket implied probabilities centered on consensus_total."""
    if consensus_total is None:
        return {}
    market_sigma = DEFAULT_HALF_WIDTH / Z_70_PERCENT
    return {
        label: student_t_range_prob(
            mu=float(consensus_total), sigma=market_sigma, low=lo, high=hi, df=df
        )
        for label, lo, hi in DEFAULT_SCORE_BUCKETS
    }


def _fit_market_residual_model(hist_raw: pd.DataFrame, hist_feat: pd.DataFrame):
    """Fit a conservative Ridge model predicting (actual_total - close_total) from pre-game features."""
    if "close_total" not in hist_raw.columns:
        return None
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from scripts.features import MODEL_FEATURE_COLUMNS

    lines = hist_raw[["game_id", "close_total"]].copy()
    lines["game_id"] = lines["game_id"].astype(str)
    feat = hist_feat.copy()
    feat["game_id"] = feat["game_id"].astype(str)
    if "close_total" in feat.columns:
        feat = feat.drop(columns=["close_total"])
    merged = feat.merge(lines.drop_duplicates("game_id"), on="game_id", how="inner")
    merged = merged.dropna(subset=["close_total", "actual_total"])
    if len(merged) < 100:
        return None
    y_resid = merged["actual_total"].astype(float).to_numpy() - merged["close_total"].astype(float).to_numpy()
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=120.0)),
        ]
    )
    pipe.fit(merged[MODEL_FEATURE_COLUMNS].astype(float), y_resid)
    return pipe, list(MODEL_FEATURE_COLUMNS)


def score_slate_probabilities(
    db_path: Path = DB_PATH,
    target_date: str | None = None,
    hist_csv: Path = REAL_GAMES_CSV,
    out_json: Path = DEFAULT_PROB_JSON,
    df: float = 6.0,
    lgb_weight: float = 0.10,
    conformal_target: float = 0.66,
    dashboard_png: Path | None = None,
    refresh_dashboard_png: bool = True,
) -> list[dict[str, Any]]:
    """Train tuned probabilistic model on real history and score slate games in SQLite."""
    from scripts.fetch_slate import derive_bucket_probs_from_strikes

    if not hist_csv.exists():
        return []

    hist_raw = pd.read_csv(hist_csv)
    hist_raw["date"] = pd.to_datetime(hist_raw["date"])
    hist_feat = build_feature_matrix(hist_raw).sort_values(["date", "game_id"]).reset_index(drop=True)

    model = ProbabilisticNBATotalModel(
        df=df,
        lgb_weight=lgb_weight,
        conformal_target=conformal_target,
    ).fit(hist_feat)
    resid_bundle = _fit_market_residual_model(hist_raw, hist_feat)
    dyn_intercept, dyn_coef_pace, dyn_coef_rtg = _fit_recent_formula_coefs(hist_feat)

    conn = get_connection(db_path)
    try:
        _ensure_prob_table(conn)
        games = fetch_games(conn, date=target_date) if target_date else fetch_games(conn)
        results: list[dict[str, Any]] = []

        # Keep team-history lookups fast by indexing prior rows up to max game date
        for g in games:
            away, home = _parse_matchup_teams(str(g.get("matchup", "")))
            if not away or not home:
                continue
            gid = str(g.get("game_id") or f"{g['date']}_{away}_{home}")
            combined = _build_upcoming_row(hist_raw, gid, str(g["date"]), away, home)
            if combined.empty:
                continue
            feat_all = build_feature_matrix(combined)
            target_feat = feat_all[feat_all["game_id"] == f"UPCOMING_{gid}"]
            if target_feat.empty:
                continue

            pred = model.predict_distribution(target_feat).iloc[0]
            mu = float(pred["mu"])
            sigma = float(pred["sigma"])
            cons = g.get("consensus_total")

            # Use real interpolated Kalshi strike probabilities when available
            mkt_probs: dict[str, float] = {}
            market_prob_source = "consensus_fallback"
            raw_strikes_json = str(g.get("kalshi_strikes_json") or "").strip()
            if raw_strikes_json:
                try:
                    parsed_strikes = json.loads(raw_strikes_json)
                    if isinstance(parsed_strikes, dict) and parsed_strikes:
                        real_buckets = derive_bucket_probs_from_strikes(parsed_strikes)
                        if len(real_buckets) == 4:
                            mkt_probs = real_buckets
                            market_prob_source = "kalshi_strikes"
                except Exception:
                    mkt_probs = {}
            if not mkt_probs:
                mkt_probs = _reference_market_probs(float(cons) if cons is not None else None, df=df)

            signals = model.price_game_ranges(mu=mu, sigma=sigma, market_probs=mkt_probs)

            bucket_map = {s.bucket: s.p_model for s in signals}
            best_sig = max(
                signals,
                key=lambda s: (s.edge if s.edge is not None else -1.0, s.p_model),
            )

            market_resid_adj = 0.0
            if resid_bundle is not None:
                r_pipe, r_cols = resid_bundle
                raw_adj = float(r_pipe.predict(target_feat[r_cols].astype(float))[0])
                market_resid_adj = round(max(-4.0, min(4.0, raw_adj)), 2)

            pace10_raw = float(target_feat["expected_pace_10"].iloc[0])
            pace10 = round(pace10_raw, 1)
            total_rtg10 = float(target_feat["expected_total_rtg_10"].iloc[0])
            injury_flag = str(g.get("injury_flag") or "NORMAL")
            cons_val = float(cons) if cons is not None else None
            is_b2b = bool(int(g.get("is_b2b") or 0))
            raw_spread = g.get("close_spread_abs")
            close_spread_abs = abs(float(raw_spread)) if raw_spread is not None else None
            raw_open = g.get("open_total")
            open_total = float(raw_open) if raw_open is not None else cons_val
            raw_move = g.get("line_move")
            if raw_move is not None:
                line_move = round(float(raw_move), 2)
            elif cons_val is not None and open_total is not None:
                line_move = round(cons_val - open_total, 2)
            else:
                line_move = None

            raw_2f_center = dyn_intercept + dyn_coef_pace * pace10_raw + dyn_coef_rtg * total_rtg10
            stat_center = round(0.5 * mu + 0.5 * raw_2f_center, 1)

            formula_center, formula_half_width, exp70_low, exp70_high = compute_formula_range(
                pace10=pace10_raw,
                total_rtg10=total_rtg10,
                mu=mu,
                consensus_total=cons_val,
                injury_flag=injury_flag,
                is_b2b=is_b2b,
                close_spread_abs=close_spread_abs,
                intercept=dyn_intercept,
                coef_pace10=dyn_coef_pace,
                coef_rtg10=dyn_coef_rtg,
            )
            confidence_tier = compute_confidence_tier(
                injury_flag=injury_flag,
                pace10=pace10_raw,
                is_b2b=is_b2b,
                close_spread_abs=close_spread_abs,
                line_move=line_move,
            )
            diff_note = compute_diff_note(
                formula_center=formula_center,
                consensus_total=cons_val,
                injury_flag=injury_flag,
                pace10=pace10,
                stat_center=stat_center,
                line_move=line_move,
                is_b2b=is_b2b,
                close_spread_abs=close_spread_abs,
            )

            rec = {
                "game_id": gid,
                "date": str(g["date"]),
                "matchup": str(g["matchup"]),
                "tipoff_cst": str(g.get("tipoff_cst") or ""),
                "mu_ridge": float(pred["mu_ridge"]),
                "mu_lgb": float(pred["mu_lgb"]),
                "mu": mu,
                "sigma": sigma,
                "q10": float(pred["q10"]),
                "q90": float(pred["q90"]),
                "p_lt_215": float(bucket_map.get("<215", 0.0)),
                "p_215_225": float(bucket_map.get("215-225", 0.0)),
                "p_225_235": float(bucket_map.get("225-235", 0.0)),
                "p_gt_235": float(bucket_map.get(">235", 0.0)),
                "best_bucket": best_sig.bucket,
                "best_p_model": float(best_sig.p_model),
                "best_p_market": float(best_sig.p_market) if best_sig.p_market is not None else None,
                "best_edge": float(best_sig.edge) if best_sig.edge is not None else None,
                "best_frac_kelly": float(best_sig.fractional_kelly),
                "consensus_total": cons_val,
                "open_total": open_total,
                "line_move": line_move,
                "close_spread_abs": close_spread_abs,
                "is_b2b": int(is_b2b),
                "recommendation": best_sig.recommendation,
                "pace10": pace10,
                "stat_center": stat_center,
                "formula_center": formula_center,
                "formula_half_width": formula_half_width,
                "exp70_low": exp70_low,
                "exp70_high": exp70_high,
                "injury_flag": injury_flag,
                "confidence_tier": confidence_tier,
                "diff_note": diff_note,
                "market_resid_adj": market_resid_adj,
                "market_prob_source": market_prob_source,
            }
            results.append(rec)

            conn.execute(
                """
                INSERT INTO prob_predictions (
                    game_id, date, matchup, mu_ridge, mu_lgb, mu, sigma, q10, q90,
                    p_lt_215, p_215_225, p_225_235, p_gt_235,
                    best_bucket, best_p_model, best_p_market, best_edge, best_frac_kelly,
                    consensus_total, recommendation,
                    pace10, formula_center, formula_half_width, exp70_low, exp70_high,
                    injury_flag, diff_note,
                    stat_center, open_total, line_move, close_spread_abs, confidence_tier, is_b2b
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    date=excluded.date, matchup=excluded.matchup,
                    mu_ridge=excluded.mu_ridge, mu_lgb=excluded.mu_lgb,
                    mu=excluded.mu, sigma=excluded.sigma, q10=excluded.q10, q90=excluded.q90,
                    p_lt_215=excluded.p_lt_215, p_215_225=excluded.p_215_225,
                    p_225_235=excluded.p_225_235, p_gt_235=excluded.p_gt_235,
                    best_bucket=excluded.best_bucket, best_p_model=excluded.best_p_model,
                    best_p_market=excluded.best_p_market, best_edge=excluded.best_edge,
                    best_frac_kelly=excluded.best_frac_kelly,
                    consensus_total=excluded.consensus_total,
                    recommendation=excluded.recommendation,
                    pace10=excluded.pace10,
                    formula_center=excluded.formula_center,
                    formula_half_width=excluded.formula_half_width,
                    exp70_low=excluded.exp70_low,
                    exp70_high=excluded.exp70_high,
                    injury_flag=excluded.injury_flag,
                    diff_note=excluded.diff_note,
                    stat_center=excluded.stat_center,
                    open_total=excluded.open_total,
                    line_move=excluded.line_move,
                    close_spread_abs=excluded.close_spread_abs,
                    confidence_tier=excluded.confidence_tier,
                    is_b2b=excluded.is_b2b
                """,
                (
                    rec["game_id"], rec["date"], rec["matchup"],
                    rec["mu_ridge"], rec["mu_lgb"], rec["mu"], rec["sigma"],
                    rec["q10"], rec["q90"],
                    rec["p_lt_215"], rec["p_215_225"], rec["p_225_235"], rec["p_gt_235"],
                    rec["best_bucket"], rec["best_p_model"], rec["best_p_market"],
                    rec["best_edge"], rec["best_frac_kelly"],
                    rec["consensus_total"], rec["recommendation"],
                    rec["pace10"], rec["formula_center"], rec["formula_half_width"],
                    rec["exp70_low"], rec["exp70_high"],
                    rec["injury_flag"], rec["diff_note"],
                    rec["stat_center"], rec["open_total"], rec["line_move"],
                    rec["close_spread_abs"], rec["confidence_tier"], rec["is_b2b"],
                ),
            )
        conn.commit()
    finally:
        conn.close()

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(
                {
                    "date": target_date,
                    "model": {
                        "df": df,
                        "lgb_weight": lgb_weight,
                        "conformal_target": conformal_target,
                        "sigma_multiplier": round(float(model.sigma_multiplier), 4),
                        "train_games": int(len(hist_feat)),
                    },
                    "predictions": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    if refresh_dashboard_png and target_date:
        png_target = (
            Path(dashboard_png)
            if dashboard_png is not None
            else (DEFAULT_DASHBOARD_PNG_PATH if out_json and Path(out_json) == DEFAULT_PROB_JSON else None)
        )
        if png_target is not None:
            from scripts.report import generate_dashboard_png

            generate_dashboard_png(db_path=db_path, output_path=png_target, date=target_date)
    return results


def fetch_prob_predictions(db_path: Path = DB_PATH, date: str | None = None) -> list[dict[str, Any]]:
    """Read stored probabilistic predictions for reporting / UI."""
    conn = get_connection(db_path)
    try:
        _ensure_prob_table(conn)
        if date:
            cur = conn.execute(
                "SELECT * FROM prob_predictions WHERE date = ? ORDER BY matchup", (date,)
            )
        else:
            cur = conn.execute("SELECT * FROM prob_predictions ORDER BY date DESC, matchup")
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]
    finally:
        conn.close()


def settle_prob_predictions(db_path: Path = DB_PATH, date: str | None = None) -> int:
    """Grade prob_predictions Pace10 anchored intervals [exp70_low, exp70_high] against settled games."""
    conn = get_connection(db_path)
    try:
        _ensure_prob_table(conn)
        if date:
            rows = conn.execute(
                """
                SELECT p.game_id, p.formula_center, p.exp70_low, p.exp70_high, g.actual_total
                FROM prob_predictions p
                INNER JOIN games g ON p.date = g.date AND p.matchup = g.matchup
                WHERE p.date = ? AND g.actual_total IS NOT NULL
                """,
                (date,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT p.game_id, p.formula_center, p.exp70_low, p.exp70_high, g.actual_total
                FROM prob_predictions p
                INNER JOIN games g ON p.date = g.date AND p.matchup = g.matchup
                WHERE g.actual_total IS NOT NULL
                """
            ).fetchall()

        updated = 0
        for row in rows:
            act = float(row["actual_total"])
            center = row["formula_center"]
            lo = row["exp70_low"]
            hi = row["exp70_high"]
            resid = round(act - float(center), 2) if center is not None else None
            is_hit = int(float(lo) <= act <= float(hi)) if (lo is not None and hi is not None) else None
            conn.execute(
                """
                UPDATE prob_predictions
                SET actual_total = ?, formula_residual = ?, formula_is_hit = ?
                WHERE game_id = ?
                """,
                (act, resid, is_hit, row["game_id"]),
            )
            updated += 1
        conn.commit()
        return updated
    finally:
        conn.close()

