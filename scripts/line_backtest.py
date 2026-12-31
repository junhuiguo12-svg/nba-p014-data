"""Chronological backtest comparing market closing lines, pure-stat model, and residual model.

Pure-statistics mode only: never places trades or touches frozen balances.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.config import DATA_DIR, DEFAULT_HALF_WIDTH, FROZEN_LIVE_BALANCE_USD
from scripts.features import MODEL_FEATURE_COLUMNS, build_feature_matrix
from scripts.prob_model import ProbabilisticNBATotalModel
from scripts.prob_pipeline import pace10_half_width

REAL_GAMES_CSV = DATA_DIR / "nba_real_games.csv"
DEFAULT_OUT_JSON = Path("reports/line_backtest_summary.json")


def _fit_residual_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=120.0)),
        ]
    )


def _hit_rate(y_true: np.ndarray, centers: np.ndarray, half_widths: np.ndarray) -> float:
    return float(np.mean((y_true >= centers - half_widths) & (y_true <= centers + half_widths)))


def run_closing_line_backtest(
    csv_path: Path | str = REAL_GAMES_CSV,
    n_splits: int = 5,
    out_json: Path | str | None = DEFAULT_OUT_JSON,
) -> dict[str, Any]:
    """Run strict chronological TimeSeriesSplit backtest against real closing totals."""
    raw = pd.read_csv(csv_path)
    if "close_total" not in raw.columns:
        raise ValueError(f"{csv_path} is missing required column 'close_total'.")

    raw = raw.dropna(subset=["close_total"]).copy()
    raw["date"] = pd.to_datetime(raw["date"])
    if len(raw) < 100:
        raise ValueError(f"Need at least 100 games with close_total, got {len(raw)}.")

    feat_df = build_feature_matrix(raw).sort_values(["date", "game_id"]).reset_index(drop=True)
    # Merge closing-line columns strictly by game_id (same game row, no leakage into X)
    line_cols = ["game_id", "close_total"]
    if "close_spread_abs" in raw.columns:
        line_cols.append("close_spread_abs")
    feat_df["game_id"] = feat_df["game_id"].astype(str)
    lines_df = raw[line_cols].copy()
    lines_df["game_id"] = lines_df["game_id"].astype(str)
    drop_existing = [c for c in ("close_total", "close_spread_abs") if c in feat_df.columns]
    if drop_existing:
        feat_df = feat_df.drop(columns=drop_existing)
    feat_df = feat_df.merge(lines_df.drop_duplicates("game_id"), on="game_id", how="inner")
    if "close_spread_abs" not in feat_df.columns:
        feat_df["close_spread_abs"] = 0.0

    resid_features = list(MODEL_FEATURE_COLUMNS) + ["close_spread_abs"]
    tscv = TimeSeriesSplit(n_splits=n_splits)

    oof_frames: list[pd.DataFrame] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(feat_df), start=1):
        train_df = feat_df.iloc[tr_idx]
        val_df = feat_df.iloc[va_idx]
        assert train_df["date"].max() <= val_df["date"].min()

        # 1) Pure-stat model
        stat_model = ProbabilisticNBATotalModel(df=6.0, lgb_weight=0.15, conformal_target=0.66)
        stat_model.fit(train_df)
        stat_preds = stat_model.predict_distribution(val_df)

        # 2) Residual model: predict (actual_total - close_total)
        y_tr_resid = train_df["actual_total"].astype(float).to_numpy() - train_df["close_total"].astype(float).to_numpy()
        resid_pipe = _fit_residual_pipeline()
        resid_pipe.fit(train_df[resid_features].astype(float), y_tr_resid)
        pred_resid = np.clip(resid_pipe.predict(val_df[resid_features].astype(float)), -8.0, 8.0)

        close_vals = val_df["close_total"].astype(float).to_numpy()
        y_true = val_df["actual_total"].astype(float).to_numpy()
        pace10 = val_df["expected_pace_10"].astype(float).to_numpy()
        pace_hw = np.array([pace10_half_width(float(p)) for p in pace10])

        oof_frames.append(
            pd.DataFrame(
                {
                    "fold": fold_idx,
                    "game_id": val_df["game_id"].values,
                    "date": pd.to_datetime(val_df["date"]).dt.strftime("%Y-%m-%d").values,
                    "actual_total": y_true,
                    "close_total": close_vals,
                    "close_spread_abs": val_df["close_spread_abs"].astype(float).to_numpy(),
                    "pace10": pace10,
                    "pace_hw": pace_hw,
                    "any_b2b": val_df["any_b2b"].astype(int).to_numpy(),
                    "mu_stat": stat_preds["mu"].astype(float).to_numpy(),
                    "mu_resid": close_vals + pred_resid,
                    "pred_resid": pred_resid,
                }
            )
        )

    oof = pd.concat(oof_frames, ignore_index=True)
    y = oof["actual_total"].to_numpy(float)
    close_arr = oof["close_total"].to_numpy(float)
    stat_arr = oof["mu_stat"].to_numpy(float)
    resid_arr = oof["mu_resid"].to_numpy(float)
    base_hw = np.full_like(y, DEFAULT_HALF_WIDTH)
    pace_hw = oof["pace_hw"].to_numpy(float)

    def _summarize(name: str, mu: np.ndarray) -> dict[str, Any]:
        return {
            "model": name,
            "mae": round(float(mean_absolute_error(y, mu)), 3),
            "rmse": round(float(root_mean_squared_error(y, mu)), 3),
            "hit_rate_18_5": round(_hit_rate(y, mu, base_hw), 4),
            "hit_rate_pace10_hw": round(_hit_rate(y, mu, pace_hw), 4),
            "mean_residual": round(float(np.mean(y - mu)), 3),
            "stdev_residual": round(float(np.std(y - mu, ddof=1)), 3),
        }

    overall = [
        _summarize("Market Close Baseline", close_arr),
        _summarize("Pure Stat Model (Ridge+LGBM)", stat_arr),
        _summarize("Residual Model (Close + Adj)", resid_arr),
    ]

    # Regime breakdown (using market close baseline vs residual model)
    regimes: list[dict[str, Any]] = []
    masks = [
        ("Pace10 < 99.0 (慢节奏)", oof["pace10"] < 99.0),
        ("Pace10 99.0–100.6 (中节奏)", (oof["pace10"] >= 99.0) & (oof["pace10"] <= 100.6)),
        ("Pace10 > 100.6 (快节奏)", oof["pace10"] > 100.6),
        ("高让分 (|Spread| >= 8)", oof["close_spread_abs"] >= 8.0),
        ("常规分差 (|Spread| < 8)", oof["close_spread_abs"] < 8.0),
        ("背靠背 (any B2B)", oof["any_b2b"] == 1),
        ("非背靠背 (Rested)", oof["any_b2b"] == 0),
    ]
    for label, mask in masks:
        sub = oof[mask]
        if sub.empty:
            continue
        ys = sub["actual_total"].to_numpy(float)
        cs = sub["close_total"].to_numpy(float)
        rs = sub["mu_resid"].to_numpy(float)
        hw = sub["pace_hw"].to_numpy(float)
        regimes.append(
            {
                "regime": label,
                "count": int(len(sub)),
                "close_mae": round(float(mean_absolute_error(ys, cs)), 3),
                "resid_mae": round(float(mean_absolute_error(ys, rs)), 3),
                "close_mean_diff": round(float(np.mean(ys - cs)), 3),
                "close_hit_18_5": round(_hit_rate(ys, cs, np.full_like(ys, DEFAULT_HALF_WIDTH)), 4),
                "resid_hit_pace10": round(_hit_rate(ys, rs, hw), 4),
            }
        )

    summary: dict[str, Any] = {
        "stats_only_mode": True,
        "frozen_live_balance_usd": FROZEN_LIVE_BALANCE_USD,
        "source_csv": str(csv_path),
        "total_games_with_close": int(len(feat_df)),
        "oof_games": int(len(oof)),
        "n_splits": int(n_splits),
        "val_range": f"{oof['date'].min()} ~ {oof['date'].max()}",
        "overall": overall,
        "regimes": regimes,
    }

    if out_json is not None:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    return summary


def format_line_backtest_text(summary: dict[str, Any]) -> str:
    lines = [
        "=== NBA P-014 真实收盘盘口回测与残差建模对比 ===",
        f"模式: 纯统计回测 (冻结实盘余额: ${summary['frozen_live_balance_usd']:.2f})",
        f"样本: OOF {summary['oof_games']} 场 (总计 {summary['total_games_with_close']} 场含收盘线) | 验证区间: {summary['val_range']}",
        "",
        "[模型整体对比 (5折严格时间切分)]",
    ]
    for row in summary["overall"]:
        lines.append(
            f"  {row['model']:<32} | MAE={row['mae']:.2f} | RMSE={row['rmse']:.2f} | "
            f"±18.5命中={row['hit_rate_18_5']*100:.1f}% | Pace10半宽命中={row['hit_rate_pace10_hw']*100:.1f}% | "
            f"STDEV={row['stdev_residual']:.2f}"
        )

    lines.append("")
    lines.append("[细分场景表现 (市场收盘线 vs 残差修正模型)]")
    for r in summary["regimes"]:
        lines.append(
            f"  {r['regime']:<24} | n={r['count']:<4} | CloseMAE={r['close_mae']:.2f} | ResidMAE={r['resid_mae']:.2f} | "
            f"均值(实际-收盘)={r['close_mean_diff']:+.2f} | ±18.5={r['close_hit_18_5']*100:.1f}% | Pace10={r['resid_hit_pace10']*100:.1f}%"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 closing-line backtest & residual model")
    parser.add_argument("--csv", type=Path, default=REAL_GAMES_CSV)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    summary = run_closing_line_backtest(csv_path=args.csv, n_splits=args.splits, out_json=args.out)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_line_backtest_text(summary))


if __name__ == "__main__":
    main()
