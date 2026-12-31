"""Probabilistic NBA Total-Points Modeling (LightGBM + Ridge + Quantile Volatility + Student-t + Kelly)."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.config import FROZEN_LIVE_BALANCE_USD
from scripts.features import (
    MODEL_FEATURE_COLUMNS,
    build_feature_matrix,
    compute_time_decay_weights,
    generate_synthetic_nba_dataset,
)

DEFAULT_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
DEFAULT_SCORE_BUCKETS: tuple[tuple[str, float | None, float | None], ...] = (
    ("<215", None, 215.0),
    ("215-225", 215.0, 225.0),
    ("225-235", 225.0, 235.0),
    (">235", 235.0, None),
)


@dataclass
class PricingSignal:
    bucket: str
    low: float | None
    high: float | None
    p_model: float
    p_market: float | None
    edge: float | None
    full_kelly: float
    fractional_kelly: float
    meets_70_prob: bool
    recommendation: str


def student_t_range_prob(
    mu: float,
    sigma: float,
    low: float | None = None,
    high: float | None = None,
    df: float = 6.0,
) -> float:
    """Integrate Student-t(df, loc=mu, scale=sigma) over [low, high] (open bounds allowed)."""
    scale = max(float(sigma), 1e-3)
    cdf_high = 1.0 if high is None else float(scipy_stats.t.cdf((float(high) - mu) / scale, df=df))
    cdf_low = 0.0 if low is None else float(scipy_stats.t.cdf((float(low) - mu) / scale, df=df))
    return float(np.clip(cdf_high - cdf_low, 0.0, 1.0))


def fractional_kelly_binary(
    p_model: float,
    p_market: float,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.10,
    min_edge: float = 0.02,
) -> tuple[float, float, float]:
    """Compute (edge, full_kelly, fractional_kelly) for a binary prediction market contract.

    In a binary market (e.g. Kalshi) priced at p_market in (0, 1) paying 1.0 on win:
      edge = p_model - p_market
      full_kelly = max(0, edge / (1 - p_market))
    """
    p_m = float(np.clip(p_model, 0.0, 1.0))
    p_k = float(np.clip(p_market, 1e-4, 1.0 - 1e-4))
    edge = p_m - p_k
    if edge <= 0.0:
        return edge, 0.0, 0.0
    full_k = edge / (1.0 - p_k)
    if edge < min_edge:
        return edge, full_k, 0.0
    frac_k = min(max_stake_fraction, max(0.0, kelly_fraction * full_k))
    return edge, full_k, frac_k


class ProbabilisticNBATotalModel:
    """Mean (LightGBM + Ridge blend) + Volatility (LightGBM Quantiles) + Student-t integration."""

    def __init__(
        self,
        df: float = 6.0,
        lgb_weight: float = 0.15,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        half_life_seasons: float = 2.0,
        min_sigma: float = 7.5,
        conformal_target: float = 0.66,
        random_state: int = 42,
    ) -> None:
        self.df = float(df)
        self.lgb_weight = float(lgb_weight)
        self.quantiles = quantiles
        self.half_life_seasons = float(half_life_seasons)
        self.min_sigma = float(min_sigma)
        self.conformal_target = float(conformal_target)
        self.random_state = int(random_state)

        self.feature_cols = list(MODEL_FEATURE_COLUMNS)
        self.ridge_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=15.0)),
            ]
        )
        self.lgb_mean_model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=self.random_state,
            verbose=-1,
        )
        self.quantile_models: dict[float, lgb.LGBMRegressor] = {
            q: lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=140,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=15,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.random_state,
                verbose=-1,
            )
            for q in self.quantiles
        }
        self.sigma_multiplier = 1.0
        self._is_fitted = False

    def _raw_sigma_from_quantiles(self, q_preds: dict[float, np.ndarray]) -> np.ndarray:
        t_90_10_span = float(
            scipy_stats.t.ppf(0.90, df=self.df) - scipy_stats.t.ppf(0.10, df=self.df)
        )
        t_75_25_span = float(
            scipy_stats.t.ppf(0.75, df=self.df) - scipy_stats.t.ppf(0.25, df=self.df)
        )
        spread_90_10 = np.maximum(q_preds[0.90] - q_preds[0.10], 1.0)
        spread_75_25 = np.maximum(q_preds[0.75] - q_preds[0.25], 1.0)
        sigma_90_10 = spread_90_10 / t_90_10_span
        sigma_75_25 = spread_75_25 / t_75_25_span
        return np.maximum(self.min_sigma, 0.5 * sigma_90_10 + 0.5 * sigma_75_25)

    def fit(self, feat_df: pd.DataFrame) -> "ProbabilisticNBATotalModel":
        """Fit Ridge baseline, LightGBM mean/quantile models with time decay & OOF sigma calibration."""
        X = feat_df[self.feature_cols].astype(float)
        y = feat_df["actual_total"].astype(float).to_numpy()
        weights = compute_time_decay_weights(
            feat_df["season"], half_life_seasons=self.half_life_seasons
        )

        # Chronological conformal/scale calibration on last 20% of train slice to prevent quantile under-dispersion
        n = len(feat_df)
        if n >= 60:
            split_at = int(n * 0.70)
            X_tr, y_tr, w_tr = X.iloc[:split_at], y[:split_at], weights[:split_at]
            X_cal, y_cal = X.iloc[split_at:], y[split_at:]

            self.ridge_model.fit(X_tr, y_tr, ridge__sample_weight=w_tr)
            self.lgb_mean_model.fit(X_tr, y_tr, sample_weight=w_tr)
            for model in self.quantile_models.values():
                model.fit(X_tr, y_tr, sample_weight=w_tr)

            mu_cal = self.lgb_weight * self.lgb_mean_model.predict(X_cal) + (
                1.0 - self.lgb_weight
            ) * self.ridge_model.predict(X_cal)
            q_cal = {q: m.predict(X_cal) for q, m in self.quantile_models.items()}
            raw_sigma_cal = self._raw_sigma_from_quantiles(q_cal)

            # Target central 70% Student-t z-score
            t_70_z = float(scipy_stats.t.ppf(0.85, df=self.df))
            norm_abs_err = np.abs(y_cal - mu_cal) / (raw_sigma_cal * t_70_z)
            # Split-conformal quantile with finite-sample correction and a small safety margin
            n_cal = len(norm_abs_err)
            q_level = min(1.0, np.ceil((n_cal + 1) * self.conformal_target) / n_cal)
            self.sigma_multiplier = float(
                np.clip(np.quantile(norm_abs_err, q_level, method="higher"), 0.75, 3.00)
            )
        else:
            self.sigma_multiplier = 1.0

        # Refit on full training slice
        self.ridge_model.fit(X, y, ridge__sample_weight=weights)
        self.lgb_mean_model.fit(X, y, sample_weight=weights)
        for model in self.quantile_models.values():
            model.fit(X, y, sample_weight=weights)

        self._is_fitted = True
        return self

    def predict_distribution(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Predict per-game mu_lgb, mu_ridge, blended mu, quantiles, and calibrated Student-t scale sigma."""
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_distribution.")

        X = feat_df[self.feature_cols].astype(float)
        mu_ridge = self.ridge_model.predict(X)
        mu_lgb = self.lgb_mean_model.predict(X)
        mu_blend = self.lgb_weight * mu_lgb + (1.0 - self.lgb_weight) * mu_ridge

        q_preds = {q: model.predict(X) for q, model in self.quantile_models.items()}
        sigma = np.maximum(
            self.min_sigma, self._raw_sigma_from_quantiles(q_preds) * self.sigma_multiplier
        )

        out = pd.DataFrame(
            {
                "game_id": feat_df["game_id"].values,
                "date": pd.to_datetime(feat_df["date"]).dt.strftime("%Y-%m-%d").values,
                "matchup": (
                    feat_df["away_team"].astype(str) + " @ " + feat_df["home_team"].astype(str)
                ).values,
                "mu_ridge": np.round(mu_ridge, 2),
                "mu_lgb": np.round(mu_lgb, 2),
                "mu": np.round(mu_blend, 2),
                "sigma": np.round(sigma, 2),
                "q10": np.round(q_preds[0.10], 2),
                "q25": np.round(q_preds[0.25], 2),
                "q50": np.round(q_preds[0.50], 2),
                "q75": np.round(q_preds[0.75], 2),
                "q90": np.round(q_preds[0.90], 2),
            }
        )
        if "actual_total" in feat_df.columns:
            out["actual_total"] = feat_df["actual_total"].values
        return out

    def price_game_ranges(
        self,
        mu: float,
        sigma: float,
        buckets: Sequence[tuple[str, float | None, float | None]] = DEFAULT_SCORE_BUCKETS,
        market_probs: dict[str, float] | None = None,
        kelly_fraction: float = 0.25,
        min_edge: float = 0.02,
    ) -> list[PricingSignal]:
        """Compute Student-t range probabilities, market edge, and Fractional Kelly sizing."""
        market_map = market_probs or {}
        signals: list[PricingSignal] = []
        for label, low, high in buckets:
            p_model = student_t_range_prob(mu=mu, sigma=sigma, low=low, high=high, df=self.df)
            p_mkt = market_map.get(label)
            if p_mkt is not None:
                edge, full_k, frac_k = fractional_kelly_binary(
                    p_model=p_model,
                    p_market=p_mkt,
                    kelly_fraction=kelly_fraction,
                    min_edge=min_edge,
                )
                if frac_k > 0.0:
                    rec = (
                        f"正期望模拟信号 (Edge {edge*100:+.1f}%, "
                        f"Fractional Kelly {frac_k*100:.2f}% | 纯统计不下单)"
                    )
                else:
                    rec = f"无正边际优势 (Edge {edge*100:+.1f}%) -> 观望"
            else:
                edge, full_k, frac_k = None, 0.0, 0.0
                rec = "未接入市场盘口，仅输出模型理论概率"

            signals.append(
                PricingSignal(
                    bucket=label,
                    low=low,
                    high=high,
                    p_model=round(p_model, 4),
                    p_market=round(p_mkt, 4) if p_mkt is not None else None,
                    edge=round(edge, 4) if edge is not None else None,
                    full_kelly=round(full_k, 4),
                    fractional_kelly=round(frac_k, 4),
                    meets_70_prob=p_model >= 0.70,
                    recommendation=rec,
                )
            )
        return signals


def evaluate_time_series_cv(
    raw_games_df: pd.DataFrame,
    n_splits: int = 4,
    df: float = 6.0,
    lgb_weight: float = 0.70,
) -> dict[str, Any]:
    """Strict chronological Time-Series Split evaluation (zero future leakage)."""
    feat_df = build_feature_matrix(raw_games_df)
    feat_df = feat_df.sort_values(["date", "game_id"]).reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_reports: list[dict[str, Any]] = []
    all_oof: list[pd.DataFrame] = []

    t_70_z = float(scipy_stats.t.ppf(0.85, df=df))

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(feat_df), start=1):
        train_df = feat_df.iloc[train_idx]
        val_df = feat_df.iloc[val_idx]

        # Enforce strict chronological ordering assertion
        assert train_df["date"].max() <= val_df["date"].min()

        model = ProbabilisticNBATotalModel(df=df, lgb_weight=lgb_weight)
        model.fit(train_df)
        preds = model.predict_distribution(val_df)
        all_oof.append(preds)

        y_true = preds["actual_total"].to_numpy(dtype=float)
        mae_ridge = float(mean_absolute_error(y_true, preds["mu_ridge"]))
        mae_lgb = float(mean_absolute_error(y_true, preds["mu_lgb"]))
        mae_blend = float(mean_absolute_error(y_true, preds["mu"]))
        rmse_blend = float(root_mean_squared_error(y_true, preds["mu"]))

        # Check empirical coverage of model's 70% central Student-t interval [mu - t_70*sigma, mu + t_70*sigma]
        half_w_70 = t_70_z * preds["sigma"].to_numpy(dtype=float)
        cov_70 = float(
            np.mean(
                (y_true >= preds["mu"].to_numpy(dtype=float) - half_w_70)
                & (y_true <= preds["mu"].to_numpy(dtype=float) + half_w_70)
            )
        )

        # Bucket log-loss / Brier score on default 4 ranges
        brier_scores: list[float] = []
        for _, row in preds.iterrows():
            for _, lo, hi in DEFAULT_SCORE_BUCKETS:
                p = student_t_range_prob(float(row["mu"]), float(row["sigma"]), lo, hi, df=df)
                y_in = int(
                    (lo is None or float(row["actual_total"]) >= lo)
                    and (hi is None or float(row["actual_total"]) < hi)
                )
                brier_scores.append((p - y_in) ** 2)

        fold_reports.append(
            {
                "fold": fold_idx,
                "train_size": int(len(train_df)),
                "val_size": int(len(val_df)),
                "val_start": str(val_df["date"].min().strftime("%Y-%m-%d")),
                "val_end": str(val_df["date"].max().strftime("%Y-%m-%d")),
                "mae_ridge": round(mae_ridge, 3),
                "mae_lgb": round(mae_lgb, 3),
                "mae_blend": round(mae_blend, 3),
                "rmse_blend": round(rmse_blend, 3),
                "central_70_coverage": round(cov_70, 4),
                "bucket_brier_score": round(float(np.mean(brier_scores)), 4),
            }
        )

    oof_df = pd.concat(all_oof, ignore_index=True)
    y_all = oof_df["actual_total"].to_numpy(dtype=float)
    summary = {
        "stats_only_mode": True,
        "frozen_live_balance_usd": FROZEN_LIVE_BALANCE_USD,
        "student_t_df": df,
        "lgb_weight": lgb_weight,
        "oof_games": int(len(oof_df)),
        "oof_mae_ridge": round(float(mean_absolute_error(y_all, oof_df["mu_ridge"])), 3),
        "oof_mae_lgb": round(float(mean_absolute_error(y_all, oof_df["mu_lgb"])), 3),
        "oof_mae_blend": round(float(mean_absolute_error(y_all, oof_df["mu"])), 3),
        "oof_rmse_blend": round(float(root_mean_squared_error(y_all, oof_df["mu"])), 3),
        "oof_central_70_coverage": round(
            float(np.mean([f["central_70_coverage"] for f in fold_reports])), 4
        ),
        "oof_bucket_brier_score": round(
            float(np.mean([f["bucket_brier_score"] for f in fold_reports])), 4
        ),
        "folds": fold_reports,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NBA P-014 Probabilistic Model (LightGBM + Ridge + Quantile + Student-t + Kelly)"
    )
    parser.add_argument("--df", type=float, default=6.0, help="Student-t degrees of freedom")
    parser.add_argument("--lgb-weight", type=float, default=0.15, help="LightGBM blend weight")
    parser.add_argument("--splits", type=int, default=4, help="Chronological TimeSeriesSplit folds")
    parser.add_argument("--csv", type=str, default=None, help="Optional historical boxscore CSV path")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    if args.csv:
        raw_df = pd.read_csv(args.csv)
    else:
        raw_df = generate_synthetic_nba_dataset()

    cv_summary = evaluate_time_series_cv(
        raw_df, n_splits=args.splits, df=args.df, lgb_weight=args.lgb_weight
    )

    # Fit on full history and demonstrate pricing on the latest game vs example Kalshi market probs
    feat_df = build_feature_matrix(raw_df)
    model = ProbabilisticNBATotalModel(df=args.df, lgb_weight=args.lgb_weight).fit(feat_df)
    latest_pred = model.predict_distribution(feat_df.tail(1)).iloc[0]
    sample_market = {"<215": 0.22, "215-225": 0.26, "225-235": 0.27, ">235": 0.25}
    pricing = [
        asdict(s)
        for s in model.price_game_ranges(
            mu=float(latest_pred["mu"]),
            sigma=float(latest_pred["sigma"]),
            market_probs=sample_market,
        )
    ]

    output = {
        "cv_validation": cv_summary,
        "sample_latest_game": {
            "matchup": latest_pred["matchup"],
            "date": latest_pred["date"],
            "mu_ridge": float(latest_pred["mu_ridge"]),
            "mu_lgb": float(latest_pred["mu_lgb"]),
            "mu_blend": float(latest_pred["mu"]),
            "sigma": float(latest_pred["sigma"]),
            "range_pricing": pricing,
        },
    }

    if args.json:
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print("=== NBA P-014 概率分布建模与时间序列验证摘要 ===")
        print(
            f"OOF 样本: {cv_summary['oof_games']} 场 | Student-t df={cv_summary['student_t_df']} | "
            f"Ridge MAE={cv_summary['oof_mae_ridge']:.2f} | LGBM MAE={cv_summary['oof_mae_lgb']:.2f} | "
            f"融合 MAE={cv_summary['oof_mae_blend']:.2f} (RMSE={cv_summary['oof_rmse_blend']:.2f})"
        )
        print(
            f"理论 70% 区间实际覆盖率: {cv_summary['oof_central_70_coverage']*100:.1f}% | "
            f"4档 Brier Score: {cv_summary['oof_bucket_brier_score']:.4f}\n"
        )
        g = output["sample_latest_game"]
        print(
            f"[示例定价] {g['date']} {g['matchup']} | "
            f"μ={g['mu_blend']:.1f} (LGBM {g['mu_lgb']:.1f} / Ridge {g['mu_ridge']:.1f}), σ={g['sigma']:.1f}"
        )
        for p in pricing:
            print(
                f"  区间 {p['bucket']:<8} | p_model={p['p_model']*100:5.1f}% | "
                f"p_market={p['p_market']*100:5.1f}% | edge={p['edge']*100:+5.1f}% | "
                f"FracKelly={p['fractional_kelly']*100:4.2f}% | {p['recommendation']}"
            )


if __name__ == "__main__":
    main()
