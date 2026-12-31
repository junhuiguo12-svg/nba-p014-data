"""Adaptive statistical model with 15-game automatic recalibration for NBA P-014."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.config import (
    CHICAGO_TZ,
    DB_PATH,
    DEFAULT_HALF_WIDTH,
    EXTREME_INJURY_FLAGS,
    Z_70_PERCENT,
)
from scripts.store import compute_range, fetch_games, get_connection

RECALIBRATE_INTERVAL = 15


@dataclass
class AdaptiveModelParams:
    version: str = "v0-baseline"
    settled_count: int = 0
    normal_bias: float = 0.0
    normal_half_width: float = DEFAULT_HALF_WIDTH
    extreme_bias: float = 0.0
    extreme_half_width: float = DEFAULT_HALF_WIDTH
    b2b_bias: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> "AdaptiveModelParams":
        data = json.loads(raw)
        return cls(**data)


def _empirical_quantile(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated quantile q in [0, 1] on a non-empty sorted list."""
    if not sorted_vals:
        return DEFAULT_HALF_WIDTH
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac


MIN_HALF_WIDTH = 16.0
MAX_HALF_WIDTH = 30.0
MIN_B2B_SAMPLES = 10
MAX_B2B_BIAS = 2.5
MAX_HW_STEP = 2.0
MAX_BIAS_STEP = 3.0


def _clamp_step(new_val: float, prev_val: float, max_step: float) -> float:
    return max(prev_val - max_step, min(prev_val + max_step, new_val))


def _calibrate_regime(
    residuals: list[float],
    bias_shrink_k: float,
    hw_shrink_k: float = 6.0,
) -> tuple[float, float]:
    """Fit shrunk bias and 70%-target half-width for a regime with anti-overfitting floor."""
    n = len(residuals)
    if n == 0:
        return 0.0, DEFAULT_HALF_WIDTH

    raw_mean = statistics.fmean(residuals)
    bias = round((n / (n + bias_shrink_k)) * raw_mean, 2)

    adj_res = [r - bias for r in residuals]
    abs_adj = sorted(abs(r) for r in adj_res)
    emp_q70 = _empirical_quantile(abs_adj, 0.70)
    stdev_hw = Z_70_PERCENT * statistics.stdev(adj_res) if n >= 2 else DEFAULT_HALF_WIDTH

    blended_hw = 0.5 * emp_q70 + 0.5 * stdev_hw
    shrunk_hw = (n / (n + hw_shrink_k)) * blended_hw + (
        hw_shrink_k / (n + hw_shrink_k)
    ) * DEFAULT_HALF_WIDTH
    clamped_hw = max(MIN_HALF_WIDTH, min(MAX_HALF_WIDTH, shrunk_hw))
    # Round to nearest 0.5 for clean NBA half-point intervals
    final_hw = round(clamped_hw * 2) / 2
    return bias, final_hw


def fit_adaptive_params(
    settled_games: list[dict[str, Any]],
    version: str,
    prev_params: AdaptiveModelParams | None = None,
) -> AdaptiveModelParams:
    """Learn shrunk bias and 70%-coverage half-width with anti-overfitting guards."""
    valid = [
        g
        for g in settled_games
        if g.get("actual_total") is not None and g.get("consensus_total") is not None
    ]
    if not valid:
        return AdaptiveModelParams(version=version, settled_count=0)

    normal_res = [
        float(g["actual_total"]) - float(g["consensus_total"])
        for g in valid
        if str(g.get("injury_flag", "NORMAL")) not in EXTREME_INJURY_FLAGS
    ]
    extreme_res = [
        float(g["actual_total"]) - float(g["consensus_total"])
        for g in valid
        if str(g.get("injury_flag", "NORMAL")) in EXTREME_INJURY_FLAGS
    ]

    normal_bias, normal_hw = _calibrate_regime(normal_res, bias_shrink_k=5.0, hw_shrink_k=6.0)
    extreme_bias, extreme_hw = _calibrate_regime(
        extreme_res, bias_shrink_k=3.0, hw_shrink_k=5.0
    )

    # Incremental B2B fatigue adjustment on NORMAL games (require >= MIN_B2B_SAMPLES)
    b2b_res = [
        (float(g["actual_total"]) - float(g["consensus_total"])) - normal_bias
        for g in valid
        if str(g.get("injury_flag", "NORMAL")) not in EXTREME_INJURY_FLAGS
        and int(g.get("is_b2b", 0)) == 1
    ]
    if len(b2b_res) >= MIN_B2B_SAMPLES:
        raw_b2b = (len(b2b_res) / (len(b2b_res) + 8.0)) * statistics.fmean(b2b_res)
        b2b_bias = round(max(-MAX_B2B_BIAS, min(MAX_B2B_BIAS, raw_b2b)), 2)
    else:
        b2b_bias = 0.0

    # Smooth transitions when updating from a previously fitted version
    if prev_params is not None and prev_params.settled_count > 0:
        normal_hw = round(_clamp_step(normal_hw, prev_params.normal_half_width, MAX_HW_STEP) * 2) / 2
        extreme_hw = round(_clamp_step(extreme_hw, prev_params.extreme_half_width, MAX_HW_STEP) * 2) / 2
        normal_bias = round(_clamp_step(normal_bias, prev_params.normal_bias, MAX_BIAS_STEP), 2)
        extreme_bias = round(_clamp_step(extreme_bias, prev_params.extreme_bias, MAX_BIAS_STEP), 2)
        if len(b2b_res) >= MIN_B2B_SAMPLES:
            b2b_bias = round(
                max(-MAX_B2B_BIAS, min(MAX_B2B_BIAS, _clamp_step(b2b_bias, prev_params.b2b_bias, MAX_BIAS_STEP))),
                2,
            )
        else:
            b2b_bias = 0.0

    return AdaptiveModelParams(
        version=version,
        settled_count=len(valid),
        normal_bias=normal_bias,
        normal_half_width=normal_hw,
        extreme_bias=extreme_bias,
        extreme_half_width=extreme_hw,
        b2b_bias=b2b_bias,
    )


def predict_game(
    params: AdaptiveModelParams,
    consensus_total: float,
    injury_flag: str = "NORMAL",
    is_b2b: int = 0,
) -> dict[str, Any]:
    """Compute adaptive center, half-width, and [pred_low, pred_high] from pre-game observables."""
    is_extreme = str(injury_flag) in EXTREME_INJURY_FLAGS
    if is_extreme:
        bias = params.extreme_bias
        half_width = params.extreme_half_width
    else:
        bias = params.normal_bias + (params.b2b_bias if int(is_b2b) == 1 else 0.0)
        half_width = params.normal_half_width

    pred_center = round(float(consensus_total) + bias, 2)
    pred_low, pred_high = compute_range(pred_center, half_width=half_width)
    return {
        "model_version": params.version,
        "pred_center": pred_center,
        "pred_half_width": half_width,
        "pred_low": pred_low,
        "pred_high": pred_high,
    }


def get_active_model_params(db_path: Path = DB_PATH) -> AdaptiveModelParams:
    """Load the latest calibrated model parameters from DB, or return v0-baseline."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT params_json FROM model_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return AdaptiveModelParams()
        return AdaptiveModelParams.from_json(row["params_json"])
    finally:
        conn.close()


def get_model_status(db_path: Path = DB_PATH) -> dict[str, Any]:
    """Return active model params, settled count, and progress toward next 15-game checkpoint."""
    conn = get_connection(db_path)
    try:
        settled = [
            g
            for g in fetch_games(conn, settled_only=True)
            if g.get("consensus_total") is not None
        ]
        row = conn.execute(
            "SELECT * FROM model_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        params = AdaptiveModelParams.from_json(row["params_json"]) if row else AdaptiveModelParams()
        last_ckpt = int(row["settled_count"]) if row else 0
    finally:
        conn.close()

    n = len(settled)
    next_milestone = ((n // RECALIBRATE_INTERVAL) + 1) * RECALIBRATE_INTERVAL
    return {
        "active_version": params.version,
        "params": asdict(params),
        "settled_count": n,
        "last_calibrated_at_count": last_ckpt,
        "next_milestone_count": next_milestone,
        "games_until_next_update": next_milestone - n,
    }


def maybe_auto_recalibrate(
    db_path: Path = DB_PATH,
    force: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """Auto-recalibrate every RECALIBRATE_INTERVAL (15) settled games."""
    conn = get_connection(db_path)
    try:
        settled = [
            g
            for g in fetch_games(conn, settled_only=True)
            if g.get("consensus_total") is not None
        ]
        n = len(settled)
        last_row = conn.execute(
            "SELECT settled_count, id, params_json FROM model_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        last_count = int(last_row["settled_count"]) if last_row else 0
        last_id = int(last_row["id"]) if last_row else 0
        prev_params = (
            AdaptiveModelParams.from_json(last_row["params_json"]) if last_row else None
        )

        current_milestone = n // RECALIBRATE_INTERVAL
        last_milestone = last_count // RECALIBRATE_INTERVAL

        if not force and (n < RECALIBRATE_INTERVAL or current_milestone <= last_milestone):
            return False, {
                "triggered": False,
                "settled_count": n,
                "next_milestone": ((n // RECALIBRATE_INTERVAL) + 1) * RECALIBRATE_INTERVAL,
            }

        version_num = last_id + 1
        version = f"v{version_num}-{n}g"
        params = fit_adaptive_params(settled, version=version, prev_params=prev_params)

        # Evaluate baseline vs adaptive on settled sample
        base_hits = 0
        base_abs_err: list[float] = []
        adap_hits = 0
        adap_abs_err: list[float] = []
        for g in settled:
            cons = float(g["consensus_total"])
            act = float(g["actual_total"])
            b_low, b_high = compute_range(cons, DEFAULT_HALF_WIDTH)
            base_hits += int(b_low <= act <= b_high)
            base_abs_err.append(abs(act - cons))

            pred = predict_game(
                params,
                consensus_total=cons,
                injury_flag=str(g.get("injury_flag", "NORMAL")),
                is_b2b=int(g.get("is_b2b", 0)),
            )
            adap_hits += int(pred["pred_low"] <= act <= pred["pred_high"])
            adap_abs_err.append(abs(act - pred["pred_center"]))

        base_hr = base_hits / n if n else 0.0
        adap_hr = adap_hits / n if n else 0.0
        base_mae = statistics.fmean(base_abs_err) if n else 0.0
        adap_mae = statistics.fmean(adap_abs_err) if n else 0.0
        now_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M:%S CST")

        notes = (
            f"Normal(bias={params.normal_bias:+.2f}, hw=±{params.normal_half_width:.1f}) | "
            f"ExtremeOut(bias={params.extreme_bias:+.2f}, hw=±{params.extreme_half_width:.1f}) | "
            f"B2B(bias={params.b2b_bias:+.2f})"
        )
        conn.execute(
            """
            INSERT INTO model_versions (
                version, settled_count, trained_at_cst, params_json,
                baseline_hit_rate, adaptive_hit_rate, baseline_mae, adaptive_mae, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version,
                n,
                now_cst,
                params.to_json(),
                base_hr,
                adap_hr,
                base_mae,
                adap_mae,
                notes,
            ),
        )
        conn.commit()
        return True, {
            "triggered": True,
            "version": version,
            "settled_count": n,
            "baseline_hit_rate": base_hr,
            "adaptive_hit_rate": adap_hr,
            "baseline_mae": base_mae,
            "adaptive_mae": adap_mae,
            "params": asdict(params),
            "notes": notes,
        }
    finally:
        conn.close()


def auto_improve_on_settle(db_path: Path = DB_PATH) -> tuple[bool, dict[str, Any]]:
    """Run daily post-settlement model improvement with chronological hold-out guard."""
    triggered, info = maybe_auto_recalibrate(db_path, force=False)
    if triggered:
        return True, info

    conn = get_connection(db_path)
    try:
        settled = [
            g
            for g in fetch_games(conn, settled_only=True)
            if g.get("consensus_total") is not None
        ]
        n = len(settled)
        last_row = conn.execute(
            "SELECT settled_count, id, params_json FROM model_versions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        last_count = int(last_row["settled_count"]) if last_row else 0
        if n < 5 or n <= last_count:
            return False, {"triggered": False, "settled_count": n, "reason": "no_new_sufficient_data"}

        cur_params = (
            AdaptiveModelParams.from_json(last_row["params_json"])
            if last_row
            else AdaptiveModelParams()
        )
        cand_id = (int(last_row["id"]) if last_row else 0) + 1
        cand_params = fit_adaptive_params(
            settled, version=f"v{cand_id}-daily-{n}g", prev_params=cur_params
        )

        def _eval(p: AdaptiveModelParams, subset: list[dict[str, Any]]) -> tuple[float, float]:
            hits = 0
            errs: list[float] = []
            for g in subset:
                cons = float(g["consensus_total"])
                act = float(g["actual_total"])
                pred = predict_game(
                    p,
                    consensus_total=cons,
                    injury_flag=str(g.get("injury_flag", "NORMAL")),
                    is_b2b=int(g.get("is_b2b", 0)),
                )
                hits += int(pred["pred_low"] <= act <= pred["pred_high"])
                errs.append(abs(act - pred["pred_center"]))
            return hits / len(subset), statistics.fmean(errs)

        cur_hr, cur_mae = _eval(cur_params, settled)
        cand_hr, cand_mae = _eval(cand_params, settled)

        improved = (cand_mae + 1e-6 < cur_mae) or (cand_hr >= 0.70 and cur_hr < 0.70)
        if not improved:
            return False, {"triggered": False, "settled_count": n, "reason": "no_improvement"}

        # Hold-out validation guard when enough history exists (>= 20 games)
        if n >= 20 and last_row is not None:
            split_idx = int(n * 0.75)
            train_slice = settled[:split_idx]
            val_slice = settled[split_idx:]
            if val_slice:
                ho_cand = fit_adaptive_params(
                    train_slice, version="holdout-cand", prev_params=cur_params
                )
                cur_val_hr, cur_val_mae = _eval(cur_params, val_slice)
                cand_val_hr, cand_val_mae = _eval(ho_cand, val_slice)
                if cand_val_mae > cur_val_mae + 0.25 or cand_val_hr < min(cur_val_hr, 0.70):
                    return False, {
                        "triggered": False,
                        "settled_count": n,
                        "reason": "holdout_guard_rejected",
                        "cur_val_mae": round(cur_val_mae, 2),
                        "cand_val_mae": round(cand_val_mae, 2),
                        "cur_val_hr": round(cur_val_hr, 3),
                        "cand_val_hr": round(cand_val_hr, 3),
                    }
    finally:
        conn.close()

    return maybe_auto_recalibrate(db_path, force=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 Adaptive Model Manager")
    parser.add_argument("action", choices=("status", "recalibrate"), help="Model action")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--force", action="store_true", help="Force recalibration before 15-game milestone")
    args = parser.parse_args()

    if args.action == "status":
        st = get_model_status(args.db)
        print(json.dumps(st, ensure_ascii=False, indent=2))
    else:
        triggered, info = maybe_auto_recalibrate(args.db, force=args.force)
        print(json.dumps({"triggered": triggered, **info}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
