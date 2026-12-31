"""Daily backtesting, matchup classification, and >=70% win-rate entry analysis (stats-only)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.config import (
    CHICAGO_TZ,
    DB_PATH,
    DEFAULT_HALF_WIDTH,
    EXTREME_INJURY_FLAGS,
    FROZEN_LIVE_BALANCE_USD,
    TARGET_HIT_RATE,
    Z_70_PERCENT,
)
from scripts.model import get_active_model_params, predict_game
from scripts.store import compute_range, fetch_games, get_connection

TIER_LABELS = {
    "NORMAL_RESTED": "常规健康盘 (无B2B)",
    "NORMAL_B2B": "常规背靠背 (B2B)",
    "EXTREME_CORE_OUT": "极端缺核盘 (EXTREME_CORE_OUT)",
}


def classify_game(game: dict[str, Any]) -> dict[str, Any]:
    """Classify a game into primary tier and total-points band using pre-game observables."""
    inj = str(game.get("injury_flag", "NORMAL"))
    is_b2b = int(game.get("is_b2b", 0))
    cons = game.get("consensus_total")

    if inj in EXTREME_INJURY_FLAGS:
        primary_tier = "EXTREME_CORE_OUT"
    elif is_b2b == 1:
        primary_tier = "NORMAL_B2B"
    else:
        primary_tier = "NORMAL_RESTED"

    if cons is None:
        total_band = "UNKNOWN"
    elif float(cons) < 218.0:
        total_band = "LOW (<218)"
    elif float(cons) <= 232.0:
        total_band = "MID (218-232)"
    else:
        total_band = "HIGH (>232)"

    return {
        "primary_tier": primary_tier,
        "tier_label": TIER_LABELS.get(primary_tier, primary_tier),
        "total_band": total_band,
    }


def _summarize_bucket(
    games: list[dict[str, Any]],
    bucket_key: str,
    bucket_label: str,
    target_hit_rate: float = TARGET_HIT_RATE,
) -> dict[str, Any]:
    """Compute backtest metrics for a classified subset of settled games."""
    n = len(games)
    if n == 0:
        return {
            "category": bucket_key,
            "label": bucket_label,
            "count": 0,
            "hits": 0,
            "hit_rate": 0.0,
            "adaptive_hits": 0,
            "adaptive_hit_rate": 0.0,
            "mean_residual": 0.0,
            "stdev": 0.0,
            "mae": 0.0,
            "recommended_half_width_70": DEFAULT_HALF_WIDTH,
            "meets_70_target": False,
        }

    residuals = [float(g["actual_total"]) - float(g["consensus_total"]) for g in games]
    hits = sum(
        1
        for g in games
        if float(g["range_low"]) <= float(g["actual_total"]) <= float(g["range_high"])
    )
    adap_hits = 0
    for g in games:
        p_low = g.get("pred_low") if g.get("pred_low") is not None else g["range_low"]
        p_high = g.get("pred_high") if g.get("pred_high") is not None else g["range_high"]
        adap_hits += int(float(p_low) <= float(g["actual_total"]) <= float(p_high))

    mean_res = statistics.fmean(residuals)
    stdev = statistics.stdev(residuals) if n >= 2 else 0.0
    mae = statistics.fmean(abs(r) for r in residuals)
    rec_hw = round(max(Z_70_PERCENT * stdev, DEFAULT_HALF_WIDTH if n < 3 else 10.0) * 2) / 2
    hit_rate = hits / n
    adap_hr = adap_hits / n

    return {
        "category": bucket_key,
        "label": bucket_label,
        "count": n,
        "hits": hits,
        "hit_rate": hit_rate,
        "adaptive_hits": adap_hits,
        "adaptive_hit_rate": adap_hr,
        "mean_residual": mean_res,
        "stdev": stdev,
        "mae": mae,
        "recommended_half_width_70": rec_hw,
        "meets_70_target": max(hit_rate, adap_hr) >= target_hit_rate,
    }


def analyze_entry_signal(
    game: dict[str, Any],
    tier_stats: dict[str, dict[str, Any]],
    active_params: Any,
    target_hit_rate: float = TARGET_HIT_RATE,
) -> dict[str, Any]:
    """Analyze how to structure a >=70% win-rate simulated entry (stats-only, no real orders)."""
    cls_info = classify_game(game)
    tier = cls_info["primary_tier"]
    cons = game.get("consensus_total")
    stats = tier_stats.get(tier, {})
    hist_n = int(stats.get("count", 0))
    hist_hr = float(stats.get("adaptive_hit_rate", 0.0) if hist_n else 0.0)

    if cons is None:
        return {
            "matchup": game["matchup"],
            "date": game["date"],
            **cls_info,
            "signal": "SKIP_NO_ODDS",
            "expected_win_rate": 0.0,
            "action_plan": "观望：缺少 Kalshi 总分盘口，不生成买入区间。",
        }

    pred = predict_game(
        active_params,
        consensus_total=float(cons),
        injury_flag=str(game.get("injury_flag", "NORMAL")),
        is_b2b=int(game.get("is_b2b", 0)),
    )
    p_low = pred["pred_low"]
    p_high = pred["pred_high"]
    p_center = pred["pred_center"]
    p_hw = pred["pred_half_width"]

    if tier == "EXTREME_CORE_OUT":
        if hist_n >= 3 and hist_hr >= target_hit_rate:
            signal = "QUALIFIED_70_CAUTIOUS"
            expected_wr = hist_hr
            plan = (
                f"谨慎模拟买入区间 [{p_low:.1f}, {p_high:.1f}]（中枢下移至 {p_center:.1f}，半宽 ±{p_hw:.1f}）；"
                f"极端缺核历史命中率 {hist_hr*100:.1f}% ≥ 70%。仅统计，不下单。"
            )
        else:
            signal = "SKIP_EXTREME_VARIANCE"
            expected_wr = hist_hr if hist_n > 0 else 0.50
            plan = (
                f"建议观望/跳过：极端缺核场次方差过大（历史 {stats.get('adaptive_hits', 0)}/{hist_n} = "
                f"{expected_wr*100:.1f}% < 70%）；若仅做参考则需下移中枢至 {p_center:.1f} 并放宽至 ±{max(p_hw, 21.0):.1f}。"
            )
    elif tier == "NORMAL_B2B":
        if hist_n == 0 or hist_hr >= target_hit_rate:
            signal = "QUALIFIED_70"
            expected_wr = hist_hr if hist_n > 0 else target_hit_rate
            plan = (
                f"模拟买入区间 [{p_low:.1f}, {p_high:.1f}]（含 B2B 疲劳修正中枢 {p_center:.1f}，半宽 ±{p_hw:.1f}），"
                f"目标胜率 ≥ 70%（纯统计，冻结余额 ${FROZEN_LIVE_BALANCE_USD:.2f}）。"
            )
        else:
            signal = "SKIP_BELOW_70"
            expected_wr = hist_hr
            plan = f"建议观望：B2B 分类历史命中率 {hist_hr*100:.1f}% < 70%。"
    else:  # NORMAL_RESTED
        if hist_n == 0 or hist_hr >= target_hit_rate:
            signal = "QUALIFIED_70"
            expected_wr = hist_hr if hist_n > 0 else target_hit_rate
            plan = (
                f"模拟买入区间 [{p_low:.1f}, {p_high:.1f}]（中心 {p_center:.1f}，半宽 ±{p_hw:.1f}），"
                f"常规健康盘历史命中率 {expected_wr*100:.1f}% ≥ 70%（纯统计，不下单）。"
            )
        else:
            signal = "SKIP_BELOW_70"
            expected_wr = hist_hr
            plan = f"建议观望：常规健康盘当前命中率 {hist_hr*100:.1f}% < 70%，等待模型自动校准。"

    return {
        "matchup": game["matchup"],
        "date": game["date"],
        **cls_info,
        "consensus_total": float(cons),
        "pred_center": p_center,
        "pred_half_width": p_hw,
        "pred_low": p_low,
        "pred_high": p_high,
        "signal": signal,
        "expected_win_rate": expected_wr,
        "action_plan": plan,
    }


def run_daily_backtest(
    db_path: Path = DB_PATH,
    target_date: str | None = None,
    save_log: bool = True,
    target_hit_rate: float = TARGET_HIT_RATE,
) -> dict[str, Any]:
    """Run full historical backtest by category and generate >=70% entry analysis."""
    active_params = get_active_model_params(db_path)
    conn = get_connection(db_path)
    try:
        all_games = fetch_games(conn)
        settled = [
            g
            for g in all_games
            if g.get("actual_total") is not None and g.get("consensus_total") is not None
        ]

        if target_date is None and all_games:
            target_date = max(g["date"] for g in all_games)
        target_games = [g for g in all_games if g["date"] == target_date] if target_date else []

        # Group settled games by primary tier
        tier_buckets: dict[str, list[dict[str, Any]]] = {
            "NORMAL_RESTED": [],
            "NORMAL_B2B": [],
            "EXTREME_CORE_OUT": [],
        }
        band_buckets: dict[str, list[dict[str, Any]]] = {}
        for g in settled:
            cls_info = classify_game(g)
            tier_buckets.setdefault(cls_info["primary_tier"], []).append(g)
            band_buckets.setdefault(cls_info["total_band"], []).append(g)

        tier_summaries = [
            _summarize_bucket(tier_buckets[k], k, TIER_LABELS[k], target_hit_rate)
            for k in ("NORMAL_RESTED", "NORMAL_B2B", "EXTREME_CORE_OUT")
        ]
        tier_map = {s["category"]: s for s in tier_summaries}
        band_summaries = [
            _summarize_bucket(v, k, k, target_hit_rate) for k, v in sorted(band_buckets.items())
        ]

        overall = _summarize_bucket(settled, "ALL", "全量回测 (ALL)", target_hit_rate)
        entry_recommendations = [
            analyze_entry_signal(g, tier_map, active_params, target_hit_rate)
            for g in target_games
        ]

        result = {
            "stats_only_mode": True,
            "frozen_live_balance_usd": FROZEN_LIVE_BALANCE_USD,
            "target_hit_rate": target_hit_rate,
            "model_version": active_params.version,
            "target_date": target_date or "NONE",
            "overall": overall,
            "by_tier": tier_summaries,
            "by_total_band": band_summaries,
            "entry_recommendations": entry_recommendations,
        }

        if save_log:
            now_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
            conn.execute(
                """
                INSERT INTO backtest_logs (
                    run_date_cst, settled_count, model_version,
                    baseline_hit_rate, adaptive_hit_rate, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    now_cst,
                    overall["count"],
                    active_params.version,
                    overall["hit_rate"],
                    overall["adaptive_hit_rate"],
                    json.dumps(result, ensure_ascii=False),
                ),
            )
            conn.commit()
    finally:
        conn.close()

    return result


def format_backtest_text(result: dict[str, Any]) -> str:
    """Format backtest & >=70% entry analysis for terminal display."""
    ov = result["overall"]
    lines = [
        "=== NBA P-014 每日自动回测与 ≥70% 胜率买入策略分析 ===",
        f"模式: 纯统计模拟 (冻结实盘余额: ${result['frozen_live_balance_usd']:.2f}) | 模型: {result['model_version']}",
        f"全量回测: 基准 {ov['hits']}/{ov['count']} ({ov['hit_rate']*100:.1f}%) | "
        f"自适应 {ov['adaptive_hits']}/{ov['count']} ({ov['adaptive_hit_rate']*100:.1f}%) | MAE {ov['mae']:.2f}",
        "",
        "[赛事分类回测表现]",
    ]
    for t in result["by_tier"]:
        tag = "✅ 达标(≥70%)" if t["meets_70_target"] else "⚠️ 未达标(<70%)"
        lines.append(
            f"  {t['label']:<26} | {t['count']}场 | 基准 {t['hit_rate']*100:5.1f}% | "
            f"自适应 {t['adaptive_hit_rate']*100:5.1f}% | 均值 {t['mean_residual']:+5.2f} | "
            f"建议70%半宽 ±{t['recommended_half_width_70']:.1f} | {tag}"
        )

    lines.extend(["", f"[目标日期 {result['target_date']} 模拟买入信号 (仅保留 ≥70% 胜率策略)]"])
    for rec in result["entry_recommendations"]:
        lines.append(
            f"  {rec['matchup']:<9} [{rec['primary_tier']:<16}] -> {rec['signal']} | {rec['action_plan']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 Daily Backtest & >=70% Strategy")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--date", type=str, default=None, help="Target slate date YYYY-MM-DD")
    parser.add_argument("--no-log", action="store_true", help="Do not write backtest_logs")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    res = run_daily_backtest(db_path=args.db, target_date=args.date, save_log=not args.no_log)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_backtest_text(res))


if __name__ == "__main__":
    main()
