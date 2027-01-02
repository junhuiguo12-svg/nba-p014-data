"""Calibration and statistical summary engine for NBA P-014."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from scripts.config import (
    DB_PATH,
    DEFAULT_COMPARE_HALF_WIDTHS,
    DEFAULT_HALF_WIDTH,
    EXTREME_INJURY_FLAGS,
    Z_70_PERCENT,
)
from scripts.store import fetch_games, get_connection


@dataclass
class CohortMetrics:
    label: str
    count: int
    hits: int
    hit_rate: float
    mean_residual: float
    stdev_sample: float
    rmse: float
    mae: float
    theoretical_70_half_width: float


@dataclass
class ShadowSummary:
    total_ou_settled: int
    total_ou_wins: int
    total_ou_win_rate: float
    ml_settled: int
    ml_wins: int
    ml_win_rate: float


def compute_cohort_metrics(
    games: Iterable[dict[str, Any]],
    label: str,
    half_width: float = DEFAULT_HALF_WIDTH,
) -> CohortMetrics:
    """Compute hit rate, mean, sample stdev (n-1), RMSE, MAE, and 1.036*stdev."""
    settled = [
        g
        for g in games
        if g.get("actual_total") is not None and g.get("consensus_total") is not None
    ]
    n = len(settled)
    if n == 0:
        return CohortMetrics(
            label=label,
            count=0,
            hits=0,
            hit_rate=0.0,
            mean_residual=0.0,
            stdev_sample=0.0,
            rmse=0.0,
            mae=0.0,
            theoretical_70_half_width=0.0,
        )

    residuals = [float(g["actual_total"]) - float(g["consensus_total"]) for g in settled]
    hits = sum(
        1
        for g in settled
        if (float(g["consensus_total"]) - half_width)
        <= float(g["actual_total"])
        <= (float(g["consensus_total"]) + half_width)
    )
    mean_res = statistics.fmean(residuals)
    stdev_res = statistics.stdev(residuals) if n >= 2 else 0.0
    rmse = math.sqrt(statistics.fmean(r * r for r in residuals))
    mae = statistics.fmean(abs(r) for r in residuals)

    return CohortMetrics(
        label=label,
        count=n,
        hits=hits,
        hit_rate=hits / n,
        mean_residual=mean_res,
        stdev_sample=stdev_res,
        rmse=rmse,
        mae=mae,
        theoretical_70_half_width=Z_70_PERCENT * stdev_res,
    )


def compare_half_widths(
    games: Iterable[dict[str, Any]],
    half_widths: Iterable[float] = DEFAULT_COMPARE_HALF_WIDTHS,
) -> list[dict[str, Any]]:
    """Evaluate hit rate across multiple candidate half-widths."""
    settled = [
        g
        for g in games
        if g.get("actual_total") is not None and g.get("consensus_total") is not None
    ]
    clean = [
        g for g in settled if g.get("injury_flag", "NORMAL") not in EXTREME_INJURY_FLAGS
    ]
    results: list[dict[str, Any]] = []
    for hw in half_widths:
        full_m = compute_cohort_metrics(settled, label="full", half_width=hw)
        clean_m = compute_cohort_metrics(clean, label="clean", half_width=hw)
        results.append(
            {
                "half_width": hw,
                "full_width": hw * 2,
                "full_hits": full_m.hits,
                "full_count": full_m.count,
                "full_hit_rate": full_m.hit_rate,
                "clean_hits": clean_m.hits,
                "clean_count": clean_m.count,
                "clean_hit_rate": clean_m.hit_rate,
            }
        )
    return results


def compute_shadow_summary(games: Iterable[dict[str, Any]]) -> ShadowSummary:
    """Summarize shadow Totals (O/U) and Moneyline win rates."""
    ou_settled = 0
    ou_wins = 0
    ml_settled = 0
    ml_wins = 0

    for g in games:
        st = str(g.get("shadow_total") or "").upper()
        if st.endswith(":WIN") or st.endswith(":LOSS"):
            ou_settled += 1
            if st.endswith(":WIN"):
                ou_wins += 1

        ml = str(g.get("shadow_ml") or "").upper()
        if ml.endswith(":WIN") or ml.endswith(":LOSS"):
            ml_settled += 1
            if ml.endswith(":WIN"):
                ml_wins += 1

    return ShadowSummary(
        total_ou_settled=ou_settled,
        total_ou_wins=ou_wins,
        total_ou_win_rate=(ou_wins / ou_settled) if ou_settled else 0.0,
        ml_settled=ml_settled,
        ml_wins=ml_wins,
        ml_win_rate=(ml_wins / ml_settled) if ml_settled else 0.0,
    )


def compute_adaptive_metrics(games: Iterable[dict[str, Any]]) -> CohortMetrics:
    """Compute metrics on adaptive predictions (pred_center, pred_low, pred_high)."""
    settled = [
        g
        for g in games
        if g.get("actual_total") is not None and g.get("pred_center") is not None
    ]
    n = len(settled)
    if n == 0:
        return CohortMetrics(
            label="自适应模型 (Adaptive)",
            count=0,
            hits=0,
            hit_rate=0.0,
            mean_residual=0.0,
            stdev_sample=0.0,
            rmse=0.0,
            mae=0.0,
            theoretical_70_half_width=0.0,
        )

    residuals = [float(g["actual_total"]) - float(g["pred_center"]) for g in settled]
    hits = sum(
        1
        for g in settled
        if float(g["pred_low"]) <= float(g["actual_total"]) <= float(g["pred_high"])
    )
    mean_res = statistics.fmean(residuals)
    stdev_res = statistics.stdev(residuals) if n >= 2 else 0.0
    rmse = math.sqrt(statistics.fmean(r * r for r in residuals))
    mae = statistics.fmean(abs(r) for r in residuals)
    return CohortMetrics(
        label="自适应模型 (Adaptive)",
        count=n,
        hits=hits,
        hit_rate=hits / n,
        mean_residual=mean_res,
        stdev_sample=stdev_res,
        rmse=rmse,
        mae=mae,
        theoretical_70_half_width=Z_70_PERCENT * stdev_res,
    )


def compute_pace10_metrics(
    db_path: Path = DB_PATH,
    date: str | None = None,
) -> CohortMetrics:
    """Compute calibration metrics for settled Pace10 anchored intervals in prob_predictions."""
    from scripts.prob_pipeline import fetch_prob_predictions

    label = "Pace10 锚定区间 (手机看板)"
    rows = [
        r
        for r in fetch_prob_predictions(db_path=db_path, date=date)
        if r.get("actual_total") is not None and r.get("formula_center") is not None
    ]
    n = len(rows)
    if n == 0:
        return CohortMetrics(
            label=label,
            count=0,
            hits=0,
            hit_rate=0.0,
            mean_residual=0.0,
            stdev_sample=0.0,
            rmse=0.0,
            mae=0.0,
            theoretical_70_half_width=0.0,
        )

    residuals = [float(r["actual_total"]) - float(r["formula_center"]) for r in rows]
    hits = sum(
        1
        for r in rows
        if r.get("formula_is_hit") == 1
        or (
            r.get("exp70_low") is not None
            and r.get("exp70_high") is not None
            and float(r["exp70_low"]) <= float(r["actual_total"]) <= float(r["exp70_high"])
        )
    )
    mean_res = statistics.fmean(residuals)
    stdev_res = statistics.stdev(residuals) if n >= 2 else 0.0
    rmse = math.sqrt(statistics.fmean(x * x for x in residuals))
    mae = statistics.fmean(abs(x) for x in residuals)
    return CohortMetrics(
        label=label,
        count=n,
        hits=hits,
        hit_rate=hits / n,
        mean_residual=mean_res,
        stdev_sample=stdev_res,
        rmse=rmse,
        mae=mae,
        theoretical_70_half_width=Z_70_PERCENT * stdev_res,
    )


def run_calibration(
    db_path: Path = DB_PATH,
    date: str | None = None,
    half_width: float = DEFAULT_HALF_WIDTH,
    compare_widths: tuple[float, ...] = DEFAULT_COMPARE_HALF_WIDTHS,
) -> dict[str, Any]:
    """Run full calibration pipeline against SQLite store."""
    from scripts.model import get_model_status

    conn = get_connection(db_path)
    try:
        games = fetch_games(conn, date=date, settled_only=True)
    finally:
        conn.close()

    clean_games = [
        g for g in games if g.get("injury_flag", "NORMAL") not in EXTREME_INJURY_FLAGS
    ]
    excluded_count = len(games) - len(clean_games)

    full_metrics = compute_cohort_metrics(games, "全量样本 (Full)", half_width=half_width)
    clean_metrics = compute_cohort_metrics(
        clean_games, "剔除极端缺核 (Clean)", half_width=half_width
    )
    adaptive_metrics = compute_adaptive_metrics(games)
    pace10_metrics = compute_pace10_metrics(db_path=db_path, date=date)
    width_comparison = compare_half_widths(games, compare_widths)
    shadow = compute_shadow_summary(games)
    model_status = get_model_status(db_path)
    from scripts.readiness import compute_readiness_metrics

    readiness = compute_readiness_metrics(db_path=db_path, half_width=half_width)

    return {
        "stats_only_mode": True,
        "date_filter": date or "ALL",
        "default_half_width": half_width,
        "excluded_extreme_injury_count": excluded_count,
        "full": asdict(full_metrics),
        "clean": asdict(clean_metrics),
        "adaptive": asdict(adaptive_metrics),
        "pace10_anchored": asdict(pace10_metrics),
        "model_status": model_status,
        "width_comparison": width_comparison,
        "shadow": asdict(shadow),
        "readiness": readiness,
    }


def format_calibration_text(result: dict[str, Any]) -> str:
    """Format calibration output for terminal display."""
    ms = result.get("model_status", {})
    lines = [
        "=== NBA P-014 全场比分范围纯统计校准报告 ===",
        "模式: 纯统计学习与校准",
        f"当前模型: {ms.get('active_version', 'v0-baseline')} | "
        f"已结算 {ms.get('settled_count', 0)} 场 (距下次每15场自动迭代还差 {ms.get('games_until_next_update', 15)} 场)",
        f"样本范围: {result['date_filter']} | 默认半宽: ±{result['default_half_width']:.1f} (全宽 {result['default_half_width'] * 2:.1f})",
        f"剔除极端缺核场次: {result['excluded_extreme_injury_count']}",
        "",
    ]

    for key in ("full", "clean", "adaptive", "pace10_anchored"):
        m = result.get(key)
        if not m:
            continue
        lines.extend(
            [
                f"[{m['label']}]",
                f"  命中率 (Hit Rate) : {m['hits']}/{m['count']} ({m['hit_rate'] * 100:.1f}%)",
                f"  残差均值 (Mean)   : {m['mean_residual']:+.2f}",
                f"  样本标准差 (STDEV): {m['stdev_sample']:.2f}",
                f"  均方根误差 (RMSE) : {m['rmse']:.2f}",
                f"  平均绝对误差 (MAE): {m['mae']:.2f}",
                f"  理论70%半宽 (1.036×STDEV): ±{m['theoretical_70_half_width']:.2f}",
                "",
            ]
        )

    lines.append("[不同半宽历史命中率对比]")
    for w in result["width_comparison"]:
        lines.append(
            f"  ±{w['half_width']:<4.1f} (全宽 {w['full_width']:<4.1f}) | "
            f"全量: {w['full_hits']}/{w['full_count']} ({w['full_hit_rate'] * 100:.1f}%) | "
            f"剔除极端缺核: {w['clean_hits']}/{w['clean_count']} ({w['clean_hit_rate'] * 100:.1f}%)"
        )

    sh = result["shadow"]
    lines.extend(
        [
            "",
            "[影子对照胜率 (仅统计)]",
            f"  常规大小分 (Totals O/U): {sh['total_ou_wins']}/{sh['total_ou_settled']} ({sh['total_ou_win_rate'] * 100:.1f}%)",
            f"  常规独赢 (Moneyline)   : {sh['ml_wins']}/{sh['ml_settled']} ({sh['ml_win_rate'] * 100:.1f}%)",
        ]
    )
    if result.get("readiness"):
        from scripts.readiness import format_readiness_text

        lines.extend(["", format_readiness_text(result["readiness"])])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 calibration & metrics")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--date", type=str, default=None, help="Filter by YYYY-MM-DD")
    parser.add_argument(
        "--half-width", type=float, default=DEFAULT_HALF_WIDTH, help="Target half-width"
    )
    parser.add_argument(
        "--half-widths",
        type=float,
        nargs="+",
        default=list(DEFAULT_COMPARE_HALF_WIDTHS),
        help="Half-widths to compare",
    )
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    result = run_calibration(
        db_path=args.db,
        date=args.date,
        half_width=args.half_width,
        compare_widths=tuple(args.half_widths),
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_calibration_text(result))


if __name__ == "__main__":
    main()
