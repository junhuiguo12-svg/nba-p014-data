"""One-command daily orchestrator for NBA P-014 (morning range generation & post-game settlement)."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.backtest import format_backtest_text, run_daily_backtest
from scripts.calibrate import format_calibration_text, run_calibration
from scripts.config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_DASHBOARD_PNG_PATH,
    DEFAULT_HALF_WIDTH,
    DEFAULT_REPORT_PATH,
)
from scripts.fetch_slate import (
    LiveWebDataSource,
    LocalSampleDataSource,
    SlateDataSource,
    run_evening_settlement,
    run_morning_slate,
    today_chicago_str,
)
import time
from scripts.model import auto_improve_on_settle
from scripts.prob_pipeline import REAL_GAMES_CSV, score_slate_probabilities, settle_prob_predictions
from scripts.publish_github import publish_reports_to_github
from scripts.report import generate_dashboard_png, generate_html_report
from scripts.resilience import is_transient_network_error, record_run_status, wait_for_dns
from scripts.store import export_csv, get_connection


def _refresh_real_history_if_live(dry_run: bool) -> None:
    """Refresh local real boxscore CSV on live runs; fall back silently to cached CSV."""
    if dry_run:
        return
    try:
        from scripts.duckdb_loader import fetch_real_games

        fetch_real_games(min_season=2024, out_path=REAL_GAMES_CSV)
    except Exception as exc:  # pragma: no cover - network best-effort
        print(f"[提示] 历史数据刷新跳过（沿用本地缓存）: {exc}")


def _publish_github_if_live(
    *,
    dry_run: bool,
    no_push: bool,
    date: str,
    phase: str,
    report_html: Path,
    dashboard_png: Path,
) -> None:
    """Best-effort commit/push of report files to GitHub for Android App polling."""
    if dry_run or no_push:
        return
    try:
        ok, msg = publish_reports_to_github(
            date=date,
            phase=phase,
            report_html=report_html,
            dashboard_png=dashboard_png,
        )
        tag = "GitHub同步" if ok else "GitHub同步失败"
        print(f"[{tag}] {msg}")
    except Exception as exc:  # pragma: no cover - network best-effort
        print(f"[GitHub同步失败] {exc}")


def _run_with_network_retry(fn, *, dry_run: bool, label: str, max_attempts: int = 2):
    """Run a live fetch callable with exponential backoff retry on transient DNS/network errors."""
    if dry_run:
        return fn()

    dns_ok, resolved, dns_errors = wait_for_dns(max_attempts=5, base_delay=2.0)
    if not dns_ok:
        raise RuntimeError(f"DNS 预检失败（{label}）: {'; '.join(dns_errors)}")

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts and is_transient_network_error(exc):
                print(f"[重试 {attempt}/{max_attempts - 1}] {label} 遇到临时网络异常，8 秒后重试: {exc}")
                time.sleep(8.0)
                continue
            raise
    if last_exc:
        raise last_exc


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 Daily One-Command SOP")
    parser.add_argument("action", choices=("morning", "settle"), help="Daily phase")
    parser.add_argument("--date", type=str, default=today_chicago_str(), help="YYYY-MM-DD (CST)")
    parser.add_argument("--dry-run", action="store_true", help="Run with local sample fixture")
    parser.add_argument("--no-push", action="store_true", help="Skip pushing reports to GitHub")
    parser.add_argument(
        "--skip-started",
        action="store_true",
        help="Skip games that have already tipped off or settled (for pregame refreshes)",
    )
    parser.add_argument("--strict", action="store_true", help="Exit non-zero on network degradation")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DATA_DIR / "sample_slate_2026_12_27.json",
        help="Fixture JSON for --dry-run",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH, help="HTML report path")
    parser.add_argument("--png", type=Path, default=DEFAULT_DASHBOARD_PNG_PATH, help="Dashboard PNG path")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "nba_p014_export.csv", help="CSV export path")
    parser.add_argument("--half-width", type=float, default=DEFAULT_HALF_WIDTH)
    args = parser.parse_args()

    source: SlateDataSource = (
        LocalSampleDataSource(args.fixture) if args.dry_run else LiveWebDataSource()
    )

    if args.action == "morning":
        try:
            n = _run_with_network_retry(
                lambda: run_morning_slate(
                    source,
                    args.date,
                    db_path=args.db,
                    half_width=args.half_width,
                    skip_started=args.skip_started,
                ),
                dry_run=args.dry_run,
                label=f"morning {args.date}",
            )
        except Exception as exc:
            if not args.dry_run and is_transient_network_error(exc):
                record_run_status(
                    status="NETWORK_DEGRADED",
                    date=args.date,
                    phase="morning",
                    message="DNS/网络临时不可用，已保留现有数据库与看板快照，未覆盖数据",
                    error=str(exc),
                )
                print(
                    f"[网络降级] {args.date} morning 无法联网（DNS/网络临时故障），"
                    "已安全保留现有数据库、报告与 GitHub 快照，并记录告警至 logs/daily_alerts.log。"
                )
                if args.strict:
                    raise SystemExit(1)
                return
            record_run_status(
                status="ERROR",
                date=args.date,
                phase="morning",
                message="早盘运行异常",
                error=str(exc),
            )
            raise

        conn = get_connection(args.db)
        try:
            export_csv(conn, args.csv)
        finally:
            conn.close()
        _refresh_real_history_if_live(args.dry_run)
        prob_rows = score_slate_probabilities(db_path=args.db, target_date=args.date)
        bt = run_daily_backtest(db_path=args.db, target_date=args.date, save_log=False)
        out_html = generate_html_report(db_path=args.db, output_path=args.report, half_width=args.half_width)
        out_png = generate_dashboard_png(
            db_path=args.db, output_path=args.png, date=args.date, half_width=args.half_width
        )
        print(
            f"[早盘完成] {args.date} (CST) 已生成 {n} 场 ±{args.half_width:.1f} 范围"
            f"（概率模型评分 {len(prob_rows)} 场） -> "
            f"DB: {args.db}, CSV: {args.csv}, 看板: {out_html}, 图片: {out_png}\n"
        )
        _publish_github_if_live(
            dry_run=args.dry_run,
            no_push=args.no_push,
            date=args.date,
            phase="morning",
            report_html=out_html,
            dashboard_png=out_png,
        )
        if not args.dry_run:
            record_run_status(
                status="OK",
                date=args.date,
                phase="morning",
                message=f"生成 {n} 场，概率评分 {len(prob_rows)} 场",
            )
        print(format_backtest_text(bt))
    else:
        try:
            n = _run_with_network_retry(
                lambda: run_evening_settlement(source, args.date, db_path=args.db),
                dry_run=args.dry_run,
                label=f"settle {args.date}",
            )
        except Exception as exc:
            if not args.dry_run and is_transient_network_error(exc):
                record_run_status(
                    status="NETWORK_DEGRADED",
                    date=args.date,
                    phase="settle",
                    message="DNS/网络临时不可用，已保留现有数据库与看板快照，未覆盖数据",
                    error=str(exc),
                )
                print(
                    f"[网络降级] {args.date} settle 无法联网（DNS/网络临时故障），"
                    "已安全保留现有数据库、报告与 GitHub 快照，并记录告警至 logs/daily_alerts.log。"
                )
                if args.strict:
                    raise SystemExit(1)
                return
            record_run_status(
                status="ERROR",
                date=args.date,
                phase="settle",
                message="赛后结算运行异常",
                error=str(exc),
            )
            raise

        triggered, model_info = auto_improve_on_settle(db_path=args.db)
        conn = get_connection(args.db)
        try:
            export_csv(conn, args.csv)
        finally:
            conn.close()
        _refresh_real_history_if_live(args.dry_run)
        prob_rows = score_slate_probabilities(
            db_path=args.db, target_date=args.date, refresh_dashboard_png=False
        )
        prob_settled = settle_prob_predictions(db_path=args.db, date=args.date)
        cal = run_calibration(db_path=args.db, half_width=args.half_width)
        bt = run_daily_backtest(db_path=args.db, target_date=args.date, save_log=True)
        out_html = generate_html_report(db_path=args.db, output_path=args.report, half_width=args.half_width)
        out_png = generate_dashboard_png(
            db_path=args.db, output_path=args.png, date=args.date, half_width=args.half_width
        )
        print(
            f"[赛后结算完成] {args.date} (CST) 已结算 {n} 场（概率模型评分 {len(prob_rows)} 场 / 锚定区间结算 {prob_settled} 场）"
            f" -> 看板: {out_html}, 图片: {out_png}"
        )
        _publish_github_if_live(
            dry_run=args.dry_run,
            no_push=args.no_push,
            date=args.date,
            phase="settle",
            report_html=out_html,
            dashboard_png=out_png,
        )
        if not args.dry_run:
            record_run_status(
                status="OK",
                date=args.date,
                phase="settle",
                message=f"结算 {n} 场，概率评分 {len(prob_rows)} 场",
            )
        if triggered:
            print(
                f"[模型自动迭代] 已达 {model_info['settled_count']} 场 -> 新版本 {model_info['version']} | "
                f"命中率: {model_info['baseline_hit_rate']*100:.1f}% -> {model_info['adaptive_hit_rate']*100:.1f}% | "
                f"MAE: {model_info['baseline_mae']:.2f} -> {model_info['adaptive_mae']:.2f} | {model_info['notes']}"
            )
        print()
        print(format_calibration_text(cal))
        print()
        print(format_backtest_text(bt))


if __name__ == "__main__":
    main()
