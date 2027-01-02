"""Weekly self-learning & improvement report generator (every Saturday 07:00 CST).

Pure-statistics learning mode only.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.calibrate import run_calibration
from scripts.config import CHICAGO_TZ, DATA_DIR, DB_PATH, DEFAULT_DASHBOARD_PNG_PATH, DEFAULT_REPORT_PATH, REPORTS_DIR
from scripts.line_backtest import run_closing_line_backtest
from scripts.model import auto_improve_on_settle, get_active_model_params
from scripts.prob_pipeline import settle_prob_predictions
from scripts.report import generate_dashboard_png, generate_html_report

DEFAULT_MD_PATH = REPORTS_DIR / "weekly_improvement_latest.md"
DEFAULT_TXT_PATH = REPORTS_DIR / "weekly_improvement_latest.txt"

_REASON_LABELS: dict[str, str] = {
    "no_new_sufficient_data": "暂无足够新增已结算样本（参数保持稳定）",
    "no_improvement": "候选参数在误差(MAE)与70%命中率上未优于当前版本，保留当前参数防过拟合",
    "holdout_guard_rejected": "样本外时间切分验证未通过（Hold-out 保护触发），拒绝参数更新以防小样本过拟合",
}


def _fmt_param_diff(label: str, before: float, after: float, signed: bool = True) -> str:
    delta = after - before
    fmt = f"{before:+.2f} → {after:+.2f}" if signed else f"{before:.2f} → {after:.2f}"
    if abs(delta) < 1e-6:
        return f"- **{label}**：`{before:+.2f}`（未变化）" if signed else f"- **{label}**：`{before:.2f}`（未变化）"
    return f"- **{label}**：`{fmt}`（变化 `{delta:+.2f}`）"


def run_weekly_improvement(
    db_path: Path = DB_PATH,
    real_games_csv: Path | None = DATA_DIR / "nba_real_games.csv",
    md_out: Path = DEFAULT_MD_PATH,
    txt_out: Path = DEFAULT_TXT_PATH,
    html_out: Path = DEFAULT_REPORT_PATH,
    png_out: Path = DEFAULT_DASHBOARD_PNG_PATH,
    run_reports: bool = True,
) -> dict[str, Any]:
    """Run weekly self-learning, evaluate before vs after, and write a Chinese changelog."""
    now_cst = datetime.now(CHICAGO_TZ)
    ts_str = now_cst.strftime("%Y-%m-%d %H:%M CST")

    # 1. Backfill any unsettled Pace10 predictions against completed games
    pace10_settled = settle_prob_predictions(db_path=db_path)

    # 2. Snapshot current model & calibration metrics BEFORE improvement
    before_params = get_active_model_params(db_path=db_path)
    before_cal = run_calibration(db_path=db_path, date=None)

    # 3. Attempt automatic model self-improvement (with chronological hold-out guard)
    improved, info = auto_improve_on_settle(db_path=db_path)

    # 4. Snapshot AFTER improvement
    after_params = get_active_model_params(db_path=db_path)
    after_cal = run_calibration(db_path=db_path, date=None)

    # 5. Refresh player PPG & real team-leader lookups + closing-line backtest
    roster_refresh_note = "已跳过（离线/测试模式）"
    line_bt: dict[str, Any] | None = None
    if real_games_csv is not None and Path(real_games_csv).exists():
        try:
            from scripts.duckdb_loader import fetch_player_ppg_lookup, refresh_team_leaders_lookup

            ppg_map = fetch_player_ppg_lookup()
            leaders_map = refresh_team_leaders_lookup()
            roster_refresh_note = f"已刷新（球员得分键 `{len(ppg_map)}` 条，球队老大 `{len(leaders_map)}` 队）"
        except Exception as exc:
            roster_refresh_note = f"刷新跳过（沿用本地缓存）: {exc}"
            print(f"[warn] Team leaders / player PPG refresh skipped: {exc}")

        try:
            line_bt = run_closing_line_backtest(
                csv_path=real_games_csv,
                out_json=REPORTS_DIR / "line_backtest_summary.json",
            )
        except Exception as exc:
            print(f"[warn] Closing-line backtest skipped: {exc}")

    # 6. Regenerate static HTML & PNG dashboard
    if run_reports:
        generate_html_report(db_path=db_path, output_path=html_out, date=None)
        generate_dashboard_png(db_path=db_path, output_path=png_out, date=None)

    # 7. Build concise Chinese changelog text
    reason_key = str(info.get("reason", ""))
    if improved:
        status_line = f"**已升级模型版本**：`{before_params.version}` → `{after_params.version}`"
        detail_lines = [
            "本周期新增数据通过了时间切分校验与防过拟合护栏，已自动采纳新参数：",
        ]
    else:
        status_line = f"**保持当前模型版本**：`{after_params.version}`（未触发参数改动）"
        reason_zh = _REASON_LABELS.get(reason_key, reason_key or "未达升级条件")
        detail_lines = [f"原因：{reason_zh}"]
        if reason_key == "holdout_guard_rejected":
            detail_lines.append(
                f"Hold-out 对比：当前 MAE `{info.get('cur_val_mae')}` / 命中率 `{info.get('cur_val_hr')}`"
                f" vs 候选 MAE `{info.get('cand_val_mae')}` / 命中率 `{info.get('cand_val_hr')}`"
            )

    full_m = after_cal["full"]
    clean_m = after_cal["clean"]
    pace10_m = after_cal["pace10_anchored"]
    shadow = after_cal["shadow"]
    adp_before = before_cal["adaptive"]
    adp_after = after_cal["adaptive"]

    lines = [
        f"# NBA P-014 每周自我学习与改进报告（{ts_str}）",
        "",
        "模式：纯统计学习与校准",
        "",
        "## 一、本周结论",
        f"- {status_line}",
        f"- 已结算样本量：**{full_m['count']} 场**（本次补结算 Pace10 预测 **{pace10_settled} 场**）",
        f"- 球队老大 / 球员得分表：{roster_refresh_note}",
    ]
    for d in detail_lines:
        lines.append(f"- {d}")

    lines.extend(
        [
            "",
            "## 二、参数变化明细（改前 → 改后）",
            _fmt_param_diff("常规盘偏差 (normal_bias)", before_params.normal_bias, after_params.normal_bias, signed=True),
            _fmt_param_diff("常规盘半宽 (normal_half_width)", before_params.normal_half_width, after_params.normal_half_width, signed=False),
            _fmt_param_diff("极端缺核偏差 (extreme_bias)", before_params.extreme_bias, after_params.extreme_bias, signed=True),
            _fmt_param_diff("极端缺核半宽 (extreme_half_width)", before_params.extreme_half_width, after_params.extreme_half_width, signed=False),
            _fmt_param_diff("背靠背修正 (b2b_bias)", before_params.b2b_bias, after_params.b2b_bias, signed=True),
            "",
            "## 三、校准指标快照",
            f"- **全量样本 (±18.5)**：`{full_m['hits']}/{full_m['count']} ({full_m['hit_rate']*100:.1f}%)` | MAE `{full_m['mae']:.2f}` | SD `{full_m['stdev_sample']:.2f}`",
            f"- **剔除极端缺核 (Clean)**：`{clean_m['hits']}/{clean_m['count']} ({clean_m['hit_rate']*100:.1f}%)` | MAE `{clean_m['mae']:.2f}` | SD `{clean_m['stdev_sample']:.2f}`",
            f"- **自适应区间 (改前→改后)**：`{adp_before['hits']}/{adp_before['count']} ({adp_before['hit_rate']*100:.1f}%)` → `{adp_after['hits']}/{adp_after['count']} ({adp_after['hit_rate']*100:.1f}%)` | MAE `{adp_before['mae']:.2f}` → `{adp_after['mae']:.2f}`",
            f"- **Pace10 锚定区间**：`{pace10_m['hits']}/{pace10_m['count']} ({pace10_m['hit_rate']*100:.1f}%)` | MAE `{pace10_m['mae']:.2f}`",
            f"- **影子方向统计**：O/U `{shadow['total_ou_wins']}/{shadow['total_ou_settled']} ({shadow['total_ou_win_rate']*100:.1f}%)` | ML `{shadow['ml_wins']}/{shadow['ml_settled']} ({shadow['ml_win_rate']*100:.1f}%)`",
        ]
    )

    if line_bt is not None:
        lines.extend(
            [
                "",
                f"## 四、多赛季收盘线回测（OOF {line_bt['oof_games']} 场，{line_bt['val_range']}）",
            ]
        )
        for row in line_bt["overall"]:
            lines.append(
                f"- **{row['model']}**：MAE `{row['mae']:.3f}` | RMSE `{row['rmse']:.3f}` | "
                f"±18.5 `{row['hit_rate_18_5']*100:.1f}%` | Pace10 `{row['hit_rate_pace10_hw']*100:.1f}%`"
            )

    from scripts.readiness import compute_readiness_metrics, format_readiness_text

    rd = compute_readiness_metrics(db_path=db_path)
    lines.extend(
        [
            "",
            "## 五、实盘成熟度 4 关追踪（纯统计影子模式）",
            "```text",
            format_readiness_text(rd),
            "```",
            "",
            "## 下一步建议",
            "- 若连续两周因样本外护栏未更新，说明当前参数已接近稳定；继续累积真实赛果即可。",
            "- 本报告由每周六 07:00 CST 自动生成，仅供统计学习参考。",
            "",
        ]
    )

    report_text = "\n".join(lines)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.write_text(report_text, encoding="utf-8")
    txt_out.parent.mkdir(parents=True, exist_ok=True)
    txt_out.write_text(report_text, encoding="utf-8")

    return {
        "timestamp_cst": ts_str,
        "improved": improved,
        "before_version": before_params.version,
        "after_version": after_params.version,
        "reason": reason_key,
        "pace10_settled": pace10_settled,
        "md_path": str(md_out),
        "txt_path": str(txt_out),
        "report_text": report_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run weekly NBA P-014 self-learning & improvement")
    parser.add_argument("--db", type=Path, default=DB_PATH)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_PATH)
    parser.add_argument("--txt-out", type=Path, default=DEFAULT_TXT_PATH)
    parser.add_argument("--no-reports", action="store_true", help="Skip HTML/PNG regeneration")
    args = parser.parse_args()

    result = run_weekly_improvement(
        db_path=args.db,
        md_out=args.md_out,
        txt_out=args.txt_out,
        run_reports=not args.no_reports,
    )
    print(result["report_text"])


if __name__ == "__main__":
    main()
