"""Static zero-JS HTML dashboard generator for NBA P-014."""

from __future__ import annotations

import argparse
import html
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.calibrate import run_calibration
from scripts.config import (
    CHICAGO_TZ,
    DB_PATH,
    DEFAULT_DASHBOARD_PNG_PATH,
    DEFAULT_HALF_WIDTH,
    DEFAULT_REPORT_PATH,
    EXTREME_INJURY_FLAGS,
)
from scripts.store import fetch_games, get_connection


def _build_range_svg(games: list[dict[str, Any]]) -> str:
    """Build an inline SVG comparing [range_low, range_high] vs actual_total."""
    ranged_games = [
        g
        for g in games
        if g.get("range_low") is not None and g.get("range_high") is not None
    ]
    if not ranged_games:
        return '<p class="muted">暂无含预测区间的比赛数据</p>'

    width = 860
    left_pad = 120
    right_pad = 50
    top_pad = 28
    row_h = 34
    height = top_pad + len(ranged_games) * row_h + 36
    plot_w = width - left_pad - right_pad

    vals: list[float] = []
    for g in ranged_games:
        vals.extend([float(g["range_low"]), float(g["range_high"])])
        if g.get("actual_total") is not None:
            vals.append(float(g["actual_total"]))
    min_v = min(vals) - 8
    max_v = max(vals) + 8
    span = max(max_v - min_v, 1.0)

    def x_pos(val: float) -> float:
        return left_pad + ((val - min_v) / span) * plot_w

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        f'aria-label="NBA P-014 区间对比图" style="max-width:{width}px;font-family:system-ui,sans-serif;">'
    ]

    # Grid lines every 20 points
    tick_start = int((min_v // 20) * 20)
    tick_end = int(((max_v // 20) + 1) * 20)
    for tick in range(tick_start, tick_end + 1, 20):
        if min_v <= tick <= max_v:
            tx = x_pos(float(tick))
            parts.append(
                f'<line x1="{tx:.1f}" y1="{top_pad - 8}" x2="{tx:.1f}" '
                f'y2="{height - 24}" stroke="#e2e8f0" stroke-dasharray="3,3" />'
            )
            parts.append(
                f'<text x="{tx:.1f}" y="{height - 8}" text-anchor="middle" '
                f'font-size="11" fill="#64748b">{tick}</text>'
            )

    for idx, g in enumerate(ranged_games):
        cy = top_pad + idx * row_h + row_h / 2
        low_x = x_pos(float(g["range_low"]))
        high_x = x_pos(float(g["range_high"]))
        mid_x = x_pos(float(g["consensus_total"]))

        label = html.escape(f"{g['matchup']}")
        parts.append(
            f'<text x="{left_pad - 10}" y="{cy + 4:.1f}" text-anchor="end" '
            f'font-size="12" font-weight="600" fill="#1e293b">{label}</text>'
        )
        # Range bar
        parts.append(
            f'<rect x="{low_x:.1f}" y="{cy - 7:.1f}" width="{max(high_x - low_x, 2):.1f}" '
            f'height="14" rx="4" fill="#dbeafe" stroke="#3b82f6" stroke-width="1.2" />'
        )
        # Consensus center tick
        parts.append(
            f'<line x1="{mid_x:.1f}" y1="{cy - 9:.1f}" x2="{mid_x:.1f}" '
            f'y2="{cy + 9:.1f}" stroke="#1d4ed8" stroke-width="2" />'
        )

        if g.get("actual_total") is not None:
            act = float(g["actual_total"])
            act_x = x_pos(act)
            dot_color = "#16a34a" if g.get("is_hit") == 1 else "#dc2626"
            parts.append(
                f'<circle cx="{act_x:.1f}" cy="{cy:.1f}" r="5.5" '
                f'fill="{dot_color}" stroke="#ffffff" stroke-width="1.5" />'
            )
            parts.append(
                f'<text x="{act_x + 9:.1f}" y="{cy + 4:.1f}" font-size="11" '
                f'font-weight="600" fill="{dot_color}">{int(act)}</text>'
            )
        else:
            parts.append(
                f'<text x="{high_x + 8:.1f}" y="{cy + 4:.1f}" font-size="11" '
                f'fill="#64748b">待赛 ({g["range_low"]:.0f}-{g["range_high"]:.0f})</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _build_residual_summary_html(games: list[dict[str, Any]]) -> str:
    """Build residual bucket distribution summary without JS."""
    settled = [g for g in games if g.get("residual") is not None]
    if not settled:
        return '<p class="muted">暂无已结算残差样本。</p>'

    buckets = [
        ("≤ -18.5 (大幅低于)", lambda r: r < -18.5),
        ("-18.5 ~ -5.0", lambda r: -18.5 <= r < -5.0),
        ("-5.0 ~ +5.0 (核心中枢)", lambda r: -5.0 <= r <= 5.0),
        ("+5.0 ~ +18.5", lambda r: 5.0 < r <= 18.5),
        ("> +18.5 (大幅高于)", lambda r: r > 18.5),
    ]
    total = len(settled)
    rows_html = []
    for label, pred in buckets:
        cnt = sum(1 for g in settled if pred(float(g["residual"])))
        pct = (cnt / total) * 100
        bar_w = max(pct, 2.0) if cnt > 0 else 0.0
        rows_html.append(
            f"<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td>{cnt} / {total} ({pct:.1f}%)</td>"
            f'<td style="width:45%;"><div style="background:#e2e8f0;border-radius:4px;height:12px;">'
            f'<div style="background:#2563eb;width:{bar_w:.1f}%;height:12px;border-radius:4px;"></div>'
            f"</div></td>"
            f"</tr>"
        )
    return (
        "<table><thead><tr><th>残差区间 (Actual - Consensus)</th>"
        "<th>场次占比</th><th>分布</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )


def generate_html_report(
    db_path: Path = DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    date: str | None = None,
    half_width: float = DEFAULT_HALF_WIDTH,
) -> Path:
    """Read SQLite DB and write a static no-JS HTML dashboard."""
    conn = get_connection(db_path)
    try:
        all_games = fetch_games(conn)
        display_games = fetch_games(conn, date=date) if date else all_games
    finally:
        conn.close()

    cal = run_calibration(db_path=db_path, date=date, half_width=half_width)
    full_m = cal["full"]
    clean_m = cal["clean"]
    shadow = cal["shadow"]
    now_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M:%S CST")

    table_rows = []
    for g in display_games:
        res_str = f"{g['residual']:+.1f}" if g["residual"] is not None else "-"
        act_str = str(g["actual_total"]) if g["actual_total"] is not None else "-"
        cons_str = f"{g['consensus_total']:.1f}" if g["consensus_total"] is not None else "-"
        range_str = (
            f"{g['range_low']:.1f} – {g['range_high']:.1f}"
            if g["range_low"] is not None and g["range_high"] is not None
            else "-"
        )
        if g["is_hit"] == 1:
            hit_badge = '<span class="badge hit">命中</span>'
        elif g["is_hit"] == 0:
            hit_badge = '<span class="badge miss">未命中</span>'
        else:
            hit_badge = '<span class="badge pending">待结算</span>'

        inj_flag = html.escape(str(g.get("injury_flag", "NORMAL")))
        odds_src = html.escape(str(g.get("odds_source", "") or "-"))
        table_rows.append(
            "<tr>"
            f"<td>{html.escape(str(g['date']))}</td>"
            f"<td><strong>{html.escape(str(g['matchup']))}</strong></td>"
            f"<td>{html.escape(str(g.get('tipoff_cst', '')))}</td>"
            f"<td>{cons_str}</td>"
            f"<td>{odds_src}</td>"
            f"<td>{range_str}</td>"
            f"<td>{inj_flag}</td>"
            f"<td>{html.escape(str(g.get('final_score', '') or '-'))}</td>"
            f"<td>{act_str}</td>"
            f"<td>{res_str}</td>"
            f"<td>{hit_badge}</td>"
            f"<td>{html.escape(str(g.get('shadow_total', '') or '-'))}</td>"
            f"<td>{html.escape(str(g.get('shadow_ml', '') or '-'))}</td>"
            f"<td>{html.escape(str(g.get('notes', '') or ''))}</td>"
            "</tr>"
        )

    width_rows = []
    for w in cal["width_comparison"]:
        width_rows.append(
            "<tr>"
            f"<td>±{w['half_width']:.1f} (全宽 {w['full_width']:.1f})</td>"
            f"<td>{w['full_hits']}/{w['full_count']} ({w['full_hit_rate'] * 100:.1f}%)</td>"
            f"<td>{w['clean_hits']}/{w['clean_count']} ({w['clean_hit_rate'] * 100:.1f}%)</td>"
            "</tr>"
        )

    from scripts.prob_pipeline import fetch_prob_predictions

    prob_preds = fetch_prob_predictions(db_path=db_path, date=date)
    if prob_preds:
        prob_rows_html = []
        for p in prob_preds:
            edge_str = f"{p['best_edge']*100:+.1f}%" if p.get("best_edge") is not None else "-"
            mkt_str = f"{p['best_p_market']*100:.1f}%" if p.get("best_p_market") is not None else "-"
            prob_rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(p['date']))}</td>"
                f"<td><strong>{html.escape(str(p['matchup']))}</strong></td>"
                f"<td>{p['mu']:.1f} ± {p['sigma']:.1f}</td>"
                f"<td>{p['p_lt_215']*100:.1f}%</td>"
                f"<td>{p['p_215_225']*100:.1f}%</td>"
                f"<td>{p['p_225_235']*100:.1f}%</td>"
                f"<td>{p['p_gt_235']*100:.1f}%</td>"
                f"<td>{html.escape(str(p.get('best_bucket') or '-'))}</td>"
                f"<td>{p['best_p_model']*100:.1f}% / {mkt_str}</td>"
                f"<td>{edge_str}</td>"
                f"<td>{p['best_frac_kelly']*100:.2f}%</td>"
                "</tr>"
            )
        prob_section_html = (
            '<div class="section">'
            "<h2>概率分布分档与凯利建议（Student-t | Ridge+LightGBM | 纯统计不下单）</h2>"
            '<p class="muted">模型默认参数：lgb_weight=0.15, conformal_target=0.66, df=6.0（基于真实历史常规赛 5 折时间切分调优）。'
            '参考盘口概率基于当前 consensus_total 推算，仅作统计对比，不构成交易指令。</p>'
            "<table><thead><tr>"
            "<th>日期</th><th>对阵</th><th>μ ± σ</th><th>&lt;215</th><th>215-225</th>"
            "<th>225-235</th><th>&gt;235</th><th>最优档位</th><th>p_model / p_mkt</th>"
            "<th>Edge</th><th>FracKelly</th>"
            f"</tr></thead><tbody>{''.join(prob_rows_html)}</tbody></table></div>"
        )
    else:
        prob_section_html = ""

    from scripts.html_version import next_version

    report_ver, report_ver_ts = next_version("nba_p014_report.html", default="v1.0")

    html_doc = f"""<!DOCTYPE html>
<!-- VERSION: {report_ver} -->
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NBA P-014 全场比分范围纯统计校准看板</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  .header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; margin-bottom: 20px; }}
  .header h1 {{ margin: 0; font-size: 22px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .ver-badge {{ display: inline-block; font-size: 11px; font-weight: 700; color: #1d4ed8; background: #dbeafe; border: 1px solid #bfdbfe; padding: 2px 8px; border-radius: 999px; letter-spacing: 0.2px; }}
  .meta {{ font-size: 13px; color: #475569; }}
  .banner {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; padding: 10px 14px; font-size: 13px; color: #1e40af; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 22px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .card .label {{ font-size: 12px; color: #64748b; margin-bottom: 6px; }}
  .card .val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
  .card .sub {{ font-size: 12px; color: #475569; margin-top: 4px; }}
  .section {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 18px; margin-bottom: 20px; overflow-x: auto; }}
  .section h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
  th {{ background: #f8fafc; color: #475569; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .hit {{ background: #dcfce7; color: #166534; }}
  .miss {{ background: #fee2e2; color: #991b1b; }}
  .pending {{ background: #e2e8f0; color: #475569; }}
  .muted {{ color: #64748b; font-size: 13px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>NBA P-014 全场比分范围纯统计与校准看板 <span class="ver-badge">{report_ver}</span></h1>
    <div class="meta">版本: {report_ver} ({report_ver_ts}) | 生成时间: {now_cst} | 筛选日期: {html.escape(date or 'ALL')}</div>
  </div>
  <div class="banner">
    <strong>模式声明：</strong> 纯统计学习与校准模式（仅供统计研究，不涉及任何实盘交易或资金）。默认预测区间：Consensus ±{half_width:.1f}（目标命中率 70%）。
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">全量命中率 (Full)</div>
      <div class="val">{full_m['hits']}/{full_m['count']} ({full_m['hit_rate']*100:.1f}%)</div>
      <div class="sub">Mean: {full_m['mean_residual']:+.2f} | STDEV: {full_m['stdev_sample']:.2f}</div>
    </div>
    <div class="card">
      <div class="label">剔除极端缺核 (Clean)</div>
      <div class="val">{clean_m['hits']}/{clean_m['count']} ({clean_m['hit_rate']*100:.1f}%)</div>
      <div class="sub">Mean: {clean_m['mean_residual']:+.2f} | STDEV: {clean_m['stdev_sample']:.2f}</div>
    </div>
    <div class="card">
      <div class="label">Pace10 锚定区间 (手机看板)</div>
      <div class="val">{cal['pace10_anchored']['hits']}/{cal['pace10_anchored']['count']} ({cal['pace10_anchored']['hit_rate']*100:.1f}%)</div>
      <div class="sub">MAE: {cal['pace10_anchored']['mae']:.2f} | STDEV: {cal['pace10_anchored']['stdev_sample']:.2f}</div>
    </div>
    <div class="card">
      <div class="label">误差与理论 70% 半宽</div>
      <div class="val">±{full_m['theoretical_70_half_width']:.2f}</div>
      <div class="sub">全量 RMSE: {full_m['rmse']:.2f} | MAE: {full_m['mae']:.2f}</div>
    </div>
    <div class="card">
      <div class="label">影子对照胜率 (仅统计)</div>
      <div class="val">O/U {shadow['total_ou_win_rate']*100:.1f}%</div>
      <div class="sub">O/U: {shadow['total_ou_wins']}/{shadow['total_ou_settled']} | ML: {shadow['ml_wins']}/{shadow['ml_settled']} ({shadow['ml_win_rate']*100:.1f}%)</div>
    </div>
  </div>

  <div class="section">
    <h2>±{half_width:.1f} 预测区间 vs 实际总分对比图 (蓝线=中枢, 绿点=命中, 红点=未命中)</h2>
    {_build_range_svg(display_games)}
  </div>

  <div class="section">
    <h2>残差分布摘要 & 不同半宽历史对比</h2>
    {_build_residual_summary_html(display_games)}
    <br />
    <table>
      <thead><tr><th>候选半宽</th><th>全量命中率</th><th>剔除极端缺核命中率</th></tr></thead>
      <tbody>{''.join(width_rows)}</tbody>
    </table>
  </div>

  <div class="section">
    <h2>比赛追踪明细表</h2>
    <table>
      <thead>
        <tr>
          <th>日期</th><th>对阵</th><th>开球(CST)</th><th>中枢</th><th>盘口来源</th><th>预测区间</th>
          <th>伤停标记</th><th>终场比分</th><th>实际总分</th><th>残差</th>
          <th>命中</th><th>影子大小分</th><th>影子独赢</th><th>备注</th>
        </tr>
      </thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </div>
  {prob_section_html}
</div>
</body>
</html>
"""
    rd = cal.get("readiness")
    if rd:
        cov = rd["coverage"]
        rcal = rd["calibration"]
        rclv = rd["clv"]
        rsl = rd["slices"]
        brier_txt = (
            f"模型 {rcal['model_brier']:.4f} vs 市场 {rcal['market_brier']:.4f} | "
            f"LogLoss {rcal['model_logloss']:.4f} vs {rcal['market_logloss']:.4f} | "
            f"净EV {rcal['net_ev_per_unit']:+.4f} ({html.escape(str(rcal['quotes_source']))})"
            if rcal["n_scored"] > 0
            else "暂无已结算 bucket 预测样本"
        )
        clv_txt = (
            f"{rclv['mean_clv']:+.2f} 分 (正占比 {rclv['positive_clv_rate']*100:.1f}%, n={rclv['n_moved']})"
            if rclv["n_moved"] > 0
            else "待累积非零变盘样本"
        )
        readiness_html = (
            '<div class="section">'
            f"<h2>实盘成熟度 4 关追踪（纯统计影子模式 · {html.escape(str(rd['status']))}）</h2>"
            '<div class="grid">'
            f'<div class="card"><div class="label">1. 样本进度 (目标 {cov["target_samples"]})</div>'
            f'<div class="val">{cov["settled_count"]}/{cov["target_samples"]} ({cov["progress_pct"]:.1f}%)</div>'
            f'<div class="sub">bid/ask快照: {cov["games_with_quotes"]} | 让分spread: {cov["games_with_spread"]}</div></div>'
            f'<div class="card"><div class="label">2. 概率校准 &amp; 扣费净EV (n={rcal["n_scored"]})</div>'
            f'<div class="val" style="font-size:15px;">{brier_txt}</div>'
            f'<div class="sub">half-spread: {rcal["avg_half_spread_used"]:.3f} | 含 Kalshi 手续费估算</div></div>'
            f'<div class="card"><div class="label">3. CLV (早盘→收盘优势)</div>'
            f'<div class="val" style="font-size:18px;">{clv_txt}</div>'
            f'<div class="sub">open_total覆盖: {cov["games_with_open"]} | 非零变盘: {cov["games_with_line_move"]}</div></div>'
            f'<div class="card"><div class="label">4. 高波动切片</div>'
            f'<div class="val" style="font-size:14px;">缺核 {rsl["extreme_core_out"]["hits"]}/{rsl["extreme_core_out"]["n"]} | B2B+大让分 {rsl["b2b_big_spread"]["hits"]}/{rsl["b2b_big_spread"]["n"]}</div>'
            f'<div class="sub">常规休息: {rsl["normal_rested"]["hits"]}/{rsl["normal_rested"]["n"]} (MAE {rsl["normal_rested"]["mae"]:.2f})</div></div>'
            "</div></div>"
        )
    else:
        readiness_html = ""

    html_doc = html_doc.replace("</div>\n</body>", f"  {readiness_html}\n</div>\n</body>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path


def generate_dashboard_png(
    db_path: Path = DB_PATH,
    output_path: Path = DEFAULT_DASHBOARD_PNG_PATH,
    date: str | None = None,
    half_width: float = DEFAULT_HALF_WIDTH,
) -> Path:
    """Render a clean summary dashboard PNG (KPIs + daily range/Kalshi/injury chart)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    conn = get_connection(db_path)
    try:
        all_games = fetch_games(conn)
        if date is None and all_games:
            date = max(g["date"] for g in all_games)
        display_games = fetch_games(conn, date=date) if date else all_games
    finally:
        conn.close()

    overall_cal = run_calibration(db_path=db_path, date=None, half_width=half_width)
    full_m = overall_cal["full"]
    clean_m = overall_cal["clean"]
    pace10_m = overall_cal["pace10_anchored"]
    shadow = overall_cal["shadow"]
    now_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST")

    n_games = max(len(display_games), 1)
    fig_h = max(6.8, 2.8 + n_games * 0.52)
    fig = plt.figure(figsize=(14, fig_h), dpi=160, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.3, max(n_games * 0.55, 3.0)], hspace=0.22)

    # Top panel: Title + 5 KPI cards
    ax_kpi = fig.add_subplot(gs[0])
    ax_kpi.set_xlim(0, 100)
    ax_kpi.set_ylim(0, 10)
    ax_kpi.axis("off")

    ax_kpi.text(
        0.5,
        9.1,
        f"NBA P-014 Daily Overview & Calibration Dashboard  |  Slate: {date or 'ALL'}",
        fontsize=15,
        fontweight="bold",
        color="#0f172a",
        va="top",
    )
    ax_kpi.text(
        0.5,
        7.3,
        f"Statistical Learning Mode Only  |  "
        f"Range: Consensus +/-{half_width:.1f}  |  Generated: {now_cst}",
        fontsize=9.5,
        color="#475569",
        va="top",
    )

    cards = [
        (
            "FULL HIT RATE",
            f"{full_m['hits']}/{full_m['count']} ({full_m['hit_rate']*100:.1f}%)",
            f"Mean {full_m['mean_residual']:+.2f} | SD {full_m['stdev_sample']:.2f}",
            "#eff6ff",
            "#3b82f6",
        ),
        (
            "CLEAN (NO EXTREME)",
            f"{clean_m['hits']}/{clean_m['count']} ({clean_m['hit_rate']*100:.1f}%)",
            f"Mean {clean_m['mean_residual']:+.2f} | SD {clean_m['stdev_sample']:.2f}",
            "#f0fdf4",
            "#22c55e",
        ),
        (
            "PACE10 ANCHORED",
            f"{pace10_m['hits']}/{pace10_m['count']} ({pace10_m['hit_rate']*100:.1f}%)",
            f"MAE {pace10_m['mae']:.2f} | SD {pace10_m['stdev_sample']:.2f}",
            "#ecfeff",
            "#06b6d4",
        ),
        (
            "SHADOW WIN RATE",
            f"O/U {shadow['total_ou_win_rate']*100:.1f}% | ML {shadow['ml_win_rate']*100:.1f}%",
            f"O/U {shadow['total_ou_wins']}/{shadow['total_ou_settled']} | ML {shadow['ml_wins']}/{shadow['ml_settled']}",
            "#faf5ff",
            "#a855f7",
        ),
        (
            "ERROR & 70% HW",
            f"MAE {full_m['mae']:.2f} / RMSE {full_m['rmse']:.2f}",
            f"1.036xSD: +/-{full_m['theoretical_70_half_width']:.2f}",
            "#fff7ed",
            "#f97316",
        ),
    ]

    card_w = 18.8
    gap = 1.25
    for idx, (title, main_val, sub_val, bg, border) in enumerate(cards):
        x0 = 0.5 + idx * (card_w + gap)
        rect = mpatches.FancyBboxPatch(
            (x0, 0.6),
            card_w,
            5.2,
            boxstyle="round,pad=0.3,rounding_size=0.4",
            facecolor=bg,
            edgecolor=border,
            linewidth=1.3,
        )
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0 + 0.65, 4.9, title, fontsize=7.4, fontweight="bold", color="#475569")
        ax_kpi.text(x0 + 0.65, 2.9, main_val, fontsize=9.2, fontweight="bold", color="#0f172a")
        ax_kpi.text(x0 + 0.65, 1.2, sub_val, fontsize=7.0, color="#334155")

    from scripts.prob_pipeline import fetch_prob_predictions

    tier_map: dict[str, str] = {}
    move_map: dict[str, float | None] = {}
    for pp in fetch_prob_predictions(db_path=db_path, date=date):
        key = str(pp.get("matchup") or "")
        if pp.get("confidence_tier"):
            tier_map[key] = str(pp["confidence_tier"])
        if pp.get("line_move") is not None:
            move_map[key] = float(pp["line_move"])

    # Bottom panel: Matchup range vs Kalshi consensus & injury highlights
    ax = fig.add_subplot(gs[1])
    ax.set_facecolor("#ffffff")

    if not display_games:
        ax.text(0.5, 0.5, "No games available for selected date.", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        ordered = list(reversed(display_games))
        y_positions = list(range(len(ordered)))
        vals: list[float] = []
        for g in ordered:
            if g.get("range_low") is not None and g.get("range_high") is not None:
                vals.extend([float(g["range_low"]), float(g["range_high"])])
            if g.get("actual_total") is not None:
                vals.append(float(g["actual_total"]))

        min_x = (min(vals) - 10) if vals else 170.0
        max_x = (max(vals) + 52) if vals else 296.0  # extra right room for annotations

        for y, g in zip(y_positions, ordered):
            is_extreme = str(g.get("injury_flag", "NORMAL")) in EXTREME_INJURY_FLAGS
            bar_face = "#fee2e2" if is_extreme else "#dbeafe"
            bar_edge = "#dc2626" if is_extreme else "#2563eb"
            cons = g.get("consensus_total")
            r_low = g.get("range_low")
            r_high = g.get("range_high")

            if r_low is not None and r_high is not None and cons is not None:
                ax.barh(
                    y,
                    float(r_high) - float(r_low),
                    left=float(r_low),
                    height=0.56,
                    color=bar_face,
                    edgecolor=bar_edge,
                    linewidth=1.4,
                    zorder=2,
                )
                ax.scatter(
                    [float(cons)],
                    [y],
                    color="#1e3a8a" if not is_extreme else "#991b1b",
                    marker="D",
                    s=36,
                    zorder=4,
                )

                shadow_t = str(g.get("shadow_total") or "-").split(":")[0]
                shadow_m = str(g.get("shadow_ml") or "-").split(":")[0]
                inj_tag = " [EXTREME_OUT]" if is_extreme else ""
                m_key = str(g.get("matchup") or "")
                tier = tier_map.get(m_key, "")
                tier_tag = f" [{tier}]" if tier else ""
                mv = g.get("line_move") if g.get("line_move") is not None else move_map.get(m_key)
                mv_tag = f" MV{float(mv):+.1f}" if mv is not None and abs(float(mv)) >= 1.5 else ""
                src_label = str(g.get("odds_source") or "Kalshi")
                note_txt = (
                    f"{src_label} {cons:.1f}{mv_tag} [{r_low:.0f}-{r_high:.0f}] | "
                    f"O/U:{shadow_t} ML:{shadow_m}{tier_tag}{inj_tag}"
                )
                text_anchor = float(r_high)
                if g.get("actual_total") is not None and float(g["actual_total"]) > text_anchor:
                    text_anchor = float(g["actual_total"]) + 1.0
                ax.text(
                    text_anchor + 1.8,
                    y,
                    note_txt,
                    va="center",
                    ha="left",
                    fontsize=8.0,
                    fontweight="bold" if is_extreme else "normal",
                    color="#991b1b" if is_extreme else "#1e293b",
                )

            if g.get("actual_total") is not None:
                act = float(g["actual_total"])
                hit = g.get("is_hit") == 1
                ax.scatter(
                    [act],
                    [y],
                    color="#16a34a" if hit else "#dc2626",
                    edgecolor="#ffffff",
                    linewidth=1.2,
                    s=70,
                    zorder=5,
                )
                ax.text(
                    act,
                    y + 0.34,
                    f"{int(act)}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#15803d" if hit else "#b91c1c",
                )

        y_labels = [
            f"{g['matchup']} ({str(g.get('tipoff_cst', '')).replace(f'{date} ', '').replace(' CST', '')})"
            if date
            else g["matchup"]
            for g in ordered
        ]
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(-0.7, len(ordered) - 0.3)
        ax.grid(axis="x", linestyle="--", alpha=0.45, color="#cbd5e1", zorder=1)
        ax.set_xlabel("Total Points (Consensus +/-18.5 Range vs Actual)", fontsize=9.5, color="#334155")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        legend_handles = [
            mpatches.Patch(facecolor="#dbeafe", edgecolor="#2563eb", label="NORMAL (+/-18.5)"),
            mpatches.Patch(facecolor="#fee2e2", edgecolor="#dc2626", label="EXTREME_CORE_OUT (+/-18.5)"),
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#1e3a8a", markersize=7, label="Kalshi Consensus"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a34a", markersize=7, label="Actual (Hit)"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#dc2626", markersize=7, label="Actual (Miss)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=5,
            fontsize=8,
            frameon=True,
            facecolor="#ffffff",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NBA P-014 static HTML & PNG reports")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_REPORT_PATH, help="Output HTML path"
    )
    parser.add_argument(
        "--png", type=Path, default=DEFAULT_DASHBOARD_PNG_PATH, help="Output PNG path"
    )
    parser.add_argument("--date", type=str, default=None, help="Filter by YYYY-MM-DD")
    parser.add_argument(
        "--half-width", type=float, default=DEFAULT_HALF_WIDTH, help="Range half-width"
    )
    args = parser.parse_args()

    out_html = generate_html_report(
        db_path=args.db,
        output_path=args.output,
        date=args.date,
        half_width=args.half_width,
    )
    out_png = generate_dashboard_png(
        db_path=args.db,
        output_path=args.png,
        date=args.date,
        half_width=args.half_width,
    )
    print(f"Generated static HTML report: {out_html}")
    print(f"Generated dashboard PNG: {out_png}")


if __name__ == "__main__":
    main()
