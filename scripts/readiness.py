"""Forward-validation readiness tracker for NBA P-014 (Pure-Statistics Mode Only).

Tracks the 4 objective gates required to evaluate long-term statistical robustness:
  1. Sample progress (settled count vs target 300+, bid/ask quote & spread coverage)
  2. Proper scoring rules: Model vs Market Brier / LogLoss + fee/spread-adjusted net EV proxy
  3. Closing Line Value (CLV): open_total -> consensus_total aligned with model lean
  4. High-volatility slices: NORMAL_RESTED, EXTREME_CORE_OUT, B2B, B2B_BIG_SPREAD
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from scripts.config import DB_PATH, DEFAULT_HALF_WIDTH, EXTREME_INJURY_FLAGS
from scripts.store import fetch_games, get_connection

TARGET_READINESS_SAMPLES = 300
KALSHI_TAKER_FEE_COEF = 0.07
DEFAULT_HALF_SPREAD = 0.02  # conservative 2¢ fallback when bid/ask quote is absent
EPS = 1e-6


def _clip_prob(p: float) -> float:
    return max(EPS, min(1.0 - EPS, float(p)))


def kalshi_taker_fee(price: float) -> float:
    """Standard Kalshi taker fee approximation per $1 contract: 0.07 * p * (1 - p)."""
    p = _clip_prob(price)
    return KALSHI_TAKER_FEE_COEF * p * (1.0 - p)


def _bucket_hit(bucket: str, actual_total: float) -> bool | None:
    b = str(bucket or "").strip()
    if b == "<215":
        return actual_total < 215.0
    if b == "215-225":
        return 215.0 <= actual_total < 225.0
    if b == "225-235":
        return 225.0 <= actual_total < 235.0
    if b == ">235":
        return actual_total >= 235.0
    return None


def _avg_quote_half_spread(games: list[dict[str, Any]]) -> tuple[float, int]:
    spreads: list[float] = []
    games_with_quotes = 0
    for g in games:
        raw = str(g.get("kalshi_quotes_json") or "").strip()
        if not raw:
            continue
        try:
            qmap = json.loads(raw)
        except Exception:
            continue
        if isinstance(qmap, dict) and qmap:
            games_with_quotes += 1
            for q in qmap.values():
                if isinstance(q, dict) and q.get("spread") is not None:
                    sp = float(q["spread"])
                    if 0.0 <= sp <= 0.30:
                        spreads.append(sp / 2.0)
    if spreads:
        return round(statistics.fmean(spreads), 4), games_with_quotes
    return DEFAULT_HALF_SPREAD, games_with_quotes


def _slice_stats(rows: list[dict[str, Any]], half_width: float = DEFAULT_HALF_WIDTH) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0, "hits": 0, "hit_rate": 0.0, "mean_resid": 0.0, "mae": 0.0, "sd": 0.0}
    resids = [float(g["actual_total"]) - float(g["consensus_total"]) for g in rows]
    hits = sum(1 for r in resids if abs(r) <= half_width)
    return {
        "n": n,
        "hits": hits,
        "hit_rate": round(hits / n, 4),
        "mean_resid": round(statistics.fmean(resids), 2),
        "mae": round(statistics.fmean(abs(r) for r in resids), 2),
        "sd": round(statistics.stdev(resids), 2) if n >= 2 else 0.0,
    }


def compute_readiness_metrics(
    db_path: Path = DB_PATH,
    target_samples: int = TARGET_READINESS_SAMPLES,
    half_width: float = DEFAULT_HALF_WIDTH,
) -> dict[str, Any]:
    """Compute all 4 readiness evaluation gates from SQLite store."""
    from scripts.prob_pipeline import fetch_prob_predictions

    conn = get_connection(db_path)
    try:
        all_games = fetch_games(conn)
    finally:
        conn.close()

    settled_games = [
        g for g in all_games if g.get("actual_total") is not None and g.get("consensus_total") is not None
    ]
    prob_rows = fetch_prob_predictions(db_path=db_path)
    prob_by_key = {(str(p.get("date")), str(p.get("matchup"))): p for p in prob_rows}

    # Gate 1: Sample & Data Coverage
    avg_half_spread, games_with_quotes = _avg_quote_half_spread(all_games)
    games_with_spread = sum(1 for g in all_games if g.get("close_spread_abs") is not None)
    games_with_open = sum(1 for g in all_games if g.get("open_total") is not None)
    games_with_move = sum(
        1 for g in all_games if g.get("line_move") is not None and abs(float(g["line_move"])) > 1e-6
    )

    # Gate 2: Brier / LogLoss & Fee+Spread-Adjusted EV proxy on settled bucket signals
    m_brier: list[float] = []
    k_brier: list[float] = []
    m_ll: list[float] = []
    k_ll: list[float] = []
    gross_ev: list[float] = []
    net_ev: list[float] = []

    for p in prob_rows:
        act = p.get("actual_total")
        pm = p.get("best_p_model")
        pk = p.get("best_p_market")
        bkt = p.get("best_bucket")
        if act is None or pm is None or pk is None or not bkt:
            continue
        y_hit = _bucket_hit(str(bkt), float(act))
        if y_hit is None:
            continue
        y = 1.0 if y_hit else 0.0
        pm_c = _clip_prob(float(pm))
        pk_c = _clip_prob(float(pk))
        m_brier.append((pm_c - y) ** 2)
        k_brier.append((pk_c - y) ** 2)
        m_ll.append(-(y * math.log(pm_c) + (1.0 - y) * math.log(1.0 - pm_c)))
        k_ll.append(-(y * math.log(pk_c) + (1.0 - y) * math.log(1.0 - pk_c)))
        # Simulated contract EV per $1 notional (pure statistical benchmark)
        ask_est = min(0.99, pk_c + avg_half_spread)
        fee = kalshi_taker_fee(ask_est)
        gross_ev.append(y - pk_c)
        net_ev.append(y - ask_est - fee)

    n_prob = len(m_brier)
    calibration = {
        "n_scored": n_prob,
        "model_brier": round(statistics.fmean(m_brier), 4) if n_prob else None,
        "market_brier": round(statistics.fmean(k_brier), 4) if n_prob else None,
        "model_logloss": round(statistics.fmean(m_ll), 4) if n_prob else None,
        "market_logloss": round(statistics.fmean(k_ll), 4) if n_prob else None,
        "gross_ev_per_unit": round(statistics.fmean(gross_ev), 4) if n_prob else None,
        "net_ev_per_unit": round(statistics.fmean(net_ev), 4) if n_prob else None,
        "avg_half_spread_used": avg_half_spread,
        "quotes_source": "real_bid_ask" if games_with_quotes > 0 else "fallback_2c",
    }

    # Gate 3: Closing Line Value (CLV) aligned with model lean
    clv_vals: list[float] = []
    for g in all_games:
        open_t = g.get("open_total")
        curr_t = g.get("consensus_total")
        if open_t is None or curr_t is None:
            continue
        move = float(curr_t) - float(open_t)
        if abs(move) < 1e-6:
            continue
        key = (str(g.get("date")), str(g.get("matchup")))
        pr = prob_by_key.get(key, {})
        lean_dir = 0.0
        if pr.get("stat_center") is not None:
            diff = float(pr["stat_center"]) - float(open_t)
            if abs(diff) >= 0.5:
                lean_dir = 1.0 if diff > 0 else -1.0
        if lean_dir == 0.0:
            st = str(g.get("shadow_total") or "").upper()
            if st.startswith("OVER"):
                lean_dir = 1.0
            elif st.startswith("UNDER"):
                lean_dir = -1.0
        if lean_dir != 0.0:
            clv_vals.append(lean_dir * move)

    n_clv = len(clv_vals)
    clv = {
        "n_moved": n_clv,
        "mean_clv": round(statistics.fmean(clv_vals), 2) if n_clv else None,
        "positive_clv_rate": round(sum(1 for x in clv_vals if x > 0) / n_clv, 4) if n_clv else None,
    }

    # Gate 4: High-volatility slices
    normal_rested = [
        g for g in settled_games
        if g.get("injury_flag", "NORMAL") not in EXTREME_INJURY_FLAGS and int(g.get("is_b2b") or 0) == 0
    ]
    extreme_out = [
        g for g in settled_games
        if g.get("injury_flag", "NORMAL") in EXTREME_INJURY_FLAGS
    ]
    b2b_all = [g for g in settled_games if int(g.get("is_b2b") or 0) == 1]
    b2b_big_spread = [
        g for g in settled_games
        if int(g.get("is_b2b") or 0) == 1
        and g.get("close_spread_abs") is not None
        and abs(float(g["close_spread_abs"])) >= 8.0
    ]

    slices = {
        "normal_rested": _slice_stats(normal_rested, half_width=half_width),
        "extreme_core_out": _slice_stats(extreme_out, half_width=half_width),
        "b2b": _slice_stats(b2b_all, half_width=half_width),
        "b2b_big_spread": _slice_stats(b2b_big_spread, half_width=half_width),
    }

    # Gate verdict
    n_settled = len(settled_games)
    unmet: list[str] = []
    if n_settled < target_samples:
        unmet.append(f"样本不足 ({n_settled}/{target_samples})")
    if games_with_quotes == 0:
        unmet.append("尚无真实 bid/ask 盘口快照")
    if n_prob < 30 or (
        calibration["model_brier"] is not None
        and calibration["market_brier"] is not None
        and calibration["model_brier"] >= calibration["market_brier"]
    ):
        unmet.append("扣费后概率校准未显著优于市场")
    if n_clv < 30 or (clv["mean_clv"] is not None and clv["mean_clv"] <= 0):
        unmet.append("CLV 样本不足或未稳定为正")
    if slices["extreme_core_out"]["n"] < 50:
        unmet.append(f"极端缺核样本不足 ({slices['extreme_core_out']['n']}/50)")

    return {
        "stats_only_mode": True,
        "status": "READY_FOR_REVIEW" if not unmet else "SHADOW_LEARNING",
        "unmet_gates": unmet,
        "coverage": {
            "settled_count": n_settled,
            "target_samples": target_samples,
            "progress_pct": round(min(100.0, n_settled / max(target_samples, 1) * 100.0), 1),
            "games_with_open": games_with_open,
            "games_with_line_move": games_with_move,
            "games_with_quotes": games_with_quotes,
            "games_with_spread": games_with_spread,
        },
        "calibration": calibration,
        "clv": clv,
        "slices": slices,
    }


def format_readiness_text(metrics: dict[str, Any]) -> str:
    """Format the 4-gate readiness summary in concise Chinese (no balance references)."""
    cov = metrics["coverage"]
    cal = metrics["calibration"]
    clv = metrics["clv"]
    sl = metrics["slices"]

    lines = [
        "=== 实盘成熟度 4 关追踪（纯统计影子模式） ===",
        f"  当前阶段: {metrics['status']} | 样本进度: {cov['settled_count']}/{cov['target_samples']} ({cov['progress_pct']:.1f}%)",
        f"  数据覆盖: open_total={cov['games_with_open']} | 非零变盘={cov['games_with_line_move']} | bid/ask快照={cov['games_with_quotes']} | 让分spread={cov['games_with_spread']}",
    ]
    if cal["n_scored"] > 0:
        lines.append(
            f"  概率校准 (n={cal['n_scored']}): Brier 模型 {cal['model_brier']:.4f} vs 市场 {cal['market_brier']:.4f} | "
            f"LogLoss {cal['model_logloss']:.4f} vs {cal['market_logloss']:.4f} | "
            f"扣费+点差净EV {cal['net_ev_per_unit']:+.4f} ({cal['quotes_source']}, half_sp={cal['avg_half_spread_used']:.3f})"
        )
    else:
        lines.append("  概率校准: 暂无已结算 bucket 预测样本")

    if clv["n_moved"] > 0:
        lines.append(
            f"  CLV 追踪 (n={clv['n_moved']}): 均值 {clv['mean_clv']:+.2f} 分 | 正 CLV 占比 {clv['positive_clv_rate']*100:.1f}%"
        )
    else:
        lines.append("  CLV 追踪: 暂无带方向变盘样本（待后续早盘→临场累积）")

    lines.append(
        "  高波动切片: "
        f"常规休息 {sl['normal_rested']['hits']}/{sl['normal_rested']['n']} ({sl['normal_rested']['hit_rate']*100:.1f}%, MAE {sl['normal_rested']['mae']:.2f}) | "
        f"极端缺核 {sl['extreme_core_out']['hits']}/{sl['extreme_core_out']['n']} ({sl['extreme_core_out']['hit_rate']*100:.1f}%, Mean {sl['extreme_core_out']['mean_resid']:+.2f}) | "
        f"B2B {sl['b2b']['hits']}/{sl['b2b']['n']} | "
        f"B2B+大让分 {sl['b2b_big_spread']['hits']}/{sl['b2b_big_spread']['n']}"
    )
    if metrics["unmet_gates"]:
        lines.append("  未达标项: " + "；".join(metrics["unmet_gates"]))
    return "\n".join(lines)
