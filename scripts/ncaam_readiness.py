"""Forward-validation readiness tracker for NCAA Men's Basketball (Pure-Statistics Mode Only).

Mirrors the 4 objective readiness gates of NBA P-014 (`scripts/readiness.py`) in an
isolated SQLite database (`data/ncaam_totals.db`):
  1. Sample progress & coverage (settled vs target 300+, open_total, line_move, bid/ask, spread)
  2. Proper scoring rules: Pure-Stat vs 80/20 Anchored vs Market Brier / LogLoss
     + Kalshi taker fee & spread-adjusted net EV proxy on OVER/UNDER lean signals
  3. Closing Line Value (CLV): open_total -> close_total aligned with model lean
  4. Slice tracking: AP_TOP_25, NCAA_D1, OVER, UNDER, PASS, HIGH_TEMPO, BIG_SPREAD
"""

from __future__ import annotations

import json
import math
import sqlite3
import statistics
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.config import CHICAGO_TZ

NCAAM_DB_PATH = Path("data/ncaam_totals.db")
TARGET_NCAAM_SAMPLES = 300
KALSHI_TAKER_FEE_COEF = 0.07
DEFAULT_HALF_SPREAD = 0.02
DEFAULT_RANGE_HALF_WIDTH = 16.5
EPS = 1e-6

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ncaam_games (
    date TEXT NOT NULL,
    matchup TEXT NOT NULL,
    event_id TEXT,
    display_matchup TEXT,
    away_team TEXT,
    home_team TEXT,
    tipoff_cst TEXT,
    division_group TEXT,
    is_top25 INTEGER DEFAULT 0,
    open_total REAL,
    close_total REAL,
    line_move REAL,
    close_spread_abs REAL,
    ou_source TEXT,
    kalshi_main_line REAL,
    kalshi_p_over REAL,
    kalshi_p_under REAL,
    kalshi_main_bid REAL,
    kalshi_main_ask REAL,
    kalshi_main_spread REAL,
    kalshi_quotes_json TEXT,
    stat_center REAL,
    anchored_center REAL,
    diff_vs_mkt REAL,
    ou_lean TEXT,
    p_stat_over REAL,
    p_model_over REAL,
    exp_tempo REAL,
    tier TEXT,
    half_width_70 REAL,
    actual_total REAL,
    status TEXT,
    settled_at_cst TEXT,
    updated_at_cst TEXT,
    PRIMARY KEY (date, matchup)
);
"""


def _clip_prob(p: float) -> float:
    return max(EPS, min(1.0 - EPS, float(p)))


def kalshi_taker_fee(price: float) -> float:
    """Standard Kalshi taker fee approximation per $1 contract: 0.07 * p * (1 - p)."""
    p = _clip_prob(price)
    return KALSHI_TAKER_FEE_COEF * p * (1.0 - p)


def get_ncaam_connection(db_path: Path = NCAAM_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA_SQL)
    conn.commit()
    return conn


def _now_cst_str() -> str:
    return datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST")


def upsert_ncaam_predictions(
    output: dict[str, Any],
    db_path: Path = NCAAM_DB_PATH,
) -> int:
    """Persist predictions from run_ncaam_totals() into ncaam_totals.db.

    Locks `open_total` on first capture using COALESCE and preserves prior non-empty
    Kalshi quotes / spreads if a later refresh omits them.
    """
    date_cst = str(output.get("date_cst") or "").strip()
    preds = output.get("predictions") or []
    if not date_cst or not preds:
        return 0

    now_str = _now_cst_str()
    conn = get_ncaam_connection(db_path)
    count = 0
    try:
        for p in preds:
            matchup = str(p.get("matchup") or "").strip()
            if not matchup:
                continue
            ou_line = p.get("ou_line")
            if ou_line is None:
                ou_line = p.get("market_total")
            line_val = float(ou_line) if ou_line is not None else None

            strikes = p.get("kalshi_strikes") or []
            quotes_map: dict[str, dict[str, Any]] = {}
            main_bid = p.get("kalshi_main_bid")
            main_ask = p.get("kalshi_main_ask")
            main_sp = p.get("kalshi_main_spread")
            main_strike = p.get("kalshi_main_line")

            for s in strikes:
                if not isinstance(s, dict) or s.get("strike") is None:
                    continue
                k_key = f"{float(s['strike']):.1f}"
                q_entry = {
                    "strike": float(s["strike"]),
                    "yes_bid": s.get("yes_bid"),
                    "yes_ask": s.get("yes_ask"),
                    "mid": s.get("p_over"),
                    "spread": s.get("spread"),
                }
                quotes_map[k_key] = q_entry
                if main_strike is not None and abs(float(s["strike"]) - float(main_strike)) < 1e-6:
                    if main_bid is None:
                        main_bid = s.get("yes_bid")
                    if main_ask is None:
                        main_ask = s.get("yes_ask")
                    if main_sp is None:
                        main_sp = s.get("spread")

            quotes_json = json.dumps(quotes_map, ensure_ascii=False) if quotes_map else None
            sp_abs = p.get("market_spread_abs")
            spread_val = float(sp_abs) if sp_abs is not None else None

            conn.execute(
                """
                INSERT INTO ncaam_games (
                    date, matchup, event_id, display_matchup, away_team, home_team,
                    tipoff_cst, division_group, is_top25,
                    open_total, close_total, line_move, close_spread_abs,
                    ou_source, kalshi_main_line, kalshi_p_over, kalshi_p_under,
                    kalshi_main_bid, kalshi_main_ask, kalshi_main_spread, kalshi_quotes_json,
                    stat_center, anchored_center, diff_vs_mkt, ou_lean,
                    p_stat_over, p_model_over, exp_tempo, tier, half_width_70,
                    updated_at_cst
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, 0.0, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?, ?,
                    ?
                )
                ON CONFLICT(date, matchup) DO UPDATE SET
                    event_id = COALESCE(excluded.event_id, ncaam_games.event_id),
                    display_matchup = excluded.display_matchup,
                    away_team = excluded.away_team,
                    home_team = excluded.home_team,
                    tipoff_cst = COALESCE(excluded.tipoff_cst, ncaam_games.tipoff_cst),
                    division_group = excluded.division_group,
                    is_top25 = excluded.is_top25,
                    open_total = COALESCE(ncaam_games.open_total, excluded.open_total),
                    close_total = COALESCE(excluded.close_total, ncaam_games.close_total),
                    line_move = CASE
                        WHEN COALESCE(ncaam_games.open_total, excluded.open_total) IS NOT NULL
                             AND COALESCE(excluded.close_total, ncaam_games.close_total) IS NOT NULL
                        THEN ROUND(
                            COALESCE(excluded.close_total, ncaam_games.close_total)
                            - COALESCE(ncaam_games.open_total, excluded.open_total), 2
                        )
                        ELSE ncaam_games.line_move
                    END,
                    close_spread_abs = COALESCE(excluded.close_spread_abs, ncaam_games.close_spread_abs),
                    ou_source = excluded.ou_source,
                    kalshi_main_line = COALESCE(excluded.kalshi_main_line, ncaam_games.kalshi_main_line),
                    kalshi_p_over = COALESCE(excluded.kalshi_p_over, ncaam_games.kalshi_p_over),
                    kalshi_p_under = COALESCE(excluded.kalshi_p_under, ncaam_games.kalshi_p_under),
                    kalshi_main_bid = COALESCE(excluded.kalshi_main_bid, ncaam_games.kalshi_main_bid),
                    kalshi_main_ask = COALESCE(excluded.kalshi_main_ask, ncaam_games.kalshi_main_ask),
                    kalshi_main_spread = COALESCE(excluded.kalshi_main_spread, ncaam_games.kalshi_main_spread),
                    kalshi_quotes_json = COALESCE(excluded.kalshi_quotes_json, ncaam_games.kalshi_quotes_json),
                    stat_center = excluded.stat_center,
                    anchored_center = excluded.anchored_center,
                    diff_vs_mkt = excluded.diff_vs_mkt,
                    ou_lean = excluded.ou_lean,
                    p_stat_over = excluded.p_stat_over,
                    p_model_over = excluded.p_model_over,
                    exp_tempo = excluded.exp_tempo,
                    tier = excluded.tier,
                    half_width_70 = excluded.half_width_70,
                    updated_at_cst = excluded.updated_at_cst
                """,
                (
                    date_cst,
                    matchup,
                    str(p.get("event_id") or "") or None,
                    str(p.get("display_matchup") or matchup),
                    str(p.get("away_team") or ""),
                    str(p.get("home_team") or ""),
                    str(p.get("tipoff_cst") or "") or None,
                    str(p.get("division_group") or "NCAA_D1"),
                    1 if p.get("is_top25") else 0,
                    line_val,
                    line_val,
                    spread_val,
                    str(p.get("ou_source") or ""),
                    float(main_strike) if main_strike is not None else None,
                    float(p["kalshi_p_over"]) if p.get("kalshi_p_over") is not None else None,
                    float(p["kalshi_p_under"]) if p.get("kalshi_p_under") is not None else None,
                    float(main_bid) if main_bid is not None else None,
                    float(main_ask) if main_ask is not None else None,
                    float(main_sp) if main_sp is not None else None,
                    quotes_json,
                    float(p["stat_center"]) if p.get("stat_center") is not None else None,
                    float(p["anchored_center"]) if p.get("anchored_center") is not None else None,
                    float(p["diff_vs_mkt"]) if p.get("diff_vs_mkt") is not None else None,
                    str(p.get("ou_lean") or "PASS"),
                    float(p["p_stat_over"]) if p.get("p_stat_over") is not None else None,
                    float(p["p_model_over"]) if p.get("p_model_over") is not None else None,
                    float(p["exp_tempo"]) if p.get("exp_tempo") is not None else None,
                    str(p.get("tier") or "MEDIUM"),
                    float(p["half_width_70"]) if p.get("half_width_70") is not None else DEFAULT_RANGE_HALF_WIDTH,
                    now_str,
                ),
            )
            count += 1
        conn.commit()
    finally:
        conn.close()
    return count


def _fetch_espn_ncaam_finals(date_cst: str) -> dict[str, tuple[float, str]]:
    """Fetch final game totals from ESPN public scoreboard for date_cst."""
    compact = date_cst.replace("-", "")
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/basketball/"
        f"mens-college-basketball/scoreboard?dates={compact}&groups=50&limit=300"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    finals: dict[str, tuple[float, str]] = {}
    for ev in data.get("events", []):
        comps = ev.get("competitions") or []
        if not comps:
            continue
        c = comps[0]
        status_name = str(c.get("status", {}).get("type", {}).get("name") or "")
        completed = bool(c.get("status", {}).get("type", {}).get("completed"))
        if not completed and "FINAL" not in status_name.upper():
            continue
        competitors = c.get("competitors") or []
        home = next((x for x in competitors if x.get("homeAway") == "home"), None)
        away = next((x for x in competitors if x.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        try:
            hs = float(home.get("score"))
            as_ = float(away.get("score"))
        except (TypeError, ValueError):
            continue
        matchup = f"{away['team'].get('abbreviation', '')} @ {home['team'].get('abbreviation', '')}"
        finals[matchup] = (hs + as_, status_name or "STATUS_FINAL")
    return finals


def settle_ncaam_date(date_cst: str, db_path: Path = NCAAM_DB_PATH) -> int:
    """Settle completed NCAAM games for date_cst against ESPN final scores."""
    finals = _fetch_espn_ncaam_finals(date_cst)
    if not finals:
        return 0
    now_str = _now_cst_str()
    conn = get_ncaam_connection(db_path)
    updated = 0
    try:
        rows = conn.execute("SELECT matchup FROM ncaam_games WHERE date = ?", (date_cst,)).fetchall()
        for r in rows:
            m = str(r["matchup"])
            if m in finals:
                tot, st = finals[m]
                conn.execute(
                    """
                    UPDATE ncaam_games
                    SET actual_total = ?, status = ?, settled_at_cst = ?
                    WHERE date = ? AND matchup = ?
                    """,
                    (tot, st, now_str, date_cst, m),
                )
                updated += 1
        conn.commit()
    finally:
        conn.close()
    return updated


def _slice_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "ou_n": 0,
            "ou_hits": 0,
            "ou_hit_rate": None,
            "range_hits": 0,
            "range_hit_rate": None,
            "mean_resid": 0.0,
            "mae": 0.0,
        }
    resids: list[float] = []
    range_hits = 0
    ou_n = 0
    ou_hits = 0
    for g in rows:
        act = float(g["actual_total"])
        line = float(g["close_total"])
        r = act - line
        resids.append(r)
        hw = float(g.get("half_width_70") or DEFAULT_RANGE_HALF_WIDTH)
        center = float(g.get("anchored_center") if g.get("anchored_center") is not None else line)
        if abs(act - center) <= hw:
            range_hits += 1
        lean = str(g.get("ou_lean") or "PASS").upper()
        if lean in ("OVER", "UNDER") and abs(r) > 1e-6:
            ou_n += 1
            if (lean == "OVER" and r > 0) or (lean == "UNDER" and r < 0):
                ou_hits += 1

    return {
        "n": n,
        "ou_n": ou_n,
        "ou_hits": ou_hits,
        "ou_hit_rate": round(ou_hits / ou_n, 4) if ou_n else None,
        "range_hits": range_hits,
        "range_hit_rate": round(range_hits / n, 4),
        "mean_resid": round(statistics.fmean(resids), 2),
        "mae": round(statistics.fmean(abs(x) for x in resids), 2),
    }


def compute_ncaam_readiness(
    db_path: Path = NCAAM_DB_PATH,
    target_samples: int = TARGET_NCAAM_SAMPLES,
) -> dict[str, Any]:
    """Compute all 4 forward-validation readiness gates from ncaam_totals.db."""
    conn = get_ncaam_connection(db_path)
    try:
        all_games = [dict(r) for r in conn.execute("SELECT * FROM ncaam_games ORDER BY date, tipoff_cst, matchup").fetchall()]
    finally:
        conn.close()

    settled_games = [
        g for g in all_games if g.get("actual_total") is not None and g.get("close_total") is not None
    ]

    # Gate 1: Coverage
    spreads: list[float] = []
    games_with_real_bid_ask = 0
    for g in all_games:
        if g.get("kalshi_main_bid") is not None and g.get("kalshi_main_ask") is not None:
            games_with_real_bid_ask += 1
            sp = float(g["kalshi_main_ask"]) - float(g["kalshi_main_bid"])
            if 0.0 <= sp <= 0.30:
                spreads.append(sp / 2.0)
        elif g.get("kalshi_main_spread") is not None:
            sp = float(g["kalshi_main_spread"])
            if 0.0 <= sp <= 0.30:
                spreads.append(sp / 2.0)

    avg_half_spread = round(statistics.fmean(spreads), 4) if spreads else DEFAULT_HALF_SPREAD
    quotes_source = "real_bid_ask" if games_with_real_bid_ask > 0 else ("mid_spread" if spreads else "fallback_2c")
    games_with_spread = sum(1 for g in all_games if g.get("close_spread_abs") is not None)
    games_with_open = sum(1 for g in all_games if g.get("open_total") is not None)
    games_with_move = sum(
        1 for g in all_games if g.get("line_move") is not None and abs(float(g["line_move"])) > 1e-6
    )

    # Gate 2: Brier / LogLoss & Fee+Spread-adjusted Net EV (exclude pushes)
    stat_brier: list[float] = []
    anch_brier: list[float] = []
    mkt_brier: list[float] = []
    stat_ll: list[float] = []
    anch_ll: list[float] = []
    mkt_ll: list[float] = []
    lean_gross_ev: list[float] = []
    lean_net_ev: list[float] = []

    for g in settled_games:
        act = float(g["actual_total"])
        line = float(g["close_total"])
        if abs(act - line) < 1e-6:
            continue  # push excluded
        ps = g.get("p_stat_over")
        pa = g.get("p_model_over")
        pk = g.get("kalshi_p_over")
        if ps is None or pa is None or pk is None:
            continue
        y = 1.0 if act > line else 0.0
        ps_c = _clip_prob(float(ps))
        pa_c = _clip_prob(float(pa))
        pk_c = _clip_prob(float(pk))

        stat_brier.append((ps_c - y) ** 2)
        anch_brier.append((pa_c - y) ** 2)
        mkt_brier.append((pk_c - y) ** 2)
        stat_ll.append(-(y * math.log(ps_c) + (1.0 - y) * math.log(1.0 - ps_c)))
        anch_ll.append(-(y * math.log(pa_c) + (1.0 - y) * math.log(1.0 - pa_c)))
        mkt_ll.append(-(y * math.log(pk_c) + (1.0 - y) * math.log(1.0 - pk_c)))

        lean = str(g.get("ou_lean") or "PASS").upper()
        if lean in ("OVER", "UNDER"):
            if lean == "OVER":
                y_side = y
                mkt_side = pk_c
                ask_side = (
                    float(g["kalshi_main_ask"])
                    if g.get("kalshi_main_ask") is not None
                    else min(0.99, pk_c + avg_half_spread)
                )
            else:
                y_side = 1.0 - y
                mkt_side = 1.0 - pk_c
                ask_side = (
                    min(0.99, 1.0 - float(g["kalshi_main_bid"]))
                    if g.get("kalshi_main_bid") is not None
                    else min(0.99, (1.0 - pk_c) + avg_half_spread)
                )
            ask_c = _clip_prob(min(0.99, ask_side))
            fee = kalshi_taker_fee(ask_c)
            lean_gross_ev.append(y_side - mkt_side)
            lean_net_ev.append(y_side - ask_c - fee)

    n_prob = len(stat_brier)
    n_lean = len(lean_net_ev)
    calibration = {
        "n_scored": n_prob,
        "n_lean_signals": n_lean,
        "stat_brier": round(statistics.fmean(stat_brier), 4) if n_prob else None,
        "anchored_brier": round(statistics.fmean(anch_brier), 4) if n_prob else None,
        "market_brier": round(statistics.fmean(mkt_brier), 4) if n_prob else None,
        "stat_logloss": round(statistics.fmean(stat_ll), 4) if n_prob else None,
        "anchored_logloss": round(statistics.fmean(anch_ll), 4) if n_prob else None,
        "market_logloss": round(statistics.fmean(mkt_ll), 4) if n_prob else None,
        "lean_gross_ev_per_unit": round(statistics.fmean(lean_gross_ev), 4) if n_lean else None,
        "lean_net_ev_per_unit": round(statistics.fmean(lean_net_ev), 4) if n_lean else None,
        "avg_half_spread_used": avg_half_spread,
        "quotes_source": quotes_source,
    }

    # Gate 3: CLV
    clv_vals: list[float] = []
    for g in all_games:
        open_t = g.get("open_total")
        close_t = g.get("close_total")
        if open_t is None or close_t is None:
            continue
        move = float(close_t) - float(open_t)
        if abs(move) < 1e-6:
            continue
        lean = str(g.get("ou_lean") or "PASS").upper()
        lean_dir = 1.0 if lean == "OVER" else (-1.0 if lean == "UNDER" else 0.0)
        if lean_dir == 0.0 and g.get("stat_center") is not None:
            diff = float(g["stat_center"]) - float(open_t)
            if abs(diff) >= 2.0:
                lean_dir = 1.0 if diff > 0 else -1.0
        if lean_dir != 0.0:
            clv_vals.append(lean_dir * move)

    n_clv = len(clv_vals)
    clv = {
        "n_moved": n_clv,
        "mean_clv": round(statistics.fmean(clv_vals), 2) if n_clv else None,
        "positive_clv_rate": round(sum(1 for x in clv_vals if x > 0) / n_clv, 4) if n_clv else None,
    }

    # Gate 4: Slices
    slices = {
        "ap_top_25": _slice_stats([g for g in settled_games if int(g.get("is_top25") or 0) == 1]),
        "ncaa_d1": _slice_stats([g for g in settled_games if int(g.get("is_top25") or 0) == 0]),
        "over_lean": _slice_stats([g for g in settled_games if str(g.get("ou_lean") or "").upper() == "OVER"]),
        "under_lean": _slice_stats([g for g in settled_games if str(g.get("ou_lean") or "").upper() == "UNDER"]),
        "pass": _slice_stats([g for g in settled_games if str(g.get("ou_lean") or "").upper() == "PASS"]),
        "high_tempo": _slice_stats([g for g in settled_games if g.get("exp_tempo") is not None and float(g["exp_tempo"]) > 70.5]),
        "big_spread": _slice_stats(
            [g for g in settled_games if g.get("close_spread_abs") is not None and float(g["close_spread_abs"]) >= 14.0]
        ),
    }

    n_settled = len(settled_games)
    unmet: list[str] = []
    if n_settled < target_samples:
        unmet.append(f"样本不足 ({n_settled}/{target_samples})")
    if games_with_real_bid_ask == 0:
        unmet.append("尚无真实 bid/ask 盘口快照")
    if n_prob < 30 or (
        calibration["stat_brier"] is not None
        and calibration["market_brier"] is not None
        and calibration["stat_brier"] >= calibration["market_brier"]
    ):
        unmet.append("纯统计 Brier 未优于市场或样本不足 (n<30)")
    if n_lean < 30 or (
        calibration["lean_net_ev_per_unit"] is not None
        and calibration["lean_net_ev_per_unit"] <= 0
    ):
        unmet.append("扣费+点差后净 EV 未转正或样本不足")
    if n_clv < 30 or (clv["mean_clv"] is not None and clv["mean_clv"] <= 0):
        unmet.append("CLV 样本不足或未稳定为正")

    return {
        "stats_only_mode": True,
        "status": "READY_FOR_REVIEW" if not unmet else "SHADOW_LEARNING",
        "unmet_gates": unmet,
        "coverage": {
            "total_tracked": len(all_games),
            "settled_count": n_settled,
            "target_samples": target_samples,
            "progress_pct": round(min(100.0, n_settled / max(target_samples, 1) * 100.0), 1),
            "games_with_open": games_with_open,
            "games_with_line_move": games_with_move,
            "games_with_real_bid_ask": games_with_real_bid_ask,
            "games_with_spread": games_with_spread,
        },
        "calibration": calibration,
        "clv": clv,
        "slices": slices,
    }


def format_ncaam_readiness_text(metrics: dict[str, Any]) -> str:
    cov = metrics.get("coverage", {})
    cal = metrics.get("calibration", {})
    clv = metrics.get("clv", {})
    sl = metrics.get("slices", {})
    lines = [
        f"NCAA 实盘成熟度 4 关（纯统计影子模式）：{metrics.get('status')} | 已结算 {cov.get('settled_count', 0)}/{cov.get('target_samples', 300)} ({cov.get('progress_pct', 0.0):.1f}%)",
        f"- 覆盖率：open_total={cov.get('games_with_open', 0)} | 非零变盘={cov.get('games_with_line_move', 0)} | 真实 bid/ask={cov.get('games_with_real_bid_ask', 0)} | 让分 spread={cov.get('games_with_spread', 0)}",
    ]
    if cal.get("n_scored", 0) > 0:
        net_s = f"{cal['lean_net_ev_per_unit']:+.4f}" if cal.get("lean_net_ev_per_unit") is not None else "-"
        gross_s = f"{cal['lean_gross_ev_per_unit']:+.4f}" if cal.get("lean_gross_ev_per_unit") is not None else "-"
        lines.append(
            f"- 校准 (n={cal['n_scored']}, Lean n={cal.get('n_lean_signals', 0)})："
            f"Brier 纯统计 {cal['stat_brier']:.4f} / 80-20 {cal['anchored_brier']:.4f} / 市场 {cal['market_brier']:.4f} | "
            f"LogLoss {cal['stat_logloss']:.4f} / {cal['anchored_logloss']:.4f} / {cal['market_logloss']:.4f} | "
            f"毛EV {gross_s} / 扣费+点差净EV {net_s} ({cal['quotes_source']}, half_sp={cal['avg_half_spread_used']:.3f})"
        )
    else:
        lines.append("- 校准：暂无已结算可评分样本")
    if clv.get("n_moved", 0) > 0:
        lines.append(
            f"- CLV (n={clv['n_moved']})：均值 {clv['mean_clv']:+.2f} 分 | 正向率 {clv['positive_clv_rate']*100:.1f}%"
        )
    else:
        lines.append("- CLV：暂无非零变盘样本")

    def _fmt_sl(label: str, key: str) -> str:
        s = sl.get(key, {})
        ou_str = f"O/U {s['ou_hits']}/{s['ou_n']}" if s.get("ou_n") else "O/U -"
        return f"{label} {s.get('n', 0)}场 ({ou_str}, 区间 {s.get('range_hits', 0)}/{s.get('n', 0)})"

    lines.append(
        "- 切片："
        + " | ".join(
            [
                _fmt_sl("AP Top25", "ap_top_25"),
                _fmt_sl("D1", "ncaa_d1"),
                _fmt_sl("OVER", "over_lean"),
                _fmt_sl("UNDER", "under_lean"),
                _fmt_sl("高节奏", "high_tempo"),
                _fmt_sl("大让分", "big_spread"),
            ]
        )
    )
    if metrics.get("unmet_gates"):
        lines.append("- 未达标项：" + "；".join(metrics["unmet_gates"]))
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NCAA Men's Basketball 4-gate readiness tracker")
    sub = parser.add_subparsers(dest="cmd")

    p_seed = sub.add_parser("seed", help="Seed DB from a ncaam_totals JSON file")
    p_seed.add_argument("--json", default="reports/ncaam_totals_latest.json")
    p_seed.add_argument("--db", default=str(NCAAM_DB_PATH))

    p_settle = sub.add_parser("settle", help="Settle completed games for date_cst")
    p_settle.add_argument("--date", required=True)
    p_settle.add_argument("--db", default=str(NCAAM_DB_PATH))

    p_rep = sub.add_parser("report", help="Print 4-gate readiness report")
    p_rep.add_argument("--db", default=str(NCAAM_DB_PATH))

    args = parser.parse_args()
    if args.cmd == "seed":
        payload = json.loads(Path(args.json).read_text(encoding="utf-8"))
        n = upsert_ncaam_predictions(payload, db_path=Path(args.db))
        print(f"Seeded {n} games from {args.json} into {args.db}")
    elif args.cmd == "settle":
        n = settle_ncaam_date(args.date, db_path=Path(args.db))
        print(f"Settled {n} games for {args.date}")
    else:
        m = compute_ncaam_readiness(db_path=Path(getattr(args, "db", NCAAM_DB_PATH)))
        print(format_ncaam_readiness_text(m))
