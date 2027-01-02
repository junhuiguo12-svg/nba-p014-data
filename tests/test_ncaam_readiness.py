"""Unit tests for NCAA Men's Basketball 4-gate readiness tracker (pure statistics mode)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from scripts.ncaam_readiness import (
    compute_ncaam_readiness,
    format_ncaam_readiness_text,
    get_ncaam_connection,
    kalshi_taker_fee,
    upsert_ncaam_predictions,
)
from scripts.ncaam_totals import _parse_kalshi_quote


def test_parse_kalshi_quote_dollars_and_cents() -> None:
    b, a, mid, sp = _parse_kalshi_quote({"yes_bid_dollars": "0.48", "yes_ask_dollars": "0.52"})
    assert b == 0.48
    assert a == 0.52
    assert abs(mid - 0.50) < 1e-6
    assert abs(sp - 0.04) < 1e-6

    b2, a2, mid2, sp2 = _parse_kalshi_quote({"yes_bid": 44, "yes_ask": 48})
    assert b2 == 0.44
    assert a2 == 0.48
    assert abs(mid2 - 0.46) < 1e-6
    assert abs(sp2 - 0.04) < 1e-6


def test_open_total_locked_and_clv_and_calibration(tmp_path: Path) -> None:
    db = tmp_path / "ncaam_test.db"

    day1 = {
        "date_cst": "2027-01-01",
        "predictions": [
            {
                "matchup": "DUKE @ UNC",
                "display_matchup": "#4 DUKE @ UNC",
                "away_team": "Duke",
                "home_team": "North Carolina",
                "is_top25": True,
                "division_group": "AP_TOP_25",
                "tipoff_cst": "2027-01-01 18:00 CST",
                "ou_line": 150.5,
                "ou_source": "Kalshi",
                "market_spread_abs": 4.5,
                "kalshi_main_line": 150.5,
                "kalshi_main_bid": 0.48,
                "kalshi_main_ask": 0.52,
                "kalshi_main_spread": 0.04,
                "kalshi_p_over": 0.50,
                "kalshi_p_under": 0.50,
                "kalshi_strikes": [
                    {"strike": 150.5, "yes_bid": 0.48, "yes_ask": 0.52, "p_over": 0.50, "spread": 0.04}
                ],
                "stat_center": 154.0,
                "anchored_center": 151.2,
                "diff_vs_mkt": 3.5,
                "ou_lean": "OVER",
                "p_stat_over": 0.60,
                "p_model_over": 0.52,
                "exp_tempo": 71.2,
                "tier": "LOW",
                "half_width_70": 16.5,
            },
            {
                "matchup": "CAN @ MRST",
                "display_matchup": "CAN @ MRST",
                "away_team": "Canisius",
                "home_team": "Marist",
                "is_top25": False,
                "division_group": "NCAA_D1",
                "tipoff_cst": "2027-01-01 19:00 CST",
                "ou_line": 135.0,
                "ou_source": "Kalshi",
                "market_spread_abs": 15.0,
                "kalshi_main_line": 135.0,
                "kalshi_main_bid": 0.49,
                "kalshi_main_ask": 0.51,
                "kalshi_main_spread": 0.02,
                "kalshi_p_over": 0.50,
                "kalshi_p_under": 0.50,
                "kalshi_strikes": [
                    {"strike": 135.0, "yes_bid": 0.49, "yes_ask": 0.51, "p_over": 0.50, "spread": 0.02}
                ],
                "stat_center": 131.0,
                "anchored_center": 134.2,
                "diff_vs_mkt": -4.0,
                "ou_lean": "UNDER",
                "p_stat_over": 0.38,
                "p_model_over": 0.48,
                "exp_tempo": 64.0,
                "tier": "LOW",
                "half_width_70": 16.5,
            },
        ],
    }
    assert upsert_ncaam_predictions(day1, db_path=db) == 2

    # Second capture moves DUKE @ UNC line up to 152.5 (+2.0 in OVER direction -> positive CLV)
    day1_refresh = json.loads(json.dumps(day1))
    day1_refresh["predictions"][0]["ou_line"] = 152.5
    day1_refresh["predictions"][0]["kalshi_main_line"] = 152.5
    day1_refresh["predictions"][0]["kalshi_main_bid"] = None
    day1_refresh["predictions"][0]["kalshi_main_ask"] = None
    day1_refresh["predictions"][0]["market_spread_abs"] = None
    upsert_ncaam_predictions(day1_refresh, db_path=db)

    conn = get_ncaam_connection(db)
    row = conn.execute("SELECT * FROM ncaam_games WHERE matchup = 'DUKE @ UNC'").fetchone()
    assert row["open_total"] == 150.5
    assert row["close_total"] == 152.5
    assert row["line_move"] == 2.0
    # Existing quote/spread preserved on None refresh
    assert row["kalshi_main_bid"] == 0.48
    assert row["close_spread_abs"] == 4.5

    # Settle: DUKE @ UNC hits OVER (160), CAN @ MRST pushes exactly (135 -> excluded from Brier/LogLoss/EV)
    conn.execute("UPDATE ncaam_games SET actual_total = 160.0, status = 'STATUS_FINAL' WHERE matchup = 'DUKE @ UNC'")
    conn.execute("UPDATE ncaam_games SET actual_total = 135.0, status = 'STATUS_FINAL' WHERE matchup = 'CAN @ MRST'")
    conn.commit()
    conn.close()

    m = compute_ncaam_readiness(db_path=db, target_samples=300)
    assert m["stats_only_mode"] is True
    assert m["status"] == "SHADOW_LEARNING"
    assert m["coverage"]["settled_count"] == 2
    assert m["coverage"]["games_with_real_bid_ask"] == 2
    assert m["coverage"]["games_with_spread"] == 2
    assert m["coverage"]["games_with_line_move"] == 1

    # Push game excluded from scoring -> n_scored = 1
    cal = m["calibration"]
    assert cal["n_scored"] == 1
    assert cal["n_lean_signals"] == 1
    assert cal["stat_brier"] == round((0.60 - 1.0) ** 2, 4)
    assert cal["market_brier"] == round((0.50 - 1.0) ** 2, 4)
    expected_net = 1.0 - 0.52 - kalshi_taker_fee(0.52)
    assert abs(cal["lean_net_ev_per_unit"] - round(expected_net, 4)) <= 1e-4
    assert cal["quotes_source"] == "real_bid_ask"

    # CLV aligned with OVER lean (+2.0)
    assert m["clv"]["n_moved"] == 1
    assert m["clv"]["mean_clv"] == 2.0
    assert m["clv"]["positive_clv_rate"] == 1.0

    # Slices
    assert m["slices"]["ap_top_25"]["n"] == 1
    assert m["slices"]["high_tempo"]["n"] == 1
    assert m["slices"]["big_spread"]["n"] == 1

    txt = format_ncaam_readiness_text(m)
    assert "NCAA 实盘成熟度 4 关" in txt
    assert "余额" not in txt
    assert "$972.57" not in txt
