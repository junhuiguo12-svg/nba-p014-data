"""Tests for 4-gate readiness metrics, Kalshi quote persistence, and clean pure-statistics output."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.fetch_slate import LiveWebDataSource
from scripts.prob_pipeline import _ensure_prob_table
from scripts.readiness import (
    compute_readiness_metrics,
    format_readiness_text,
    kalshi_taker_fee,
)
from scripts.store import get_connection, upsert_game


def test_kalshi_quote_and_taker_fee() -> None:
    q = LiveWebDataSource._kalshi_quote(
        {"yes_bid_dollars": "0.4800", "yes_ask_dollars": "0.5200"}
    )
    assert q == {"yes_bid": 0.48, "yes_ask": 0.52, "mid": 0.5, "spread": 0.04}
    assert round(kalshi_taker_fee(0.5), 4) == 0.0175


def test_readiness_metrics_brier_clv_and_slices(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    conn = get_connection(db_path)
    _ensure_prob_table(conn)

    upsert_game(
        conn,
        {
            "date": "2026-12-30",
            "matchup": "AAA @ BBB",
            "consensus_total": 220.0,
            "open_total": 218.0,
            "actual_total": 222,
            "injury_flag": "NORMAL",
            "is_b2b": 1,
            "close_spread_abs": 9.5,
            "shadow_total": "OVER:WIN",
            "kalshi_quotes_json": json.dumps(
                {"220.5": {"yes_bid": 0.48, "yes_ask": 0.52, "mid": 0.5, "spread": 0.04}}
            ),
        },
    )
    upsert_game(
        conn,
        {
            "date": "2026-12-31",
            "matchup": "CCC @ DDD",
            "consensus_total": 225.0,
            "open_total": 225.0,
            "actual_total": 210,
            "injury_flag": "EXTREME_CORE_OUT",
            "is_b2b": 0,
            "close_spread_abs": 4.0,
        },
    )
    conn.execute(
        """
        INSERT INTO prob_predictions (
            game_id, date, matchup, best_bucket, best_p_model, best_p_market,
            stat_center, formula_center, formula_half_width, exp70_low, exp70_high, actual_total
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        ("g1", "2026-12-30", "AAA @ BBB", "215-225", 0.40, 0.30, 224.0, 220.0, 18.5, 201.5, 238.5, 222.0),
    )
    conn.commit()
    conn.close()

    m = compute_readiness_metrics(db_path=db_path, target_samples=300)
    assert m["status"] == "SHADOW_LEARNING"
    assert m["coverage"]["settled_count"] == 2
    assert m["coverage"]["games_with_quotes"] == 1
    assert m["coverage"]["games_with_spread"] == 2
    assert m["coverage"]["games_with_line_move"] == 1
    assert m["calibration"]["n_scored"] == 1
    assert m["calibration"]["quotes_source"] == "real_bid_ask"
    assert m["calibration"]["avg_half_spread_used"] == 0.02
    assert m["calibration"]["model_brier"] < m["calibration"]["market_brier"]
    assert m["clv"]["n_moved"] == 1
    assert m["clv"]["mean_clv"] == 2.0
    assert m["clv"]["positive_clv_rate"] == 1.0
    assert m["slices"]["b2b_big_spread"]["n"] == 1
    assert m["slices"]["extreme_core_out"]["n"] == 1

    txt = format_readiness_text(m)
    assert "实盘成熟度 4 关追踪" in txt
    assert "972.57" not in txt
    assert "余额" not in txt
