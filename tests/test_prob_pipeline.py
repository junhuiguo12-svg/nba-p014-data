"""Unit tests for Pace10 empirical range blending, anchoring, and diff_note wording."""

from __future__ import annotations

from scripts.prob_pipeline import (
    EXTREME_MARKET_WEIGHT,
    FORMULA_COEF_PACE10,
    FORMULA_COEF_RTG10,
    FORMULA_INTERCEPT,
    NORMAL_MARKET_WEIGHT,
    SPREAD_B2B_HW_BOOST,
    compute_confidence_tier,
    compute_diff_note,
    compute_formula_range,
    pace10_half_width,
)


def test_pace10_half_width_tiers() -> None:
    assert pace10_half_width(98.9) == 17.8
    assert pace10_half_width(99.0) == 18.6
    assert pace10_half_width(100.6) == 18.6
    assert pace10_half_width(100.7) == 18.8
    assert pace10_half_width(98.5, is_b2b=True, close_spread_abs=9.5) == round(17.8 + SPREAD_B2B_HW_BOOST, 1)
    assert pace10_half_width(98.5, is_b2b=True, close_spread_abs=5.0) == 17.8


def test_healthy_center_anchors_80pct_to_market() -> None:
    pace10, rtg10, mu, cons = 100.1, 229.3, 230.0, 226.5
    raw = FORMULA_INTERCEPT + FORMULA_COEF_PACE10 * pace10 + FORMULA_COEF_RTG10 * rtg10
    blended = 0.5 * mu + 0.5 * raw
    expected = round(NORMAL_MARKET_WEIGHT * cons + (1.0 - NORMAL_MARKET_WEIGHT) * blended, 1)

    center, hw, lo, hi = compute_formula_range(
        pace10, rtg10, mu=mu, consensus_total=cons, injury_flag="NORMAL"
    )
    assert center == expected
    assert hw == 18.6
    assert lo == round(center - hw, 1)
    assert hi == round(center + hw, 1)

    note = compute_diff_note(center, cons, "NORMAL", pace10, stat_center=round(blended, 1), line_move=3.5)
    assert "健康盘已按80%权重锚定盘口" in note
    assert "大幅变盘+3.5" in note


def test_extreme_injury_center_anchors_85pct_to_market() -> None:
    pace10, rtg10, mu, cons = 97.9, 226.4, 226.8, 220.5
    raw = FORMULA_INTERCEPT + FORMULA_COEF_PACE10 * pace10 + FORMULA_COEF_RTG10 * rtg10
    blended = 0.5 * mu + 0.5 * raw
    expected = round(EXTREME_MARKET_WEIGHT * cons + (1.0 - EXTREME_MARKET_WEIGHT) * blended, 1)

    center, hw, lo, hi = compute_formula_range(
        pace10, rtg10, mu=mu, consensus_total=cons, injury_flag="EXTREME_CORE_OUT",
        is_b2b=True, close_spread_abs=10.0,
    )
    assert center == expected
    assert hw == round(17.8 + SPREAD_B2B_HW_BOOST, 1)
    assert lo == round(center - hw, 1)
    assert hi == round(center + hw, 1)

    note = compute_diff_note(
        center, cons, "EXTREME_CORE_OUT", pace10,
        stat_center=round(blended, 1), is_b2b=True, close_spread_abs=10.0,
    )
    assert "极端缺核已按85%权重锚定盘口" in note
    assert "B2B+大让分放宽+1.8" in note


def test_extreme_injury_without_market_falls_back_to_blended() -> None:
    pace10, rtg10, mu = 98.0, 220.0, 219.0
    raw = FORMULA_INTERCEPT + FORMULA_COEF_PACE10 * pace10 + FORMULA_COEF_RTG10 * rtg10
    expected = round(0.5 * mu + 0.5 * raw, 1)

    center, hw, lo, hi = compute_formula_range(
        pace10, rtg10, mu=mu, consensus_total=None, injury_flag="EXTREME_CORE_OUT"
    )
    assert center == expected
    assert hw == 17.8
    assert lo == round(center - hw, 1)
    assert hi == round(center + hw, 1)
    assert "暂无市场盘口" in compute_diff_note(center, None, "EXTREME_CORE_OUT", pace10)


def test_confidence_tier_classification() -> None:
    assert compute_confidence_tier(injury_flag="NORMAL", pace10=98.5, is_b2b=False) == "HIGH"
    assert compute_confidence_tier(injury_flag="NORMAL", pace10=98.5, is_b2b=True, close_spread_abs=5.0) == "MEDIUM"
    assert compute_confidence_tier(injury_flag="NORMAL", pace10=98.5, is_b2b=False, line_move=-3.0) == "MEDIUM"
    assert compute_confidence_tier(injury_flag="EXTREME_CORE_OUT", pace10=98.5) == "LOW"
    assert compute_confidence_tier(injury_flag="NORMAL", pace10=101.2) == "LOW"
    assert compute_confidence_tier(injury_flag="NORMAL", pace10=98.5, is_b2b=True, close_spread_abs=8.5) == "LOW"


def test_model_anti_overfitting_guards() -> None:
    from scripts.model import AdaptiveModelParams, MAX_B2B_BIAS, MIN_HALF_WIDTH, fit_adaptive_params

    # 12 tiny-variance normal games + 5 extreme B2B outliers (< MIN_B2B_SAMPLES=10)
    games = [
        {"consensus_total": 220.0, "actual_total": 220 + (i % 3) - 1, "injury_flag": "NORMAL", "is_b2b": 0}
        for i in range(12)
    ]
    for _ in range(5):
        games.append(
            {"consensus_total": 220.0, "actual_total": 252.5, "injury_flag": "NORMAL", "is_b2b": 1}
        )

    params = fit_adaptive_params(games, version="v1-guard")
    assert params.normal_half_width >= MIN_HALF_WIDTH
    # Fewer than 10 B2B games -> must NOT learn a wild bias
    assert params.b2b_bias == 0.0

    # Even with 12 extreme B2B games, b2b_bias must be clamped to [-MAX_B2B_BIAS, MAX_B2B_BIAS]
    for _ in range(7):
        games.append(
            {"consensus_total": 220.0, "actual_total": 252.5, "injury_flag": "NORMAL", "is_b2b": 1}
        )
    params_many = fit_adaptive_params(games, version="v1-b2b-cap")
    assert abs(params_many.b2b_bias) <= MAX_B2B_BIAS

    # Step clamping from previous params
    prev = AdaptiveModelParams(version="v0", settled_count=15, normal_half_width=22.0)
    clamped = fit_adaptive_params(games, version="v2-step", prev_params=prev)
    assert abs(clamped.normal_half_width - 22.0) <= 2.0


def test_shadow_auto_settlement_and_pace10_grading(tmp_path) -> None:
    from scripts.calibrate import compute_pace10_metrics
    from scripts.prob_pipeline import _ensure_prob_table, settle_prob_predictions
    from scripts.store import get_connection, settle_game, upsert_game

    db = tmp_path / "test_settle_all.db"
    conn = get_connection(db)
    try:
        upsert_game(
            conn,
            {
                "date": "2026-12-30",
                "matchup": "BOS @ CHI",
                "consensus_total": 226.5,
                "injury_flag": "NORMAL",
                "shadow_total": "OVER:PENDING",
                "shadow_ml": "BOS:PENDING",
            },
        )
        _ensure_prob_table(conn)
        conn.execute(
            """
            INSERT INTO prob_predictions (
                game_id, date, matchup, mu, sigma, formula_center, formula_half_width, exp70_low, exp70_high
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("2026-12-30_BOS_CHI", "2026-12-30", "BOS @ CHI", 230.0, 16.0, 230.6, 19.5, 211.1, 250.1),
        )
        conn.commit()

        settled = settle_game(
            conn,
            date="2026-12-30",
            matchup="BOS @ CHI",
            final_score="BOS 125-110 CHI",
            actual_total=235,
        )
        assert settled["shadow_total"] == "OVER:WIN"
        assert settled["shadow_ml"] == "BOS:WIN"
    finally:
        conn.close()

    n_graded = settle_prob_predictions(db_path=db, date="2026-12-30")
    assert n_graded == 1
    m = compute_pace10_metrics(db_path=db, date="2026-12-30")
    assert m.count == 1
    assert m.hits == 1
    assert abs(m.mean_residual - (235.0 - 230.6)) < 1e-6

