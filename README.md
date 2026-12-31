# nba-p014-data
![NBA P-014 Dashboard](./nba_p014_dashboard.png)
NBA P-014 daily pure-statistics prediction reports, calibration dashboards, and a mobile live-tracking interface (**stats-only mode, no automated live trading, historical balance frozen at `$972.57`**).

## Quick Links

- **Mobile Live Tracker**: [Open tracker.html (v2.7)](https://junhuiguo12-svg.github.io/nba-p014-data/tracker.html)
- **Daily Static Calibration Report**: [View nba_p014_report.html (v1.0)](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/nba_p014_report.html)
- **Daily Overview Dashboard**: [View nba_p014_dashboard.png](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/nba_p014_dashboard.png)
- **Predictions JSON**: [prob_predictions.json](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/prob_predictions.json)

## Repository Files

| File | Description |
| :--- | :--- |
| `tracker.html` | Lightweight mobile live-tracking dashboard (v2.7) supporting manual entry of target total ranges, local caching (`localStorage`), one-tap sync with the latest model JSON, ESPN live scores, and DraftKings live odds (`id=200 Live Odds`). Auto-refreshes live games every 30 seconds and provides HOLD / WATCH / SELL reference signals. |
| `prob_predictions.json` | Daily model output containing the Ridge + LightGBM blended mean (`mu`), volatility (`sigma`), bucket probabilities, Edge, Fractional Kelly, `Pace10`-based empirical 70% intervals, and injury-anchoring fields. |
| `nba_p014_report.html` | Historical settlement and calibration report (v1.0), including residual distributions, candidate half-width hit-rate comparisons, and game-by-game tracking details. |
| `nba_p014_dashboard.png` | Visual overview of daily predicted total-point intervals and calibration metrics. |

## Core Methodology & Risk Controls

- **Probability Distribution**: Built on an **85% Ridge + 15% LightGBM** ensemble trained on historical regular-season games, using a heavy-tailed **Student-t (`df=6`)** distribution to estimate interval hit probabilities.
- **Pregame Center & Empirical Half-Width**:
  - **Healthy Slate (`NORMAL`)**: Uses a 50/50 smoothed blend of the `Ridge+LGB` ensemble mean and the two-factor formula center.
  - **Extreme Injury Slate (`EXTREME_CORE_OUT`)**: Anchors to the market line via `0.7 × consensus_total + 0.3 × blended_center` to reduce errors caused by sudden core-player absences.
  - **`Pace10` Dynamic Half-Width**: `±17.7` for `< 99.0`, `±19.5` for `99.0–100.6`, and `±20.6` for `> 100.6`.
- **In-Game Dynamic Adjustments (`tracker.html`)**: Incorporates elapsed-time pace blending, regression adjustments for extreme 3PT% variance, continuous blowout pace penalties based on margin and Live Spread, and late-game close-margin tactical foul boosts.

## Disclaimer

This repository contains only public schedule statistics and model output artifacts (no core training source code, local databases, or API keys). All probabilities, projected ranges, and HOLD / WATCH / SELL indicators are strictly for statistical research and calibration reference and do not constitute trading advice or execution instructions.
