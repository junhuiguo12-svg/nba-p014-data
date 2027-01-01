"""NCAA Men's Basketball (NCAAM) totals statistical calibration & daily slate analyzer.

Pure-statistics mode only: uses public Bart Torvik tempo-adjusted ratings + ESPN scoreboard
from ncaam.duckdb (strictly leakage-free: prior-day ratings only).
Does NOT modify NBA P-014 files or place trades.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from scripts.config import CHICAGO_TZ

NCAAM_DUCKDB_URL = "https://basketball-data.billmill.org/ncaam/ncaam.duckdb"
DEFAULT_OUT_JSON = Path("reports/ncaam_totals_latest.json")

FEAT_COLS = [
    "exp_tempo",
    "home_adj_oe",
    "home_adj_de",
    "away_adj_oe",
    "away_adj_de",
    "proj_raw_total",
    "oe_de_gap",
    "neutral_site",
    "conference_game",
]


def _fetch_espn_ncaam_slate(date_cst: str) -> list[dict[str, Any]]:
    """Fetch D1 NCAAM schedule and consensus totals from ESPN public scoreboard (groups=50)."""
    compact = date_cst.replace("-", "")
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/basketball/"
        f"mens-college-basketball/scoreboard?dates={compact}&groups=50&limit=300"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    games: list[dict[str, Any]] = []
    for ev in data.get("events", []):
        comps = ev.get("competitions") or []
        if not comps:
            continue
        c = comps[0]
        competitors = c.get("competitors") or []
        home = next((x for x in competitors if x.get("homeAway") == "home"), None)
        away = next((x for x in competitors if x.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        odds_list = c.get("odds") or []
        odds = odds_list[0] if odds_list else {}
        ou = odds.get("overUnder")
        spread_raw = odds.get("spread")
        provider = (odds.get("provider") or {}).get("name") or ""
        tip_iso = str(ev.get("date") or "")
        tip_cst = ""
        if tip_iso:
            try:
                dt = datetime.fromisoformat(tip_iso.replace("Z", "+00:00")).astimezone(CHICAGO_TZ)
                tip_cst = dt.strftime("%Y-%m-%d %H:%M CST")
            except ValueError:
                tip_cst = tip_iso

        conf_comp = bool(c.get("conferenceCompetition"))
        neutral = bool(c.get("neutralSite"))
        games.append(
            {
                "event_id": str(ev.get("id") or ""),
                "matchup": f"{away['team'].get('abbreviation', '')} @ {home['team'].get('abbreviation', '')}",
                "away_id": str(away["team"].get("id") or ""),
                "home_id": str(home["team"].get("id") or ""),
                "away_name": str(away["team"].get("displayName") or away["team"].get("location") or ""),
                "home_name": str(home["team"].get("displayName") or home["team"].get("location") or ""),
                "away_loc": str(away["team"].get("location") or ""),
                "home_loc": str(home["team"].get("location") or ""),
                "tipoff_cst": tip_cst,
                "status": str(c.get("status", {}).get("type", {}).get("name") or ""),
                "market_total": float(ou) if ou is not None else None,
                "market_spread_abs": abs(float(spread_raw)) if spread_raw is not None else None,
                "spread_details": str(odds.get("details") or ""),
                "odds_provider": str(provider),
                "neutral_site": int(neutral),
                "conference_game": int(conf_comp),
            }
        )
    games.sort(key=lambda g: (g["tipoff_cst"], g["matchup"]))
    return games


def _build_features_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # NCAAM is 40 minutes; Torvik adj_tempo is possessions per 40 min
    # Expected possessions * avg efficiency / 100 (simple multiplicative baseline)
    h_oe = out["home_adj_oe"].astype(float)
    h_de = out["home_adj_de"].astype(float)
    a_oe = out["away_adj_oe"].astype(float)
    a_de = out["away_adj_de"].astype(float)
    h_t = out["home_adj_tempo"].astype(float)
    a_t = out["away_adj_tempo"].astype(float)

    out["exp_tempo"] = (h_t + a_t) / 2.0
    # Matchup-adjusted efficiency against ~106 D1 avg baseline
    d1_avg = 106.0
    h_eff = h_oe + a_de - d1_avg
    a_eff = a_oe + h_de - d1_avg
    out["proj_raw_total"] = out["exp_tempo"] * (h_eff + a_eff) / 100.0
    out["oe_de_gap"] = (h_oe - h_de) - (a_oe - a_de)
    out["neutral_site"] = out["neutral_site"].fillna(0).astype(int)
    out["conference_game"] = out["conference_game"].fillna(0).astype(int)
    return out


def run_ncaam_totals(date_cst: str | None = None, out_json: Path = DEFAULT_OUT_JSON) -> dict[str, Any]:
    target_date = date_cst or datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d")

    con = duckdb.connect(":memory:")
    con.execute("LOAD httpfs;")
    con.execute(f"ATTACH '{NCAAM_DUCKDB_URL}' AS ncaam (READ_ONLY);")

    # Pull 2025-2027 D1 regular-season games with strictly prior-day Torvik ratings via ASOF JOIN
    hist_q = """
    WITH ts AS (
        SELECT season, team_id, torvik_team, is_d1
        FROM ncaam.team_seasons
        WHERE season >= 2025 AND is_d1 = true AND torvik_team IS NOT NULL
    ),
    bl AS (
        SELECT
            game_id,
            close_total,
            open_total,
            ABS(close_spread) AS close_spread_abs,
            ROW_NUMBER() OVER (
                PARTITION BY game_id
                ORDER BY
                    CASE WHEN close_total IS NOT NULL THEN 0 ELSE 1 END,
                    CASE WHEN provider ILIKE '%draft%' THEN 0 ELSE 1 END
            ) AS rn
        FROM ncaam.betting_lines
    ),
    g AS (
        SELECT
            gm.game_id,
            gm.season,
            gm.game_date,
            (gm.home_pts + gm.away_pts) AS actual_total,
            CAST(COALESCE(gm.neutral_site, false) AS INT) AS neutral_site,
            CAST(COALESCE(gm.conference_game, false) AS INT) AS conference_game,
            th.torvik_team AS home_torvik,
            ta.torvik_team AS away_torvik,
            b.close_total,
            b.open_total,
            b.close_spread_abs
        FROM ncaam.games gm
        INNER JOIN ts th ON gm.season = th.season AND gm.home_team_id = th.team_id
        INNER JOIN ts ta ON gm.season = ta.season AND gm.away_team_id = ta.team_id
        LEFT JOIN bl b ON gm.game_id = b.game_id AND b.rn = 1
        WHERE gm.season >= 2025
          AND gm.season_type = 'regular_season'
          AND gm.home_pts IS NOT NULL AND gm.away_pts IS NOT NULL
          AND (gm.home_pts + gm.away_pts) BETWEEN 85 AND 230
    ),
    tv AS (
        SELECT season, date, team, adj_oe, adj_de, adj_tempo
        FROM ncaam.torvik_ratings_daily
        WHERE season >= 2025
          AND adj_oe IS NOT NULL AND adj_de IS NOT NULL AND adj_tempo IS NOT NULL
    ),
    h_joined AS (
        SELECT
            g.*,
            tvh.adj_oe AS home_adj_oe,
            tvh.adj_de AS home_adj_de,
            tvh.adj_tempo AS home_adj_tempo
        FROM g
        ASOF LEFT JOIN tv tvh
          ON g.season = tvh.season AND g.home_torvik = tvh.team AND (g.game_date - INTERVAL 1 DAY) >= tvh.date
    )
    SELECT
        hj.*,
        tva.adj_oe AS away_adj_oe,
        tva.adj_de AS away_adj_de,
        tva.adj_tempo AS away_adj_tempo
    FROM h_joined hj
    ASOF LEFT JOIN tv tva
      ON hj.season = tva.season AND hj.away_torvik = tva.team AND (hj.game_date - INTERVAL 1 DAY) >= tva.date
    WHERE hj.home_adj_oe IS NOT NULL AND tva.adj_oe IS NOT NULL
    ORDER BY hj.game_date, hj.game_id
    """
    hist_df = con.execute(hist_q).df()

    max_season = int(
        con.execute("SELECT MAX(season) FROM ncaam.torvik_ratings_daily WHERE adj_oe IS NOT NULL").fetchone()[0]
    )
    latest_q = f"""
    WITH latest_tv AS (
        SELECT team, adj_oe, adj_de, adj_tempo, date,
               ROW_NUMBER() OVER (PARTITION BY team ORDER BY date DESC) AS rn
        FROM ncaam.torvik_ratings_daily
        WHERE season = {max_season}
          AND adj_oe IS NOT NULL AND adj_de IS NOT NULL AND adj_tempo IS NOT NULL
    )
    SELECT
        ts.team_id,
        ts.location,
        ts.display_name,
        ts.abbrev,
        ts.torvik_team,
        lt.adj_oe,
        lt.adj_de,
        lt.adj_tempo,
        lt.date AS rating_date
    FROM ncaam.team_seasons ts
    INNER JOIN latest_tv lt ON ts.torvik_team = lt.team AND lt.rn = 1
    WHERE ts.season = {max_season} AND ts.is_d1 = true
    """
    teams_df = con.execute(latest_q).df()
    con.close()

    hist_f = _build_features_df(hist_df)
    hist_f = hist_f.dropna(subset=FEAT_COLS + ["actual_total"]).reset_index(drop=True)

    # 5-fold chronological OOF on Torvik-rated D1 games
    tscv = TimeSeriesSplit(n_splits=5)
    oof_pred = np.full(len(hist_f), np.nan)
    for tr, va in tscv.split(hist_f):
        tr_df, va_df = hist_f.iloc[tr], hist_f.iloc[va]
        Xtr = tr_df[FEAT_COLS].to_numpy(dtype=float)
        Xva = va_df[FEAT_COLS].to_numpy(dtype=float)
        mu_s = Xtr.mean(axis=0)
        sd_s = np.where(Xtr.std(axis=0) > 1e-8, Xtr.std(axis=0), 1.0)
        reg = Ridge(alpha=50.0).fit((Xtr - mu_s) / sd_s, tr_df["actual_total"].to_numpy(dtype=float))
        oof_pred[va] = reg.predict((Xva - mu_s) / sd_s)

    valid_mask = ~np.isnan(oof_pred)
    ov = hist_f.iloc[valid_mask].copy()
    ov["pred_stat"] = oof_pred[valid_mask]
    ov["err_stat"] = ov["actual_total"] - ov["pred_stat"]
    ov_abs = ov["err_stat"].abs()

    stat_q70 = round(float(ov_abs.quantile(0.70)), 2)

    # Compare pure stat vs closing line on 2027 games with real close_total
    mkt_ov = ov.dropna(subset=["close_total"]).copy()
    mkt_ov["err_close"] = mkt_ov["actual_total"] - mkt_ov["close_total"]
    mkt_ov["err_blend_80"] = mkt_ov["actual_total"] - (0.80 * mkt_ov["close_total"] + 0.20 * mkt_ov["pred_stat"])

    close_q70 = round(float(mkt_ov["err_close"].abs().quantile(0.70)), 2) if len(mkt_ov) else 15.0
    blend_q70 = round(float(mkt_ov["err_blend_80"].abs().quantile(0.70)), 2) if len(mkt_ov) else 15.0

    # Empirical q70 by tempo tier (using real close line when available, else OOF stat)
    tempo_hw_ref = {}
    if len(mkt_ov) >= 200:
        for lbl, lo, hi in [("slow (<66.5)", 0, 66.5), ("mid (66.5-70.5)", 66.5, 70.5), ("fast (>70.5)", 70.5, 100)]:
            sub = mkt_ov[(mkt_ov["exp_tempo"] >= lo) & (mkt_ov["exp_tempo"] < hi)]
            if len(sub) >= 30:
                tempo_hw_ref[lbl] = {
                    "n": int(len(sub)),
                    "mae_close": round(float(sub["err_close"].abs().mean()), 2),
                    "q70_close": round(float(sub["err_close"].abs().quantile(0.70)), 2),
                }

    # Fit final Ridge on all recent 2025-2027 games for today's slate
    X_all = hist_f[FEAT_COLS].to_numpy(dtype=float)
    mu_all = X_all.mean(axis=0)
    sd_all = np.where(X_all.std(axis=0) > 1e-8, X_all.std(axis=0), 1.0)
    final_reg = Ridge(alpha=50.0).fit((X_all - mu_all) / sd_all, hist_f["actual_total"].to_numpy(dtype=float))

    # Build fast lookup maps for ESPN -> Torvik ratings
    by_id = {str(r["team_id"]): r for _, r in teams_df.iterrows()}
    by_name = {str(r["display_name"]).lower().strip(): r for _, r in teams_df.iterrows()}
    by_loc = {str(r["location"]).lower().strip(): r for _, r in teams_df.iterrows()}

    def _find_team(tid: str, disp: str, loc: str):
        if tid in by_id:
            return by_id[tid]
        if disp.lower().strip() in by_name:
            return by_name[disp.lower().strip()]
        if loc.lower().strip() in by_loc:
            return by_loc[loc.lower().strip()]
        return None

    slate = _fetch_espn_ncaam_slate(target_date)
    predictions: list[dict[str, Any]] = []
    for g in slate:
        h_row = _find_team(g["home_id"], g["home_name"], g["home_loc"])
        a_row = _find_team(g["away_id"], g["away_name"], g["away_loc"])
        if h_row is None or a_row is None:
            continue
        row_df = pd.DataFrame(
            [
                {
                    "home_adj_oe": float(h_row["adj_oe"]),
                    "home_adj_de": float(h_row["adj_de"]),
                    "home_adj_tempo": float(h_row["adj_tempo"]),
                    "away_adj_oe": float(a_row["adj_oe"]),
                    "away_adj_de": float(a_row["adj_de"]),
                    "away_adj_tempo": float(a_row["adj_tempo"]),
                    "neutral_site": g["neutral_site"],
                    "conference_game": g["conference_game"],
                }
            ]
        )
        rf = _build_features_df(row_df)
        x_s = (rf[FEAT_COLS].to_numpy(dtype=float) - mu_all) / sd_all
        stat_center = round(float(final_reg.predict(x_s)[0]), 1)
        exp_tempo = round(float(rf["exp_tempo"].iloc[0]), 1)

        mkt = g["market_total"]
        if mkt is not None:
            # 80% market anchor + 20% Torvik statistical center
            anchored_center = round(0.80 * float(mkt) + 0.20 * stat_center, 1)
            hw = round(blend_q70, 1)
            diff_vs_mkt = round(stat_center - float(mkt), 1)
        else:
            anchored_center = stat_center
            hw = round(stat_q70, 1)
            diff_vs_mkt = None

        # Tier by tempo & spread volatility
        sp_abs = g["market_spread_abs"]
        if exp_tempo > 70.5 or (sp_abs is not None and sp_abs >= 14.0):
            tier = "LOW"
        elif exp_tempo <= 68.5 and (sp_abs is None or sp_abs <= 10.0):
            tier = "HIGH"
        else:
            tier = "MEDIUM"

        predictions.append(
            {
                "matchup": g["matchup"],
                "away_team": str(a_row["torvik_team"]),
                "home_team": str(h_row["torvik_team"]),
                "tipoff_cst": g["tipoff_cst"],
                "market_total": mkt,
                "spread_details": g["spread_details"],
                "odds_provider": g["odds_provider"],
                "exp_tempo": exp_tempo,
                "stat_center": stat_center,
                "diff_vs_mkt": diff_vs_mkt,
                "anchored_center": anchored_center,
                "half_width_70": hw,
                "exp70_low": round(anchored_center - hw, 1),
                "exp70_high": round(anchored_center + hw, 1),
                "tier": tier,
            }
        )

    # Sort by |diff_vs_mkt| descending? No, keep chronological tipoff like NBA P-014
    output = {
        "stats_only_mode": True,
        "date_cst": target_date,
        "generated_at_cst": datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST"),
        "rating_date_max": str(teams_df["rating_date"].max()) if len(teams_df) else "",
        "oof_validation": {
            "total_games_train": int(len(hist_f)),
            "oof_games_stat": int(len(ov)),
            "stat_mae": round(float(ov_abs.mean()), 3),
            "stat_rmse": round(float(np.sqrt((ov["err_stat"] ** 2).mean())), 3),
            "stat_q70_hw": stat_q70,
            "market_sample_2027": int(len(mkt_ov)),
            "close_mae": round(float(mkt_ov["err_close"].abs().mean()), 3) if len(mkt_ov) else None,
            "close_rmse": round(float(np.sqrt((mkt_ov["err_close"] ** 2).mean())), 3) if len(mkt_ov) else None,
            "close_q70_hw": close_q70 if len(mkt_ov) else None,
            "blend_80_20_mae": round(float(mkt_ov["err_blend_80"].abs().mean()), 3) if len(mkt_ov) else None,
            "blend_80_20_rmse": round(float(np.sqrt((mkt_ov["err_blend_80"] ** 2).mean())), 3) if len(mkt_ov) else None,
            "blend_80_20_q70_hw": blend_q70 if len(mkt_ov) else None,
            "tempo_tiers_2027": tempo_hw_ref,
        },
        "slate_total_espn": len(slate),
        "slate_matched_torvik": len(predictions),
        "predictions": predictions,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    res = run_ncaam_totals()
    print(json.dumps(res, ensure_ascii=False, indent=2))
