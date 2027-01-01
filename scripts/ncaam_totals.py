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
        away_rk_raw = (away.get("curatedRank") or {}).get("current")
        home_rk_raw = (home.get("curatedRank") or {}).get("current")
        away_rank = int(away_rk_raw) if isinstance(away_rk_raw, (int, float)) and 1 <= int(away_rk_raw) <= 25 else None
        home_rank = int(home_rk_raw) if isinstance(home_rk_raw, (int, float)) and 1 <= int(home_rk_raw) <= 25 else None
        is_top25 = (away_rank is not None) or (home_rank is not None)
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
                "away_logo": str(away["team"].get("logo") or ""),
                "home_logo": str(home["team"].get("logo") or ""),
                "away_rank": away_rank,
                "home_rank": home_rank,
                "is_top25": is_top25,
                "division_group": "AP_TOP_25" if is_top25 else "NCAA_D1",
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

    def _fmt_display_matchup(g: dict[str, Any]) -> str:
        away_abbr, home_abbr = [p.strip() for p in g["matchup"].split("@", 1)]
        a_lbl = f"#{g['away_rank']} {away_abbr}" if g.get("away_rank") else away_abbr
        h_lbl = f"#{g['home_rank']} {home_abbr}" if g.get("home_rank") else home_abbr
        return f"{a_lbl} @ {h_lbl}"

    slate = _fetch_espn_ncaam_slate(target_date)
    predictions: list[dict[str, Any]] = []
    unmatched_games: list[dict[str, Any]] = []
    for g in slate:
        h_row = _find_team(g["home_id"], g["home_name"], g["home_loc"])
        a_row = _find_team(g["away_id"], g["away_name"], g["away_loc"])
        if h_row is None or a_row is None:
            unmatched_games.append(
                {
                    "matchup": g["matchup"],
                    "display_matchup": _fmt_display_matchup(g),
                    "away_name": g["away_name"],
                    "home_name": g["home_name"],
                    "away_logo": g["away_logo"],
                    "home_logo": g["home_logo"],
                    "away_rank": g["away_rank"],
                    "home_rank": g["home_rank"],
                    "is_top25": g["is_top25"],
                    "division_group": g["division_group"],
                    "tipoff_cst": g["tipoff_cst"],
                    "market_total": g["market_total"],
                    "spread_details": g["spread_details"],
                    "odds_provider": g["odds_provider"],
                    "note": "非 D1 对手或暂无 Torvik 评分 / 盘口",
                }
            )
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
            anchored_center = round(0.80 * float(mkt) + 0.20 * stat_center, 1)
            hw = round(blend_q70, 1)
            diff_vs_mkt = round(stat_center - float(mkt), 1)
        else:
            anchored_center = stat_center
            hw = round(stat_q70, 1)
            diff_vs_mkt = None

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
                "display_matchup": _fmt_display_matchup(g),
                "away_team": str(a_row["torvik_team"]),
                "home_team": str(h_row["torvik_team"]),
                "away_logo": g["away_logo"],
                "home_logo": g["home_logo"],
                "away_rank": g["away_rank"],
                "home_rank": g["home_rank"],
                "is_top25": g["is_top25"],
                "division_group": g["division_group"],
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

    ap_top25_total = sum(1 for g in slate if g["is_top25"])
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
        "ap_top25_count": ap_top25_total,
        "d1_other_count": len(slate) - ap_top25_total,
        "predictions": predictions,
        "unmatched_games": unmatched_games,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


DEFAULT_DASHBOARD_PNG = Path("reports/ncaam_dashboard.png")


def generate_ncaam_dashboard_png(
    data: dict[str, Any],
    output_path: Path = DEFAULT_DASHBOARD_PNG,
) -> Path:
    """Render a clean NCAAM Men's Basketball totals overview dashboard PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    preds = data.get("predictions", [])
    unmatched = data.get("unmatched_games", [])
    oof = data.get("oof_validation", {})
    date_cst = str(data.get("date_cst") or "")
    gen_cst = str(data.get("generated_at_cst") or "")

    n_games = max(len(preds), 1)
    fig_h = max(7.4, 3.0 + n_games * 0.54)
    fig = plt.figure(figsize=(14.2, fig_h), dpi=160, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, max(n_games * 0.58, 3.4)], hspace=0.20)

    ax_kpi = fig.add_subplot(gs[0])
    ax_kpi.set_xlim(0, 100)
    ax_kpi.set_ylim(0, 10)
    ax_kpi.axis("off")

    ax_kpi.text(
        0.5, 9.2,
        f"NCAA Men's Basketball Totals Overview  |  Slate: {date_cst}",
        fontsize=15, fontweight="bold", color="#0f172a", va="top",
    )
    ax_kpi.text(
        0.5, 7.35,
        f"Statistical Learning Mode Only  |  Torvik Prior-Day Ratings ({str(data.get('rating_date_max',''))[:10]})  |  Generated: {gen_cst}",
        fontsize=9.3, color="#475569", va="top",
    )

    cards = [
        ("OOF STAT MAE", f"{oof.get('stat_mae', 0):.3f}", f"{oof.get('oof_games_stat', 0):,} D1 games", "#eff6ff", "#3b82f6"),
        ("2027 CLOSE MAE", f"{oof.get('close_mae', 0):.3f}", f"q70: +/-{oof.get('close_q70_hw', 0):.2f} ({oof.get('market_sample_2027', 0):,})", "#f0fdf4", "#22c55e"),
        ("80/20 ANCHORED", f"{oof.get('blend_80_20_mae', 0):.3f}", f"70% HW: +/-{oof.get('blend_80_20_q70_hw', 0):.1f} pts", "#ecfeff", "#06b6d4"),
        ("AP TOP 25 TODAY", f"{data.get('ap_top25_count', 0)} game(s)", "Ranked via ESPN curatedRank", "#fefce8", "#eab308"),
        ("NCAA D1 MATCHED", f"{len(preds)} / {data.get('slate_total_espn', 0)}", f"{len(unmatched)} non-D1/no-odds", "#faf5ff", "#a855f7"),
    ]
    card_w, gap = 18.8, 1.25
    for idx, (title, main_val, sub_val, bg, border) in enumerate(cards):
        x0 = 0.5 + idx * (card_w + gap)
        rect = mpatches.FancyBboxPatch(
            (x0, 0.7), card_w, 5.2,
            boxstyle="round,pad=0.3,rounding_size=0.4",
            facecolor=bg, edgecolor=border, linewidth=1.3,
        )
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0 + 0.65, 4.95, title, fontsize=7.4, fontweight="bold", color="#475569")
        ax_kpi.text(x0 + 0.65, 2.95, main_val, fontsize=9.8, fontweight="bold", color="#0f172a")
        ax_kpi.text(x0 + 0.65, 1.25, sub_val, fontsize=7.0, color="#334155")

    ax = fig.add_subplot(gs[1])
    ax.set_facecolor("#ffffff")

    ordered = list(reversed(preds))
    y_positions = list(range(len(ordered)))
    vals: list[float] = []
    for p in ordered:
        vals.extend([float(p["exp70_low"]), float(p["exp70_high"]), float(p["stat_center"])])
        if p.get("market_total") is not None:
            vals.append(float(p["market_total"]))
    min_x = (min(vals) - 6.0) if vals else 105.0
    max_x = (max(vals) + 46.0) if vals else 210.0

    tier_colors = {
        "HIGH": ("#dbeafe", "#2563eb", "#1e3a8a"),
        "MEDIUM": ("#fef3c7", "#d97706", "#92400e"),
        "LOW": ("#fee2e2", "#dc2626", "#991b1b"),
    }

    for y, p in zip(y_positions, ordered):
        tier = str(p.get("tier") or "MEDIUM")
        face, edge, txt_col = tier_colors.get(tier, tier_colors["MEDIUM"])
        lo, hi = float(p["exp70_low"]), float(p["exp70_high"])
        center = float(p["anchored_center"])
        stat_c = float(p["stat_center"])
        mkt = p.get("market_total")

        ax.barh(y, hi - lo, left=lo, height=0.56, color=face, edgecolor=edge, linewidth=1.35, zorder=2)
        if mkt is not None:
            ax.scatter([float(mkt)], [y], color=edge, marker="D", s=38, zorder=4)
        ax.scatter([stat_c], [y], color="#0f172a", facecolor="#ffffff", marker="o", s=34, linewidths=1.5, zorder=5)

        diff = p.get("diff_vs_mkt")
        diff_str = f"({diff:+.1f})" if diff is not None else ""
        mkt_str = f"DK {float(mkt):.1f}" if mkt is not None else "No Line"
        rk_tag = "[TOP25] " if p.get("is_top25") else ""
        note_txt = (
            f"{rk_tag}{mkt_str} | Torvik {stat_c:.1f} {diff_str} | "
            f"[{lo:.0f}-{hi:.0f}] | T:{p['exp_tempo']:.1f} [{tier}]"
        )
        anchor_x = max(hi, stat_c, float(mkt) if mkt is not None else hi) + 1.6
        ax.text(anchor_x, y, note_txt, va="center", ha="left", fontsize=7.9, color=txt_col, fontweight="bold" if tier == "LOW" else "normal")

    y_labels = [
        f"{p['display_matchup']} ({str(p.get('tipoff_cst', '')).replace(f'{date_cst} ', '').replace(' CST', '')})"
        for p in ordered
    ]
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.set_xlim(min_x, max_x)
    ax.set_xlabel("Total Points (80% Market + 20% Torvik Anchored 70% Interval)", fontsize=9.5, color="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor="#dbeafe", edgecolor="#2563eb", label="HIGH Stability"),
        mpatches.Patch(facecolor="#fef3c7", edgecolor="#d97706", label="MEDIUM"),
        mpatches.Patch(facecolor="#fee2e2", edgecolor="#dc2626", label="LOW (Fast Tempo/Big Spread)"),
        plt.Line2D([0], [0], marker="D", color="w", label="DraftKings Line", markerfacecolor="#2563eb", markersize=6.5),
        plt.Line2D([0], [0], marker="o", color="w", label="Torvik Stat Center", markerfacecolor="#ffffff", markeredgecolor="#0f172a", markeredgewidth=1.4, markersize=6.5),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0, 1.12), ncol=5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.8)

    if unmatched:
        u_txt = "Unmatched (AP Top 25 / Non-D1 or No Line): " + "; ".join(
            f"{u['display_matchup']} ({u['away_name']} vs {u['home_name']})" for u in unmatched[:3]
        )
        fig.text(0.06, 0.012, u_txt, fontsize=7.8, color="#64748b", style="italic")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.94, bottom=0.11 if unmatched else 0.09)
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    import sys

    arg_date = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else None
    res = run_ncaam_totals(date_cst=arg_date)
    png_out = generate_ncaam_dashboard_png(res)
    print(f"Saved JSON: {DEFAULT_OUT_JSON} | PNG: {png_out} | Top25: {res['ap_top25_count']} | D1 matched: {res['slate_matched_torvik']}/{res['slate_total_espn']}")

