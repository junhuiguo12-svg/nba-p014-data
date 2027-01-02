"""NCAA Men's Basketball (NCAAM) totals statistical calibration & daily slate analyzer.

Pure-statistics mode only: uses public Bart Torvik tempo-adjusted ratings + ESPN scoreboard
from ncaam.duckdb (strictly leakage-free: prior-day ratings only).
Does NOT modify NBA P-014 files or place trades.
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit

from scripts.config import CHICAGO_TZ

NCAAM_DUCKDB_URL = "https://basketball-data.billmill.org/ncaam/ncaam.duckdb"
KALSHI_NCAAM_TOTAL_SERIES = "KXNCAAMBTOTAL"
DEFAULT_OUT_JSON = Path("reports/ncaam_totals_latest.json")
DEFAULT_DF = 6.0


def _student_t_over_prob(mu: float, sd: float, strike: float, df: float = DEFAULT_DF) -> float:
    """Compute P(Total > strike) under variance-matched Student-t(mu, sd, df)."""
    if sd <= 1e-6:
        return 1.0 if mu > strike else 0.0
    scale = sd * math.sqrt((df - 2.0) / df) if df > 2.0 else sd
    return float(student_t.sf((strike - mu) / scale, df=df))


def _norm_tok(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _parse_kalshi_quote(m: dict[str, Any]) -> tuple[float | None, float | None, float | None, float | None]:
    bid = m.get("yes_bid_dollars")
    ask = m.get("yes_ask_dollars")
    if bid is not None and ask is not None:
        try:
            b, a = float(bid), float(ask)
            if 0.0 <= b <= a <= 1.0 and (a > 0):
                return round(b, 4), round(a, 4), (b + a) / 2.0, a - b
        except (TypeError, ValueError):
            pass
    yb, ya = m.get("yes_bid"), m.get("yes_ask")
    if yb is not None and ya is not None:
        try:
            b, a = float(yb) / 100.0, float(ya) / 100.0
            if 0.0 <= b <= a <= 1.0 and (a > 0):
                return round(b, 4), round(a, 4), (b + a) / 2.0, a - b
        except (TypeError, ValueError):
            pass
    return None, None, None, None


def _parse_kalshi_mid_spread(m: dict[str, Any]) -> tuple[float | None, float | None]:
    _, _, mid, spread = _parse_kalshi_quote(m)
    return mid, spread


def _fetch_kalshi_ncaam_ou_events(date_cst: str, max_pages: int = 8) -> dict[str, list[dict[str, Any]]]:
    """Fetch open read-only Kalshi KXNCAAMBTOTAL Over/Under strikes for date_cst."""
    dt = datetime.strptime(date_cst, "%Y-%m-%d")
    date_tag = dt.strftime("%y%b%d").upper()  # e.g. 27JAN01
    events: dict[str, list[dict[str, Any]]] = {}
    cursor = ""
    for _ in range(max_pages):
        url = f"https://api.elections.kalshi.com/trade-api/v2/markets?series_ticker={KALSHI_NCAAM_TOTAL_SERIES}&status=open&limit=200"
        if cursor:
            url += f"&cursor={cursor}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        markets = payload.get("markets") or []
        if not markets:
            break
        for m in markets:
            ticker = str(m.get("ticker") or "")
            if date_tag not in ticker:
                continue
            strike = m.get("floor_strike")
            if strike is None:
                continue
            yes_bid, yes_ask, mid, spread = _parse_kalshi_quote(m)
            if mid is None or spread is None or spread > 0.12:
                continue
            ev = str(m.get("event_ticker") or "")
            suffix = ev.split(date_tag, 1)[-1] if date_tag in ev else ev
            events.setdefault(suffix.upper(), []).append(
                {
                    "strike": float(strike),
                    "yes_bid": yes_bid,
                    "yes_ask": yes_ask,
                    "p_over": round(float(mid), 4),
                    "spread": round(float(spread), 4),
                    "ticker": ticker,
                }
            )
        cursor = str(payload.get("cursor") or "")
        if not cursor:
            break
        time.sleep(0.25)

    for k in list(events.keys()):
        events[k].sort(key=lambda x: x["strike"])
    return events


def _match_kalshi_event(
    g: dict[str, Any],
    kalshi_events: dict[str, list[dict[str, Any]]],
    used: set[str],
) -> tuple[str, list[dict[str, Any]]]:
    """Match an ESPN NCAAM game to a Kalshi KXNCAAMBTOTAL event suffix."""
    a_abbr = _norm_tok(g["matchup"].split("@")[0])
    h_abbr = _norm_tok(g["matchup"].split("@")[1])
    a_loc = _norm_tok(g.get("away_loc", ""))
    h_loc = _norm_tok(g.get("home_loc", ""))

    def _side_score(suffix: str, abbr: str, loc: str) -> int:
        s = suffix.lower()
        # Direct abbreviation match (e.g. can, mrst, uic, bel)
        if abbr and abbr in s:
            return 10 + len(abbr)
        # First 3-4 chars of abbreviation or location (e.g. gweb/webb, nia/niag, spu/spc, pres/pre)
        for cand in (loc, abbr):
            if len(cand) >= 4 and cand[:4] in s:
                return 7
        for cand in (loc, abbr):
            if len(cand) >= 3 and cand[:3] in s:
                return 4
        # Substring fallback for Gardner Webb -> WEBB
        for part in re.split(r"[^a-z0-9]+", str(g.get("away_loc", "") + " " + g.get("home_loc", "")).lower()):
            if len(part) >= 4 and part in s and (part in loc):
                return 6
        return 0

    best_key = ""
    best_score = 0
    for suffix, strikes in kalshi_events.items():
        if suffix in used or not strikes:
            continue
        sa = _side_score(suffix, a_abbr, a_loc)
        sh = _side_score(suffix, h_abbr, h_loc)
        if sa == 0 or sh == 0:
            # Handle special aliases explicitly (e.g. SPU -> SPC, GWEB -> WEBB, UPST -> SCUS)
            s_low = suffix.lower()
            aliases = {
                "spu": "spc", "gweb": "webb", "upst": "scus",
                "wuut": "west", "nia": "niag", "mur": "murr",
            }
            if sa == 0 and a_abbr in aliases and aliases[a_abbr] in s_low:
                sa = 8
            if sh == 0 and h_abbr in aliases and aliases[h_abbr] in s_low:
                sh = 8
        if sa > 0 and sh > 0 and (sa + sh) > best_score:
            best_score = sa + sh
            best_key = suffix

    if best_key:
        used.add(best_key)
        return best_key, kalshi_events[best_key]
    return "", []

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
    try:
        kalshi_events = _fetch_kalshi_ncaam_ou_events(target_date)
    except Exception:
        kalshi_events = {}
    used_kalshi: set[str] = set()
    sigma_stat = round(float(ov["err_stat"].std(ddof=1)), 2) if len(ov) > 1 else 17.1
    sigma_market = round(float(mkt_ov["err_close"].std(ddof=1)), 2) if len(mkt_ov) > 1 else 16.6

    predictions: list[dict[str, Any]] = []
    unmatched_games: list[dict[str, Any]] = []
    for g in slate:
        k_event, k_strikes = _match_kalshi_event(g, kalshi_events, used_kalshi)
        k_main = (
            min(k_strikes, key=lambda s: abs(float(s["p_over"]) - 0.5))
            if k_strikes
            else None
        )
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
                    "kalshi_event": k_event,
                    "kalshi_main_line": k_main["strike"] if k_main else None,
                    "kalshi_p_over": k_main["p_over"] if k_main else None,
                    "kalshi_strikes": k_strikes,
                    "spread_details": g["spread_details"],
                    "odds_provider": g["odds_provider"],
                    "note": "非 D1 对手，暂无 Torvik 评分（已匹配 Kalshi 盘口）" if k_main else "非 D1 对手或暂无 Torvik 评分 / 盘口",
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

        # Primary Over/Under reference line: prefer live Kalshi main strike, else ESPN DraftKings line
        ou_line = float(k_main["strike"]) if k_main else (float(g["market_total"]) if g["market_total"] is not None else None)
        ou_source = "Kalshi" if k_main else (g["odds_provider"] or "ESPN")
        k_p_over = float(k_main["p_over"]) if k_main else (0.50 if ou_line is not None else None)
        k_p_under = round(1.0 - k_p_over, 4) if k_p_over is not None else None

        mkt = g["market_total"] if g["market_total"] is not None else ou_line
        if mkt is not None:
            anchored_center = round(0.80 * float(mkt) + 0.20 * stat_center, 1)
            hw = round(blend_q70, 1)
            diff_vs_mkt = round(stat_center - float(ou_line), 1) if ou_line is not None else None
        else:
            anchored_center = stat_center
            hw = round(stat_q70, 1)
            diff_vs_mkt = None

        if ou_line is not None:
            p_stat_over = round(_student_t_over_prob(stat_center, sigma_stat, ou_line, df=DEFAULT_DF), 4)
            p_stat_under = round(1.0 - p_stat_over, 4)
            p_model_over = round(_student_t_over_prob(anchored_center, sigma_market, ou_line, df=DEFAULT_DF), 4)
            p_model_under = round(1.0 - p_model_over, 4)
            edge_over_stat = round(p_stat_over - float(k_p_over), 4) if k_p_over is not None else None
            edge_under_stat = round(p_stat_under - float(k_p_under), 4) if k_p_under is not None else None
            edge_over_8020 = round(p_model_over - float(k_p_over), 4) if k_p_over is not None else None
            if diff_vs_mkt is not None and diff_vs_mkt >= 2.0:
                ou_lean = "OVER"
                ou_edge_stat = edge_over_stat
                ou_prob_stat = p_stat_over
                ou_prob_8020 = p_model_over
            elif diff_vs_mkt is not None and diff_vs_mkt <= -2.0:
                ou_lean = "UNDER"
                ou_edge_stat = edge_under_stat
                ou_prob_stat = p_stat_under
                ou_prob_8020 = p_model_under
            else:
                ou_lean = "PASS"
                ou_edge_stat = max(edge_over_stat or 0.0, edge_under_stat or 0.0)
                ou_prob_stat = max(p_stat_over, p_stat_under)
                ou_prob_8020 = max(p_model_over, p_model_under)
        else:
            p_stat_over = p_stat_under = p_model_over = p_model_under = None
            edge_over_stat = edge_under_stat = edge_over_8020 = None
            ou_lean = "PASS"
            ou_edge_stat = ou_prob_stat = ou_prob_8020 = None

        sp_abs = g["market_spread_abs"]
        if exp_tempo > 70.5 or (sp_abs is not None and sp_abs >= 14.0):
            tier = "LOW"
        elif exp_tempo <= 68.5 and (sp_abs is None or sp_abs <= 10.0):
            tier = "HIGH"
        else:
            tier = "MEDIUM"

        predictions.append(
            {
                "event_id": g.get("event_id"),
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
                "market_spread_abs": g["market_spread_abs"],
                "ou_line": ou_line,
                "ou_source": ou_source,
                "kalshi_event": k_event,
                "kalshi_main_line": k_main["strike"] if k_main else None,
                "kalshi_main_bid": k_main.get("yes_bid") if k_main else None,
                "kalshi_main_ask": k_main.get("yes_ask") if k_main else None,
                "kalshi_main_spread": k_main.get("spread") if k_main else None,
                "kalshi_p_over": k_p_over,
                "kalshi_p_under": k_p_under,
                "kalshi_strikes": k_strikes,
                "p_stat_over": p_stat_over,
                "p_stat_under": p_stat_under,
                "p_model_over": p_model_over,
                "p_model_under": p_model_under,
                "edge_over_stat": edge_over_stat,
                "edge_under_stat": edge_under_stat,
                "edge_over_8020": edge_over_8020,
                "ou_lean": ou_lean,
                "ou_prob_stat": ou_prob_stat,
                "ou_prob_8020": ou_prob_8020,
                "ou_edge_stat": ou_edge_stat,
                "sigma_stat": sigma_stat,
                "sigma_market": sigma_market,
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
    kalshi_matched = sum(1 for p in predictions if p.get("kalshi_main_line") is not None)
    output = {
        "stats_only_mode": True,
        "date_cst": target_date,
        "generated_at_cst": datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M CST"),
        "rating_date_max": str(teams_df["rating_date"].max()) if len(teams_df) else "",
        "model_params": {
            "dist": "Student-t",
            "df": DEFAULT_DF,
            "sigma_stat": sigma_stat,
            "sigma_market": sigma_market,
        },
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
        "kalshi_matched_count": kalshi_matched,
        "ap_top25_count": ap_top25_total,
        "d1_other_count": len(slate) - ap_top25_total,
        "predictions": predictions,
        "unmatched_games": unmatched_games,
    }

    try:
        from scripts.ncaam_readiness import compute_ncaam_readiness, upsert_ncaam_predictions

        upsert_ncaam_predictions(output)
        output["readiness"] = compute_ncaam_readiness()
    except Exception:
        pass

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


DEFAULT_DASHBOARD_PNG = Path("reports/ncaam_dashboard.png")


def generate_ncaam_dashboard_png(
    data: dict[str, Any],
    output_path: Path = DEFAULT_DASHBOARD_PNG,
) -> Path:
    """Render an Over/Under probability & edge overview dashboard PNG tailored for Kalshi NCAAM."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    preds = data.get("predictions", [])
    unmatched = data.get("unmatched_games", [])
    oof = data.get("oof_validation", {})
    mp = data.get("model_params", {})
    date_cst = str(data.get("date_cst") or "")
    gen_cst = str(data.get("generated_at_cst") or "")

    n_games = max(len(preds), 1)
    fig_h = max(7.5, 3.05 + n_games * 0.54)
    fig = plt.figure(figsize=(14.4, fig_h), dpi=160, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.28, max(n_games * 0.58, 3.4)], hspace=0.22)

    ax_kpi = fig.add_subplot(gs[0])
    ax_kpi.set_xlim(0, 100)
    ax_kpi.set_ylim(0, 10)
    ax_kpi.axis("off")

    ax_kpi.text(
        0.5, 9.25,
        f"NCAA Men's Basketball Over/Under (Kalshi)  |  Slate: {date_cst}",
        fontsize=15, fontweight="bold", color="#0f172a", va="top",
    )
    ax_kpi.text(
        0.5, 7.35,
        f"Statistical Learning Mode Only  |  Student-t (df={mp.get('df',6.0)}, SD={mp.get('sigma_stat',17.1)})  |  Torvik Prior-Day ({str(data.get('rating_date_max',''))[:10]})  |  {gen_cst}",
        fontsize=9.1, color="#475569", va="top",
    )

    n_over = sum(1 for p in preds if p.get("ou_lean") == "OVER")
    n_under = sum(1 for p in preds if p.get("ou_lean") == "UNDER")
    n_pass = sum(1 for p in preds if p.get("ou_lean") == "PASS")
    cards = [
        ("KALSHI O/U MATCHED", f"{data.get('kalshi_matched_count', 0)} / {len(preds)} D1", "Live KXNCAAMBTOTAL strikes", "#eff6ff", "#3b82f6"),
        ("LEAN SUMMARY", f"OVER {n_over} | UNDER {n_under}", f"PASS {n_pass} (|diff| < 2.0 pts)", "#f0fdf4", "#22c55e"),
        ("OOF STAT MAE", f"{oof.get('stat_mae', 0):.3f}", f"{oof.get('oof_games_stat', 0):,} D1 games", "#ecfeff", "#06b6d4"),
        ("2027 CLOSE MAE", f"{oof.get('close_mae', 0):.3f}", f"SD {mp.get('sigma_market', 16.6):.2f} ({oof.get('market_sample_2027', 0):,})", "#fff7ed", "#f97316"),
        ("AP TOP 25 TODAY", f"{data.get('ap_top25_count', 0)} game(s)", "Warning: Jan conf bias +3~4", "#fefce8", "#eab308"),
    ]
    card_w, gap = 18.8, 1.25
    for idx, (title, main_val, sub_val, bg, border) in enumerate(cards):
        x0 = 0.5 + idx * (card_w + gap)
        rect = mpatches.FancyBboxPatch(
            (x0, 0.55), card_w, 5.15,
            boxstyle="round,pad=0.3,rounding_size=0.4",
            facecolor=bg, edgecolor=border, linewidth=1.3,
        )
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0 + 0.65, 4.85, title, fontsize=7.3, fontweight="bold", color="#475569")
        ax_kpi.text(x0 + 0.65, 2.85, main_val, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax_kpi.text(x0 + 0.65, 1.15, sub_val, fontsize=6.9, color="#334155")

    # Diverging probability chart centered at 50% (right = OVER %, left = UNDER %)
    ax = fig.add_subplot(gs[1])
    ax.set_facecolor("#ffffff")

    ordered = list(reversed(preds))
    y_positions = list(range(len(ordered)))

    for y, p in zip(y_positions, ordered):
        lean = str(p.get("ou_lean") or "PASS")
        p_over = float(p.get("p_stat_over") if p.get("p_stat_over") is not None else 0.5) * 100.0
        p_8020 = float(p.get("p_model_over") if p.get("p_model_over") is not None else 0.5) * 100.0
        k_prob = float(p.get("kalshi_p_over") if p.get("kalshi_p_over") is not None else 0.5) * 100.0
        delta = p_over - 50.0

        if lean == "OVER":
            face, edge, txt_col = "#bbf7d0", "#16a34a", "#166534"
        elif lean == "UNDER":
            face, edge, txt_col = "#fed7aa", "#ea580c", "#9a3412"
        else:
            face, edge, txt_col = "#e2e8f0", "#64748b", "#334155"

        # Bar from 50% to Torvik P(Over)
        left_x = min(50.0, p_over)
        width = max(abs(delta), 0.4)
        ax.barh(y, width, left=left_x, height=0.56, color=face, edgecolor=edge, linewidth=1.35, zorder=2)
        # Small marker for conservative 80/20 anchored P(Over)
        ax.scatter([p_8020], [y], color="#0f172a", marker="|", s=140, linewidths=2.2, zorder=4)
        # Tiny diamond for live Kalshi implied P(Over)
        ax.scatter([k_prob], [y], color="#2563eb", marker="D", s=26, zorder=5)

        line_val = p.get("ou_line")
        line_str = f"{float(line_val):.1f}" if line_val is not None else "-"
        diff = p.get("diff_vs_mkt")
        diff_str = f"{diff:+.1f}" if diff is not None else "-"
        lean_pct = p.get("ou_prob_stat")
        lean_pct_str = f"{float(lean_pct)*100:.1f}%" if lean_pct is not None else "-"
        edge_v = p.get("ou_edge_stat")
        edge_str = f"{float(edge_v)*100:+.1f}%" if edge_v is not None else "-"
        src_tag = "K" if p.get("kalshi_main_line") is not None else "DK"
        note = (
            f"{src_tag} {line_str} (mkt {k_prob:.0f}%) | Torvik {p['stat_center']:.1f} ({diff_str}) "
            f"-> {lean} {lean_pct_str} | Edge {edge_str} [{p['tier']}]"
        )
        ax.text(78.2, y, note, va="center", ha="left", fontsize=7.75, color=txt_col, fontweight="bold" if lean != "PASS" else "normal")

    ax.axvline(50.0, color="#0f172a", linewidth=1.3, linestyle="-", alpha=0.75, zorder=3)
    ax.set_yticks(y_positions)
    y_labels = [
        f"{p['display_matchup']} ({str(p.get('tipoff_cst', '')).replace(f'{date_cst} ', '').replace(' CST', '')})"
        for p in ordered
    ]
    ax.set_yticklabels(y_labels, fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.set_xlim(26, 128)
    ax.set_xticks([30, 40, 50, 60, 70])
    ax.set_xticklabels(["30%\n(UNDER)", "40%", "50%\n(EVEN)", "60%", "70%\n(OVER)"], fontsize=8.3, color="#334155")
    ax.set_xlabel("Torvik Pure-Stat P(OVER main line) vs Kalshi Market Probability", fontsize=9.3, color="#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor="#bbf7d0", edgecolor="#16a34a", label="OVER Lean (diff >= +2.0)"),
        mpatches.Patch(facecolor="#fed7aa", edgecolor="#ea580c", label="UNDER Lean (diff <= -2.0)"),
        mpatches.Patch(facecolor="#e2e8f0", edgecolor="#64748b", label="PASS (|diff| < 2.0)"),
        plt.Line2D([0], [0], marker="D", color="w", label="Kalshi P(Over)", markerfacecolor="#2563eb", markersize=6.0),
        plt.Line2D([0], [0], marker="|", color="#0f172a", label="80/20 Anchored P(Over)", linestyle="None", markersize=9.5, markeredgewidth=2.0),
    ]
    ax.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=5, frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=7.6)

    note_parts = []
    if unmatched:
        note_parts.append(
            "AP Top 25 / Unmatched: " + "; ".join(
                f"{u['display_matchup']} (Kalshi {u['kalshi_main_line']:.1f}, non-D1 no Torvik)"
                if u.get("kalshi_main_line") else f"{u['display_matchup']} (no line)"
                for u in unmatched[:2]
            )
        )
    note_parts.append("Note: Early-season Jan conference games may run slower than Nov-Dec Torvik ratings (check 80/20 marker).")
    fig.text(0.055, 0.012, " | ".join(note_parts), fontsize=7.6, color="#64748b", style="italic")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(left=0.145, right=0.985, top=0.94, bottom=0.12)
    fig.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    import sys

    arg_date = sys.argv[1].strip() if len(sys.argv) > 1 and sys.argv[1].strip() else None
    res = run_ncaam_totals(date_cst=arg_date)
    png_out = generate_ncaam_dashboard_png(res)
    print(
        f"Saved JSON: {DEFAULT_OUT_JSON} | PNG: {png_out} | "
        f"Kalshi O/U: {res['kalshi_matched_count']}/{res['slate_matched_torvik']} | Top25: {res['ap_top25_count']}"
    )

