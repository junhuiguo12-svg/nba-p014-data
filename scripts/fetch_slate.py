"""Data-fetching interfaces, live NBA/Odds/PDF providers, and dry-run pipeline."""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sqlite3
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from scripts.config import CHICAGO_TZ, DATA_DIR, DB_PATH, DEFAULT_HALF_WIDTH
from scripts.model import get_active_model_params, predict_game
from scripts.store import compute_range, detect_b2b, get_connection, settle_game, upsert_game

EASTERN_TZ = ZoneInfo("America/New_York")

DEFAULT_NBA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
}

STATS_NBA_HEADERS = {
    **DEFAULT_NBA_HEADERS,
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

# Mapping from full NBA team names (The Odds API) to standard 3-letter tricodes
TEAM_NAME_TO_TRICODE = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


@dataclass
class ScheduleGame:
    date: str
    matchup: str
    tipoff_cst: str
    source_url: str = ""


@dataclass
class InjuryEntry:
    matchup: str
    injury_flag: str = "NORMAL"
    notes: str = ""
    missing_ppg: float = 0.0


@dataclass
class ConsensusLine:
    matchup: str
    consensus_total: float | None = None
    shadow_total_pick: str = ""
    shadow_ml_pick: str = ""
    total_implied_prob: float | None = None
    ml_implied_prob: float | None = None
    source_url: str = ""
    kalshi_strikes: dict[float, float] = field(default_factory=dict)
    odds_source: str = "Kalshi"
    close_spread_abs: float | None = None
    kalshi_quotes: dict[str, dict[str, float]] = field(default_factory=dict)


@dataclass
class SettlementEntry:
    matchup: str
    final_score: str
    actual_total: int
    shadow_total: str = ""
    shadow_ml: str = ""


class SlateDataSource(Protocol):
    """Abstract interface for NBA P-014 data providers."""

    def fetch_schedule(self, date_cst: str) -> list[ScheduleGame]: ...

    def fetch_injury_report(self, date_cst: str) -> dict[str, InjuryEntry]: ...

    def fetch_consensus_totals(self, date_cst: str) -> dict[str, ConsensusLine]: ...

    def fetch_settlements(self, date_cst: str) -> list[SettlementEntry]: ...


class LocalSampleDataSource:
    """Dry-run data source backed by a local JSON fixture."""

    def __init__(self, fixture_path: Path) -> None:
        self.fixture_path = fixture_path
        self._payload = json.loads(fixture_path.read_text(encoding="utf-8"))

    def fetch_schedule(self, date_cst: str) -> list[ScheduleGame]:
        if self._payload.get("date") != date_cst:
            return []
        return [
            ScheduleGame(
                date=date_cst,
                matchup=item["matchup"],
                tipoff_cst=item["tipoff_cst"],
                source_url=item.get("source_url", ""),
            )
            for item in self._payload.get("schedule", [])
        ]

    def fetch_injury_report(self, date_cst: str) -> dict[str, InjuryEntry]:
        if self._payload.get("date") != date_cst:
            return {}
        return {
            item["matchup"]: InjuryEntry(
                matchup=item["matchup"],
                injury_flag=item.get("injury_flag", "NORMAL"),
                notes=item.get("notes", ""),
            )
            for item in self._payload.get("injuries", [])
        }

    def fetch_consensus_totals(self, date_cst: str) -> dict[str, ConsensusLine]:
        if self._payload.get("date") != date_cst:
            return {}
        return {
            item["matchup"]: ConsensusLine(
                matchup=item["matchup"],
                consensus_total=float(item["consensus_total"]),
                shadow_total_pick=item.get("shadow_total_pick", ""),
                shadow_ml_pick=item.get("shadow_ml_pick", ""),
                source_url=item.get("source_url", ""),
            )
            for item in self._payload.get("consensus_totals", [])
        }

    def fetch_settlements(self, date_cst: str) -> list[SettlementEntry]:
        if self._payload.get("date") != date_cst:
            return []
        return [
            SettlementEntry(
                matchup=item["matchup"],
                final_score=item["final_score"],
                actual_total=int(item["actual_total"]),
                shadow_total=item.get("shadow_total", ""),
                shadow_ml=item.get("shadow_ml", ""),
            )
            for item in self._payload.get("settlements", [])
        ]


def _http_get_bytes(
    url: str,
    headers: dict[str, str] | None = None,
    retries: int = 3,
    backoff: float = 1.5,
    timeout: float = 12.0,
) -> bytes:
    """Fetch URL bytes with retry/backoff for transient 429/5xx/network errors."""
    req_headers = headers or DEFAULT_NBA_HEADERS
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                time.sleep(backoff * (2**attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt < retries - 1:
                time.sleep(backoff * (2**attempt))
                continue
            raise
    assert last_err is not None
    raise last_err


def _utc_iso_to_chicago(utc_str: str) -> tuple[str, str]:
    """Convert ISO-8601 UTC timestamp to (YYYY-MM-DD, 'YYYY-MM-DD HH:MM CST/CDT') in Chicago."""
    dt_utc = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
    dt_chi = dt_utc.astimezone(CHICAGO_TZ)
    tz_abbr = dt_chi.tzname() or "CST"
    return dt_chi.strftime("%Y-%m-%d"), f"{dt_chi.strftime('%Y-%m-%d %H:%M')} {tz_abbr}"


_INJURY_STOP_WORDS = {
    "out",
    "injury",
    "not",
    "yet",
    "submitted",
    "illness",
    "rest",
    "personal",
    "g",
    "league",
}


def _load_player_ppg_cache() -> dict[str, float]:
    """Load local data/player_ppg.json if present; return empty dict otherwise."""
    path = DATA_DIR / "player_ppg.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(k).lower(): float(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _lookup_player_ppg(player_name: str, player_ppg: dict[str, float]) -> float | None:
    """Match PDF 'Last,First' token against normalized PPG dictionary."""
    import unicodedata

    folded = unicodedata.normalize("NFKD", player_name).encode("ascii", "ignore").decode("ascii").lower()
    clean = folded.strip(" ,.;:")
    if "," in clean:
        last_part, first_part = clean.split(",", 1)
        last_tok = re.sub(r"[^a-z0-9]", "", last_part)
        first_tok = re.sub(r"[^a-z0-9]", "", first_part)
        for key in (
            f"{last_tok},{first_tok}",
            f"{first_tok} {last_tok}",
        ):
            if key in player_ppg:
                return float(player_ppg[key])
        # Strip suffix (jr/sr/ii/iii/iv) from last_tok
        base_last = re.sub(r"(jr|sr|iii|ii|iv|v)$", "", last_tok)
        if base_last and f"{base_last},{first_tok}" in player_ppg:
            return float(player_ppg[f"{base_last},{first_tok}"])
    else:
        key = re.sub(r"\s+", " ", clean)
        if key in player_ppg:
            return float(player_ppg[key])
    return None


_TEAM_LEADERS_PATH = DATA_DIR / "team_leaders.json"
_TEAM_LEADERS_CACHE: dict[str, list[dict[str, Any]]] | None = None


def _norm_person_key(player_name: str) -> str:
    """Normalize 'Last,First' or 'First Last' into a canonical ASCII 'first last' key."""
    import unicodedata

    if not player_name:
        return ""
    folded = unicodedata.normalize("NFKD", player_name).encode("ascii", "ignore").decode("ascii").lower()
    clean = folded.strip(" ,.;:")
    if "," in clean:
        last_part, first_part = clean.split(",", 1)
        last_tok = re.sub(r"[^a-z0-9]", "", last_part)
        first_tok = re.sub(r"[^a-z0-9]", "", first_part)
        return f"{first_tok} {last_tok}".strip()
    tokens = [re.sub(r"[^a-z0-9]", "", t) for t in clean.split()]
    return " ".join(t for t in tokens if t)


def _load_team_leaders_cache() -> dict[str, list[dict[str, Any]]]:
    global _TEAM_LEADERS_CACHE
    if _TEAM_LEADERS_CACHE is None:
        if _TEAM_LEADERS_PATH.exists():
            try:
                _TEAM_LEADERS_CACHE = json.loads(_TEAM_LEADERS_PATH.read_text(encoding="utf-8"))
            except Exception:
                _TEAM_LEADERS_CACHE = {}
        else:
            _TEAM_LEADERS_CACHE = {}
    return _TEAM_LEADERS_CACHE


def parse_injury_pdf_bytes(
    pdf_bytes: bytes,
    source_url: str = "",
    player_ppg: dict[str, float] | None = None,
    team_leaders: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, InjuryEntry]:
    """Parse an NBA official injury report PDF into deduplicated, leader-aware InjuryEntry records."""
    import pdfplumber

    ppg_map = _load_player_ppg_cache() if player_ppg is None else player_ppg
    leaders_map = _load_team_leaders_cache() if (team_leaders is None and player_ppg is None) else (team_leaders or {})

    full_text_lines: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            full_text_lines.extend(text.splitlines())

    # Match both "01:00(ET) SAS@CHA ..." and same-time rows where NBA omits the repeated time: "MIL@ATL ..."
    valid_abbrs = frozenset(
        {
            "ATL", "BKN", "BOS", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
            "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
            "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SAS", "TOR", "UTA", "WAS",
        }
    )
    matchup_re = re.compile(r"\b([A-Z]{2,3})@([A-Z]{2,3})\b")
    out_players: dict[str, list[str]] = {}
    non_gleague_outs: dict[str, list[str]] = {}
    seen_all: dict[str, set[str]] = {}
    seen_core: dict[str, set[str]] = {}
    current_matchup: str | None = None

    for raw_line in full_text_lines:
        line = raw_line.strip()
        if not line or line.startswith("Injury Report:") or line.startswith("GameDate ") or line.startswith("Page"):
            continue

        m = matchup_re.search(line)
        if m:
            away_code, home_code = m.group(1), m.group(2)
            # Guard against false matches: valid NBA team codes are distinct 3-letter abbreviations
            if away_code != home_code and away_code in valid_abbrs and home_code in valid_abbrs:
                current_matchup = f"{away_code} @ {home_code}"
                out_players.setdefault(current_matchup, [])
                non_gleague_outs.setdefault(current_matchup, [])
                seen_all.setdefault(current_matchup, set())
                seen_core.setdefault(current_matchup, set())

        if current_matchup is None:
            continue

        if " Out " in f" {line} ":
            # Extract player name token before " Out "
            prefix = line.split(" Out ", 1)[0].strip()
            # Player names are formatted like "Last,First" or "LastJr.,First"
            name_match = re.search(r"([A-Za-zÀ-ÿ'’\.-]+,[A-Za-zÀ-ÿ'’\.-]+)$", prefix)
            player_name = name_match.group(1) if name_match else (prefix.split()[-1] if prefix else "")
            player_name = player_name.strip(" ,.;:")
            low_clean = re.sub(r"[^a-z]", "", player_name.lower())
            if not player_name or player_name.lower() in _INJURY_STOP_WORDS or low_clean in _INJURY_STOP_WORDS:
                continue

            dedup_key = re.sub(r"[^a-z0-9,]", "", player_name.lower())
            if dedup_key not in seen_all[current_matchup]:
                seen_all[current_matchup].add(dedup_key)
                out_players[current_matchup].append(player_name)

            if "GLeague" not in line and "G League" not in line:
                if dedup_key not in seen_core[current_matchup]:
                    seen_core[current_matchup].add(dedup_key)
                    non_gleague_outs[current_matchup].append(player_name)

    entries: dict[str, InjuryEntry] = {}
    for matchup, all_outs in out_players.items():
        core_outs = non_gleague_outs.get(matchup, [])
        missing_ppg = 0.0
        leaders_out: list[str] = []
        active_leaders: list[str] = []
        if ppg_map:
            out_norm_keys = {_norm_person_key(pname) for pname in core_outs}
            for pname in core_outs:
                matched = _lookup_player_ppg(pname, ppg_map)
                missing_ppg += matched if matched is not None else 6.0
            missing_ppg = round(missing_ppg, 1)

            if leaders_map and " @ " in matchup:
                away_code, home_code = [t.strip() for t in matchup.split(" @ ", 1)]
                for tcode in (away_code, home_code):
                    t_leaders = leaders_map.get(tcode, [])
                    top1 = next((x for x in t_leaders if int(x.get("rank", 99)) == 1), None)
                    if top1:
                        l_key = _norm_person_key(str(top1.get("name", "")))
                        l_ppg = float(top1.get("ppg", 0.0))
                        if l_key in out_norm_keys and l_ppg >= 18.0:
                            leaders_out.append(f"{tcode}:{top1['name']}({l_ppg:.1f})")
                        else:
                            active_leaders.append(f"{tcode}:{top1['name']}")

            if leaders_out or missing_ppg >= 65.0 or (not leaders_map and (missing_ppg >= 35.0 or len(core_outs) >= 6)):
                flag = "EXTREME_CORE_OUT"
            else:
                flag = "NORMAL"

            sample_names = ", ".join(core_outs[:5]) if core_outs else "无核心Out"
            leader_note = ""
            if leaders_out:
                leader_note = f", 老大缺阵:{'/'.join(leaders_out)}"
            elif active_leaders and core_outs:
                leader_note = f", 双方老大仍在阵({'/'.join(active_leaders)})"
            notes = (
                f"伤病PDF({len(core_outs)}非G联盟Out/{len(all_outs)}总Out, 缺阵权重~{missing_ppg:.1f}分{leader_note}): "
                f"{sample_names}"
            )
        else:
            # Offline/test fallback when player_ppg lookup is empty
            flag = "EXTREME_CORE_OUT" if len(core_outs) >= 4 else "NORMAL"
            sample_names = ", ".join(core_outs[:5]) if core_outs else "无核心Out"
            notes = f"伤病PDF({len(core_outs)}非G联盟Out/{len(all_outs)}总Out): {sample_names}"

        if source_url:
            notes = f"{notes} | {source_url.rsplit('/', 1)[-1]}"
        entries[matchup] = InjuryEntry(
            matchup=matchup, injury_flag=flag, notes=notes, missing_ppg=missing_ppg
        )
    return entries


class LiveWebDataSource:
    """Live data provider using cdn.nba.com, stats.nba.com, ak-static.cms.nba.com, and The Odds API."""

    INJURY_REPORT_SLOTS = (
        "08_00PM",
        "05_00PM",
        "01_00PM",
        "11_00AM",
        "09_00AM",
        "05_00AM",
        "01_00AM",
    )

    ESPN_SCOREBOARD_URL = (
        "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    )
    ESPN_ABBR_TO_TRICODE = {
        "GS": "GSW",
        "NO": "NOP",
        "NY": "NYK",
        "SA": "SAS",
        "UTAH": "UTA",
        "WSH": "WAS",
    }

    @classmethod
    def _normalize_espn_abbr(cls, abbr: str) -> str:
        code = abbr.strip().upper()
        return cls.ESPN_ABBR_TO_TRICODE.get(code, code)

    def _fetch_espn_scoreboard(self, date_cst: str) -> tuple[dict[str, Any], str]:
        date_compact = date_cst.replace("-", "")
        url = f"{self.ESPN_SCOREBOARD_URL}?dates={date_compact}"
        payload = json.loads(
            _http_get_bytes(
                url,
                headers={"User-Agent": DEFAULT_NBA_HEADERS["User-Agent"], "Accept": "application/json"},
                retries=2,
                timeout=10.0,
            ).decode("utf-8")
        )
        return payload, url

    def fetch_schedule(self, date_cst: str) -> list[ScheduleGame]:
        """Fetch NBA schedule for date_cst (America/Chicago) with ESPN fallback."""
        errors: list[str] = []

        # 1) Primary: cdn.nba.com full league schedule
        sched_url = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
        try:
            payload = json.loads(_http_get_bytes(sched_url, DEFAULT_NBA_HEADERS, retries=1, timeout=6.0).decode("utf-8"))
            games: list[ScheduleGame] = []
            for day_block in payload.get("leagueSchedule", {}).get("gameDates", []):
                for g in day_block.get("games", []):
                    utc_ts = g.get("gameDateTimeUTC")
                    if not utc_ts:
                        continue
                    g_date_cst, tipoff_cst = _utc_iso_to_chicago(utc_ts)
                    if g_date_cst != date_cst:
                        continue
                    away = g["awayTeam"]["teamTricode"]
                    home = g["homeTeam"]["teamTricode"]
                    games.append(
                        ScheduleGame(
                            date=date_cst,
                            matchup=f"{away} @ {home}",
                            tipoff_cst=tipoff_cst,
                            source_url=sched_url,
                        )
                    )
            return games
        except Exception as exc:
            errors.append(f"cdn.nba.com scheduleLeagueV2: {exc}")

        # 2) Secondary: cdn.nba.com todaysScoreboard_00.json
        sb_url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
        try:
            payload = json.loads(_http_get_bytes(sb_url, DEFAULT_NBA_HEADERS, retries=1, timeout=6.0).decode("utf-8"))
            games = []
            for g in payload.get("scoreboard", {}).get("games", []):
                utc_ts = g.get("gameTimeUTC")
                if not utc_ts:
                    continue
                g_date_cst, tipoff_cst = _utc_iso_to_chicago(utc_ts)
                if g_date_cst != date_cst:
                    continue
                away = g["awayTeam"]["teamTricode"]
                home = g["homeTeam"]["teamTricode"]
                games.append(
                    ScheduleGame(
                        date=date_cst,
                        matchup=f"{away} @ {home}",
                        tipoff_cst=tipoff_cst,
                        source_url=sb_url,
                    )
                )
            return games
        except Exception as exc:
            errors.append(f"cdn.nba.com todaysScoreboard: {exc}")

        # 3) Tertiary: stats.nba.com scoreboardv2
        dt = datetime.strptime(date_cst, "%Y-%m-%d")
        stats_url = (
            "https://stats.nba.com/stats/scoreboardv2"
            f"?GameDate={urllib.parse.quote(dt.strftime('%m/%d/%Y'))}&LeagueID=00&DayOffset=0"
        )
        try:
            payload = json.loads(_http_get_bytes(stats_url, STATS_NBA_HEADERS, retries=1, timeout=5.0).decode("utf-8"))
            return self._parse_stats_scoreboard_schedule(payload, date_cst, stats_url)
        except Exception as exc:
            errors.append(f"stats.nba.com scoreboardv2: {exc}")

        # 4) Fallback: ESPN public scoreboard JSON API
        try:
            payload, espn_url = self._fetch_espn_scoreboard(date_cst)
            games = []
            for ev in payload.get("events", []):
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                teams = {
                    c["homeAway"]: self._normalize_espn_abbr(c["team"]["abbreviation"])
                    for c in comps[0].get("competitors", [])
                }
                if "away" not in teams or "home" not in teams:
                    continue
                utc_ts = ev.get("date", "")
                if utc_ts:
                    g_date_cst, tipoff_cst = _utc_iso_to_chicago(utc_ts)
                else:
                    g_date_cst, tipoff_cst = date_cst, f"{date_cst} TBD CST"
                games.append(
                    ScheduleGame(
                        date=g_date_cst,
                        matchup=f"{teams['away']} @ {teams['home']}",
                        tipoff_cst=tipoff_cst,
                        source_url=espn_url,
                    )
                )
            print(f"[info] NBA 官网接口不可达，已自动回退至 ESPN Scoreboard API（获取 {len(games)} 场）。")
            return games
        except Exception as exc:
            errors.append(f"site.api.espn.com scoreboard: {exc}")

        raise RuntimeError("Failed to fetch NBA schedule from all endpoints: " + "; ".join(errors))

    @staticmethod
    def _parse_stats_scoreboard_schedule(
        payload: dict[str, Any], date_cst: str, source_url: str
    ) -> list[ScheduleGame]:
        result_sets = {rs["name"]: rs for rs in payload.get("resultSets", [])}
        header_rs = result_sets.get("GameHeader", {})
        line_rs = result_sets.get("LineScore", {})
        h_idx = {col: i for i, col in enumerate(header_rs.get("headers", []))}
        l_idx = {col: i for i, col in enumerate(line_rs.get("headers", []))}

        team_by_id: dict[int, str] = {}
        for row in line_rs.get("rowSet", []):
            team_by_id[int(row[l_idx["TEAM_ID"]])] = str(row[l_idx["TEAM_ABBREVIATION"]])

        games: list[ScheduleGame] = []
        for row in header_rs.get("rowSet", []):
            away = team_by_id.get(int(row[h_idx["VISITOR_TEAM_ID"]]), "AWY")
            home = team_by_id.get(int(row[h_idx["HOME_TEAM_ID"]]), "HME")
            status_text = str(row[h_idx.get("GAME_STATUS_TEXT", 0)] or "").strip()
            games.append(
                ScheduleGame(
                    date=date_cst,
                    matchup=f"{away} @ {home}",
                    tipoff_cst=f"{date_cst} {status_text} (ET/CST)",
                    source_url=source_url,
                )
            )
        return games

    def fetch_injury_report(self, date_cst: str) -> dict[str, InjuryEntry]:
        """Fetch and parse latest available NBA official injury report PDF for date_cst."""
        for slot in self.INJURY_REPORT_SLOTS:
            url = f"https://ak-static.cms.nba.com/referee/injury/Injury-Report_{date_cst}_{slot}.pdf"
            try:
                pdf_bytes = _http_get_bytes(url, DEFAULT_NBA_HEADERS, retries=2, timeout=12.0)
                return parse_injury_pdf_bytes(pdf_bytes, source_url=url)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404):
                    continue
                raise
        return {}

    KALSHI_MARKETS_URL = "https://api.elections.kalshi.com/trade-api/v2/markets"

    @staticmethod
    def _date_to_kalshi_token(date_cst: str) -> str:
        """Convert YYYY-MM-DD to Kalshi event date token like 26DEC27."""
        dt = datetime.strptime(date_cst, "%Y-%m-%d")
        return dt.strftime("%y%b%d").upper()

    @staticmethod
    def _kalshi_implied_prob(market: dict[str, Any]) -> float | None:
        """Convert Kalshi yes_bid/yes_ask/last_price (cents or dollars) to implied probability [0, 1]."""

        def _to_prob(cents_key: str, dollars_key: str) -> float | None:
            if market.get(cents_key) is not None:
                return float(market[cents_key]) / 100.0
            if market.get(dollars_key) is not None:
                return float(market[dollars_key])
            return None

        bid_p = _to_prob("yes_bid", "yes_bid_dollars")
        ask_p = _to_prob("yes_ask", "yes_ask_dollars")
        last_p = _to_prob("last_price", "last_price_dollars")

        if (
            bid_p is not None
            and ask_p is not None
            and bid_p <= ask_p
            and (bid_p > 0.0 or ask_p < 1.0)
        ):
            # Avoid unquoted 0.00 / 1.00 empty books
            if not (bid_p == 0.0 and ask_p == 1.0):
                return round((bid_p + ask_p) / 2.0, 4)

        if last_p is not None and 0.0 < last_p < 1.0:
            return round(last_p, 4)
        return None

    @staticmethod
    def _kalshi_market_spread(market: dict[str, Any]) -> float | None:
        """Compute Kalshi bid-ask spread in probability [0, 1] when both sides are quoted."""

        def _to_prob(cents_key: str, dollars_key: str) -> float | None:
            if market.get(cents_key) is not None:
                return float(market[cents_key]) / 100.0
            if market.get(dollars_key) is not None:
                return float(market[dollars_key])
            return None

        bid_p = _to_prob("yes_bid", "yes_bid_dollars")
        ask_p = _to_prob("yes_ask", "yes_ask_dollars")
        if bid_p is not None and ask_p is not None and ask_p >= bid_p:
            if not (bid_p == 0.0 and ask_p == 1.0):
                return round(ask_p - bid_p, 4)
        return None

    def _fetch_kalshi_series_markets(
        self, series_ticker: str, date_token: str, max_pages: int = 4
    ) -> list[dict[str, Any]]:
        """Read-only pagination of Kalshi public markets filtered by event date token with 429 backoff."""
        matched: list[dict[str, Any]] = []
        cursor: str | None = None
        headers = {"User-Agent": DEFAULT_NBA_HEADERS["User-Agent"], "Accept": "application/json"}
        for page_idx in range(max_pages):
            if page_idx > 0:
                time.sleep(0.35)
            params = {"series_ticker": series_ticker, "limit": "200"}
            if cursor:
                params["cursor"] = cursor
            url = f"{self.KALSHI_MARKETS_URL}?{urllib.parse.urlencode(params)}"
            raw_bytes: bytes | None = None
            last_exc: Exception | None = None
            for attempt in range(4):
                try:
                    raw_bytes = _http_get_bytes(url, headers=headers, retries=1, timeout=10.0)
                    break
                except urllib.error.HTTPError as exc:
                    last_exc = exc
                    if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                        retry_after = exc.headers.get("Retry-After") if exc.headers else None
                        try:
                            wait_s = min(10.0, max(1.0, float(retry_after))) if retry_after else min(10.0, 1.5 * (2**attempt))
                        except ValueError:
                            wait_s = min(10.0, 1.5 * (2**attempt))
                        time.sleep(wait_s)
                        continue
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                        continue
                    raise
            if raw_bytes is None:
                raise RuntimeError(f"Kalshi fetch failed for {series_ticker}: {last_exc}")
            payload = json.loads(raw_bytes.decode("utf-8"))
            for m in payload.get("markets", []):
                if date_token in str(m.get("event_ticker", "")):
                    matched.append(m)
            cursor = payload.get("cursor")
            if not cursor:
                break
        return matched

    @staticmethod
    def _parse_kalshi_matchup(event_ticker: str, date_token: str) -> tuple[str, str] | None:
        """Extract (AWAY, HOME) tricodes from e.g. KXNBATOTAL-26DEC27UTASAC."""
        marker = f"-{date_token}"
        if marker not in event_ticker:
            return None
        suffix = event_ticker.split(marker, 1)[1]
        if len(suffix) == 6 and suffix.isalpha():
            return suffix[:3], suffix[3:]
        return None

    @staticmethod
    def _kalshi_quote(market: dict[str, Any]) -> dict[str, float] | None:
        def _to_prob(cents_key: str, dollars_key: str) -> float | None:
            d_val = market.get(dollars_key)
            if d_val not in (None, ""):
                try:
                    p = float(d_val)
                    return round(p, 4) if 0.0 <= p <= 1.0 else None
                except (TypeError, ValueError):
                    pass
            c_val = market.get(cents_key)
            if c_val not in (None, ""):
                try:
                    p = float(c_val) / 100.0
                    return round(p, 4) if 0.0 <= p <= 1.0 else None
                except (TypeError, ValueError):
                    pass
            return None

        bid_p = _to_prob("yes_bid", "yes_bid_dollars")
        ask_p = _to_prob("yes_ask", "yes_ask_dollars")
        if bid_p is None or ask_p is None or ask_p < bid_p or ask_p <= 0.0:
            return None
        mid_p = round((bid_p + ask_p) / 2.0, 4)
        return {
            "yes_bid": bid_p,
            "yes_ask": ask_p,
            "mid": mid_p,
            "spread": round(ask_p - bid_p, 4),
        }

    def _fetch_espn_spreads_map(self, date_cst: str) -> dict[str, float]:
        """Best-effort fetch of absolute point spreads from ESPN public NBA scoreboard."""
        compact = date_cst.replace("-", "")
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={compact}"
        try:
            payload = json.loads(_http_get_bytes(url, DEFAULT_NBA_HEADERS, retries=1, timeout=6.0).decode("utf-8"))
        except Exception:
            return {}
        spreads: dict[str, float] = {}
        for ev in payload.get("events", []):
            comps = ev.get("competitions") or []
            if not comps:
                continue
            comp = comps[0]
            odds_list = comp.get("odds") or []
            if not odds_list:
                continue
            sp_val = odds_list[0].get("spread")
            if sp_val is None:
                continue
            try:
                sp_abs = round(abs(float(sp_val)), 1)
            except (TypeError, ValueError):
                continue
            competitors = comp.get("competitors") or []
            home = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home or not away:
                continue
            ha = self._normalize_espn_abbr(home.get("team", {}).get("abbreviation", ""))
            aa = self._normalize_espn_abbr(away.get("team", {}).get("abbreviation", ""))
            if aa and ha:
                spreads[f"{aa} @ {ha}"] = sp_abs
        return spreads

    def fetch_consensus_totals(self, date_cst: str) -> dict[str, ConsensusLine]:
        """Fetch read-only Kalshi KXNBATOTAL & KXNBAGAME markets with liquidity filtering and bid/ask quotes."""
        date_token = self._date_to_kalshi_token(date_cst)
        espn_spreads = self._fetch_espn_spreads_map(date_cst)
        try:
            total_markets = self._fetch_kalshi_series_markets("KXNBATOTAL", date_token)
            game_markets = self._fetch_kalshi_series_markets("KXNBAGAME", date_token)
        except Exception as exc:
            print(f"[warn] Kalshi 公开行情抓取失败，已优雅降级跳过（不阻塞赛程/赛果）: {exc}")
            return {}

        # Group total strikes by matchup: (strike, prob, spread, quote_dict)
        totals_by_matchup: dict[str, list[tuple[float, float | None, float | None, dict[str, float] | None]]] = {}
        for m in total_markets:
            pair = self._parse_kalshi_matchup(str(m.get("event_ticker", "")), date_token)
            if not pair:
                continue
            strike = m.get("floor_strike")
            if strike is None:
                continue
            matchup = f"{pair[0]} @ {pair[1]}"
            prob = self._kalshi_implied_prob(m)
            spread = self._kalshi_market_spread(m)
            quote = self._kalshi_quote(m)
            totals_by_matchup.setdefault(matchup, []).append((float(strike), prob, spread, quote))

        # Group moneyline probs by matchup
        ml_by_matchup: dict[str, dict[str, float]] = {}
        for m in game_markets:
            pair = self._parse_kalshi_matchup(str(m.get("event_ticker", "")), date_token)
            if not pair:
                continue
            away, home = pair
            matchup = f"{away} @ {home}"
            ticker = str(m.get("ticker", ""))
            team_code = ticker.rsplit("-", 1)[-1]
            if team_code not in (away, home):
                continue
            prob = self._kalshi_implied_prob(m)
            if prob is not None:
                ml_by_matchup.setdefault(matchup, {})[team_code] = prob

        lines: dict[str, ConsensusLine] = {}
        all_matchups = set(totals_by_matchup.keys()) | set(ml_by_matchup.keys())
        for matchup in sorted(all_matchups):
            strikes = totals_by_matchup.get(matchup, [])
            priced_strikes = [(s, p, sp, q) for s, p, sp, q in strikes if p is not None]
            # Prefer tight, non-degenerate quotes (spread <= 0.08 and 0.05 <= prob <= 0.95)
            liquid_strikes = [
                (s, p, q)
                for s, p, sp, q in priced_strikes
                if (sp is None or sp <= 0.08) and (0.05 <= p <= 0.95)
            ]
            active_strikes = liquid_strikes if liquid_strikes else [(s, p, q) for s, p, _, q in priced_strikes]

            consensus_total: float | None = None
            shadow_total_pick = ""
            total_prob: float | None = None
            strike_map: dict[float, float] = {}
            quote_map: dict[str, dict[str, float]] = {}

            if active_strikes:
                best_strike, best_prob, _ = min(active_strikes, key=lambda sp: abs(sp[1] - 0.5))
                consensus_total = best_strike
                total_prob = best_prob
                shadow_total_pick = "OVER" if best_prob >= 0.5 else "UNDER"
                strike_map = {float(s): round(float(p), 4) for s, p, _ in sorted(active_strikes, key=lambda x: x[0])}
                quote_map = {
                    str(float(s)): q
                    for s, _, q in sorted(active_strikes, key=lambda x: x[0])
                    if q is not None
                }

            ml_probs = ml_by_matchup.get(matchup, {})
            shadow_ml_pick = ""
            ml_prob: float | None = None
            if ml_probs:
                best_team, best_ml_prob = max(ml_probs.items(), key=lambda kv: kv[1])
                shadow_ml_pick = best_team
                ml_prob = best_ml_prob

            if consensus_total is None and not shadow_ml_pick:
                continue

            lines[matchup] = ConsensusLine(
                matchup=matchup,
                consensus_total=consensus_total,
                shadow_total_pick=shadow_total_pick,
                shadow_ml_pick=shadow_ml_pick,
                total_implied_prob=total_prob,
                ml_implied_prob=ml_prob,
                source_url=f"{self.KALSHI_MARKETS_URL}?series_ticker=KXNBATOTAL",
                kalshi_strikes=strike_map,
                odds_source="Kalshi",
                close_spread_abs=espn_spreads.get(matchup),
                kalshi_quotes=quote_map,
            )
        return lines

    def fetch_settlements(self, date_cst: str) -> list[SettlementEntry]:
        """Fetch final scores for completed games on date_cst with ESPN fallback."""
        errors: list[str] = []
        sb_url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
        try:
            payload = json.loads(_http_get_bytes(sb_url, DEFAULT_NBA_HEADERS, retries=1, timeout=6.0).decode("utf-8"))
            settlements: list[SettlementEntry] = []
            for g in payload.get("scoreboard", {}).get("games", []):
                if int(g.get("gameStatus", 0)) != 3:
                    continue
                utc_ts = g.get("gameTimeUTC")
                if utc_ts:
                    g_date_cst, _ = _utc_iso_to_chicago(utc_ts)
                    if g_date_cst != date_cst:
                        continue
                away = g["awayTeam"]["teamTricode"]
                home = g["homeTeam"]["teamTricode"]
                away_pts = int(g["awayTeam"]["score"])
                home_pts = int(g["homeTeam"]["score"])
                if home_pts >= away_pts:
                    score_str = f"{home} {home_pts}-{away_pts} {away}"
                else:
                    score_str = f"{away} {away_pts}-{home_pts} {home}"
                settlements.append(
                    SettlementEntry(
                        matchup=f"{away} @ {home}",
                        final_score=score_str,
                        actual_total=away_pts + home_pts,
                    )
                )
            return settlements
        except Exception as exc:
            errors.append(f"cdn.nba.com todaysScoreboard: {exc}")

        dt = datetime.strptime(date_cst, "%Y-%m-%d")
        stats_url = (
            "https://stats.nba.com/stats/scoreboardv2"
            f"?GameDate={urllib.parse.quote(dt.strftime('%m/%d/%Y'))}&LeagueID=00&DayOffset=0"
        )
        try:
            payload = json.loads(_http_get_bytes(stats_url, STATS_NBA_HEADERS, retries=1, timeout=5.0).decode("utf-8"))
            return self._parse_stats_scoreboard_settlements(payload)
        except Exception as exc:
            errors.append(f"stats.nba.com scoreboardv2: {exc}")

        # Fallback: ESPN public scoreboard JSON API
        try:
            payload, _ = self._fetch_espn_scoreboard(date_cst)
            settlements = []
            for ev in payload.get("events", []):
                comps = ev.get("competitions", [])
                if not comps:
                    continue
                comp = comps[0]
                status_type = comp.get("status", {}).get("type", {})
                if not status_type.get("completed") and status_type.get("state") != "post":
                    continue
                by_side: dict[str, tuple[str, int]] = {}
                for c in comp.get("competitors", []):
                    abbr = self._normalize_espn_abbr(c["team"]["abbreviation"])
                    pts = int(c.get("score", 0))
                    by_side[c["homeAway"]] = (abbr, pts)
                if "away" not in by_side or "home" not in by_side:
                    continue
                away_abbr, away_pts = by_side["away"]
                home_abbr, home_pts = by_side["home"]
                score_str = (
                    f"{home_abbr} {home_pts}-{away_pts} {away_abbr}"
                    if home_pts >= away_pts
                    else f"{away_abbr} {away_pts}-{home_pts} {home_abbr}"
                )
                settlements.append(
                    SettlementEntry(
                        matchup=f"{away_abbr} @ {home_abbr}",
                        final_score=score_str,
                        actual_total=away_pts + home_pts,
                    )
                )
            print(f"[info] NBA 官网赛果不可达，已自动回退至 ESPN Scoreboard API（已完赛 {len(settlements)} 场）。")
            return settlements
        except Exception as exc:
            errors.append(f"site.api.espn.com scoreboard: {exc}")

        raise RuntimeError(
            "Failed to fetch NBA settlements from all endpoints: " + "; ".join(errors)
        )

    @staticmethod
    def _parse_stats_scoreboard_settlements(payload: dict[str, Any]) -> list[SettlementEntry]:
        result_sets = {rs["name"]: rs for rs in payload.get("resultSets", [])}
        header_rs = result_sets.get("GameHeader", {})
        line_rs = result_sets.get("LineScore", {})
        h_idx = {col: i for i, col in enumerate(header_rs.get("headers", []))}
        l_idx = {col: i for i, col in enumerate(line_rs.get("headers", []))}

        team_info: dict[tuple[str, int], tuple[str, int]] = {}
        for row in line_rs.get("rowSet", []):
            gid = str(row[l_idx["GAME_ID"]])
            tid = int(row[l_idx["TEAM_ID"]])
            abbr = str(row[l_idx["TEAM_ABBREVIATION"]])
            pts = row[l_idx["PTS"]]
            if pts is not None:
                team_info[(gid, tid)] = (abbr, int(pts))

        settlements: list[SettlementEntry] = []
        for row in header_rs.get("rowSet", []):
            if int(row[h_idx["GAME_STATUS_ID"]]) != 3:
                continue
            gid = str(row[h_idx["GAME_ID"]])
            away_id = int(row[h_idx["VISITOR_TEAM_ID"]])
            home_id = int(row[h_idx["HOME_TEAM_ID"]])
            if (gid, away_id) not in team_info or (gid, home_id) not in team_info:
                continue
            away_abbr, away_pts = team_info[(gid, away_id)]
            home_abbr, home_pts = team_info[(gid, home_id)]
            score_str = (
                f"{home_abbr} {home_pts}-{away_pts} {away_abbr}"
                if home_pts >= away_pts
                else f"{away_abbr} {away_pts}-{home_pts} {home_abbr}"
            )
            settlements.append(
                SettlementEntry(
                    matchup=f"{away_abbr} @ {home_abbr}",
                    final_score=score_str,
                    actual_total=away_pts + home_pts,
                )
            )
        return settlements


def derive_bucket_probs_from_strikes(strikes: dict[float | str, float]) -> dict[str, float]:
    """Interpolate real Kalshi survival probabilities P(Total > K) into 4 standard buckets.

    Returns {} when fewer than 2 strikes are present or strikes do not bracket [215, 235].
    """
    pts = sorted((float(k), float(v)) for k, v in strikes.items() if v is not None)
    if len(pts) < 2:
        return {}
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if xs[0] > 215.0 or xs[-1] < 235.0:
        return {}

    def _interp_survival(target: float) -> float:
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            if x0 <= target <= x1:
                if x1 == x0:
                    return ys[i]
                t = (target - x0) / (x1 - x0)
                return ys[i] + t * (ys[i + 1] - ys[i])
        return ys[0] if target < xs[0] else ys[-1]

    s215 = max(0.0, min(1.0, _interp_survival(215.0)))
    s225 = max(0.0, min(1.0, _interp_survival(225.0)))
    s235 = max(0.0, min(1.0, _interp_survival(235.0)))

    raw = {
        "<215": max(0.0, 1.0 - s215),
        "215-225": max(0.0, s215 - s225),
        "225-235": max(0.0, s225 - s235),
        ">235": max(0.0, s235),
    }
    total_p = sum(raw.values())
    if total_p <= 1e-6:
        return {}
    return {k: round(v / total_p, 4) for k, v in raw.items()}


def parse_tipoff_cst(tipoff_str: str | None) -> datetime | None:
    """Parse 'YYYY-MM-DD HH:MM CST/CDT' string into an America/Chicago aware datetime."""
    raw = str(tipoff_str or "").strip()
    if not raw:
        return None
    cleaned = raw.replace(" CST", "").replace(" CDT", "").strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=CHICAGO_TZ)
        except ValueError:
            continue
    return None


def run_morning_slate(
    source: SlateDataSource,
    date_cst: str,
    db_path: Path = DB_PATH,
    half_width: float = DEFAULT_HALF_WIDTH,
    skip_started: bool = False,
    now_cst: datetime | None = None,
) -> int:
    """Fetch schedule, injury flags, and consensus totals; write baseline & adaptive ranges."""
    schedule = source.fetch_schedule(date_cst)
    injuries = source.fetch_injury_report(date_cst)
    lines = source.fetch_consensus_totals(date_cst)
    active_params = get_active_model_params(db_path)

    current_cst = now_cst or datetime.now(CHICAGO_TZ)
    default_source = "Sample" if isinstance(source, LocalSampleDataSource) else "Kalshi"
    conn = get_connection(db_path)
    count = 0
    try:
        for game in schedule:
            if skip_started:
                tip_dt = parse_tipoff_cst(game.tipoff_cst)
                if tip_dt is not None and current_cst >= tip_dt:
                    print(f"[skip-started] {game.matchup} ({game.tipoff_cst}) 已开赛，保留赛前快照。")
                    continue
                done_row = conn.execute(
                    "SELECT actual_total FROM games WHERE date = ? AND matchup = ?",
                    (date_cst, game.matchup),
                ).fetchone()
                if done_row is not None and done_row["actual_total"] is not None:
                    print(f"[skip-started] {game.matchup} 已有终场比分，保留赛前快照。")
                    continue
            line = lines.get(game.matchup)
            inj = injuries.get(game.matchup, InjuryEntry(matchup=game.matchup))
            is_b2b = detect_b2b(conn, date_cst, game.matchup)
            odds_source = ""
            kalshi_strikes_json = ""
            kalshi_quotes_json = ""
            if line is not None:
                odds_source = default_source if isinstance(source, LocalSampleDataSource) else (line.odds_source or "Kalshi")
                if line.kalshi_strikes:
                    kalshi_strikes_json = json.dumps(
                        {str(k): v for k, v in sorted(line.kalshi_strikes.items())},
                        ensure_ascii=False,
                    )
                if line.kalshi_quotes:
                    kalshi_quotes_json = json.dumps(line.kalshi_quotes, ensure_ascii=False, sort_keys=True)
                consensus: float | None = line.consensus_total
                if consensus is not None:
                    low, high = compute_range(consensus, half_width=half_width)
                    pred = predict_game(
                        active_params,
                        consensus_total=consensus,
                        injury_flag=inj.injury_flag,
                        is_b2b=is_b2b,
                    )
                else:
                    low, high = None, None
                    pred = {}
                shadow_total = f"{line.shadow_total_pick}:PENDING" if line.shadow_total_pick else ""
                shadow_ml = f"{line.shadow_ml_pick}:PENDING" if line.shadow_ml_pick else ""
                source_url = line.source_url or game.source_url
                prob_parts = []
                if line.total_implied_prob is not None:
                    prob_parts.append(f"Kalshi总分P={line.total_implied_prob*100:.1f}%")
                if line.ml_implied_prob is not None and line.shadow_ml_pick:
                    prob_parts.append(f"Kalshi独赢{line.shadow_ml_pick}={line.ml_implied_prob*100:.1f}%")
                if is_b2b:
                    prob_parts.append("B2B")
                note_str = " | ".join(p for p in [inj.notes, ", ".join(prob_parts)] if p)
            else:
                existing = conn.execute(
                    """
                    SELECT consensus_total, range_low, range_high, shadow_total, shadow_ml,
                           source_url, notes, odds_source, kalshi_strikes_json, kalshi_quotes_json
                    FROM games
                    WHERE date = ? AND matchup = ?
                    """,
                    (date_cst, game.matchup),
                ).fetchone()
                if existing is not None and existing["consensus_total"] is not None:
                    consensus = float(existing["consensus_total"])
                    low = float(existing["range_low"]) if existing["range_low"] is not None else compute_range(consensus, half_width=half_width)[0]
                    high = float(existing["range_high"]) if existing["range_high"] is not None else compute_range(consensus, half_width=half_width)[1]
                    pred = predict_game(
                        active_params,
                        consensus_total=consensus,
                        injury_flag=inj.injury_flag,
                        is_b2b=is_b2b,
                    )
                    shadow_total = str(existing["shadow_total"] or "")
                    shadow_ml = str(existing["shadow_ml"] or "")
                    source_url = str(existing["source_url"] or game.source_url)
                    odds_source = str(existing["odds_source"] or "")
                    kalshi_strikes_json = str(existing["kalshi_strikes_json"] or "")
                    kalshi_quotes_json = str(existing["kalshi_quotes_json"] or "")
                    old_notes = str(existing["notes"] or "")
                    kalshi_tail = old_notes[old_notes.index("Kalshi"):].strip() if "Kalshi" in old_notes else ""
                    note_str = " | ".join(p for p in [inj.notes, kalshi_tail] if p)
                else:
                    consensus = None
                    low, high = None, None
                    pred = {}
                    shadow_total = ""
                    shadow_ml = ""
                    source_url = game.source_url
                    note_str = inj.notes

            try:
                upsert_game(
                    conn,
                    {
                        "date": date_cst,
                        "matchup": game.matchup,
                        "tipoff_cst": game.tipoff_cst,
                        "consensus_total": consensus,
                        "range_low": low,
                        "range_high": high,
                        "injury_flag": inj.injury_flag,
                        "shadow_total": shadow_total,
                        "shadow_ml": shadow_ml,
                        "source_url": source_url,
                        "notes": note_str,
                        "is_b2b": is_b2b,
                        "odds_source": odds_source,
                        "kalshi_strikes_json": kalshi_strikes_json,
                        "kalshi_quotes_json": kalshi_quotes_json,
                        "close_spread_abs": line.close_spread_abs if line is not None else None,
                        **pred,
                    },
                )
            except sqlite3.IntegrityError:
                print(f"[warn] {game.matchup} 暂无有效盘口（可能触发 Kalshi 429 限流），旧库约束不允许空值，已安全跳过。")
                continue
            count += 1
    finally:
        conn.close()
    return count


def run_evening_settlement(
    source: SlateDataSource,
    date_cst: str,
    db_path: Path = DB_PATH,
) -> int:
    """Fetch final scores and settle existing games in DB."""
    settlements = source.fetch_settlements(date_cst)
    conn = get_connection(db_path)
    settled_count = 0
    try:
        for item in settlements:
            settle_game(
                conn,
                date=date_cst,
                matchup=item.matchup,
                final_score=item.final_score,
                actual_total=item.actual_total,
                shadow_total=item.shadow_total,
                shadow_ml=item.shadow_ml,
            )
            settled_count += 1
    finally:
        conn.close()
    return settled_count


def today_chicago_str() -> str:
    """Return current date in America/Chicago (YYYY-MM-DD)."""
    return datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description="NBA P-014 slate fetcher & live/dry-run runner")
    parser.add_argument("--mode", choices=("morning", "settle"), required=True)
    parser.add_argument("--date", type=str, default=today_chicago_str(), help="YYYY-MM-DD (CST)")
    parser.add_argument("--dry-run", action="store_true", help="Use local sample fixture")
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DATA_DIR / "sample_slate_2026_12_27.json",
        help="Path to local JSON fixture for --dry-run",
    )
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--half-width", type=float, default=DEFAULT_HALF_WIDTH)
    args = parser.parse_args()

    source: SlateDataSource = (
        LocalSampleDataSource(args.fixture) if args.dry_run else LiveWebDataSource()
    )

    if args.mode == "morning":
        n = run_morning_slate(source, args.date, db_path=args.db, half_width=args.half_width)
        print(f"[morning] Upserted {n} game(s) for {args.date} (CST) into {args.db}")
    else:
        n = run_evening_settlement(source, args.date, db_path=args.db)
        print(f"[settle] Settled {n} game(s) for {args.date} (CST) in {args.db}")


if __name__ == "__main__":
    main()
