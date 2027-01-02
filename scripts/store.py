"""SQLite storage layer and CSV export for NBA P-014 tracking."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any

from scripts.config import DB_PATH, DEFAULT_HALF_WIDTH

COLUMNS = [
    "date",
    "matchup",
    "tipoff_cst",
    "consensus_total",
    "range_low",
    "range_high",
    "injury_flag",
    "final_score",
    "actual_total",
    "residual",
    "is_hit",
    "shadow_total",
    "shadow_ml",
    "source_url",
    "notes",
]

ADAPTIVE_COLUMNS = [
    ("model_version", "TEXT NOT NULL DEFAULT 'v0-baseline'"),
    ("pred_center", "REAL"),
    ("pred_half_width", "REAL"),
    ("pred_low", "REAL"),
    ("pred_high", "REAL"),
    ("pred_residual", "REAL"),
    ("pred_is_hit", "INTEGER"),
    ("is_b2b", "INTEGER NOT NULL DEFAULT 0"),
    ("odds_source", "TEXT NOT NULL DEFAULT ''"),
    ("kalshi_strikes_json", "TEXT NOT NULL DEFAULT ''"),
    ("open_total", "REAL"),
    ("line_move", "REAL"),
    ("close_spread_abs", "REAL"),
    ("kalshi_quotes_json", "TEXT NOT NULL DEFAULT ''"),
]

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS games (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    matchup TEXT NOT NULL,
    tipoff_cst TEXT NOT NULL DEFAULT '',
    consensus_total REAL,
    range_low REAL,
    range_high REAL,
    injury_flag TEXT NOT NULL DEFAULT 'NORMAL',
    final_score TEXT NOT NULL DEFAULT '',
    actual_total INTEGER,
    residual REAL,
    is_hit INTEGER,
    shadow_total TEXT NOT NULL DEFAULT '',
    shadow_ml TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    model_version TEXT NOT NULL DEFAULT 'v0-baseline',
    pred_center REAL,
    pred_half_width REAL,
    pred_low REAL,
    pred_high REAL,
    pred_residual REAL,
    pred_is_hit INTEGER,
    is_b2b INTEGER NOT NULL DEFAULT 0,
    odds_source TEXT NOT NULL DEFAULT '',
    kalshi_strikes_json TEXT NOT NULL DEFAULT '',
    open_total REAL,
    line_move REAL,
    close_spread_abs REAL,
    kalshi_quotes_json TEXT NOT NULL DEFAULT '',
    UNIQUE(date, matchup)
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE,
    settled_count INTEGER NOT NULL,
    trained_at_cst TEXT NOT NULL,
    params_json TEXT NOT NULL,
    baseline_hit_rate REAL NOT NULL,
    adaptive_hit_rate REAL NOT NULL,
    baseline_mae REAL NOT NULL,
    adaptive_mae REAL NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS backtest_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date_cst TEXT NOT NULL,
    settled_count INTEGER NOT NULL,
    model_version TEXT NOT NULL,
    baseline_hit_rate REAL NOT NULL,
    adaptive_hit_rate REAL NOT NULL,
    summary_json TEXT NOT NULL
);
"""

# 2026-12-26 (Saturday) 8 settled baseline games
BASELINE_2026_12_26: list[dict[str, Any]] = [
    {
        "date": "2026-12-26",
        "matchup": "POR @ WAS",
        "tipoff_cst": "2026-12-26 18:00 CST",
        "consensus_total": 223.5,
        "range_low": 205.0,
        "range_high": 242.0,
        "injury_flag": "NORMAL",
        "final_score": "WAS 123-113 POR",
        "actual_total": 236,
        "residual": 12.5,
        "is_hit": 1,
        "shadow_total": "OVER:WIN",
        "shadow_ml": "WAS:WIN",
        "source_url": "baseline://2026-12-26/por-was",
        "notes": "奇才 123-113 开拓者 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "CHA @ ATL",
        "tipoff_cst": "2026-12-26 18:30 CST",
        "consensus_total": 215.5,
        "range_low": 197.0,
        "range_high": 234.0,
        "injury_flag": "NORMAL",
        "final_score": "CHA 111-107 ATL",
        "actual_total": 218,
        "residual": 2.5,
        "is_hit": 1,
        "shadow_total": "OVER:WIN",
        "shadow_ml": "CHA:WIN",
        "source_url": "baseline://2026-12-26/cha-atl",
        "notes": "黄蜂 111-107 老鹰 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "IND @ UTA",
        "tipoff_cst": "2026-12-26 20:00 CST",
        "consensus_total": 232.5,
        "range_low": 214.0,
        "range_high": 251.0,
        "injury_flag": "NORMAL",
        "final_score": "IND 118-114 UTA",
        "actual_total": 232,
        "residual": -0.5,
        "is_hit": 1,
        "shadow_total": "UNDER:WIN",
        "shadow_ml": "IND:WIN",
        "source_url": "baseline://2026-12-26/ind-uta",
        "notes": "步行者 118-114 爵士 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "NOP @ BKN",
        "tipoff_cst": "2026-12-26 18:30 CST",
        "consensus_total": 225.5,
        "range_low": 207.0,
        "range_high": 244.0,
        "injury_flag": "NORMAL",
        "final_score": "BKN 113-110 NOP",
        "actual_total": 223,
        "residual": -2.5,
        "is_hit": 1,
        "shadow_total": "UNDER:WIN",
        "shadow_ml": "BKN:WIN",
        "source_url": "baseline://2026-12-26/nop-bkn",
        "notes": "篮网 113-110 鹈鹕 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "TOR @ ORL",
        "tipoff_cst": "2026-12-26 18:00 CST",
        "consensus_total": 215.5,
        "range_low": 197.0,
        "range_high": 234.0,
        "injury_flag": "EXTREME_CORE_OUT",
        "final_score": "ORL 94-84 TOR",
        "actual_total": 178,
        "residual": -37.5,
        "is_hit": 0,
        "shadow_total": "UNDER:WIN",
        "shadow_ml": "ORL:WIN",
        "source_url": "baseline://2026-12-26/tor-orl",
        "notes": "魔术 94-84 猛龙 | 未命中（极端缺核）",
    },
    {
        "date": "2026-12-26",
        "matchup": "DET @ CHI",
        "tipoff_cst": "2026-12-26 19:00 CST",
        "consensus_total": 226.5,
        "range_low": 208.0,
        "range_high": 245.0,
        "injury_flag": "NORMAL",
        "final_score": "DET 115-106 CHI",
        "actual_total": 221,
        "residual": -5.5,
        "is_hit": 1,
        "shadow_total": "UNDER:WIN",
        "shadow_ml": "DET:WIN",
        "source_url": "baseline://2026-12-26/det-chi",
        "notes": "活塞 115-106 公牛 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "PHX @ DAL",
        "tipoff_cst": "2026-12-26 19:30 CST",
        "consensus_total": 222.5,
        "range_low": 204.0,
        "range_high": 241.0,
        "injury_flag": "NORMAL",
        "final_score": "DAL 117-109 PHX",
        "actual_total": 226,
        "residual": 3.5,
        "is_hit": 1,
        "shadow_total": "OVER:WIN",
        "shadow_ml": "DAL:WIN",
        "source_url": "baseline://2026-12-26/phx-dal",
        "notes": "独行侠 117-109 太阳 | 命中",
    },
    {
        "date": "2026-12-26",
        "matchup": "MEM @ LAC",
        "tipoff_cst": "2026-12-26 21:30 CST",
        "consensus_total": 220.5,
        "range_low": 202.0,
        "range_high": 239.0,
        "injury_flag": "NORMAL",
        "final_score": "MEM 122-100 LAC",
        "actual_total": 222,
        "residual": 1.5,
        "is_hit": 1,
        "shadow_total": "OVER:WIN",
        "shadow_ml": "MEM:WIN",
        "source_url": "baseline://2026-12-26/mem-lac",
        "notes": "灰熊 122-100 快船 | 命中",
    },
]


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open SQLite connection with row_factory enabled and ensure schema/migrations exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA_SQL)
    existing_cols = {
        r["name"] for r in conn.execute("PRAGMA table_info(games)").fetchall()
    }
    for col_name, col_def in ADAPTIVE_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE games ADD COLUMN {col_name} {col_def}")
    conn.commit()
    return conn


def detect_b2b(conn: sqlite3.Connection, date_cst: str, matchup: str) -> int:
    """Return 1 if either team in matchup played the previous day in games table."""
    from datetime import datetime, timedelta

    if "@" not in matchup:
        return 0
    away, home = [t.strip() for t in matchup.split("@", 1)]
    prev_date = (datetime.strptime(date_cst, "%Y-%m-%d") - timedelta(days=1)).strftime(
        "%Y-%m-%d"
    )
    rows = conn.execute("SELECT matchup FROM games WHERE date = ?", (prev_date,)).fetchall()
    for r in rows:
        teams = {t.strip() for t in str(r["matchup"]).split("@")}
        if away in teams or home in teams:
            return 1
    return 0


def compute_range(
    consensus_total: float, half_width: float = DEFAULT_HALF_WIDTH
) -> tuple[float, float]:
    """Compute [consensus - half_width, consensus + half_width]."""
    return (round(consensus_total - half_width, 2), round(consensus_total + half_width, 2))


def upsert_game(conn: sqlite3.Connection, record: dict[str, Any]) -> None:
    """Insert or update a game record keyed by (date, matchup)."""
    raw_consensus = record.get("consensus_total")
    consensus = float(raw_consensus) if raw_consensus is not None else None
    range_low = record.get("range_low")
    range_high = record.get("range_high")
    if consensus is not None and (range_low is None or range_high is None):
        range_low, range_high = compute_range(consensus)

    pred_center = record.get("pred_center")
    pred_half_width = record.get("pred_half_width")
    pred_low = record.get("pred_low")
    pred_high = record.get("pred_high")
    if pred_center is None and consensus is not None:
        pred_center = consensus
    if pred_half_width is None and consensus is not None:
        pred_half_width = DEFAULT_HALF_WIDTH
    if pred_center is not None and pred_half_width is not None and (pred_low is None or pred_high is None):
        pred_low, pred_high = compute_range(float(pred_center), float(pred_half_width))

    actual_total = record.get("actual_total")
    residual = record.get("residual")
    is_hit = record.get("is_hit")
    pred_residual = record.get("pred_residual")
    pred_is_hit = record.get("pred_is_hit")

    if actual_total is not None:
        actual_total = int(actual_total)
        if consensus is not None:
            if residual is None:
                residual = round(actual_total - consensus, 2)
            if is_hit is None and range_low is not None and range_high is not None:
                is_hit = int(float(range_low) <= actual_total <= float(range_high))
        if pred_center is not None:
            if pred_residual is None:
                pred_residual = round(actual_total - float(pred_center), 2)
            if pred_is_hit is None and pred_low is not None and pred_high is not None:
                pred_is_hit = int(float(pred_low) <= actual_total <= float(pred_high))

    raw_open = record.get("open_total")
    open_total = float(raw_open) if raw_open is not None else consensus
    raw_move = record.get("line_move")
    if raw_move is not None:
        line_move: float | None = round(float(raw_move), 2)
    elif consensus is not None and open_total is not None:
        line_move = round(consensus - open_total, 2)
    else:
        line_move = None
    raw_spread = record.get("close_spread_abs")
    close_spread_abs = abs(float(raw_spread)) if raw_spread is not None else None

    all_cols = COLUMNS + [c[0] for c in ADAPTIVE_COLUMNS]
    values = (
        record["date"],
        record["matchup"],
        record.get("tipoff_cst", ""),
        consensus,
        float(range_low) if range_low is not None else None,
        float(range_high) if range_high is not None else None,
        record.get("injury_flag", "NORMAL"),
        record.get("final_score", ""),
        actual_total,
        residual,
        is_hit,
        record.get("shadow_total", ""),
        record.get("shadow_ml", ""),
        record.get("source_url", ""),
        record.get("notes", ""),
        record.get("model_version", "v0-baseline"),
        float(pred_center) if pred_center is not None else None,
        float(pred_half_width) if pred_half_width is not None else None,
        float(pred_low) if pred_low is not None else None,
        float(pred_high) if pred_high is not None else None,
        pred_residual,
        pred_is_hit,
        int(record.get("is_b2b", 0)),
        str(record.get("odds_source", "") or ""),
        str(record.get("kalshi_strikes_json", "") or ""),
        open_total,
        line_move,
        close_spread_abs,
        str(record.get("kalshi_quotes_json", "") or ""),
    )

    conn.execute(
        f"""
        INSERT INTO games ({", ".join(all_cols)})
        VALUES ({", ".join(["?"] * len(all_cols))})
        ON CONFLICT(date, matchup) DO UPDATE SET
            tipoff_cst=excluded.tipoff_cst,
            consensus_total=COALESCE(excluded.consensus_total, games.consensus_total),
            range_low=COALESCE(excluded.range_low, games.range_low),
            range_high=COALESCE(excluded.range_high, games.range_high),
            injury_flag=excluded.injury_flag,
            final_score=CASE WHEN excluded.final_score != '' THEN excluded.final_score ELSE games.final_score END,
            actual_total=COALESCE(excluded.actual_total, games.actual_total),
            residual=COALESCE(excluded.residual, games.residual),
            is_hit=COALESCE(excluded.is_hit, games.is_hit),
            shadow_total=CASE WHEN excluded.shadow_total != '' THEN excluded.shadow_total ELSE games.shadow_total END,
            shadow_ml=CASE WHEN excluded.shadow_ml != '' THEN excluded.shadow_ml ELSE games.shadow_ml END,
            source_url=CASE WHEN excluded.source_url != '' THEN excluded.source_url ELSE games.source_url END,
            notes=CASE WHEN excluded.notes != '' THEN excluded.notes ELSE games.notes END,
            model_version=excluded.model_version,
            pred_center=COALESCE(excluded.pred_center, games.pred_center),
            pred_half_width=COALESCE(excluded.pred_half_width, games.pred_half_width),
            pred_low=COALESCE(excluded.pred_low, games.pred_low),
            pred_high=COALESCE(excluded.pred_high, games.pred_high),
            pred_residual=COALESCE(excluded.pred_residual, games.pred_residual),
            pred_is_hit=COALESCE(excluded.pred_is_hit, games.pred_is_hit),
            is_b2b=MAX(games.is_b2b, excluded.is_b2b),
            odds_source=CASE WHEN excluded.odds_source != '' THEN excluded.odds_source ELSE games.odds_source END,
            kalshi_strikes_json=CASE WHEN excluded.kalshi_strikes_json != '' THEN excluded.kalshi_strikes_json ELSE games.kalshi_strikes_json END,
            open_total=COALESCE(games.open_total, excluded.open_total),
            line_move=CASE
                WHEN COALESCE(excluded.consensus_total, games.consensus_total) IS NOT NULL
                     AND COALESCE(games.open_total, excluded.open_total) IS NOT NULL
                THEN ROUND(COALESCE(excluded.consensus_total, games.consensus_total) - COALESCE(games.open_total, excluded.open_total), 2)
                ELSE COALESCE(excluded.line_move, games.line_move)
            END,
            close_spread_abs=COALESCE(excluded.close_spread_abs, games.close_spread_abs),
            kalshi_quotes_json=CASE WHEN excluded.kalshi_quotes_json != '' THEN excluded.kalshi_quotes_json ELSE games.kalshi_quotes_json END
        """,
        values,
    )
    conn.commit()


def _parse_winner_from_final_score(final_score: str) -> str | None:
    """Extract winning team abbreviation from formats like 'OKC 119-102 HOU'."""
    import re

    m = re.match(r"^\s*([A-Z]{2,4})\s+(\d+)\s*[-–]\s*(\d+)\s+([A-Z]{2,4})\s*$", str(final_score or "").strip().upper())
    if not m:
        return None
    t1, s1, s2, t2 = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    if s1 > s2:
        return t1
    if s2 > s1:
        return t2
    return None


def _resolve_shadow_results(
    existing_shadow_total: str,
    existing_shadow_ml: str,
    final_score: str,
    actual_total: int,
    consensus_total: float | None,
) -> tuple[str, str]:
    """Auto-settle PENDING shadow_total (OVER/UNDER) and shadow_ml (<TEAM>) picks."""
    resolved_total = str(existing_shadow_total or "").strip()
    if resolved_total and consensus_total is not None:
        upper_t = resolved_total.upper()
        if upper_t in ("OVER", "OVER:PENDING"):
            if actual_total > consensus_total:
                resolved_total = "OVER:WIN"
            elif actual_total < consensus_total:
                resolved_total = "OVER:LOSS"
            else:
                resolved_total = "OVER:PUSH"
        elif upper_t in ("UNDER", "UNDER:PENDING"):
            if actual_total < consensus_total:
                resolved_total = "UNDER:WIN"
            elif actual_total > consensus_total:
                resolved_total = "UNDER:LOSS"
            else:
                resolved_total = "UNDER:PUSH"

    resolved_ml = str(existing_shadow_ml or "").strip()
    if resolved_ml:
        upper_ml = resolved_ml.upper()
        if upper_ml.endswith(":PENDING") or (":" not in upper_ml and upper_ml.isalpha()):
            pick_team = upper_ml.split(":", 1)[0].strip()
            winner = _parse_winner_from_final_score(final_score)
            if pick_team and winner:
                resolved_ml = f"{pick_team}:WIN" if pick_team == winner else f"{pick_team}:LOSS"

    return resolved_total, resolved_ml


def backfill_pending_shadows(conn: sqlite3.Connection) -> int:
    """Resolve any already-settled games whose shadow_total or shadow_ml is still PENDING."""
    rows = conn.execute(
        """
        SELECT id, final_score, actual_total, consensus_total, shadow_total, shadow_ml
        FROM games
        WHERE actual_total IS NOT NULL
          AND (upper(shadow_total) LIKE '%PENDING%' OR upper(shadow_ml) LIKE '%PENDING%')
        """
    ).fetchall()
    updated = 0
    for row in rows:
        cons = float(row["consensus_total"]) if row["consensus_total"] is not None else None
        new_st, new_ml = _resolve_shadow_results(
            row["shadow_total"] or "",
            row["shadow_ml"] or "",
            row["final_score"] or "",
            int(row["actual_total"]),
            cons,
        )
        if new_st != (row["shadow_total"] or "") or new_ml != (row["shadow_ml"] or ""):
            conn.execute(
                "UPDATE games SET shadow_total = ?, shadow_ml = ? WHERE id = ?",
                (new_st, new_ml, row["id"]),
            )
            updated += 1
    if updated:
        conn.commit()
    return updated


def settle_game(
    conn: sqlite3.Connection,
    date: str,
    matchup: str,
    final_score: str,
    actual_total: int,
    shadow_total: str = "",
    shadow_ml: str = "",
    injury_flag: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Settle an existing game with final score and compute baseline + adaptive + shadow results."""
    row = conn.execute(
        "SELECT * FROM games WHERE date = ? AND matchup = ?", (date, matchup)
    ).fetchone()
    if row is None:
        raise ValueError(f"Game not found for settlement: {date} {matchup}")

    raw_consensus = row["consensus_total"]
    if raw_consensus is not None:
        consensus = float(raw_consensus)
        range_low = float(row["range_low"])
        range_high = float(row["range_high"])
        residual: float | None = round(int(actual_total) - consensus, 2)
        is_hit: int | None = int(range_low <= int(actual_total) <= range_high)
    else:
        consensus = None
        residual = None
        is_hit = None

    raw_pred_center = row["pred_center"] if row["pred_center"] is not None else raw_consensus
    if raw_pred_center is not None:
        pred_center = float(raw_pred_center)
        pred_low = float(row["pred_low"]) if row["pred_low"] is not None else float(row["range_low"])
        pred_high = float(row["pred_high"]) if row["pred_high"] is not None else float(row["range_high"])
        pred_residual: float | None = round(int(actual_total) - pred_center, 2)
        pred_is_hit: int | None = int(pred_low <= int(actual_total) <= pred_high)
    else:
        pred_residual = None
        pred_is_hit = None

    auto_st, auto_ml = _resolve_shadow_results(
        row["shadow_total"] or "",
        row["shadow_ml"] or "",
        final_score,
        int(actual_total),
        consensus,
    )
    final_shadow_total = shadow_total if shadow_total else auto_st
    final_shadow_ml = shadow_ml if shadow_ml else auto_ml

    new_injury = injury_flag if injury_flag is not None else row["injury_flag"]
    new_notes = notes if notes is not None else row["notes"]

    conn.execute(
        """
        UPDATE games
        SET final_score = ?,
            actual_total = ?,
            residual = ?,
            is_hit = ?,
            pred_residual = ?,
            pred_is_hit = ?,
            shadow_total = COALESCE(NULLIF(?, ''), shadow_total),
            shadow_ml = COALESCE(NULLIF(?, ''), shadow_ml),
            injury_flag = ?,
            notes = ?
        WHERE date = ? AND matchup = ?
        """,
        (
            final_score,
            int(actual_total),
            residual,
            is_hit,
            pred_residual,
            pred_is_hit,
            final_shadow_total,
            final_shadow_ml,
            new_injury,
            new_notes,
            date,
            matchup,
        ),
    )
    conn.commit()
    updated = conn.execute(
        "SELECT * FROM games WHERE date = ? AND matchup = ?", (date, matchup)
    ).fetchone()
    return dict(updated)


def fetch_games(
    conn: sqlite3.Connection,
    date: str | None = None,
    settled_only: bool = False,
) -> list[dict[str, Any]]:
    """Query games ordered by date and id."""
    clauses = []
    params: list[Any] = []
    if date is not None:
        clauses.append("date = ?")
        params.append(date)
    if settled_only:
        clauses.append("actual_total IS NOT NULL")

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM games {where_sql} ORDER BY date ASC, id ASC", params
    ).fetchall()
    return [dict(r) for r in rows]


def seed_baseline(conn: sqlite3.Connection) -> int:
    """Seed the 2026-12-26 8-game real baseline into the database."""
    for game in BASELINE_2026_12_26:
        upsert_game(conn, game)
    return len(BASELINE_2026_12_26)


def export_csv(conn: sqlite3.Connection, csv_path: Path, date: str | None = None) -> int:
    """Export games to CSV with exact tracking columns."""
    rows = fetch_games(conn, date=date)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in COLUMNS})
    return len(rows)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="NBA P-014 SQLite/CSV storage manager")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite DB path")
    parser.add_argument("--seed", action="store_true", help="Seed 2026-12-26 baseline")
    parser.add_argument("--export-csv", type=Path, help="Export table to CSV path")
    args = parser.parse_args()

    conn = get_connection(args.db)
    try:
        if args.seed:
            count = seed_baseline(conn)
            print(f"Seeded {count} baseline games into {args.db}")
        if args.export_csv:
            count = export_csv(conn, args.export_csv)
            print(f"Exported {count} rows to {args.export_csv}")
        if not args.seed and not args.export_csv:
            rows = fetch_games(conn)
            print(f"Database {args.db} currently has {len(rows)} game(s).")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
