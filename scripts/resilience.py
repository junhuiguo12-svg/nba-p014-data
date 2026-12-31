"""Network/DNS resilience, retry, and graceful alert logging for NBA P-014."""

from __future__ import annotations

import json
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from scripts.config import CHICAGO_TZ

DEFAULT_PROBE_HOSTS = (
    "site.api.espn.com",
    "api.elections.kalshi.com",
    "ak-static.cms.nba.com",
)
DEFAULT_STATUS_PATH = Path("reports/last_run_status.json")
DEFAULT_ALERT_LOG_PATH = Path("logs/daily_alerts.log")


def is_transient_network_error(exc: BaseException) -> bool:
    """Return True if an exception looks like a temporary DNS/connection/timeout issue."""
    if isinstance(exc, (socket.gaierror, socket.timeout, TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    markers = (
        "temporary failure in name resolution",
        "name or service not known",
        "nodename nor servname",
        "dns 预检失败",
        "timed out",
        "connection reset",
        "remote end closed",
        "network is unreachable",
        "errno -3",
        "errno -2",
    )
    return any(m in msg for m in markers)


def wait_for_dns(
    hosts: Sequence[str] = DEFAULT_PROBE_HOSTS,
    max_attempts: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 12.0,
    resolver: Callable[[str, int], object] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bool, dict[str, str], list[str]]:
    """Probe DNS resolution with exponential backoff before live network fetches.

    Returns (ok, resolved_map, errors). Succeeds as soon as at least one core host resolves.
    """
    resolve = resolver or socket.getaddrinfo
    resolved: dict[str, str] = {}
    last_errors: list[str] = []

    for attempt in range(1, max_attempts + 1):
        resolved.clear()
        last_errors.clear()
        for host in hosts:
            try:
                info = resolve(host, 443)
                ip = info[0][4][0] if isinstance(info, list) and info else "ok"
                resolved[host] = str(ip)
            except Exception as exc:
                last_errors.append(f"{host}: {exc}")

        if resolved:
            return True, dict(resolved), last_errors

        if attempt < max_attempts:
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
            sleep_fn(delay)

    return False, {}, last_errors


def record_run_status(
    *,
    status: str,
    date: str,
    phase: str,
    message: str,
    error: str | None = None,
    status_path: Path = DEFAULT_STATUS_PATH,
    alert_log_path: Path = DEFAULT_ALERT_LOG_PATH,
) -> dict[str, str | None]:
    """Persist structured last-run health status and append degraded/error events to alert log."""
    ts_cst = datetime.now(CHICAGO_TZ).strftime("%Y-%m-%d %H:%M:%S CST")
    payload: dict[str, str | None] = {
        "timestamp_cst": ts_cst,
        "date": date,
        "phase": phase,
        "status": status,
        "message": message,
        "error": error,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if status != "OK":
        alert_log_path.parent.mkdir(parents=True, exist_ok=True)
        line = f"[{ts_cst}] [{status}] {phase} {date}: {message}"
        if error:
            line += f" | error={error}"
        with alert_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    return payload
