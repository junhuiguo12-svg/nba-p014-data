#!/usr/bin/env bash
set -euo pipefail

# Resolve project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# Activate virtual environment if present
if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
elif [[ -f "venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "venv/bin/activate"
fi

# Ensure logs directory exists
mkdir -p "${PROJECT_ROOT}/logs"
LOG_FILE="${PROJECT_ROOT}/logs/daily.log"

MODE="${1:-}"
if [[ "${MODE}" != "morning" && "${MODE}" != "settle" ]]; then
  echo "Usage: $0 {morning|settle} [--dry-run] [--date YYYY-MM-DD] [extra scripts.daily args...]" >&2
  exit 1
fi
shift

# Default Chicago date: today for morning, yesterday for settle (avoids cross-midnight misses)
HAS_DATE=false
for arg in "$@"; do
  if [[ "${arg}" == "--date" || "${arg}" == --date=* ]]; then
    HAS_DATE=true
    break
  fi
done

EXTRA_ARGS=()
if [[ "${HAS_DATE}" == "false" ]]; then
  if [[ "${MODE}" == "morning" ]]; then
    TARGET_DATE="$(TZ=America/Chicago date +%F)"
  else
    TARGET_DATE="$(TZ=America/Chicago date -d "yesterday" +%F)"
  fi
  EXTRA_ARGS+=(--date "${TARGET_DATE}")
fi

RUN_TS="$(TZ=America/Chicago date '+%Y-%m-%d %H:%M:%S %Z')"
{
  echo "============================================================"
  echo "[${RUN_TS}] Running: python3 -m scripts.daily ${MODE} ${EXTRA_ARGS[*]:-} $*"
  python3 -m scripts.daily "${MODE}" "${EXTRA_ARGS[@]}" "$@"
  echo "[${RUN_TS}] Finished: ${MODE} (exit=0)"
} 2>&1 | tee -a "${LOG_FILE}"
