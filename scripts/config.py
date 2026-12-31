"""Core configuration and constants for NBA P-014 statistical calibration."""

from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DB_PATH = DATA_DIR / "nba_p014.db"
DEFAULT_REPORT_PATH = REPORTS_DIR / "nba_p014_report.html"
DEFAULT_DASHBOARD_PNG_PATH = REPORTS_DIR / "nba_p014_dashboard.png"

# Hard constraints
STATS_ONLY_MODE = True
FROZEN_LIVE_BALANCE_USD = 972.57  # Frozen historical balance; never modified

# Prediction & calibration parameters
DEFAULT_HALF_WIDTH = 18.5  # Total range width = 37.0 points
TARGET_HIT_RATE = 0.70
Z_70_PERCENT = 1.036  # Normal distribution z-score for central 70% interval
DEFAULT_COMPARE_HALF_WIDTHS = (15.0, 18.5, 21.0)

# Timezone
CHICAGO_TZ = ZoneInfo("America/Chicago")

# Injury flags considered extreme core-player absences
EXTREME_INJURY_FLAGS = frozenset({"EXTREME_CORE_OUT", "极端缺核"})
