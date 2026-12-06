"""Configuration & Localization for Colombia Quantitative Sports Betting.

Defines:
- Bankroll management in Colombian Pesos (COP): default $2.000.000 COP.
- Stake capping & rounding to exact thousands (multiples of $1.000 COP) for BetPlay / Rushbet.
- America/Bogota (UTC-5) timezone formatting with 12h AM/PM.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Union

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    env_file = Path(__file__).resolve().parent / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

# Default Bankroll & Stake Constraints in COP
DEFAULT_BANKROLL_COP: float = float(os.getenv("INITIAL_BANKROLL_COP", "2000000"))
DEFAULT_MAX_STAKE_COP: float = float(os.getenv("MAX_STAKE_COP", "50000"))

# Colombia Timezone (UTC-5)
COLOMBIA_TZ = timezone(timedelta(hours=-5))


def format_cop(amount: float, show_sign: bool = False) -> str:
    """Formats an amount in Colombian Pesos with dot thousand separators.

    Example:
    24000 -> "$24.000 COP"
    2000000 -> "$2.000.000 COP"
    -15000 -> "-$15.000 COP"
    """
    is_neg = amount < 0
    abs_amt = int(round(abs(amount)))
    formatted_num = f"{abs_amt:,}".replace(",", ".")
    if is_neg:
        return f"-${formatted_num} COP"
    if show_sign and amount > 0:
        return f"+${formatted_num} COP"
    return f"${formatted_num} COP"


def round_stake_cop(
    raw_stake: float,
    min_stake: float = 1_000.0,
    max_stake: float = DEFAULT_MAX_STAKE_COP,
) -> int:
    """Rounds the recommended fractional stake to the nearest multiple of $1.000 COP.

    Ensures direct bet compatibility with Colombian sportsbooks (BetPlay, Rushbet).
    Example:
    23650.0 -> 24000
    12400.0 -> 12000
    55000.0 -> 50000 (capped)
    """
    if raw_stake < min_stake:
        return int(min_stake)
    rounded = int(round(raw_stake / 1_000.0) * 1_000)
    capped = min(rounded, int(max_stake))
    return max(capped, int(min_stake))


def to_colombia_datetime(dt_input: Union[str, int, float, None] = None) -> str:
    """Converts a UTC datetime string or timestamp to America/Bogota (UTC-5) full date & 12h AM/PM.

    Example:
    '2026-11-08 22:30' -> '08/11/2026 - 05:30 PM (Hora COL)'
    '2026-11-08T23:10:00Z' -> '08/11/2026 - 06:10 PM (Hora COL)'
    None -> '08/11/2026 - 05:24 PM (Hora COL)' (current time)
    """
    try:
        if not dt_input:
            dt_utc = datetime.now(timezone.utc)
        elif isinstance(dt_input, (int, float)):
            dt_utc = datetime.fromtimestamp(dt_input, tz=timezone.utc)
        else:
            clean_str = str(dt_input).replace("T", " ")[:16]
            dt_utc = datetime.strptime(clean_str, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)

        dt_col = dt_utc.astimezone(COLOMBIA_TZ)
        date_str = dt_col.strftime("%d/%m/%Y")
        time_12h = dt_col.strftime("%I:%M %p")
        return f"{date_str} - {time_12h} (Hora COL)"
    except Exception:
        dt_col = datetime.now(timezone.utc).astimezone(COLOMBIA_TZ)
        return f"{dt_col.strftime('%d/%m/%Y - %I:%M %p')} (Hora COL)"


def to_colombia_time(dt_input: Union[str, int, float, None]) -> str:
    """Converts a UTC datetime string or timestamp to America/Bogota (UTC-5) date & 12-hour AM/PM format."""
    return to_colombia_datetime(dt_input)
