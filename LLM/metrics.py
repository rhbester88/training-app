"""Deterministic training-load metrics for power-based cycling.

All functions are pure: no I/O, no global state. That makes them easy to test
and safe for the validator to call repeatedly.

Formulas follow the standard Coggan / TrainingPeaks definitions:
    NP  = 4th root of the mean of (30 s rolling average power)^4
    IF  = NP / FTP
    TSS = (duration_s * NP * IF) / (FTP * 3600) * 100
    CTL = exponentially weighted average of daily TSS, 42-day time constant
    ATL = exponentially weighted average of daily TSS, 7-day time constant
    TSB = CTL - ATL
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

NP_WINDOW_SECONDS = 30
CTL_DAYS = 42
ATL_DAYS = 7


def average_power(power: Sequence[float]) -> float:
    """Mean power in watts. Returns 0.0 for an empty ride."""
    if not power:
        return 0.0
    return sum(power) / len(power)


def normalized_power(power: Sequence[float], window: int = NP_WINDOW_SECONDS) -> float:
    """Normalized Power from a 1 Hz power stream (watts).

    Rides shorter than ``window`` seconds have no full rolling window, so we
    fall back to plain average power rather than returning nonsense.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if not power:
        return 0.0
    if len(power) < window:
        return average_power(power)

    # Rolling mean using a running sum: O(n) instead of O(n * window).
    window_sum = sum(power[:window])
    fourth_power_total = (window_sum / window) ** 4
    count = 1
    for i in range(window, len(power)):
        window_sum += power[i] - power[i - window]
        fourth_power_total += (window_sum / window) ** 4
        count += 1

    return (fourth_power_total / count) ** 0.25


def intensity_factor(np_watts: float, ftp: float) -> float:
    """IF = NP / FTP."""
    if ftp <= 0:
        raise ValueError("ftp must be > 0")
    return np_watts / ftp


def training_stress_score(duration_s: float, np_watts: float, ftp: float) -> float:
    """TSS for one workout. One hour exactly at FTP scores 100."""
    if duration_s < 0:
        raise ValueError("duration_s must be >= 0")
    if_ = intensity_factor(np_watts, ftp)
    return (duration_s * np_watts * if_) / (ftp * 3600) * 100


def tss_from_power_stream(power: Sequence[float], ftp: float) -> float:
    """Convenience wrapper: 1 Hz power samples -> TSS."""
    return training_stress_score(len(power), normalized_power(power), ftp)


@dataclass(frozen=True)
class PMCPoint:
    """One day of the Performance Management Chart."""

    tss: float
    ctl: float  # fitness
    atl: float  # fatigue
    tsb: float  # form = ctl - atl


def performance_management_chart(
    daily_tss: Sequence[float],
    initial_ctl: float = 0.0,
    initial_atl: float = 0.0,
    ctl_days: int = CTL_DAYS,
    atl_days: int = ATL_DAYS,
) -> list[PMCPoint]:
    """Compute CTL / ATL / TSB for each day.

    ``daily_tss`` must have one entry per calendar day (use 0.0 for rest days).
    Uses the common simple EWMA update:
        load_today = load_yesterday + (tss_today - load_yesterday) / time_constant
    """
    if ctl_days < 1 or atl_days < 1:
        raise ValueError("time constants must be >= 1")

    ctl, atl = initial_ctl, initial_atl
    series: list[PMCPoint] = []
    for tss in daily_tss:
        ctl += (tss - ctl) / ctl_days
        atl += (tss - atl) / atl_days
        series.append(PMCPoint(tss=tss, ctl=ctl, atl=atl, tsb=ctl - atl))
    return series


def ctl_ramp_rate(series: Sequence[PMCPoint], days: int = 7) -> float:
    """Change in CTL over the last ``days`` days (a standard overreach guard).

    Needs ``days + 1`` points so there is a baseline to compare against.
    """
    if days < 1:
        raise ValueError("days must be >= 1")
    if len(series) < days + 1:
        raise ValueError(f"need at least {days + 1} points, got {len(series)}")
    return series[-1].ctl - series[-1 - days].ctl