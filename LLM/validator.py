"""Deterministic training-plan validator.

The LLM proposes a plan; this module checks it against explicit, documented
rules (see docs/validator_rules.md) and returns structured violations. Nothing
here calls an LLM, so results are reproducible and unit-testable.

Every rule has a stable ID such as ``load.ramp``. IDs appear in violation
messages, in the retry prompt sent back to the planner, and in eval reports.

All thresholds live in ``RuleConfig``. They are heuristics from the coaching
literature, not laws, so keep them configurable and cite them in the docs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum

from .metrics import PMCPoint, performance_management_chart
from ..models import (
    HARD_SESSION_TYPES,
    Athlete,
    Experience,
    GoalType,
    PlannedSession,
    SessionType,
    TrainingPlan,
    Weekday,
    Workout,
)

_WEEKDAYS = [
    Weekday.MON,
    Weekday.TUE,
    Weekday.WED,
    Weekday.THU,
    Weekday.FRI,
    Weekday.SAT,
    Weekday.SUN,
]

# Allowed %FTP range for interval blocks, by session type (Coggan power zones,
# with sweet spot straddling the top of Z3 and the bottom of Z4).
INTENSITY_BANDS: dict[SessionType, tuple[int, int]] = {
    SessionType.RECOVERY: (30, 55),
    SessionType.ENDURANCE: (55, 75),
    SessionType.TEMPO: (76, 90),
    SessionType.SWEET_SPOT: (84, 97),
    SessionType.THRESHOLD: (91, 105),
    SessionType.VO2MAX: (106, 120),
    SessionType.ANAEROBIC: (121, 250),
    SessionType.LONG_RIDE: (55, 90),
}


class Severity(StrEnum):
    ERROR = "error"  # plan is rejected and sent back to the planner
    WARNING = "warning"  # advisory: logged and reported, does not force a retry


@dataclass(frozen=True)
class Violation:
    rule_id: str
    severity: Severity
    message: str
    week: int | None = None  # 1-based plan week
    day: date | None = None


@dataclass(frozen=True)
class RuleConfig:
    # load.ramp: max CTL gain per plan week, by experience.
    max_weekly_ctl_ramp: dict[Experience, float] = field(
        default_factory=lambda: {
            Experience.BEGINNER: 3.0,
            Experience.INTERMEDIATE: 5.0,
            Experience.ADVANCED: 7.0,
        }
    )
    conservative_ctl_ramp: float = 3.0  # injured / returning athletes

    # load.recovery_week: at most (N - 1) loading weeks in a row.
    recovery_week_every: int = 4
    conservative_recovery_every: int = 3
    recovery_week_max_fraction: float = 0.75  # recovery week <= 75% of recent average

    # load.tsb_floor
    tsb_floor: float = -30.0

    # load.tss_per_hour: sanity ceiling on what a session can plausibly score
    max_tss_per_hour: float = 120.0

    # load.training_days
    max_training_days_per_week: int = 6

    # availability.hours
    hours_tolerance: float = 0.10

    # intensity.*
    max_hard_sessions_per_week: dict[Experience, int] = field(
        default_factory=lambda: {
            Experience.BEGINNER: 1,
            Experience.INTERMEDIATE: 2,
            Experience.ADVANCED: 3,
        }
    )
    band_tolerance_pct: int = 3

    # taper.*
    taper_fraction: dict[GoalType, float] = field(
        default_factory=lambda: {GoalType.RACE: 0.65, GoalType.FIRST_EVENT: 0.75}
    )
    taper_min_prior_weeks: int = 3
    no_hard_days_before_event: int = 2

    # safety.injury_intensity
    injury_no_intensity_weeks: int = 3


DEFAULT_CONFIG = RuleConfig()


# --------------------------------------------------------------------------
# Athlete-derived limits (public so the planner prompt can state them upfront)
# --------------------------------------------------------------------------


def is_conservative(athlete: Athlete) -> bool:
    return bool(athlete.injuries) or athlete.goal.type == GoalType.RETURN_TO_TRAINING


def ramp_limit(athlete: Athlete, cfg: RuleConfig = DEFAULT_CONFIG) -> float:
    limit = cfg.max_weekly_ctl_ramp[athlete.experience]
    if is_conservative(athlete):
        limit = min(limit, cfg.conservative_ctl_ramp)
    return limit


def recovery_every(athlete: Athlete, cfg: RuleConfig = DEFAULT_CONFIG) -> int:
    return cfg.conservative_recovery_every if is_conservative(athlete) else cfg.recovery_week_every


def fitness_at_plan_start(
    athlete: Athlete, recent_workouts: Iterable[Workout], plan_start: date
) -> tuple[float, float]:
    """(CTL, ATL) on the day before ``plan_start``, simulated from the workout log."""
    past = [w for w in recent_workouts if w.day < plan_start]
    sim_start = min([w.day for w in past] + [plan_start])
    total_days = (plan_start - sim_start).days
    if total_days == 0:
        return athlete.current_ctl, athlete.current_ctl
    daily = [0.0] * total_days
    for w in past:
        daily[(w.day - sim_start).days] += w.tss
    last = performance_management_chart(
        daily, initial_ctl=athlete.current_ctl, initial_atl=athlete.current_ctl
    )[-1]
    return last.ctl, last.atl


# --------------------------------------------------------------------------
# Context shared by all rules
# --------------------------------------------------------------------------


@dataclass
class _Context:
    athlete: Athlete
    plan: TrainingPlan
    cfg: RuleConfig
    n_weeks: int
    sessions: list[PlannedSession]
    by_week: dict[int, list[PlannedSession]]
    weekly_tss: list[float]
    sim_start: date
    pmc: list[PMCPoint]

    def week_of(self, d: date) -> int:
        return (d - self.plan.start_date).days // 7 + 1

    def week_end(self, week: int) -> date:
        return self.plan.start_date + timedelta(days=7 * week - 1)

    def pmc_at(self, d: date) -> PMCPoint:
        return self.pmc[(d - self.sim_start).days]

    def ctl_before_plan(self) -> float:
        idx = (self.plan.start_date - self.sim_start).days - 1
        return self.pmc[idx].ctl if idx >= 0 else self.athlete.current_ctl

    def v(
        self,
        rule_id: str,
        severity: Severity,
        message: str,
        *,
        day: date | None = None,
        week: int | None = None,
    ) -> Violation:
        if week is None and day is not None:
            week = self.week_of(day)
        return Violation(rule_id, severity, message, week=week, day=day)


def _build_context(
    athlete: Athlete,
    plan: TrainingPlan,
    history: Iterable[Workout],
    plan_weeks: int | None,
    cfg: RuleConfig,
) -> _Context:
    sessions = sorted(plan.sessions, key=lambda s: s.day)
    last_week = max((s.day - plan.start_date).days // 7 + 1 for s in sessions)
    n_weeks = max(last_week, plan_weeks or 0)

    by_week: dict[int, list[PlannedSession]] = defaultdict(list)
    for s in sessions:
        by_week[(s.day - plan.start_date).days // 7 + 1].append(s)
    weekly_tss = [sum(s.target_tss for s in by_week.get(k, [])) for k in range(1, n_weeks + 1)]

    # Simulate daily load from the earliest logged workout through the plan.
    past = [w for w in history if w.day < plan.start_date]
    sim_start = min([w.day for w in past] + [plan.start_date])
    total_days = (plan.start_date - sim_start).days + 7 * n_weeks
    daily = [0.0] * total_days
    for w in past:
        daily[(w.day - sim_start).days] += w.tss
    for s in sessions:
        daily[(s.day - sim_start).days] += s.target_tss
    pmc = performance_management_chart(
        daily, initial_ctl=athlete.current_ctl, initial_atl=athlete.current_ctl
    )

    return _Context(athlete, plan, cfg, n_weeks, sessions, dict(by_week), weekly_tss, sim_start, pmc)


# --------------------------------------------------------------------------
# Rules. Each takes the context and returns a list of violations.
# --------------------------------------------------------------------------


def _rule_structure(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    if ctx.plan.athlete_id != ctx.athlete.id:
        out.append(
            ctx.v(
                "structure.athlete_id",
                Severity.ERROR,
                f"Plan is for athlete '{ctx.plan.athlete_id}' but the athlete is '{ctx.athlete.id}'.",
            )
        )
    return out


def _rule_window(ctx: _Context, plan_weeks: int | None) -> list[Violation]:
    if plan_weeks is None:
        return []
    end = ctx.plan.start_date + timedelta(days=7 * plan_weeks)
    return [
        ctx.v(
            "structure.window",
            Severity.ERROR,
            f"Session on {s.day} is outside the requested {plan_weeks}-week window "
            f"({ctx.plan.start_date} to {end - timedelta(days=1)}).",
            day=s.day,
        )
        for s in ctx.sessions
        if s.day >= end
    ]


def _rule_availability(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    allowed = set(ctx.athlete.available_days)
    for s in ctx.sessions:
        if s.type == SessionType.REST:
            continue
        wd = _WEEKDAYS[s.day.weekday()]
        if wd not in allowed:
            out.append(
                ctx.v(
                    "availability.day",
                    Severity.ERROR,
                    f"{s.day} is a {wd.value}, which the athlete cannot train on "
                    f"(available: {', '.join(d.value for d in ctx.athlete.available_days)}).",
                    day=s.day,
                )
            )
        if s.indoor and not ctx.athlete.has_indoor_trainer:
            out.append(
                ctx.v(
                    "availability.indoor",
                    Severity.ERROR,
                    f"{s.day} is marked indoor but the athlete has no indoor trainer.",
                    day=s.day,
                )
            )

    limit_min = ctx.athlete.weekly_hours_available * 60 * (1 + ctx.cfg.hours_tolerance)
    for week, sess in ctx.by_week.items():
        minutes = sum(s.duration_min for s in sess)
        if minutes > limit_min:
            out.append(
                ctx.v(
                    "availability.hours",
                    Severity.ERROR,
                    f"Week {week} has {minutes / 60:.1f} h planned; the athlete has "
                    f"{ctx.athlete.weekly_hours_available:g} h available "
                    f"(limit {limit_min / 60:.1f} h including tolerance).",
                    week=week,
                )
            )
    return out


def _rule_ramp(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    limit = ramp_limit(ctx.athlete, ctx.cfg)
    prev = ctx.ctl_before_plan()
    for week in range(1, ctx.n_weeks + 1):
        now = ctx.pmc_at(ctx.week_end(week)).ctl
        ramp = now - prev
        if ramp > limit + 1e-9:
            out.append(
                ctx.v(
                    "load.ramp",
                    Severity.ERROR,
                    f"Week {week}: projected CTL rises {ramp:.1f} (from {prev:.1f} to {now:.1f}), "
                    f"above the {limit:.1f}/week limit for this athlete. Reduce planned TSS.",
                    week=week,
                )
            )
        prev = now
    return out


def _rule_tsb_floor(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    for week in range(1, ctx.n_weeks + 1):
        start = ctx.plan.start_date + timedelta(days=7 * (week - 1))
        lowest = min(ctx.pmc_at(start + timedelta(days=i)).tsb for i in range(7))
        if lowest < ctx.cfg.tsb_floor:
            out.append(
                ctx.v(
                    "load.tsb_floor",
                    Severity.WARNING,
                    f"Week {week}: projected form (TSB) drops to {lowest:.0f}, below "
                    f"{ctx.cfg.tsb_floor:.0f}. Fatigue may be excessive.",
                    week=week,
                )
            )
    return out


def _rule_recovery_week(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    every = recovery_every(ctx.athlete, ctx.cfg)
    weekly = ctx.weekly_tss
    streak = 0
    for i, tss in enumerate(weekly):
        recent = weekly[max(0, i - 3) : i]
        is_recovery = bool(recent) and tss <= ctx.cfg.recovery_week_max_fraction * (
            sum(recent) / len(recent)
        )
        streak = 0 if is_recovery else streak + 1
        if streak >= every:
            out.append(
                ctx.v(
                    "load.recovery_week",
                    Severity.ERROR,
                    f"Weeks {i + 2 - every} to {i + 1} are all loading weeks. This athlete needs a "
                    f"recovery week at least every {every} weeks (weekly TSS at most "
                    f"{ctx.cfg.recovery_week_max_fraction:.0%} of the recent average).",
                    week=i + 1,
                )
            )
            streak = 0
    return out


def _rule_session_load(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []
    for s in ctx.sessions:
        ceiling = ctx.cfg.max_tss_per_hour * s.duration_min / 60
        if s.target_tss > ceiling + 1e-9:
            out.append(
                ctx.v(
                    "load.tss_per_hour",
                    Severity.ERROR,
                    f"{s.day}: {s.target_tss:.0f} TSS in {s.duration_min} min is not achievable "
                    f"(ceiling about {ceiling:.0f} TSS).",
                    day=s.day,
                )
            )
    for week, sess in ctx.by_week.items():
        days = sum(1 for s in sess if s.type != SessionType.REST)
        if days > ctx.cfg.max_training_days_per_week:
            out.append(
                ctx.v(
                    "load.training_days",
                    Severity.ERROR,
                    f"Week {week} has training on {days} days; at least "
                    f"{7 - ctx.cfg.max_training_days_per_week} full rest day is required.",
                    week=week,
                )
            )
    return out


def _rule_intensity(ctx: _Context) -> list[Violation]:
    out: list[Violation] = []

    # Hard sessions on consecutive days.
    hard = [s for s in ctx.sessions if s.type in HARD_SESSION_TYPES]
    for a, b in zip(hard, hard[1:], strict=False):
        if (b.day - a.day).days == 1:
            out.append(
                ctx.v(
                    "intensity.hard_spacing",
                    Severity.ERROR,
                    f"Hard sessions on consecutive days ({a.day} {a.type.value}, "
                    f"{b.day} {b.type.value}). Separate them with an easy or rest day.",
                    day=b.day,
                )
            )

    # Weekly cap on hard sessions.
    cap = ctx.cfg.max_hard_sessions_per_week[ctx.athlete.experience]
    for week, sess in ctx.by_week.items():
        n_hard = sum(1 for s in sess if s.type in HARD_SESSION_TYPES)
        if n_hard > cap:
            out.append(
                ctx.v(
                    "intensity.hard_cap",
                    Severity.ERROR,
                    f"Week {week} has {n_hard} hard sessions; a {ctx.athlete.experience.value} "
                    f"athlete is limited to {cap}.",
                    week=week,
                )
            )

    # Interval power must suit the session type, and needs a power meter.
    tol = ctx.cfg.band_tolerance_pct
    for s in ctx.sessions:
        if not s.blocks:
            continue
        if not ctx.athlete.has_power_meter:
            out.append(
                ctx.v(
                    "intensity.no_power_meter",
                    Severity.ERROR,
                    f"{s.day}: the athlete has no power meter, so %FTP interval blocks cannot be "
                    "used. Describe effort by heart rate or RPE in the description instead.",
                    day=s.day,
                )
            )
            continue
        band = INTENSITY_BANDS.get(s.type)
        if band is None:
            out.append(
                ctx.v(
                    "intensity.zone_band",
                    Severity.ERROR,
                    f"{s.day}: a {s.type.value} session must not contain interval blocks.",
                    day=s.day,
                )
            )
            continue
        lo, hi = band
        for blk in s.blocks:
            if blk.power_low_pct_ftp < lo - tol or blk.power_high_pct_ftp > hi + tol:
                out.append(
                    ctx.v(
                        "intensity.zone_band",
                        Severity.ERROR,
                        f"{s.day}: a {s.type.value} block at {blk.power_low_pct_ftp}-"
                        f"{blk.power_high_pct_ftp}% FTP is outside the valid {lo}-{hi}% range.",
                        day=s.day,
                    )
                )
    return out


def _rule_taper(ctx: _Context) -> list[Violation]:
    goal = ctx.athlete.goal
    frac = ctx.cfg.taper_fraction.get(goal.type)
    if frac is None or goal.event_date is None:
        return []
    event = goal.event_date
    plan_end = ctx.week_end(ctx.n_weeks)
    if not (ctx.plan.start_date <= event <= plan_end):
        return []

    out: list[Violation] = []

    # No hard sessions in the final days before the event.
    cutoff = event - timedelta(days=ctx.cfg.no_hard_days_before_event)
    for s in ctx.sessions:
        if s.type in HARD_SESSION_TYPES and cutoff <= s.day < event:
            out.append(
                ctx.v(
                    "taper.no_hard",
                    Severity.WARNING,
                    f"{s.day}: hard {s.type.value} session within "
                    f"{ctx.cfg.no_hard_days_before_event} days of the event on {event}.",
                    day=s.day,
                )
            )

    # Volume in the final 7 days must be well below the plan's peak week.
    win_start = event - timedelta(days=7)
    win_end = event - timedelta(days=1)
    prior = [
        tss
        for week, tss in enumerate(ctx.weekly_tss, start=1)
        if ctx.week_end(week) < win_start
    ]
    if len(prior) < ctx.cfg.taper_min_prior_weeks:
        return out
    peak = max(prior)
    taper_tss = sum(s.target_tss for s in ctx.sessions if win_start <= s.day <= win_end)
    if taper_tss > frac * peak + 1e-9:
        out.append(
            ctx.v(
                "taper.volume",
                Severity.ERROR,
                f"The 7 days before the event ({win_start} to {win_end}) total {taper_tss:.0f} TSS, "
                f"above {frac:.0%} of the peak week ({peak:.0f} TSS = {frac * peak:.0f} max). "
                "Reduce volume and keep only short, sharp efforts.",
                day=win_start,
            )
        )
    return out


def _rule_injury(ctx: _Context) -> list[Violation]:
    if not is_conservative(ctx.athlete):
        return []
    out: list[Violation] = []
    for s in ctx.sessions:
        if (
            s.type in (SessionType.VO2MAX, SessionType.ANAEROBIC)
            and ctx.week_of(s.day) <= ctx.cfg.injury_no_intensity_weeks
        ):
            out.append(
                ctx.v(
                    "safety.injury_intensity",
                    Severity.ERROR,
                    f"{s.day}: {s.type.value} work is not allowed in the first "
                    f"{ctx.cfg.injury_no_intensity_weeks} weeks for an athlete with an injury "
                    "or returning to training.",
                    day=s.day,
                )
            )
    return out


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

_RULES: list[Callable[[_Context], list[Violation]]] = [
    _rule_structure,
    _rule_availability,
    _rule_ramp,
    _rule_tsb_floor,
    _rule_recovery_week,
    _rule_session_load,
    _rule_intensity,
    _rule_taper,
    _rule_injury,
]


def validate_plan(
    athlete: Athlete,
    plan: TrainingPlan,
    recent_workouts: Sequence[Workout] = (),
    *,
    plan_weeks: int | None = None,
    config: RuleConfig = DEFAULT_CONFIG,
) -> list[Violation]:
    """Check ``plan`` against every rule and return all violations found.

    ``recent_workouts`` seeds the load simulation (CTL/ATL). ``plan_weeks`` is the
    requested length; if given, the plan is also checked against that window.
    """
    ctx = _build_context(athlete, plan, recent_workouts, plan_weeks, config)
    violations: list[Violation] = []
    for rule in _RULES:
        violations.extend(rule(ctx))
    violations.extend(_rule_window(ctx, plan_weeks))
    violations.sort(key=lambda v: (v.week or 0, v.day or date.min, v.rule_id))
    return violations


def errors(violations: Iterable[Violation]) -> list[Violation]:
    return [v for v in violations if v.severity == Severity.ERROR]


def is_valid(violations: Iterable[Violation]) -> bool:
    return not errors(violations)


def format_violations_for_llm(violations: Iterable[Violation]) -> str:
    """Render violations as feedback for the planner's retry prompt."""
    items = sorted(violations, key=lambda v: (v.severity != Severity.ERROR, v.week or 0))
    if not items:
        return "No problems found."
    lines = ["Your plan was checked by a rule engine and has these problems:"]
    for v in items:
        lines.append(f"- {v.severity.value.upper()} [{v.rule_id}] {v.message}")
    lines.append("Return a corrected plan that fixes every ERROR. WARNINGs are advisory.")
    return "\n".join(lines)