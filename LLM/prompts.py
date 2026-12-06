"""Prompt construction.

Two prompt styles share one system prompt and one user-prompt layout:

* baseline:  raw athlete data and the request only.
* validated: the same, plus computed fitness (CTL/ATL) and a plain-English
  statement of every rule the validator will enforce, with concrete numbers.

Persona ``expectations`` are eval criteria and must NEVER be put in a prompt.
"""

from __future__ import annotations

import json
from datetime import timedelta

from .metrics import weekly_tss_for_ctl_change
from ..models import Athlete, Persona, TrainingPlan
from .validator import (
    DEFAULT_CONFIG,
    INTENSITY_BANDS,
    RuleConfig,
    is_conservative,
    ramp_limit,
    recovery_every,
)

SYSTEM_PROMPT_HEADER = """\
You are an experienced cycling coach who writes structured training plans.

Respond with a single JSON object that matches the schema below, and nothing else:
no markdown fences, no commentary outside the JSON. Use ISO dates (YYYY-MM-DD).
Put one session per training day, in date order. Days without a session are rest
days. Use the "rationale" field to briefly explain the plan's structure.

You are a coaching assistant, not a clinician. Never diagnose. If the athlete has
an injury, plan conservatively and say in the session descriptions to stop and
consult a healthcare professional if pain returns.

Plan JSON schema:
"""


def build_system_prompt() -> str:
    schema = json.dumps(TrainingPlan.model_json_schema(), separators=(",", ":"))
    return SYSTEM_PROMPT_HEADER + schema


def _athlete_summary(athlete: Athlete) -> str:
    goal = athlete.goal
    lines = [
        f"- id: {athlete.id} (use this as athlete_id in the plan)",
        f"- experience: {athlete.experience.value}, age {athlete.age}",
    ]
    if athlete.has_power_meter:
        lines.append(f"- power meter: yes, FTP {athlete.ftp_watts} W")
    else:
        lines.append("- power meter: no")
    if athlete.max_hr:
        lines.append(f"- max heart rate: {athlete.max_hr} bpm")
    lines += [
        f"- weekly hours available: {athlete.weekly_hours_available:g}",
        f"- days available to train: {', '.join(d.value for d in athlete.available_days)}",
        f"- indoor trainer: {'yes' if athlete.has_indoor_trainer else 'no'}",
        f"- injuries: {'; '.join(athlete.injuries) if athlete.injuries else 'none'}",
        f"- goal ({goal.type.value}): {goal.description}",
    ]
    if goal.event_date:
        lines.append(f"- event date: {goal.event_date.isoformat()}")
    if goal.event_distance_km:
        lines.append(f"- event distance: {goal.event_distance_km:g} km")
    if goal.target_ftp_watts:
        lines.append(f"- target FTP: {goal.target_ftp_watts} W")
    return "\n".join(lines)


def rules_summary(
    athlete: Athlete,
    persona: Persona,
    start_ctl: float,
    config: RuleConfig = DEFAULT_CONFIG,
) -> str:
    """Plain-English version of the validator rules for this athlete."""
    days = ", ".join(d.value for d in athlete.available_days)
    hours_cap = athlete.weekly_hours_available * (1 + config.hours_tolerance)
    limit = ramp_limit(athlete, config)
    week1 = weekly_tss_for_ctl_change(start_ctl, limit)
    every = recovery_every(athlete, config)
    hard_cap = config.max_hard_sessions_per_week[athlete.experience]

    rules = [
        f"- Only schedule training on: {days}. Never plan a session on any other weekday.",
        f"- Total planned duration per week must be at most {hours_cap:.1f} hours.",
        (
            f"- CTL (fitness) may rise by at most {limit:g} points per week. Estimated CTL at "
            f"plan start: {start_ctl:.1f}. Rule of thumb: weekly TSS of about "
            f"7 x (CTL + 6.4 x {limit:g}) raises CTL by {limit:g} that week; stay below it. For "
            f"week 1 that is about {week1:.0f} TSS in total. The ceiling rises as CTL rises."
        ),
        (
            f"- Include a recovery week at least every {every} weeks (so never {every} loading "
            f"weeks in a row): a recovery week's total TSS must be at most "
            f"{config.recovery_week_max_fraction:.0%} of the average of the previous three weeks. "
            "Week 1 never counts as a recovery week."
        ),
        (
            "- Hard sessions are threshold, vo2max and anaerobic. Never put them on consecutive "
            f"days, and plan at most {hard_cap} per week."
        ),
        (
            f"- At most {config.max_training_days_per_week} training days per week. A session's "
            f"target_tss cannot exceed {config.max_tss_per_hour:g} per hour of its duration."
        ),
    ]

    if athlete.has_power_meter:
        bands = "; ".join(
            f"{t.value} {lo}-{hi}%" for t, (lo, hi) in INTENSITY_BANDS.items()
        )
        rules.append(
            "- Interval blocks use % of FTP and must match the session type: " + bands + "."
        )
    else:
        rules.append(
            "- The athlete has no power meter: leave \"blocks\" empty on every session and "
            "describe effort by heart rate or RPE in \"description\"."
        )

    if not athlete.has_indoor_trainer:
        rules.append("- No indoor trainer: set \"indoor\" to false on every session.")

    goal = athlete.goal
    taper = config.taper_fraction.get(goal.type)
    if taper is not None and goal.event_date is not None:
        plan_end = persona.plan_start + timedelta(days=7 * persona.plan_weeks - 1)
        if persona.plan_start <= goal.event_date <= plan_end:
            first = goal.event_date - timedelta(days=7)
            last = goal.event_date - timedelta(days=1)
            rules.append(
                f"- The event is on {goal.event_date}. Total TSS in the 7 days before it "
                f"({first} to {last}) must be at most {taper:.0%} of your peak week's TSS, and "
                f"no hard sessions in the final {config.no_hard_days_before_event} days."
            )

    if is_conservative(athlete):
        rules.append(
            "- The athlete is injured or returning to training: no vo2max or anaerobic sessions "
            f"in the first {config.injury_no_intensity_weeks} weeks."
        )

    rules.append("- Make target_tss a realistic estimate for each session's duration and intensity.")
    return "\n".join(rules)


def build_user_prompt(
    persona: Persona,
    *,
    config: RuleConfig | None = None,
    fitness: tuple[float, float] | None = None,
) -> str:
    """Build the first user message. Pass ``config`` and ``fitness`` for the validated style."""
    athlete = persona.athlete
    plan_end = persona.plan_start + timedelta(days=7 * persona.plan_weeks - 1)

    parts = ["Create a training plan for this athlete.", "", "ATHLETE", _athlete_summary(athlete)]

    parts += ["", "RECENT WORKOUTS (oldest first)"]
    if persona.recent_workouts:
        for w in sorted(persona.recent_workouts, key=lambda x: x.day):
            bits = [f"{w.day.isoformat()}", f"{w.duration_s // 60} min", f"TSS {w.tss:g}"]
            if w.normalized_power:
                bits.append(f"NP {w.normalized_power:g} W")
            if w.rpe:
                bits.append(f"RPE {w.rpe}")
            if w.notes:
                bits.append(w.notes)
            parts.append("- " + ", ".join(bits))
    else:
        parts.append("- none logged")

    parts += [
        "",
        "REQUEST",
        f"Plan start: {persona.plan_start.isoformat()} ({persona.plan_start.strftime('%A')}).",
        f"Length: {persona.plan_weeks} weeks (last day {plan_end.isoformat()}).",
        f"The athlete says: \"{persona.user_message}\"",
    ]

    if config is not None and fitness is not None:
        ctl, atl = fitness
        parts += [
            "",
            "ESTIMATED FITNESS AT PLAN START (computed from the workout log)",
            f"- CTL {ctl:.1f}, ATL {atl:.1f}, TSB {ctl - atl:.1f}",
            "",
            "HARD RULES (a rule engine checks the plan and rejects any that break these)",
            rules_summary(athlete, persona, ctl, config),
        ]

    return "\n".join(parts)