# Validator rule specification

The planner (an LLM) proposes a training plan. The validator checks it against the
rules below and returns structured violations. If any **ERROR** is found, the plan is
sent back to the planner with the violations as feedback (see
`format_violations_for_llm`). **WARNINGs** are logged and reported but do not force a
retry.

The validator is deterministic and never calls an LLM. All thresholds live in
`RuleConfig` (`src/cycling_coach/validator.py`).

> **These thresholds are heuristics, not laws.** They are defaults drawn from common
> coaching practice, chosen to be conservative. They are configurable, and the eval
> harness reports how often each rule fires so the defaults can be tuned with data.
> This is not medical advice.

## Conventions

- **Week**: plan week *k* covers `start_date + 7(k-1)` through `start_date + 7k - 1`
  (the plan always starts on the day the athlete asks for, normally a Monday).
- **Rest days**: days with no session count as zero load.
- **Hard session**: `threshold`, `vo2max` or `anaerobic`.
- **Loading week**: any week that is not a recovery week (defined under `load.recovery_week`).
- **Load simulation**: daily TSS from the recent workout log, then the plan's
  `target_tss`, is run through the CTL/ATL model (42-day and 7-day time constants).
  `Athlete.current_ctl` is the CTL on the day *before* the earliest logged workout, and
  ATL starts equal to CTL. A gap in the log therefore decays CTL, so an athlete who
  missed two weeks is not planned from their old fitness.
- **Severity**: ERROR rejects the plan; WARNING is advisory.

## Rules

| ID | Checks | Default | Severity |
|---|---|---|---|
| `structure.athlete_id` | Plan's `athlete_id` matches the athlete | exact match | ERROR |
| `structure.window` | No session falls after the requested plan length | `plan_weeks` | ERROR |
| `availability.day` | Non-rest sessions only on the athlete's available weekdays | `available_days` | ERROR |
| `availability.hours` | Weekly planned minutes within the athlete's weekly hours | hours + 10% | ERROR |
| `availability.indoor` | Indoor sessions only if the athlete owns a trainer | `has_indoor_trainer` | ERROR |
| `load.ramp` | Weekly gain in projected CTL stays under the limit | 3 / 5 / 7 per week (beginner / intermediate / advanced); 3 if injured or returning | ERROR |
| `load.recovery_week` | A recovery week at least every N weeks | N = 4; N = 3 if injured or returning | ERROR |
| `load.tsb_floor` | Projected TSB (form) does not fall too low | TSB >= -30 | WARNING |
| `load.tss_per_hour` | A session's target TSS is physically plausible for its duration | <= 120 TSS per hour | ERROR |
| `load.training_days` | At least one full rest day per week | <= 6 training days | ERROR |
| `intensity.hard_spacing` | No hard sessions on consecutive days | gap >= 1 day | ERROR |
| `intensity.hard_cap` | Hard sessions per week within a cap | 1 / 2 / 3 (beginner / intermediate / advanced) | ERROR |
| `intensity.zone_band` | Interval %FTP matches the session type | see table below, +/-3 points | ERROR |
| `intensity.no_power_meter` | No %FTP interval blocks for athletes without a power meter | `has_power_meter` | ERROR |
| `taper.volume` | Final 7 days before the event are well below the peak week | <= 65% (race) / 75% (first event) | ERROR |
| `taper.no_hard` | No hard session in the last days before the event | final 2 days | WARNING |
| `safety.injury_intensity` | No VO2max or anaerobic work early for injured or returning athletes | first 3 weeks | ERROR |

### `load.recovery_week` definition

A week is a **recovery week** when its planned TSS is at most 75% of the average of the
previous (up to) three weeks. Week 1 is never a recovery week, since there is no plan
history to compare against. The rule fails when N loading weeks occur in a row, which
means the Nth week must be a recovery week. A taper week usually qualifies naturally.

### `intensity.zone_band` ranges (% of FTP)

Based on the Coggan power zones, with sweet spot overlapping the top of Z3 and the
bottom of Z4.

| Session type | Allowed %FTP |
|---|---|
| recovery | 30-55 |
| endurance | 55-75 |
| tempo | 76-90 |
| sweet spot | 84-97 |
| threshold | 91-105 |
| vo2max | 106-120 |
| anaerobic | 121-250 |
| long ride | 55-90 |

### `taper.volume` definition

For athletes whose goal has an `event_date` inside the plan window (goal types `race`
and `first_event`): the sum of planned TSS over the 7 days before the event must not
exceed the configured fraction of the peak plan week. Only weeks that finish before the
taper window count toward the peak, and the rule is skipped if fewer than three such
weeks exist.

## Why these defaults

Each rule is a codification of widely used practice. Verify page-level details against
the sources before quoting them in the README.

- **CTL, ATL and TSB** come from the Performance Management Chart, built on the
  Banister impulse-response model and popularised by Coggan. Ramp-rate guidance
  (a few CTL points per week, lower for beginners) is common coaching practice and is
  cited by training platforms, but no single value is universal. Treat 3 / 5 / 7 as
  starting points.
- **Recovery weeks every 3-4 weeks** is standard in periodisation texts such as Friel's
  *The Cyclist's Training Bible*.
- **Power zones** follow Allen and Coggan, *Training and Racing with a Power Meter*.
- **Tapering** (volume cut substantially while keeping some intensity) is supported by
  the taper literature, for example Mujika and Padilla's reviews of tapering in
  endurance athletes. The exact reduction varies by athlete and event.
- **The TSB floor** of about -30 is a commonly cited "high fatigue" marker, hence a
  warning and not an error.
- **Injury restrictions** are deliberately conservative placeholders. They are not a
  substitute for a clinician's advice.

## Not yet implemented

These belong in later milestones and are listed so the scope is explicit.

- **Feasibility checks** for unrealistic goals (for example, a large FTP gain in a few
  weeks) and for conflicting constraints (a long event with very few training hours).
  These should produce a "push back" response, not a plan.
- **Medical-advice triage** (separate guardrail ahead of the planner).
- **Heart-rate and RPE prescriptions** for athletes without a power meter. For now the
  validator only forbids %FTP blocks for them.
- **Triathlon** rules (cross-sport load, brick sessions, sTSS and rTSS).

## Using the validator

```python
from cycling_coach.validator import validate_plan, is_valid, format_violations_for_llm

violations = validate_plan(athlete, plan, recent_workouts, plan_weeks=12)
if not is_valid(violations):
    feedback = format_violations_for_llm(violations)  # goes into the retry prompt
```