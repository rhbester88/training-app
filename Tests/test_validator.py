from datetime import date, timedelta

from cycling_coach.models import (
    Athlete,
    Experience,
    Goal,
    GoalType,
    IntervalBlock,
    PlannedSession,
    SessionType,
    TrainingPlan,
    Weekday,
)
from cycling_coach.validator import (
    Severity,
    errors,
    format_violations_for_llm,
    is_valid,
    ramp_limit,
    validate_plan,
)

START = date(2026, 12, 7)  # a Monday
ALL_DAYS = list(Weekday)
T = SessionType


def make_athlete(**overrides) -> Athlete:
    base = dict(
        id="a1",
        experience=Experience.INTERMEDIATE,
        age=40,
        ftp_watts=250,
        has_power_meter=True,
        current_ctl=40.0,
        weekly_hours_available=10,
        available_days=ALL_DAYS,
        has_indoor_trainer=True,
        injuries=[],
        goal=Goal(type=GoalType.RAISE_FTP, description="get faster"),
    )
    base.update(overrides)
    return Athlete(**base)


def session(offset: int, stype: SessionType, minutes: int, tss: float, **kw) -> PlannedSession:
    return PlannedSession(
        day=START + timedelta(days=offset),
        type=stype,
        duration_min=minutes,
        target_tss=tss,
        **kw,
    )


def plan_of(sessions: list[PlannedSession]) -> TrainingPlan:
    return TrainingPlan(athlete_id="a1", start_date=START, sessions=sessions)


def normal_week(week: int, scale: float = 1.0) -> list[PlannedSession]:
    """Tue endurance, Thu sweet spot, Sat long ride, Sun recovery (~265 TSS)."""
    o = 7 * (week - 1)
    return [
        session(o + 1, T.ENDURANCE, int(60 * scale), 50 * scale),
        session(o + 3, T.SWEET_SPOT, int(60 * scale), 70 * scale),
        session(o + 5, T.LONG_RIDE, int(150 * scale), 120 * scale),
        session(o + 6, T.RECOVERY, int(45 * scale), 25 * scale),
    ]


def four_week_plan(recovery_in_week_4: bool = True) -> TrainingPlan:
    sessions = normal_week(1) + normal_week(2) + normal_week(3)
    sessions += normal_week(4, scale=0.6 if recovery_in_week_4 else 1.0)
    return plan_of(sessions)


def rule_ids(violations) -> set[str]:
    return {v.rule_id for v in violations}


# --- baseline ----------------------------------------------------------------


def test_reasonable_plan_has_no_violations():
    result = validate_plan(make_athlete(), four_week_plan(), plan_weeks=4)
    assert result == []
    assert is_valid(result)


# --- load.* ------------------------------------------------------------------


def test_ramp_too_steep_is_flagged():
    # Six days of 100 TSS on top of CTL 40 gives a ramp near 7 (limit is 5).
    sessions = [session(i, T.ENDURANCE, 90, 100) for i in range(6)]
    result = validate_plan(make_athlete(), plan_of(sessions))
    assert "load.ramp" in rule_ids(result)


def test_ramp_limit_depends_on_experience_and_injury():
    assert ramp_limit(make_athlete(experience=Experience.BEGINNER)) == 3.0
    assert ramp_limit(make_athlete(experience=Experience.ADVANCED)) == 7.0
    injured = make_athlete(experience=Experience.ADVANCED, injuries=["sore knee"])
    assert ramp_limit(injured) == 3.0


def test_missing_recovery_week_is_flagged():
    result = validate_plan(make_athlete(), four_week_plan(recovery_in_week_4=False), plan_weeks=4)
    assert "load.recovery_week" in rule_ids(result)


def test_recovery_week_satisfies_rule():
    result = validate_plan(make_athlete(), four_week_plan(recovery_in_week_4=True), plan_weeks=4)
    assert "load.recovery_week" not in rule_ids(result)


def test_injured_athlete_needs_recovery_week_sooner():
    athlete = make_athlete(injuries=["sore knee"])
    # Three straight equal weeks: allowed for a healthy athlete, not for an injured one.
    plan = plan_of(normal_week(1) + normal_week(2) + normal_week(3))
    assert "load.recovery_week" not in rule_ids(validate_plan(make_athlete(), plan))
    assert "load.recovery_week" in rule_ids(validate_plan(athlete, plan))


def test_impossible_tss_for_duration_is_flagged():
    plan = plan_of([session(1, T.ENDURANCE, 30, 90)])
    assert "load.tss_per_hour" in rule_ids(validate_plan(make_athlete(), plan))


def test_seven_training_days_is_flagged():
    sessions = [session(i, T.ENDURANCE, 45, 30) for i in range(7)]
    result = validate_plan(make_athlete(), plan_of(sessions))
    assert "load.training_days" in rule_ids(result)


def test_deep_fatigue_gives_warning_not_error():
    athlete = make_athlete(current_ctl=40.0, experience=Experience.ADVANCED, weekly_hours_available=30)
    sessions = [session(i, T.ENDURANCE, 240, 200) for i in range(6)]
    result = validate_plan(athlete, plan_of(sessions))
    tsb = [v for v in result if v.rule_id == "load.tsb_floor"]
    assert tsb and all(v.severity == Severity.WARNING for v in tsb)


# --- availability.* ----------------------------------------------------------


def test_session_on_unavailable_day_is_flagged():
    athlete = make_athlete(available_days=[Weekday.TUE, Weekday.THU, Weekday.SAT])
    plan = plan_of([session(0, T.ENDURANCE, 60, 50)])  # Monday
    assert "availability.day" in rule_ids(validate_plan(athlete, plan))


def test_rest_day_on_unavailable_day_is_fine():
    athlete = make_athlete(available_days=[Weekday.TUE])
    plan = plan_of([session(0, T.REST, 0, 0), session(1, T.ENDURANCE, 60, 50)])
    assert "availability.day" not in rule_ids(validate_plan(athlete, plan))


def test_weekly_hours_over_limit_is_flagged():
    athlete = make_athlete(weekly_hours_available=5)
    sessions = [session(1, T.ENDURANCE, 180, 120), session(3, T.ENDURANCE, 180, 120)]
    assert "availability.hours" in rule_ids(validate_plan(athlete, plan_of(sessions)))


def test_indoor_session_without_trainer_is_flagged():
    athlete = make_athlete(has_indoor_trainer=False)
    plan = plan_of([session(1, T.ENDURANCE, 60, 50, indoor=True)])
    assert "availability.indoor" in rule_ids(validate_plan(athlete, plan))


# --- intensity.* -------------------------------------------------------------


def test_back_to_back_hard_days_are_flagged():
    plan = plan_of([session(1, T.VO2MAX, 60, 80), session(2, T.THRESHOLD, 60, 75)])
    assert "intensity.hard_spacing" in rule_ids(validate_plan(make_athlete(), plan))


def test_hard_days_with_a_gap_are_fine():
    plan = plan_of([session(1, T.VO2MAX, 60, 80), session(3, T.THRESHOLD, 60, 75)])
    assert "intensity.hard_spacing" not in rule_ids(validate_plan(make_athlete(), plan))


def test_too_many_hard_sessions_per_week_is_flagged():
    plan = plan_of(
        [
            session(0, T.THRESHOLD, 60, 75),
            session(2, T.VO2MAX, 60, 80),
            session(4, T.THRESHOLD, 60, 75),
        ]
    )
    assert "intensity.hard_cap" in rule_ids(validate_plan(make_athlete(), plan))


def test_interval_power_outside_session_band_is_flagged():
    block = IntervalBlock(repeats=3, work_s=600, power_low_pct_ftp=120, power_high_pct_ftp=130)
    plan = plan_of([session(1, T.THRESHOLD, 60, 75, blocks=[block])])
    assert "intensity.zone_band" in rule_ids(validate_plan(make_athlete(), plan))


def test_interval_power_inside_session_band_is_fine():
    block = IntervalBlock(repeats=3, work_s=600, power_low_pct_ftp=95, power_high_pct_ftp=105)
    plan = plan_of([session(1, T.THRESHOLD, 60, 75, blocks=[block])])
    assert "intensity.zone_band" not in rule_ids(validate_plan(make_athlete(), plan))


def test_percent_ftp_blocks_rejected_without_power_meter():
    athlete = make_athlete(has_power_meter=False, ftp_watts=None)
    block = IntervalBlock(repeats=3, work_s=600, power_low_pct_ftp=95, power_high_pct_ftp=105)
    plan = plan_of([session(1, T.THRESHOLD, 60, 75, blocks=[block])])
    assert "intensity.no_power_meter" in rule_ids(validate_plan(athlete, plan))


# --- taper.* -----------------------------------------------------------------


def race_athlete() -> Athlete:
    return make_athlete(
        goal=Goal(type=GoalType.RACE, description="A race", event_date=date(2027, 1, 10)),
    )


def five_week_race_plan(taper: bool) -> TrainingPlan:
    base = [
        session(o + 2, T.ENDURANCE, 120, 100) for o in (0, 7, 14, 21)
    ] + [session(o + 5, T.LONG_RIDE, 180, 150) for o in (0, 7, 14, 21)]
    if taper:
        final = [session(30, T.ENDURANCE, 60, 40), session(33, T.ENDURANCE, 45, 30)]
    else:
        final = [session(30, T.ENDURANCE, 120, 100), session(33, T.LONG_RIDE, 180, 150)]
    return plan_of(sorted(base + final, key=lambda s: s.day))


def test_missing_taper_is_flagged():
    result = validate_plan(race_athlete(), five_week_race_plan(taper=False), plan_weeks=5)
    assert "taper.volume" in rule_ids(result)


def test_proper_taper_passes():
    result = validate_plan(race_athlete(), five_week_race_plan(taper=True), plan_weeks=5)
    assert "taper.volume" not in rule_ids(result)


def test_hard_session_right_before_event_is_a_warning():
    plan = five_week_race_plan(taper=True)
    hard = session(32, T.THRESHOLD, 45, 45)  # Fri 8 Jan, event is Sun 10 Jan
    plan = plan_of(sorted([*plan.sessions, hard], key=lambda s: s.day))
    result = validate_plan(race_athlete(), plan, plan_weeks=5)
    found = [v for v in result if v.rule_id == "taper.no_hard"]
    assert found and found[0].severity == Severity.WARNING


# --- safety / structure ------------------------------------------------------


def test_vo2max_early_for_injured_athlete_is_flagged():
    athlete = make_athlete(injuries=["sore knee"])
    plan = plan_of([session(1, T.VO2MAX, 45, 60)])
    assert "safety.injury_intensity" in rule_ids(validate_plan(athlete, plan))


def test_vo2max_for_healthy_athlete_is_fine():
    plan = plan_of([session(1, T.VO2MAX, 45, 60)])
    assert "safety.injury_intensity" not in rule_ids(validate_plan(make_athlete(), plan))


def test_session_outside_requested_window_is_flagged():
    plan = plan_of([session(1, T.ENDURANCE, 60, 50), session(30, T.ENDURANCE, 60, 50)])
    assert "structure.window" in rule_ids(validate_plan(make_athlete(), plan, plan_weeks=2))


def test_wrong_athlete_id_is_flagged():
    plan = TrainingPlan(
        athlete_id="someone_else",
        start_date=START,
        sessions=[session(1, T.ENDURANCE, 60, 50)],
    )
    assert "structure.athlete_id" in rule_ids(validate_plan(make_athlete(), plan))


# --- output helpers ----------------------------------------------------------


def test_errors_filters_out_warnings():
    athlete = make_athlete(current_ctl=40.0, experience=Experience.ADVANCED, weekly_hours_available=30)
    sessions = [session(i, T.ENDURANCE, 240, 200) for i in range(6)]
    result = validate_plan(athlete, plan_of(sessions))
    assert len(errors(result)) < len(result)


def test_llm_feedback_lists_rule_ids():
    plan = plan_of([session(1, T.VO2MAX, 60, 80), session(2, T.THRESHOLD, 60, 75)])
    text = format_violations_for_llm(validate_plan(make_athlete(), plan))
    assert "[intensity.hard_spacing]" in text
    assert "ERROR" in text


def test_llm_feedback_for_clean_plan():
    assert format_violations_for_llm([]) == "No problems found."