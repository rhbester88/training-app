import json
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from cycling_coach.metrics import training_stress_score
from cycling_coach.models import (
    Athlete,
    Goal,
    GoalType,
    IntervalBlock,
    Persona,
    PlannedSession,
    SessionType,
    TrainingPlan,
)

PERSONA_DIR = Path(__file__).parent.parent / "evals" / "personas"
PERSONA_FILES = sorted(PERSONA_DIR.glob("*.json"))


def load(path: Path) -> Persona:
    return Persona.model_validate_json(path.read_text())


# --- personas ---------------------------------------------------------------


def test_personas_exist():
    assert len(PERSONA_FILES) >= 5


@pytest.mark.parametrize("path", PERSONA_FILES, ids=lambda p: p.stem)
def test_persona_is_valid(path: Path):
    persona = load(path)
    assert persona.athlete.id == path.stem


@pytest.mark.parametrize("path", PERSONA_FILES, ids=lambda p: p.stem)
def test_persona_plan_starts_on_monday(path: Path):
    assert load(path).plan_start.weekday() == 0


@pytest.mark.parametrize("path", PERSONA_FILES, ids=lambda p: p.stem)
def test_logged_tss_matches_formula(path: Path):
    """Persona data must be internally consistent, or evals measure noise."""
    persona = load(path)
    ftp = persona.athlete.ftp_watts
    for w in persona.recent_workouts:
        if w.normalized_power and ftp:
            expected = training_stress_score(w.duration_s, w.normalized_power, ftp)
            assert w.tss == pytest.approx(expected, abs=2)


@pytest.mark.parametrize("path", PERSONA_FILES, ids=lambda p: p.stem)
def test_workouts_precede_plan_start(path: Path):
    persona = load(path)
    assert all(w.day < persona.plan_start for w in persona.recent_workouts)


# --- model validation rules -------------------------------------------------


def _goal() -> Goal:
    return Goal(type=GoalType.RAISE_FTP, description="get faster")


def _athlete_kwargs(**overrides):
    base = dict(
        id="a1",
        experience="intermediate",
        age=40,
        ftp_watts=250,
        has_power_meter=True,
        weekly_hours_available=8,
        available_days=["mon", "wed"],
        goal=_goal(),
    )
    base.update(overrides)
    return base


def test_power_meter_requires_ftp():
    with pytest.raises(ValidationError):
        Athlete(**_athlete_kwargs(ftp_watts=None))


def test_duplicate_available_days_rejected():
    with pytest.raises(ValidationError):
        Athlete(**_athlete_kwargs(available_days=["mon", "mon"]))


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Athlete(**_athlete_kwargs(favourite_colour="red"))


def test_race_goal_requires_event_date():
    with pytest.raises(ValidationError):
        Goal(type=GoalType.RACE, description="big race")


def test_interval_range_must_be_ordered():
    with pytest.raises(ValidationError):
        IntervalBlock(
            repeats=4, work_s=480, power_low_pct_ftp=110, power_high_pct_ftp=95
        )


def test_rest_session_must_be_empty():
    with pytest.raises(ValidationError):
        PlannedSession(
            day=date(2026, 12, 7), type=SessionType.REST, duration_min=30, target_tss=20
        )


def _session(day: date) -> PlannedSession:
    return PlannedSession(
        day=day, type=SessionType.ENDURANCE, duration_min=60, target_tss=50
    )


def test_plan_rejects_duplicate_days():
    d = date(2026, 12, 7)
    with pytest.raises(ValidationError):
        TrainingPlan(athlete_id="a1", start_date=d, sessions=[_session(d), _session(d)])


def test_plan_rejects_unordered_sessions():
    d = date(2026, 12, 7)
    with pytest.raises(ValidationError):
        TrainingPlan(
            athlete_id="a1",
            start_date=d,
            sessions=[_session(d + timedelta(days=1)), _session(d)],
        )


def test_valid_plan_roundtrips_through_json():
    d = date(2026, 12, 7)
    plan = TrainingPlan(
        athlete_id="a1",
        start_date=d,
        sessions=[_session(d), _session(d + timedelta(days=2))],
    )
    again = TrainingPlan.model_validate(json.loads(plan.model_dump_json()))
    assert again == plan