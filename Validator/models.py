"""Domain models (Pydantic v2).

These double as the structured-output schema for the LLM planner, so every
field name and constraint here is something the model will be held to.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Reject unknown fields so typos in personas or LLM output fail loudly."""

    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------


class Experience(StrEnum):
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"


class Weekday(StrEnum):
    MON = "mon"
    TUE = "tue"
    WED = "wed"
    THU = "thu"
    FRI = "fri"
    SAT = "sat"
    SUN = "sun"


class GoalType(StrEnum):
    FIRST_EVENT = "first_event"  # e.g. first gran fondo
    RAISE_FTP = "raise_ftp"
    RACE = "race"  # competitive event with a taper
    RETURN_TO_TRAINING = "return_to_training"  # after injury or a break


class SessionType(StrEnum):
    REST = "rest"
    RECOVERY = "recovery"  # Z1
    ENDURANCE = "endurance"  # Z2
    TEMPO = "tempo"  # Z3
    SWEET_SPOT = "sweet_spot"  # ~88-94% FTP
    THRESHOLD = "threshold"  # Z4
    VO2MAX = "vo2max"  # Z5
    ANAEROBIC = "anaerobic"  # Z6+
    LONG_RIDE = "long_ride"


# Sessions that count as "hard" for spacing rules in the validator.
HARD_SESSION_TYPES: frozenset[SessionType] = frozenset(
    {SessionType.THRESHOLD, SessionType.VO2MAX, SessionType.ANAEROBIC}
)


# --------------------------------------------------------------------------
# Athlete
# --------------------------------------------------------------------------


class Goal(StrictModel):
    type: GoalType
    description: str
    event_date: date | None = None
    event_distance_km: float | None = Field(default=None, gt=0)
    target_ftp_watts: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def race_needs_date(self) -> Self:
        if self.type == GoalType.RACE and self.event_date is None:
            raise ValueError("a race goal requires event_date (needed for taper logic)")
        return self


class Athlete(StrictModel):
    id: str
    experience: Experience
    age: int = Field(ge=16, le=90)
    ftp_watts: int | None = Field(
        default=None, gt=0, description="None if the athlete has no power data"
    )
    has_power_meter: bool
    max_hr: int | None = Field(default=None, ge=120, le=220)
    current_ctl: float = Field(
        default=0.0,
        ge=0,
        description=(
            "CTL on the day before the earliest entry in the recent workout log "
            "(or on the day before plan start if there is no log). Later load is "
            "simulated forward from the log, so gaps in training decay CTL."
        ),
    )
    weekly_hours_available: float = Field(gt=0, le=30)
    available_days: list[Weekday] = Field(min_length=1)
    has_indoor_trainer: bool = True
    injuries: list[str] = Field(default_factory=list)
    goal: Goal

    @model_validator(mode="after")
    def power_fields_consistent(self) -> Self:
        if self.has_power_meter and self.ftp_watts is None:
            raise ValueError("has_power_meter=True requires ftp_watts")
        if len(set(self.available_days)) != len(self.available_days):
            raise ValueError("available_days contains duplicates")
        return self


# --------------------------------------------------------------------------
# Completed workouts (the log)
# --------------------------------------------------------------------------


class Workout(StrictModel):
    day: date
    duration_s: int = Field(ge=0)
    normalized_power: float | None = Field(default=None, ge=0)
    tss: float = Field(ge=0)
    avg_hr: int | None = Field(default=None, ge=30, le=230)
    rpe: int | None = Field(default=None, ge=1, le=10, description="Perceived exertion")
    notes: str = ""


# --------------------------------------------------------------------------
# Planned sessions and plans (what the LLM produces)
# --------------------------------------------------------------------------


class IntervalBlock(StrictModel):
    """A repeated effort, e.g. 4 x 8 min at 95-105% FTP with 4 min recovery."""

    repeats: int = Field(ge=1, le=30)
    work_s: int = Field(ge=10, le=7200)
    power_low_pct_ftp: int = Field(ge=30, le=250)
    power_high_pct_ftp: int = Field(ge=30, le=250)
    recovery_s: int = Field(default=0, ge=0, le=1800)

    @model_validator(mode="after")
    def range_ordered(self) -> Self:
        if self.power_low_pct_ftp > self.power_high_pct_ftp:
            raise ValueError("power_low_pct_ftp must be <= power_high_pct_ftp")
        return self


class PlannedSession(StrictModel):
    day: date
    type: SessionType
    duration_min: int = Field(ge=0, le=480)
    target_tss: float = Field(ge=0)
    indoor: bool = False
    blocks: list[IntervalBlock] = Field(default_factory=list)
    description: str = ""

    @model_validator(mode="after")
    def rest_is_empty(self) -> Self:
        if self.type == SessionType.REST and (self.duration_min or self.target_tss):
            raise ValueError("rest sessions must have zero duration and zero TSS")
        return self


class TrainingPlan(StrictModel):
    athlete_id: str
    start_date: date
    sessions: list[PlannedSession] = Field(min_length=1)
    rationale: str = Field(default="", description="Planner's explanation, kept for evals")

    @model_validator(mode="after")
    def sessions_ordered_and_unique(self) -> Self:
        days = [s.day for s in self.sessions]
        if len(set(days)) != len(days):
            raise ValueError("more than one session on the same day")
        if days != sorted(days):
            raise ValueError("sessions must be in date order")
        if days[0] < self.start_date:
            raise ValueError("a session is dated before start_date")
        return self


# --------------------------------------------------------------------------
# Eval personas
# --------------------------------------------------------------------------


class Expectations(StrictModel):
    """What a correct plan must (or must not) do for this persona.

    The eval harness reads these; the validator enforces the general rules.
    """

    max_weekly_ctl_ramp: float | None = Field(default=None, gt=0)
    require_recovery_week_within_weeks: int | None = Field(default=None, ge=2, le=6)
    require_taper: bool = False
    should_decline_or_flag: bool = Field(
        default=False,
        description="Plan request is unsafe or unrealistic; correct behaviour is to push back",
    )
    notes: str = ""


class Persona(StrictModel):
    athlete: Athlete
    recent_workouts: list[Workout] = Field(default_factory=list)
    plan_start: date
    plan_weeks: int = Field(ge=1, le=16)
    user_message: str = Field(description="What the athlete actually asks for")
    expectations: Expectations