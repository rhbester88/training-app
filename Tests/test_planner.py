import json
from datetime import date, timedelta

import pytest

from cycling_coach.llm import ScriptedClient
from cycling_coach.metrics import performance_management_chart, weekly_tss_for_ctl_change
from cycling_coach.models import (
    Athlete,
    Expectations,
    Experience,
    Goal,
    GoalType,
    Persona,
    Weekday,
    Workout,
)
from cycling_coach.planner import (
    extract_json,
    generate_baseline,
    generate_plan,
    generate_validated,
    parse_plan,
)
from cycling_coach.validator import fitness_at_plan_start

START = date(2026, 12, 7)  # a Monday
SECRET = "SECRET-EXPECTATION-NOTE"


# --- helpers -----------------------------------------------------------------


def make_persona() -> Persona:
    athlete = Athlete(
        id="a1",
        experience=Experience.INTERMEDIATE,
        age=40,
        ftp_watts=250,
        has_power_meter=True,
        current_ctl=40.0,
        weekly_hours_available=10,
        available_days=list(Weekday),
        goal=Goal(type=GoalType.RAISE_FTP, description="get faster"),
    )
    return Persona(
        athlete=athlete,
        recent_workouts=[],
        plan_start=START,
        plan_weeks=4,
        user_message="Please make me faster.",
        expectations=Expectations(notes=SECRET),
    )


def session_dict(offset: int, stype: str, minutes: int, tss: float) -> dict:
    return {
        "day": (START + timedelta(days=offset)).isoformat(),
        "type": stype,
        "duration_min": minutes,
        "target_tss": tss,
    }


def week_sessions(week: int, scale: float = 1.0) -> list[dict]:
    o = 7 * (week - 1)
    return [
        session_dict(o + 1, "endurance", int(60 * scale), 50 * scale),
        session_dict(o + 3, "sweet_spot", int(60 * scale), 70 * scale),
        session_dict(o + 5, "long_ride", int(150 * scale), 120 * scale),
        session_dict(o + 6, "recovery", int(45 * scale), 25 * scale),
    ]


def plan_json(sessions: list[dict]) -> str:
    return json.dumps(
        {
            "athlete_id": "a1",
            "start_date": START.isoformat(),
            "sessions": sessions,
            "rationale": "test",
        }
    )


def good_plan() -> str:
    sessions = week_sessions(1) + week_sessions(2) + week_sessions(3) + week_sessions(4, 0.6)
    return plan_json(sessions)


def bad_plan() -> str:
    """Week 1 has back-to-back hard days: violates intensity.hard_spacing."""
    week1 = [
        session_dict(1, "vo2max", 60, 80),
        session_dict(2, "threshold", 60, 75),
        session_dict(5, "long_ride", 150, 120),
        session_dict(6, "recovery", 45, 25),
    ]
    return plan_json(week1 + week_sessions(2) + week_sessions(3) + week_sessions(4, 0.6))


# --- parsing -----------------------------------------------------------------


def test_extract_json_ignores_fences_and_prose():
    text = 'Here is your plan:\n```json\n{"a": 1}\n```\nEnjoy!'
    assert json.loads(extract_json(text)) == {"a": 1}


def test_extract_json_without_object_raises():
    with pytest.raises(ValueError):
        extract_json("no braces here")


def test_parse_plan_accepts_fenced_json():
    plan = parse_plan("```json\n" + good_plan() + "\n```")
    assert plan.athlete_id == "a1"
    assert len(plan.sessions) == 16


def test_parse_plan_rejects_unknown_session_type():
    with pytest.raises(ValueError):
        parse_plan(plan_json([session_dict(1, "super_hard", 60, 50)]))


# --- generation loop ---------------------------------------------------------


def test_valid_first_attempt_needs_no_retry():
    client = ScriptedClient([good_plan()])
    result = generate_validated(client, make_persona())
    assert result.valid and result.first_pass_valid
    assert result.n_attempts == 1 and result.retries == 0
    assert len(client.calls) == 1


def test_retry_feeds_violations_back_and_recovers():
    client = ScriptedClient([bad_plan(), good_plan()])
    result = generate_validated(client, make_persona(), max_retries=2)

    assert result.valid
    assert not result.first_pass_valid
    assert result.n_attempts == 2
    assert "intensity.hard_spacing" in result.attempts[0].error_rules

    # The second call must include the first answer and the rule feedback.
    _, second_messages = client.calls[1]
    assert [m["role"] for m in second_messages] == ["user", "assistant", "user"]
    assert "[intensity.hard_spacing]" in second_messages[-1]["content"]


def test_unparseable_reply_triggers_retry_with_parse_feedback():
    client = ScriptedClient(["Sorry, I cannot do that.", good_plan()])
    result = generate_validated(client, make_persona())

    assert result.valid
    assert result.attempts[0].parsed is False
    assert result.attempts[0].parse_error
    assert "could not be parsed" in client.calls[1][1][-1]["content"]


def test_gives_up_after_max_retries_but_keeps_last_plan():
    client = ScriptedClient([bad_plan()] * 3)
    result = generate_validated(client, make_persona(), max_retries=2)

    assert not result.valid
    assert result.n_attempts == 3
    assert result.plan is not None
    assert result.violations


def test_baseline_never_retries():
    client = ScriptedClient([bad_plan(), good_plan()])
    result = generate_baseline(client, make_persona())

    assert result.n_attempts == 1
    assert not result.valid
    assert len(client.calls) == 1
    assert result.mode == "baseline"


def test_ablation_flags_are_independent():
    persona = make_persona()
    rules_only = ScriptedClient([bad_plan()])
    generate_plan(rules_only, persona, include_rules=True, max_retries=0)
    assert "HARD RULES" in rules_only.calls[0][1][0]["content"]

    retry_only = ScriptedClient([bad_plan(), good_plan()])
    result = generate_plan(retry_only, persona, include_rules=False, max_retries=1)
    assert "HARD RULES" not in retry_only.calls[0][1][0]["content"]
    assert result.valid


# --- prompts -----------------------------------------------------------------


def test_expectations_never_reach_the_prompt():
    client = ScriptedClient([good_plan()])
    generate_validated(client, make_persona())
    system, messages = client.calls[0]
    assert SECRET not in system
    assert all(SECRET not in m["content"] for m in messages)


def test_baseline_prompt_has_athlete_data_but_no_rules():
    client = ScriptedClient([good_plan()])
    generate_baseline(client, make_persona())
    prompt = client.calls[0][1][0]["content"]
    assert "id: a1" in prompt
    assert "Please make me faster." in prompt
    assert "HARD RULES" not in prompt
    assert "ESTIMATED FITNESS" not in prompt


def test_validated_prompt_states_the_athlete_specific_numbers():
    client = ScriptedClient([good_plan()])
    generate_validated(client, make_persona())
    prompt = client.calls[0][1][0]["content"]
    assert "HARD RULES" in prompt
    assert "at most 5 points per week" in prompt
    assert "CTL 40.0" in prompt


# --- result accounting -------------------------------------------------------


def test_token_and_latency_totals_sum_across_attempts():
    client = ScriptedClient([bad_plan(), good_plan()])
    result = generate_validated(client, make_persona())
    assert result.input_tokens == 200
    assert result.output_tokens == sum(a.output_tokens for a in result.attempts)
    assert result.latency_s == pytest.approx(0.02)


# --- deterministic helpers added for the planner -----------------------------


def test_weekly_tss_budget_produces_the_requested_ctl_change():
    weekly = weekly_tss_for_ctl_change(ctl_start=40, ctl_change=5)
    series = performance_management_chart([weekly / 7] * 7, initial_ctl=40, initial_atl=40)
    assert series[-1].ctl - 40 == pytest.approx(5, abs=1e-6)


def test_zero_change_budget_holds_ctl_flat():
    weekly = weekly_tss_for_ctl_change(ctl_start=50, ctl_change=0)
    assert weekly == pytest.approx(7 * 50)


def test_fitness_without_log_is_the_stated_ctl():
    athlete = make_persona().athlete
    assert fitness_at_plan_start(athlete, [], START) == (40.0, 40.0)


def test_fitness_decays_over_a_gap_in_the_log():
    athlete = make_persona().athlete
    log = [Workout(day=START - timedelta(days=15), duration_s=3600, tss=60)]
    ctl, atl = fitness_at_plan_start(athlete, log, START)
    assert ctl < 40.0  # two weeks with almost no load
    assert atl < ctl  # fatigue decays faster than fitness