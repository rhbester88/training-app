"""Plan generation: an LLM proposes, the rule engine verifies.

One loop implements every variant, so evals compare like with like:

    baseline       include_rules=False, max_retries=0   (naive single prompt)
    rules_only     include_rules=True,  max_retries=0   (ablation: prompt rules only)
    retry_only     include_rules=False, max_retries=N   (ablation: feedback loop only)
    validated      include_rules=True,  max_retries=N   (the full pipeline)

Every variant records what happened on each attempt, because "how often is the
first draft valid, and how many retries did it take" is a headline eval metric.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .llm import LLMClient
from ..models import Persona, TrainingPlan
from .prompts import build_system_prompt, build_user_prompt
from .validator import (
    DEFAULT_CONFIG,
    RuleConfig,
    Severity,
    Violation,
    fitness_at_plan_start,
    format_violations_for_llm,
    is_valid,
    validate_plan,
)

MAX_ERROR_CHARS = 800


@dataclass
class AttemptRecord:
    number: int
    parsed: bool
    error_rules: list[str]
    warning_rules: list[str]
    parse_error: str | None
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def valid(self) -> bool:
        return self.parsed and not self.error_rules


@dataclass
class PlanResult:
    mode: str
    model: str
    plan: TrainingPlan | None  # last plan that parsed, even if it still has errors
    violations: list[Violation]  # violations of that plan
    attempts: list[AttemptRecord] = field(default_factory=list)
    final_text: str = ""

    @property
    def n_attempts(self) -> int:
        return len(self.attempts)

    @property
    def valid(self) -> bool:
        """True if the final attempt produced a plan with no rule errors."""
        return bool(self.attempts) and self.attempts[-1].valid

    @property
    def first_pass_valid(self) -> bool:
        return bool(self.attempts) and self.attempts[0].valid

    @property
    def retries(self) -> int:
        return max(0, self.n_attempts - 1)

    @property
    def input_tokens(self) -> int:
        return sum(a.input_tokens for a in self.attempts)

    @property
    def output_tokens(self) -> int:
        return sum(a.output_tokens for a in self.attempts)

    @property
    def latency_s(self) -> float:
        return sum(a.latency_s for a in self.attempts)


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply, tolerating fences and stray prose."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the response")
    return text[start : end + 1]


def parse_plan(text: str) -> TrainingPlan:
    """Parse a model reply into a TrainingPlan. Raises ValueError on any failure."""
    return TrainingPlan.model_validate_json(extract_json(text))


def _short(message: str) -> str:
    message = " ".join(message.split())
    return message if len(message) <= MAX_ERROR_CHARS else message[:MAX_ERROR_CHARS] + " ..."


# --------------------------------------------------------------------------
# Generation loop
# --------------------------------------------------------------------------


def generate_plan(
    client: LLMClient,
    persona: Persona,
    *,
    include_rules: bool,
    max_retries: int,
    config: RuleConfig = DEFAULT_CONFIG,
    mode: str | None = None,
) -> PlanResult:
    """Generate a plan, validate it, and retry with feedback up to ``max_retries`` times.

    Every plan is validated, even in baseline mode, so results can be scored. Only
    the retry loop uses the validator's output to change what the model sees.
    """
    athlete = persona.athlete
    history = persona.recent_workouts

    fitness = (
        fitness_at_plan_start(athlete, history, persona.plan_start) if include_rules else None
    )
    system = build_system_prompt()
    user = build_user_prompt(
        persona, config=config if include_rules else None, fitness=fitness
    )
    messages = [{"role": "user", "content": user}]

    result = PlanResult(
        mode=mode or ("validated" if include_rules and max_retries else "baseline"),
        model=getattr(client, "model", ""),
        plan=None,
        violations=[],
    )

    for number in range(1, max_retries + 2):
        response = client.complete(system, messages)
        result.final_text = response.text

        parsed: TrainingPlan | None = None
        parse_error: str | None = None
        try:
            parsed = parse_plan(response.text)
        except ValueError as exc:  # covers JSON and pydantic validation errors
            parse_error = _short(str(exc))

        feedback: str
        if parsed is not None:
            result.plan = parsed
            result.violations = validate_plan(
                athlete, parsed, history, plan_weeks=persona.plan_weeks, config=config
            )
            feedback = format_violations_for_llm(result.violations)
            error_rules = [v.rule_id for v in result.violations if v.severity == Severity.ERROR]
            warning_rules = [
                v.rule_id for v in result.violations if v.severity == Severity.WARNING
            ]
        else:
            feedback = (
                f"Your response could not be parsed as a valid plan: {parse_error}\n"
                "Return only a single JSON object that matches the schema."
            )
            error_rules, warning_rules = [], []

        result.attempts.append(
            AttemptRecord(
                number=number,
                parsed=parsed is not None,
                error_rules=error_rules,
                warning_rules=warning_rules,
                parse_error=parse_error,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_s=response.latency_s,
            )
        )

        if parsed is not None and is_valid(result.violations):
            break
        if number > max_retries:
            break
        messages.append({"role": "assistant", "content": response.text})
        messages.append({"role": "user", "content": feedback})

    return result


def generate_baseline(client: LLMClient, persona: Persona, **kw) -> PlanResult:
    """Naive single prompt: no rules in the prompt, no retries."""
    return generate_plan(
        client, persona, include_rules=False, max_retries=0, mode="baseline", **kw
    )


def generate_validated(
    client: LLMClient, persona: Persona, *, max_retries: int = 2, **kw
) -> PlanResult:
    """Full pipeline: rules and computed fitness in the prompt, plus the retry loop."""
    return generate_plan(
        client, persona, include_rules=True, max_retries=max_retries, mode="validated", **kw
    )