"""Run one persona through the planner.

Examples:
    uv run python scripts/run_persona.py evals/personas/masters_time_crunched.json --dry-run
    uv run python scripts/run_persona.py evals/personas/masters_time_crunched.json --mode baseline
    uv run python scripts/run_persona.py evals/personas/masters_time_crunched.json \
        --mode validated --provider openai --model <model-name> --out plan.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cycling_coach.models import Persona
from cycling_coach.planner import generate_plan
from cycling_coach.prompts import build_system_prompt, build_user_prompt
from cycling_coach.validator import DEFAULT_CONFIG, fitness_at_plan_start

# mode -> (include_rules, max_retries); retries are filled in from --retries
MODES = {
    "baseline": (False, False),
    "rules_only": (True, False),
    "retry_only": (False, True),
    "validated": (True, True),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("persona", type=Path)
    parser.add_argument("--mode", choices=MODES, default="validated")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--model", default=None, help="model name (provider default if omitted)")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None, help="write the plan JSON here")
    parser.add_argument("--dry-run", action="store_true", help="print the prompt; no API call")
    args = parser.parse_args()

    persona = Persona.model_validate_json(args.persona.read_text())
    include_rules, uses_retries = MODES[args.mode]

    if args.dry_run:
        fitness = (
            fitness_at_plan_start(persona.athlete, persona.recent_workouts, persona.plan_start)
            if include_rules
            else None
        )
        print(f"(system prompt: {len(build_system_prompt())} chars, includes the plan JSON schema)")
        print("=== USER PROMPT ===\n")
        print(build_user_prompt(persona, config=DEFAULT_CONFIG if include_rules else None, fitness=fitness))
        return

    if args.provider == "anthropic":
        from cycling_coach.llm import AnthropicClient

        client = AnthropicClient(**({"model": args.model} if args.model else {}))
    else:
        from cycling_coach.llm import OpenAIClient

        if not args.model:
            parser.error("--model is required for --provider openai")
        client = OpenAIClient(model=args.model)

    result = generate_plan(
        client,
        persona,
        include_rules=include_rules,
        max_retries=args.retries if uses_retries else 0,
        mode=args.mode,
    )

    print(f"mode={result.mode} model={result.model}")
    print(f"valid={result.valid} first_pass_valid={result.first_pass_valid} attempts={result.n_attempts}")
    print(f"tokens in/out={result.input_tokens}/{result.output_tokens} latency={result.latency_s:.1f}s")
    for a in result.attempts:
        status = "parse error" if not a.parsed else (", ".join(a.error_rules) or "ok")
        print(f"  attempt {a.number}: {status}")
    for v in result.violations:
        print(f"  [{v.severity.value}] {v.rule_id}: {v.message}")

    if args.out and result.plan is not None:
        args.out.write_text(result.plan.model_dump_json(indent=2))
        print(f"plan written to {args.out}")


if __name__ == "__main__":
    main()