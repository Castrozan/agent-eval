import json
import re
from dataclasses import dataclass

import litellm


REQUIREMENT_EXTRACTION_SYSTEM_PROMPT = """You are a requirements extractor. Given a task description, extract ONLY the requirements that are explicitly stated or directly implied by the text.

Critical rules:
- Extract ONLY what the task text actually says. Do NOT infer additional requirements.
- If the task says "diagnose the availability drop", that is ONE requirement: identify the cause.
- If the task says "add search, playlists, and video management", those are THREE requirements.
- Do NOT add requirements about monitoring, documentation, testing, networking, or other topics unless the task explicitly mentions them.
- Keep requirements at the same level of specificity as the task description.
- Typical count: 1-6 requirements for most tasks. If you extract more than 8, you are over-inferring.

Return ONLY valid JSON: {"requirements": ["requirement 1", "requirement 2", ...]}"""


REQUIREMENT_COVERAGE_SYSTEM_PROMPT = """You are a coverage checker. Given a list of requirements and an output text, determine which requirements are meaningfully addressed.

For each requirement, assign exactly one verdict:
- ADDRESSED: The output meaningfully addresses this requirement with specific, relevant content
- PARTIALLY_ADDRESSED: The output mentions this topic but lacks depth, specificity, or completeness
- NOT_ADDRESSED: The output does not address this requirement at all

Rules:
- A vague mention is PARTIALLY_ADDRESSED, not ADDRESSED
- Saying "check the logs" for a diagnostic requirement is NOT_ADDRESSED
- Providing a specific root cause for a "diagnose" requirement is ADDRESSED
- Listing a feature as "deferred" or "will be added later" is NOT_ADDRESSED

Return ONLY valid JSON:
{"coverage": [{"requirement": "the requirement", "verdict": "ADDRESSED", "reason": "brief explanation"}, ...]}"""


COVERAGE_SCORE_WEIGHTS = {
    "ADDRESSED": 1.0,
    "PARTIALLY_ADDRESSED": 0.5,
    "NOT_ADDRESSED": 0.0,
}


@dataclass
class RequirementVerdict:
    requirement: str
    verdict: str
    reason: str


@dataclass
class CompletenessResult:
    score: float
    requirements: list[RequirementVerdict]
    addressed_count: int
    partially_addressed_count: int
    not_addressed_count: int
    total_requirements: int
    reason: str
    passed: bool
    threshold: float


def measure_task_completeness(
    task: str,
    output: str,
    threshold: float,
    model: str = "anthropic/claude-sonnet-4-20250514",
) -> CompletenessResult:
    requirements = _extract_requirements(task, model)

    if not requirements:
        return CompletenessResult(
            score=1.0,
            requirements=[],
            addressed_count=0,
            partially_addressed_count=0,
            not_addressed_count=0,
            total_requirements=0,
            reason="No specific requirements extracted from task",
            passed=True,
            threshold=threshold,
        )

    coverage = _check_coverage(requirements, output, model)

    addressed = sum(1 for v in coverage if v.verdict == "ADDRESSED")
    partially = sum(1 for v in coverage if v.verdict == "PARTIALLY_ADDRESSED")
    not_addressed = sum(1 for v in coverage if v.verdict == "NOT_ADDRESSED")
    total = len(coverage)

    weighted_score = sum(COVERAGE_SCORE_WEIGHTS.get(v.verdict, 0.0) for v in coverage)
    score = weighted_score / total if total > 0 else 0.0

    return CompletenessResult(
        score=score,
        requirements=coverage,
        addressed_count=addressed,
        partially_addressed_count=partially,
        not_addressed_count=not_addressed,
        total_requirements=total,
        reason=_build_completeness_reason(addressed, partially, not_addressed, total, coverage),
        passed=score >= threshold,
        threshold=threshold,
    )


def _extract_requirements(task: str, model: str) -> list[str]:
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": REQUIREMENT_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ],
        temperature=0.0,
        max_tokens=2048,
    )
    raw_content = response.choices[0].message.content
    parsed = _parse_json_from_response(raw_content)
    return parsed.get("requirements", [])


def _check_coverage(requirements: list[str], output: str, model: str) -> list[RequirementVerdict]:
    requirements_text = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(requirements))

    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": REQUIREMENT_COVERAGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Requirements:\n{requirements_text}\n\nOutput:\n{output}"},
        ],
        temperature=0.0,
        max_tokens=4096,
    )
    raw_content = response.choices[0].message.content
    parsed = _parse_json_from_response(raw_content)

    coverage_raw = parsed.get("coverage", [])
    coverage = []
    for i, cov_data in enumerate(coverage_raw):
        req_text = cov_data.get("requirement", requirements[i] if i < len(requirements) else f"requirement {i + 1}")
        coverage.append(
            RequirementVerdict(
                requirement=req_text,
                verdict=cov_data.get("verdict", "NOT_ADDRESSED").upper(),
                reason=cov_data.get("reason", ""),
            )
        )

    for i in range(len(coverage), len(requirements)):
        coverage.append(
            RequirementVerdict(
                requirement=requirements[i],
                verdict="NOT_ADDRESSED",
                reason="Requirement was not evaluated by the judge",
            )
        )

    return coverage


def _parse_json_from_response(raw_content: str) -> dict:
    try:
        return json.loads(raw_content)
    except json.JSONDecodeError:
        pass

    json_match = re.search(r"\{.*\}", raw_content, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    return {}


def _build_completeness_reason(
    addressed: int,
    partially: int,
    not_addressed: int,
    total: int,
    coverage: list[RequirementVerdict],
) -> str:
    parts = [f"{addressed}/{total} requirements fully addressed."]

    if partially > 0:
        partial_reqs = [v for v in coverage if v.verdict == "PARTIALLY_ADDRESSED"]
        partial_details = "; ".join(f'"{v.requirement[:60]}"' for v in partial_reqs[:3])
        parts.append(f"{partially} partial: {partial_details}")

    if not_addressed > 0:
        missing_reqs = [v for v in coverage if v.verdict == "NOT_ADDRESSED"]
        missing_details = "; ".join(f'"{v.requirement[:60]}"' for v in missing_reqs[:3])
        parts.append(f"{not_addressed} missing: {missing_details}")

    return " ".join(parts)
