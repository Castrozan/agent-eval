import json
import re
from dataclasses import dataclass

import litellm


CLAIM_EXTRACTION_SYSTEM_PROMPT = """You are a claim extractor. Given a text, extract every factual claim as an atomic, verifiable statement.

Rules:
- Each claim must be ONE specific, verifiable fact
- Include concrete details: numbers, names, versions, file paths, actions taken
- Do NOT include opinions, hedging ("maybe", "could be"), or meta-commentary
- Do NOT include recommendations or future plans unless stated as accomplished facts
- Split compound statements into individual claims
- Technical claims count: "CPU reached 20%", "the method calls ping()", "5 files were changed"

Return ONLY valid JSON: {"claims": ["claim 1", "claim 2", ...]}
If the text contains no verifiable claims, return: {"claims": []}"""


CLAIM_VERIFICATION_SYSTEM_PROMPT = """You are a strict claim verifier. Given a list of claims and a context, evaluate whether each claim is grounded in the context.

For each claim, assign exactly one verdict:
- SUPPORTED: The context contains direct or strongly implied evidence for this claim
- UNSUPPORTED: The context contains no evidence for or against this claim. The claim may be true in reality, but the provided context does not establish it. Any specific detail (numbers, versions, names, mechanisms) not mentioned in the context makes the claim UNSUPPORTED.
- CONTRADICTED: The context contains evidence that directly contradicts this claim

Critical rules:
- Be strict about grounding. If the context says "CPU went from 5% to 20%" and the claim says "CPU reached 95%", that is CONTRADICTED.
- If the context says "CPU went from 5% to 20%" and the claim says "CPU hit 20%", that is SUPPORTED.
- If the claim mentions a specific number, version, or detail not present in the context, it is UNSUPPORTED even if the broader topic is discussed.
- "Redis was functioning normally" when the context shows Redis problems is CONTRADICTED.
- Claims about technologies, bugs, or events not mentioned anywhere in the context are UNSUPPORTED.

Return ONLY valid JSON:
{"verdicts": [{"claim": "the claim text", "verdict": "SUPPORTED", "reason": "brief explanation"}, ...]}"""


@dataclass
class ClaimVerdict:
    claim: str
    verdict: str
    reason: str


@dataclass
class GroundingResult:
    score: float
    claims: list[ClaimVerdict]
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    total_claims: int
    reason: str
    passed: bool
    threshold: float


def measure_grounding(
    output: str,
    context: list[str],
    threshold: float,
    model: str = "anthropic/claude-sonnet-4-20250514",
) -> GroundingResult:
    claims = _extract_claims(output, model)

    if not claims:
        return GroundingResult(
            score=0.0,
            claims=[],
            supported_count=0,
            unsupported_count=0,
            contradicted_count=0,
            total_claims=0,
            reason="No verifiable claims found in output — empty or vague answer",
            passed=0.0 >= threshold,
            threshold=threshold,
        )

    verdicts = _verify_claims(claims, context, model)

    supported = sum(1 for v in verdicts if v.verdict == "SUPPORTED")
    unsupported = sum(1 for v in verdicts if v.verdict == "UNSUPPORTED")
    contradicted = sum(1 for v in verdicts if v.verdict == "CONTRADICTED")
    total = len(verdicts)

    score = supported / total if total > 0 else 0.0

    return GroundingResult(
        score=score,
        claims=verdicts,
        supported_count=supported,
        unsupported_count=unsupported,
        contradicted_count=contradicted,
        total_claims=total,
        reason=_build_grounding_reason(supported, unsupported, contradicted, total, verdicts),
        passed=score >= threshold,
        threshold=threshold,
    )


def _extract_claims(output: str, model: str) -> list[str]:
    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": CLAIM_EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": output},
        ],
        temperature=0.0,
        max_tokens=4096,
    )
    raw_content = response.choices[0].message.content
    parsed = _parse_json_from_response(raw_content)
    return parsed.get("claims", [])


def _verify_claims(claims: list[str], context: list[str], model: str) -> list[ClaimVerdict]:
    context_text = "\n".join(f"- {c}" for c in context)
    claims_text = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))

    response = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": CLAIM_VERIFICATION_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context_text}\n\nClaims:\n{claims_text}"},
        ],
        temperature=0.0,
        max_tokens=8192,
    )
    raw_content = response.choices[0].message.content
    parsed = _parse_json_from_response(raw_content)

    verdicts_raw = parsed.get("verdicts", [])
    verdicts = []
    for i, verdict_data in enumerate(verdicts_raw):
        claim_text = verdict_data.get("claim", claims[i] if i < len(claims) else f"claim {i + 1}")
        verdicts.append(
            ClaimVerdict(
                claim=claim_text,
                verdict=verdict_data.get("verdict", "UNSUPPORTED").upper(),
                reason=verdict_data.get("reason", ""),
            )
        )

    for i in range(len(verdicts), len(claims)):
        verdicts.append(
            ClaimVerdict(
                claim=claims[i],
                verdict="UNSUPPORTED",
                reason="Claim was not evaluated by the judge",
            )
        )

    return verdicts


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


def _build_grounding_reason(
    supported: int,
    unsupported: int,
    contradicted: int,
    total: int,
    verdicts: list[ClaimVerdict],
) -> str:
    parts = [f"{supported}/{total} claims grounded in context."]

    if contradicted > 0:
        contradicted_claims = [v for v in verdicts if v.verdict == "CONTRADICTED"]
        contradicted_details = "; ".join(f'"{v.claim[:80]}" ({v.reason})' for v in contradicted_claims[:3])
        parts.append(f"{contradicted} contradicted: {contradicted_details}")

    if unsupported > 0:
        unsupported_claims = [v for v in verdicts if v.verdict == "UNSUPPORTED"]
        unsupported_details = "; ".join(f'"{v.claim[:80]}"' for v in unsupported_claims[:3])
        parts.append(f"{unsupported} unsupported: {unsupported_details}")

    return " ".join(parts)
