from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    HallucinationMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

DEFAULT_JUDGE_MODEL = "anthropic/claude-sonnet-4-20250514"


class MetricName(str, Enum):
    FAITHFULNESS = "faithfulness"
    HALLUCINATION = "hallucination"
    ANSWER_RELEVANCY = "answer_relevancy"
    CONTEXTUAL_RELEVANCY = "contextual_relevancy"
    GROUNDING = "grounding"
    TASK_COMPLETENESS = "task_completeness"


@dataclass
class MetricResult:
    name: MetricName
    score: float
    passed: bool
    threshold: float
    reason: str


def build_judge_model(model_name: str = DEFAULT_JUDGE_MODEL) -> DeepEvalBaseLLM:
    from deepeval.models.llms.litellm_model import LiteLLMModel
    return LiteLLMModel(model=model_name)


def _measure_and_build_result(metric, name: MetricName, threshold: float) -> MetricResult:
    return MetricResult(
        name=name,
        score=metric.score,
        passed=metric.is_successful(),
        threshold=threshold,
        reason=metric.reason or "",
    )


def measure_faithfulness(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    metric = FaithfulnessMetric(threshold=threshold, model=judge, include_reason=True)
    metric.measure(test_case)
    return _measure_and_build_result(metric, MetricName.FAITHFULNESS, threshold)


def measure_hallucination(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    metric = HallucinationMetric(threshold=threshold, model=judge, include_reason=True)
    metric.measure(test_case)
    return _measure_and_build_result(metric, MetricName.HALLUCINATION, threshold)


def measure_answer_relevancy(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    metric = AnswerRelevancyMetric(threshold=threshold, model=judge, include_reason=True)
    metric.measure(test_case)
    return _measure_and_build_result(metric, MetricName.ANSWER_RELEVANCY, threshold)


def measure_contextual_relevancy(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    metric = ContextualRelevancyMetric(threshold=threshold, model=judge, include_reason=True)
    metric.measure(test_case)
    return _measure_and_build_result(metric, MetricName.CONTEXTUAL_RELEVANCY, threshold)


def _extract_model_name_from_judge(judge: Optional[DeepEvalBaseLLM]) -> str:
    if judge:
        for attr in ("name", "model_name", "model"):
            value = getattr(judge, attr, None)
            if value:
                return value
    return DEFAULT_JUDGE_MODEL


def measure_grounding(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    from agent_eval.claim_grounding import measure_grounding as _measure

    model_name = _extract_model_name_from_judge(judge)

    context = test_case.retrieval_context or test_case.context or []
    result = _measure(
        output=test_case.actual_output,
        context=context,
        threshold=threshold,
        model=model_name,
    )
    return MetricResult(
        name=MetricName.GROUNDING,
        score=result.score,
        passed=result.passed,
        threshold=threshold,
        reason=result.reason,
    )


def measure_task_completeness(test_case: LLMTestCase, threshold: float, judge: Optional[DeepEvalBaseLLM] = None) -> MetricResult:
    from agent_eval.task_completeness import measure_task_completeness as _measure

    model_name = _extract_model_name_from_judge(judge)

    result = _measure(
        task=test_case.input,
        output=test_case.actual_output,
        threshold=threshold,
        model=model_name,
    )
    return MetricResult(
        name=MetricName.TASK_COMPLETENESS,
        score=result.score,
        passed=result.passed,
        threshold=threshold,
        reason=result.reason,
    )


METRIC_MEASURE_DISPATCH: dict[MetricName, Callable] = {
    MetricName.FAITHFULNESS: measure_faithfulness,
    MetricName.HALLUCINATION: measure_hallucination,
    MetricName.ANSWER_RELEVANCY: measure_answer_relevancy,
    MetricName.CONTEXTUAL_RELEVANCY: measure_contextual_relevancy,
    MetricName.GROUNDING: measure_grounding,
    MetricName.TASK_COMPLETENESS: measure_task_completeness,
}

DEFAULT_METRICS_FOR_EVALUATION: list[MetricName] = [
    MetricName.GROUNDING,
    MetricName.HALLUCINATION,
    MetricName.ANSWER_RELEVANCY,
    MetricName.TASK_COMPLETENESS,
]
