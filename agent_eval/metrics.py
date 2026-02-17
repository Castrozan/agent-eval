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


METRIC_MEASURE_DISPATCH: dict[MetricName, Callable] = {
    MetricName.FAITHFULNESS: measure_faithfulness,
    MetricName.HALLUCINATION: measure_hallucination,
    MetricName.ANSWER_RELEVANCY: measure_answer_relevancy,
    MetricName.CONTEXTUAL_RELEVANCY: measure_contextual_relevancy,
}

DEFAULT_METRICS_FOR_EVALUATION: list[MetricName] = [
    MetricName.FAITHFULNESS,
    MetricName.HALLUCINATION,
    MetricName.ANSWER_RELEVANCY,
    MetricName.CONTEXTUAL_RELEVANCY,
]
