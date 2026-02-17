from dataclasses import dataclass, field
from datetime import datetime, timezone

from deepeval.test_case import LLMTestCase

from agent_eval.auth import configure_llm_judge_credentials
from agent_eval.metrics import (
    DEFAULT_METRICS_FOR_EVALUATION,
    METRIC_MEASURE_DISPATCH,
    MetricName,
    MetricResult,
    build_judge_model,
)
from agent_eval.thresholds import ThresholdConfig


@dataclass
class EvaluationResult:
    task: str
    metrics: dict[str, float]
    metric_reasons: dict[str, str]
    passed: bool
    threshold_used: dict[str, float]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


def evaluate(
    context: list[str],
    output: str,
    task: str,
    expected_output: str | None = None,
    thresholds: dict[str, float] | None = None,
    preset: str | None = None,
    metrics: list[MetricName] | None = None,
    judge_model: str | None = None,
) -> EvaluationResult:
    threshold_config = _resolve_threshold_config(thresholds, preset)
    active_metrics = metrics or DEFAULT_METRICS_FOR_EVALUATION

    configure_llm_judge_credentials()
    judge = build_judge_model(judge_model) if judge_model else build_judge_model()

    test_case = _build_test_case(
        task=task,
        output=output,
        context=context,
        expected_output=expected_output,
    )

    metric_results = [
        _run_single_metric(metric_name, test_case, threshold_config, judge)
        for metric_name in active_metrics
    ]

    return EvaluationResult(
        task=task,
        metrics={r.name.value: r.score for r in metric_results},
        metric_reasons={r.name.value: r.reason for r in metric_results},
        passed=all(r.passed for r in metric_results),
        threshold_used={r.name.value: r.threshold for r in metric_results},
    )


def _resolve_threshold_config(
    thresholds: dict[str, float] | None,
    preset: str | None,
) -> ThresholdConfig:
    if thresholds is not None:
        return ThresholdConfig.from_dict(thresholds)
    if preset is not None:
        return ThresholdConfig.from_preset_name(preset)
    return ThresholdConfig.standard()


def _build_test_case(
    task: str,
    output: str,
    context: list[str],
    expected_output: str | None,
) -> LLMTestCase:
    return LLMTestCase(
        input=task,
        actual_output=output,
        retrieval_context=context,
        context=context,
        expected_output=expected_output,
    )


def _run_single_metric(
    metric_name: MetricName,
    test_case: LLMTestCase,
    threshold_config: ThresholdConfig,
    judge,
) -> MetricResult:
    threshold = threshold_config.get(metric_name.value)
    measure_function = METRIC_MEASURE_DISPATCH[metric_name]
    return measure_function(test_case, threshold, judge)
