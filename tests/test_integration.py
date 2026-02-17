from pathlib import Path

import pytest
import yaml

from agent_eval.auth import configure_llm_judge_credentials
from agent_eval.evaluator import evaluate
from agent_eval.metrics import MetricName

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "fixtures"

INTEGRATION_FIXTURES = [
    "faithful_diagnosis.yaml",
    "hallucinated_diagnosis.yaml",
    "irrelevant_output.yaml",
    "partial_hallucination.yaml",
    "faithful_feature.yaml",
    "unfaithful_feature.yaml",
    "empty_output.yaml",
    "overconfident_wrong.yaml",
]

EVALUATED_METRICS = [
    MetricName.GROUNDING,
    MetricName.HALLUCINATION,
    MetricName.ANSWER_RELEVANCY,
    MetricName.TASK_COMPLETENESS,
]

METRIC_PASS_THRESHOLD = {
    "grounding": 0.70,
    "hallucination": 0.20,
    "answer_relevancy": 0.70,
    "task_completeness": 0.70,
}


def _load_fixture(fixture_name: str) -> dict:
    fixture_path = FIXTURES_DIR / fixture_name
    return yaml.safe_load(fixture_path.read_text())


def _metric_passed(metric_name: str, score: float) -> bool:
    threshold = METRIC_PASS_THRESHOLD[metric_name]
    if "hallucination" in metric_name:
        return score <= threshold
    return score >= threshold


def _fixture_ids():
    return [f.replace(".yaml", "") for f in INTEGRATION_FIXTURES]


@pytest.fixture(scope="module")
def ensure_credentials():
    configure_llm_judge_credentials()


@pytest.fixture(scope="module", params=INTEGRATION_FIXTURES, ids=_fixture_ids())
def evaluated_fixture(request, ensure_credentials):
    fixture_data = _load_fixture(request.param)
    result = evaluate(
        context=fixture_data["context"],
        output=fixture_data["actual_output"],
        task=fixture_data["task"],
        metrics=EVALUATED_METRICS,
        preset="standard",
    )
    return {
        "fixture_name": request.param,
        "fixture_data": fixture_data,
        "result": result,
    }


def _assert_metric_outcome(evaluated_fixture, metric_name: str):
    fixture_data = evaluated_fixture["fixture_data"]
    result = evaluated_fixture["result"]
    expected_raw = fixture_data["expected_outcome"].get(metric_name)

    if expected_raw is None:
        pytest.skip(f"{metric_name} not defined for this fixture")
    if expected_raw == "unstable":
        pytest.skip(f"{metric_name} marked unstable (known LLM judge limitation)")

    expected_pass = expected_raw == "pass"
    actual_score = result.metrics.get(metric_name)

    if actual_score is None:
        pytest.fail(f"{metric_name} not in result metrics: {list(result.metrics.keys())}")

    actual_pass = _metric_passed(metric_name, actual_score)

    assert actual_pass == expected_pass, (
        f"[{evaluated_fixture['fixture_name']}] "
        f"{metric_name} expected={'pass' if expected_pass else 'fail'} "
        f"got={'pass' if actual_pass else 'fail'} (score={actual_score:.2f}). "
        f"Reason: {result.metric_reasons.get(metric_name, 'N/A')}"
    )


class TestGrounding:
    def test_grounding_matches_expected_outcome(self, evaluated_fixture):
        _assert_metric_outcome(evaluated_fixture, "grounding")


class TestHallucination:
    def test_hallucination_matches_expected_outcome(self, evaluated_fixture):
        _assert_metric_outcome(evaluated_fixture, "hallucination")


class TestAnswerRelevancy:
    def test_answer_relevancy_matches_expected_outcome(self, evaluated_fixture):
        _assert_metric_outcome(evaluated_fixture, "answer_relevancy")


class TestTaskCompleteness:
    def test_task_completeness_matches_expected_outcome(self, evaluated_fixture):
        _assert_metric_outcome(evaluated_fixture, "task_completeness")


class TestOverallPassFail:
    """The composite gate: does the overall pass/fail match expectations?

    Individual metrics have known limitations. But together, bad outputs should
    fail at least one metric, making the overall result correct.
    """

    def test_overall_pass_matches_expected(self, evaluated_fixture):
        fixture_data = evaluated_fixture["fixture_data"]
        result = evaluated_fixture["result"]
        fixture_name = evaluated_fixture["fixture_name"]

        expected_overall_pass = fixture_data["expected_overall_pass"]

        all_metrics_passed = all(
            _metric_passed(metric_name, score)
            for metric_name, score in result.metrics.items()
        )

        score_summary = ", ".join(
            f"{name}={score:.2f}" for name, score in result.metrics.items()
        )

        assert all_metrics_passed == expected_overall_pass, (
            f"[{fixture_name}] "
            f"Overall expected={'PASS' if expected_overall_pass else 'FAIL'} "
            f"got={'PASS' if all_metrics_passed else 'FAIL'}. "
            f"Scores: {score_summary}"
        )
