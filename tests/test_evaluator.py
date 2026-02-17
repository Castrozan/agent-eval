from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from agent_eval.evaluator import EvaluationResult, _build_test_case, evaluate
from agent_eval.metrics import MetricName, MetricResult
from agent_eval.reporter import (
    format_evaluation_result_as_table,
    format_history_trend_as_table,
    format_run_report_as_table,
    serialize_result_to_json,
)
from agent_eval.store import ScoreStore
from agent_eval.thresholds import ThresholdConfig


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_metric_result(name: MetricName, score: float, threshold: float) -> MetricResult:
    if name == MetricName.HALLUCINATION:
        passed = score <= threshold
    else:
        passed = score >= threshold
    return MetricResult(name=name, score=score, passed=passed, threshold=threshold, reason=f"mock {name.value}")


# --- ThresholdConfig ---

def test_threshold_config_loads_standard_preset():
    config = ThresholdConfig.from_preset_name("standard")
    assert config.get("faithfulness") == 0.85
    assert config.get("hallucination") == 0.15
    assert config.get("answer_relevancy") == 0.80


def test_threshold_config_loads_strict_preset():
    config = ThresholdConfig.from_preset_name("strict")
    assert config.get("faithfulness") == 0.95
    assert config.get("hallucination") == 0.05


def test_threshold_config_loads_permissive_preset():
    config = ThresholdConfig.from_preset_name("permissive")
    assert config.get("faithfulness") == 0.70
    assert config.get("hallucination") == 0.30


def test_threshold_config_raises_for_unknown_preset():
    with pytest.raises(ValueError, match="not found"):
        ThresholdConfig.from_preset_name("nonexistent_preset")


def test_threshold_config_falls_back_to_default_for_unknown_metric():
    config = ThresholdConfig.from_dict({"faithfulness": 0.85})
    assert config.get("totally_unknown_metric") == 0.80


def test_threshold_config_set_and_retrieve():
    config = ThresholdConfig.from_dict({})
    config.set("faithfulness", 0.99)
    assert config.get("faithfulness") == 0.99


def test_threshold_config_from_dict():
    config = ThresholdConfig.from_dict({"faithfulness": 0.77, "hallucination": 0.22})
    assert config.get("faithfulness") == 0.77


def test_threshold_config_saves_and_reloads_yaml(tmp_path):
    config = ThresholdConfig.from_dict({"faithfulness": 0.91})
    output_path = tmp_path / "custom.yaml"
    config.save_to_yaml_file(output_path)
    reloaded = ThresholdConfig.from_yaml_file(output_path)
    assert reloaded.get("faithfulness") == 0.91


def test_threshold_config_lists_available_presets():
    config = ThresholdConfig.standard()
    presets = config.list_available_presets()
    assert "standard" in presets
    assert "strict" in presets
    assert "permissive" in presets


# --- build_test_case ---

def test_build_test_case_sets_all_fields():
    test_case = _build_test_case(
        task="Diagnose the issue",
        output="Memory leak in OAuth cache",
        context=["OOMKilled log", "memory spike"],
        expected_output="OOM from cache",
    )
    assert test_case.input == "Diagnose the issue"
    assert test_case.actual_output == "Memory leak in OAuth cache"
    assert test_case.retrieval_context == ["OOMKilled log", "memory spike"]
    assert test_case.expected_output == "OOM from cache"


def test_build_test_case_without_expected_output():
    test_case = _build_test_case(
        task="Summarize the logs",
        output="No critical errors found",
        context=["log line 1"],
        expected_output=None,
    )
    assert test_case.expected_output is None


# --- evaluate() ---

@patch("agent_eval.evaluator.configure_llm_judge_credentials")
@patch("agent_eval.evaluator.build_judge_model_name")
@patch("agent_eval.evaluator._run_single_metric")
def test_evaluate_returns_passed_when_all_metrics_pass(mock_run_metric, mock_model, mock_creds):
    mock_creds.return_value = "openai"
    mock_model.return_value = "gpt-4o"
    mock_run_metric.side_effect = [
        _make_metric_result(MetricName.FAITHFULNESS, 0.90, 0.85),
        _make_metric_result(MetricName.HALLUCINATION, 0.10, 0.15),
        _make_metric_result(MetricName.ANSWER_RELEVANCY, 0.88, 0.80),
        _make_metric_result(MetricName.CONTEXTUAL_RELEVANCY, 0.85, 0.80),
    ]

    result = evaluate(
        context=["OOMKilled log", "memory spike"],
        output="OOM kill due to memory leak in OAuth token cache",
        task="Diagnose the failing pod",
    )

    assert result.passed is True
    assert result.metrics["faithfulness"] == 0.90
    assert result.metrics["hallucination"] == 0.10
    assert result.task == "Diagnose the failing pod"


@patch("agent_eval.evaluator.configure_llm_judge_credentials")
@patch("agent_eval.evaluator.build_judge_model_name")
@patch("agent_eval.evaluator._run_single_metric")
def test_evaluate_returns_failed_when_any_metric_fails(mock_run_metric, mock_model, mock_creds):
    mock_creds.return_value = "openai"
    mock_model.return_value = "gpt-4o"
    mock_run_metric.side_effect = [
        _make_metric_result(MetricName.FAITHFULNESS, 0.50, 0.85),
        _make_metric_result(MetricName.HALLUCINATION, 0.10, 0.15),
        _make_metric_result(MetricName.ANSWER_RELEVANCY, 0.88, 0.80),
        _make_metric_result(MetricName.CONTEXTUAL_RELEVANCY, 0.85, 0.80),
    ]

    result = evaluate(
        context=["some log"],
        output="partial answer",
        task="Diagnose something",
    )

    assert result.passed is False


@patch("agent_eval.evaluator.configure_llm_judge_credentials")
@patch("agent_eval.evaluator.build_judge_model_name")
@patch("agent_eval.evaluator._run_single_metric")
def test_evaluate_uses_custom_thresholds_dict(mock_run_metric, mock_model, mock_creds):
    mock_creds.return_value = "openai"
    mock_model.return_value = "gpt-4o"
    mock_run_metric.side_effect = [
        _make_metric_result(MetricName.FAITHFULNESS, 0.55, 0.50),
        _make_metric_result(MetricName.HALLUCINATION, 0.25, 0.30),
        _make_metric_result(MetricName.ANSWER_RELEVANCY, 0.72, 0.70),
        _make_metric_result(MetricName.CONTEXTUAL_RELEVANCY, 0.71, 0.70),
    ]

    result = evaluate(
        context=["log"],
        output="output",
        task="task",
        thresholds={"faithfulness": 0.50, "hallucination": 0.30, "answer_relevancy": 0.70, "contextual_relevancy": 0.70},
    )

    assert result.passed is True


@patch("agent_eval.evaluator.configure_llm_judge_credentials")
@patch("agent_eval.evaluator.build_judge_model_name")
@patch("agent_eval.evaluator._run_single_metric")
def test_evaluate_respects_preset_selection(mock_run_metric, mock_model, mock_creds):
    mock_creds.return_value = "anthropic"
    mock_model.return_value = "anthropic/claude-3-5-haiku-20241022"
    mock_run_metric.side_effect = [
        _make_metric_result(MetricName.FAITHFULNESS, 0.96, 0.95),
        _make_metric_result(MetricName.HALLUCINATION, 0.04, 0.05),
        _make_metric_result(MetricName.ANSWER_RELEVANCY, 0.96, 0.95),
        _make_metric_result(MetricName.CONTEXTUAL_RELEVANCY, 0.97, 0.95),
    ]

    result = evaluate(
        context=["doc"],
        output="precise output",
        task="strict task",
        preset="strict",
    )

    assert result.passed is True


# --- ScoreStore ---

def test_store_saves_and_loads_by_run_id(tmp_path):
    store = ScoreStore(database_path=tmp_path / "scores.db")
    result = EvaluationResult(
        task="Diagnose pod failure",
        metrics={"faithfulness": 0.88, "hallucination": 0.12},
        metric_reasons={"faithfulness": "High", "hallucination": "Low"},
        passed=True,
        threshold_used={"faithfulness": 0.85, "hallucination": 0.15},
        timestamp="2026-02-17T00:00:00+00:00",
    )
    row_id = store.save(result, run_id="run-abc", agent="triage-bot", tag="diagnosis")
    assert row_id == 1

    records = store.load_by_run_id("run-abc")
    assert len(records) == 1
    assert records[0]["run_id"] == "run-abc"
    assert records[0]["agent"] == "triage-bot"
    assert records[0]["tag"] == "diagnosis"
    assert records[0]["task"] == "Diagnose pod failure"
    assert records[0]["metrics"]["faithfulness"] == 0.88
    assert records[0]["passed"] is True


def test_store_filters_by_agent(tmp_path):
    store = ScoreStore(database_path=tmp_path / "scores.db")
    result = EvaluationResult(
        task="Code review",
        metrics={"answer_relevancy": 0.90},
        metric_reasons={"answer_relevancy": "Good"},
        passed=True,
        threshold_used={"answer_relevancy": 0.80},
    )
    store.save(result, run_id="run-1", agent="claude-code", tag="review")
    store.save(result, run_id="run-2", agent="codex", tag="review")

    claude_records = store.load_by_agent("claude-code")
    assert len(claude_records) == 1
    assert claude_records[0]["agent"] == "claude-code"


def test_store_returns_empty_for_unknown_run_id(tmp_path):
    store = ScoreStore(database_path=tmp_path / "scores.db")
    assert store.load_by_run_id("nonexistent-run") == []


def test_store_history_returns_recent_records(tmp_path):
    store = ScoreStore(database_path=tmp_path / "scores.db")
    result = EvaluationResult(
        task="Summarize logs",
        metrics={"faithfulness": 0.89},
        metric_reasons={},
        passed=True,
        threshold_used={"faithfulness": 0.85},
    )
    store.save(result, run_id="run-recent", agent="my-bot", tag="summarize")
    records = store.load_history(days=7)
    assert any(r["run_id"] == "run-recent" for r in records)


# --- Reporter ---

def test_reporter_table_contains_task_and_metrics():
    result = EvaluationResult(
        task="Diagnose pod failure",
        metrics={"faithfulness": 0.88, "hallucination": 0.12},
        metric_reasons={"faithfulness": "High fidelity", "hallucination": "Low score"},
        passed=True,
        threshold_used={"faithfulness": 0.85, "hallucination": 0.15},
        timestamp="2026-02-17T00:00:00+00:00",
    )
    table = format_evaluation_result_as_table(result)
    assert "Diagnose pod failure" in table
    assert "faithfulness" in table
    assert "0.8800" in table
    assert "✓" in table


def test_reporter_shows_failed_status():
    result = EvaluationResult(
        task="Some task",
        metrics={"faithfulness": 0.50},
        metric_reasons={"faithfulness": "Low"},
        passed=False,
        threshold_used={"faithfulness": 0.85},
        timestamp="2026-02-17T00:00:00+00:00",
    )
    table = format_evaluation_result_as_table(result)
    assert "✗" in table


def test_reporter_run_report_shows_no_records_message():
    output = format_run_report_as_table("run-xyz", [])
    assert "No records" in output


def test_reporter_history_shows_no_records_message():
    output = format_history_trend_as_table([], 30, None)
    assert "No records" in output


def test_reporter_serializes_to_valid_json():
    import json
    result = EvaluationResult(
        task="Check summary",
        metrics={"faithfulness": 0.91},
        metric_reasons={"faithfulness": "Accurate"},
        passed=True,
        threshold_used={"faithfulness": 0.85},
        timestamp="2026-02-17T00:00:00+00:00",
    )
    parsed = json.loads(serialize_result_to_json(result))
    assert parsed["task"] == "Check summary"
    assert parsed["passed"] is True
    assert parsed["metrics"]["faithfulness"] == 0.91


# --- Fixture integrity ---

def test_ap_9433_fixture_has_expected_structure():
    fixture_path = FIXTURES_DIR / "ap_9433.yaml"
    assert fixture_path.exists(), "AP-9433 ground truth fixture must exist"
    data = yaml.safe_load(fixture_path.read_text())
    assert data["ticket_id"] == "AP-9433"
    assert data["agent"] == "triage-bot"
    for stage_name, stage_data in data["stages"].items():
        assert "task" in stage_data, f"Stage '{stage_name}' missing 'task'"
        assert "context" in stage_data, f"Stage '{stage_name}' missing 'context'"
        assert isinstance(stage_data["context"], list)
        assert "actual_output" in stage_data
        assert "expected_output" in stage_data
        assert "tag" in stage_data
