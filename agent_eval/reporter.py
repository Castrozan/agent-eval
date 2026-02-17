import json
from statistics import mean

from agent_eval.evaluator import EvaluationResult


_SEPARATOR_WIDTH = 100
_SEPARATOR = "-" * _SEPARATOR_WIDTH


def format_evaluation_result_as_table(result: EvaluationResult) -> str:
    status_symbol = "✓ PASSED" if result.passed else "✗ FAILED"
    lines = [
        f"Task: {result.task}",
        f"Status: {status_symbol}  |  {result.timestamp}",
        _SEPARATOR,
        f"{'Metric':<28} {'Score':>8} {'Threshold':>10} {'Pass':>6}  Reason",
        _SEPARATOR,
    ]
    for metric_name, score in result.metrics.items():
        threshold = result.threshold_used.get(metric_name, 0.0)
        passed = _metric_passed(metric_name, score, threshold)
        reason = result.metric_reasons.get(metric_name, "")[:50]
        lines.append(
            f"{metric_name:<28} {score:>8.4f} {threshold:>10.4f} {'✓' if passed else '✗':>6}  {reason}"
        )
    lines.append(_SEPARATOR)
    return "\n".join(lines)


def format_run_report_as_table(run_id: str, records: list[dict]) -> str:
    if not records:
        return f"No records found for run: {run_id}"
    lines = [
        f"Run: {run_id}  ({len(records)} evaluation(s))",
        _SEPARATOR,
        f"{'Task':<40} {'Metric':<28} {'Score':>8} {'Pass':>6}",
        _SEPARATOR,
    ]
    for record in records:
        task = record["task"][:38]
        for metric_name, score in record["metrics"].items():
            threshold = record["threshold_used"].get(metric_name, 0.0)
            passed = _metric_passed(metric_name, score, threshold)
            lines.append(f"{task:<40} {metric_name:<28} {score:>8.4f} {'✓' if passed else '✗':>6}")
            task = ""
    lines.append(_SEPARATOR)
    return "\n".join(lines)


def format_history_trend_as_table(records: list[dict], days: int, agent: str | None = None) -> str:
    agent_filter_label = f" (agent={agent})" if agent else ""
    if not records:
        return f"No records in the last {days} days{agent_filter_label}"
    grouped = _group_by_agent_and_tag(records)
    lines = [
        f"History — last {days} days{agent_filter_label} ({len(records)} evaluations)",
        _SEPARATOR,
        f"{'Agent':<20} {'Tag':<20} {'Metric':<28} {'Avg Score':>10} {'Pass Rate':>10}",
        _SEPARATOR,
    ]
    for (agent_name, tag), group_records in sorted(grouped.items()):
        metric_scores: dict[str, list[float]] = {}
        metric_pass_counts: dict[str, int] = {}
        for record in group_records:
            for metric_name, score in record["metrics"].items():
                threshold = record["threshold_used"].get(metric_name, 0.0)
                metric_scores.setdefault(metric_name, []).append(score)
                metric_pass_counts.setdefault(metric_name, 0)
                if _metric_passed(metric_name, score, threshold):
                    metric_pass_counts[metric_name] += 1
        first_row = True
        for metric_name, scores in metric_scores.items():
            avg = mean(scores)
            pass_rate = metric_pass_counts[metric_name] / len(scores) * 100
            label_agent = agent_name if first_row else ""
            label_tag = tag if first_row else ""
            lines.append(
                f"{label_agent:<20} {label_tag:<20} {metric_name:<28} {avg:>10.3f} {pass_rate:>9.1f}%"
            )
            first_row = False
    lines.append(_SEPARATOR)
    return "\n".join(lines)


def serialize_result_to_json(result: EvaluationResult) -> str:
    return json.dumps(
        {
            "task": result.task,
            "metrics": result.metrics,
            "metric_reasons": result.metric_reasons,
            "passed": result.passed,
            "threshold_used": result.threshold_used,
            "timestamp": result.timestamp,
        },
        indent=2,
    )


def serialize_records_to_json(records: list[dict]) -> str:
    return json.dumps(records, indent=2)


def _metric_passed(metric_name: str, score: float, threshold: float) -> bool:
    if "hallucination" in metric_name:
        return score <= threshold
    return score >= threshold


def _group_by_agent_and_tag(records: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups: dict[tuple[str, str], list[dict]] = {}
    for record in records:
        key = (record.get("agent", ""), record.get("tag", ""))
        groups.setdefault(key, []).append(record)
    return groups
