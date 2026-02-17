import json
import sys
from pathlib import Path

import click
import yaml

from agent_eval.evaluator import evaluate
from agent_eval.metrics import MetricName
from agent_eval.reporter import (
    format_evaluation_result_as_table,
    format_history_trend_as_table,
    format_run_report_as_table,
    serialize_records_to_json,
    serialize_result_to_json,
)
from agent_eval.store import ScoreStore
from agent_eval.thresholds import PRESETS_DIRECTORY, ThresholdConfig


@click.group()
def main():
    pass


@main.command()
@click.option("--task", required=True, help="Task description given to the agent")
@click.option("--context", "context_file", required=True, type=click.Path(exists=True), help="YAML/JSON/text file with context list")
@click.option("--output", "output_file", required=True, type=click.Path(exists=True), help="File with agent's actual output")
@click.option("--expected", "expected_file", type=click.Path(exists=True), default=None, help="File with expected output (optional)")
@click.option("--preset", default="standard", show_default=True, help="Threshold preset: strict, standard, permissive")
@click.option("--thresholds", "thresholds_file", type=click.Path(exists=True), default=None, help="Custom YAML threshold file (overrides --preset)")
@click.option("--run-id", default=None, help="Identifier for this evaluation run (auto-generated if omitted)")
@click.option("--agent", default="", help="Agent name for grouping (e.g. triage-bot, codex, claude-code)")
@click.option("--tag", default="", help="Workflow tag for filtering (e.g. diagnosis, code-review, summarize)")
@click.option("--metrics", "metric_names", multiple=True, type=click.Choice([m.value for m in MetricName], case_sensitive=False), default=None, help="Metrics to evaluate (repeatable, default: all)")
@click.option("--judge-model", default=None, help="LiteLLM model for judge (default: anthropic/claude-sonnet-4-20250514)")
@click.option("--store", is_flag=True, default=False, help="Persist scores to SQLite database")
@click.option("--json", "output_json", is_flag=True, default=False, help="Output results as JSON")
def score(task, context_file, output_file, expected_file, preset, thresholds_file, run_id, agent, tag, metric_names, judge_model, store, output_json):
    context_list = _load_context_from_file(context_file)
    actual_output = Path(output_file).read_text().strip()
    expected_output = Path(expected_file).read_text().strip() if expected_file else None

    threshold_config = (
        ThresholdConfig.from_yaml_file(Path(thresholds_file))
        if thresholds_file
        else None
    )

    selected_metrics = [MetricName(m) for m in metric_names] if metric_names else None

    result = evaluate(
        context=context_list,
        output=actual_output,
        task=task,
        expected_output=expected_output,
        thresholds=threshold_config.as_dict() if threshold_config else None,
        preset=preset if not thresholds_file else None,
        metrics=selected_metrics,
        judge_model=judge_model,
    )

    if store:
        effective_run_id = run_id or _generate_run_id(task, agent)
        ScoreStore().save(result, run_id=effective_run_id, agent=agent, tag=tag)

    if output_json:
        click.echo(serialize_result_to_json(result))
    else:
        click.echo(format_evaluation_result_as_table(result))

    sys.exit(0 if result.passed else 1)


@main.command()
@click.option("--run-id", required=True, help="Run ID to report on")
@click.option("--json", "output_json", is_flag=True, default=False, help="Output as JSON")
def report(run_id, output_json):
    records = ScoreStore().load_by_run_id(run_id)
    if output_json:
        click.echo(serialize_records_to_json(records))
    else:
        click.echo(format_run_report_as_table(run_id, records))


@main.command()
@click.option("--days", default=30, show_default=True, help="Days to look back")
@click.option("--agent", default=None, help="Filter by agent name")
@click.option("--json", "output_json", is_flag=True, default=False, help="Output as JSON")
def history(days, agent, output_json):
    records = ScoreStore().load_history(days=days, agent=agent)
    if output_json:
        click.echo(serialize_records_to_json(records))
    else:
        click.echo(format_history_trend_as_table(records, days, agent))


@main.command()
@click.option("--show", is_flag=True, default=False, help="Show thresholds for a preset")
@click.option("--preset", default="standard", show_default=True, help="Preset to show or modify")
@click.option("--set", "set_values", multiple=True, metavar="METRIC=VALUE", help="Set threshold (e.g. faithfulness=0.90)")
def threshold(show, preset, set_values):
    preset_path = PRESETS_DIRECTORY / f"{preset}.yaml"
    threshold_config = ThresholdConfig.from_preset_name(preset)

    if set_values:
        for set_expression in set_values:
            _apply_set_expression(threshold_config, set_expression)
        threshold_config.save_to_yaml_file(preset_path)
        click.echo(f"Updated preset '{preset}' at {preset_path}")

    if show or not set_values:
        click.echo(f"\nPreset: {preset}")
        click.echo(f"{'Metric':<32} {'Threshold':>10}")
        click.echo("-" * 44)
        for key, value in sorted(threshold_config.as_dict().items()):
            click.echo(f"{key:<32} {value:>10.4f}")
        click.echo("-" * 44)


def _load_context_from_file(context_file: str) -> list[str]:
    file_path = Path(context_file)
    content = file_path.read_text()
    if file_path.suffix in (".yaml", ".yml"):
        parsed = yaml.safe_load(content)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        if isinstance(parsed, dict) and "context" in parsed:
            return [str(item) for item in parsed["context"]]
        raise click.ClickException(f"Expected a list or dict with 'context' key in {context_file}")
    if file_path.suffix == ".json":
        parsed = json.loads(content)
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        raise click.ClickException(f"Expected a JSON array in {context_file}")
    return [line.strip() for line in content.splitlines() if line.strip()]


def _apply_set_expression(config: ThresholdConfig, expression: str) -> None:
    if "=" not in expression:
        raise click.ClickException(f"Invalid format '{expression}'. Expected: metric=value")
    metric_name, value_str = expression.split("=", 1)
    try:
        value = float(value_str.strip())
    except ValueError:
        raise click.ClickException(f"Invalid value '{value_str}' — expected a float")
    config.set(metric_name.strip(), value)


def _generate_run_id(task: str, agent: str) -> str:
    import hashlib
    import time
    raw = f"{task}-{agent}-{time.time()}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]
