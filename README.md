# agent-eval

Generic AI agent output quality scoring using [DeepEval](https://github.com/confident-ai/deepeval) metrics.

Works with any agent workflow: OpenClaw, Claude Code, CI pipelines, custom chatbots.

## Install

```bash
pip install -e .
```

## Usage

```bash
agent-eval score \
  --task "Diagnose the OOMKilled pod" \
  --context context.yaml \
  --output output.txt \
  --preset standard \
  --store

agent-eval report --run-id abc123
agent-eval history --days 30 --agent triage-bot
agent-eval threshold --show --preset strict
```

## Environment

Requires one of:
- `OPENAI_API_KEY` — uses GPT-4o as judge
- `ANTHROPIC_API_KEY` — uses Claude via litellm
- openclaw auth-profiles at `~/.openclaw/agents/*/agent/auth-profiles.json`

## Presets

| Preset      | Faithfulness | Hallucination (max) | Relevancy |
|-------------|-------------|---------------------|-----------|
| strict      | 0.95        | 0.05                | 0.95      |
| standard    | 0.85        | 0.15                | 0.80      |
| permissive  | 0.70        | 0.30                | 0.70      |

## Schema (SQLite)

```
scores(id, run_id, agent, tag, task, scores_json, passed, timestamp)
```
