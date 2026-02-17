# agent-eval

Generic AI agent output quality scoring using custom LLM-judge metrics and [DeepEval](https://github.com/confident-ai/deepeval).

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
  --metrics grounding hallucination task_completeness \
  --judge-model anthropic/claude-sonnet-4-20250514 \
  --store

agent-eval report --run-id abc123
agent-eval history --days 30 --agent triage-bot
agent-eval threshold --show --preset strict
```

## Metrics

| Metric | What It Does | Source |
|---|---|---|
| `grounding` | Extracts atomic claims from output, verifies each against context as SUPPORTED/UNSUPPORTED/CONTRADICTED | Custom (litellm) |
| `task_completeness` | Extracts requirements from task description, checks if output addresses each one | Custom (litellm) |
| `hallucination` | Checks if output contradicts provided context | DeepEval |
| `answer_relevancy` | Checks if output addresses the question asked | DeepEval |
| `faithfulness` | Checks if output contradicts retrieval context (legacy, use `grounding` instead) | DeepEval |
| `contextual_relevancy` | Checks if retrieved context is relevant to the query (legacy) | DeepEval |

Default evaluation uses: `grounding`, `hallucination`, `answer_relevancy`, `task_completeness`.

## Presets

| Preset | Grounding | Hallucination (max) | Relevancy | Task Completeness |
|---|---|---|---|---|
| strict | 0.95 | 0.05 | 0.95 | 0.90 |
| standard | 0.85 | 0.15 | 0.80 | 0.70 |
| permissive | 0.70 | 0.30 | 0.70 | 0.50 |

## Environment

Requires one of:
- `ANTHROPIC_API_KEY` — uses Claude via litellm (recommended)
- `OPENAI_API_KEY` — uses GPT-4o as judge
- openclaw auth-profiles at `~/.openclaw/agents/*/agent/auth-profiles.json`

## Schema (SQLite)

```
scores(id, run_id, agent, tag, task, scores_json, passed, timestamp)
```

Storage: `~/.local/share/agent-eval/scores.db`

## Limitations and Honest Assessment

See [EVALUATION.md](EVALUATION.md) for a detailed analysis of what this tool can and cannot do, real-world validation results, and recommendations for when to use it.

**TL;DR**: Reliably catches obvious failures (hallucinations, off-topic, empty outputs). Does not catch subtle quality issues (wrong prioritization, incomplete reasoning, technically-correct-but-unhelpful). Best used as a CI regression gate or bulk screening filter, not as a replacement for human review.
