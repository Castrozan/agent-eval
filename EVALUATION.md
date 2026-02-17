# Evaluation: What This Tool Can and Cannot Do

Honest assessment of agent-eval's capabilities, validated against 8 adversarial fixtures and 9 real agent task outputs.

## What It Catches

The composite gate (all 4 default metrics) reliably catches:

- **Hallucinated content**: Output fabricates information not in context → grounding score 0.00, hallucination score 1.00
- **Irrelevant output**: Output ignores the task entirely → answer_relevancy 0.00, task_completeness 0.00
- **Empty or trivial output**: Agent produces nothing useful → task_completeness 0.00
- **Overconfident wrong diagnoses**: Output confidently states incorrect conclusions → grounding catches ungrounded claims
- **Contradictions**: Output directly contradicts provided context → hallucination metric flags it

Across 8 adversarial fixtures, every negative control (bad output) failed at least one metric. No bad output slipped through the composite gate.

## What It Misses

- **Subtle reasoning errors**: Agent follows correct process but draws wrong conclusion from ambiguous data. Scores high on all metrics because claims are technically grounded.
- **Wrong prioritization**: Agent addresses minor issues while ignoring the critical one. Task completeness sees "requirements addressed" without judging importance.
- **Technically-correct-but-unhelpful**: Agent produces a verbose, accurate, but useless response. All claims are grounded, task is nominally addressed.
- **Incomplete investigation**: Agent stops short of root cause. Partial work that's all correct scores well on grounding and hallucination.
- **Quality of reasoning**: Two outputs can score identically despite one being significantly more insightful.

## Real-World Validation

Evaluated 9 real agent task outputs (Jira triage, feature implementation, skill creation):

| Metric | Average Score | Pass Rate |
|---|---|---|
| Faithfulness | 0.979 | 100% |
| Hallucination | 0.042 | 100% |
| Answer Relevancy | 1.000 | 100% |
| Contextual Relevancy | 0.767 | 33.3% |

Every real output passed the standard composite gate. This means either:
1. Our agents produce consistently high-quality output (optimistic)
2. The metrics only catch failures severe enough to spot in 10 seconds of reading (realistic)

The truth is likely both — the agents are generally good, AND the metrics have a high floor for what counts as "failure."

## Known Metric Limitations

### Weaker Judge, Stronger Agent

The default judge (Sonnet 4) evaluates output from a stronger model (Opus 4.6). The judge cannot detect mistakes it wouldn't catch itself. For complex reasoning tasks — where eval matters most — this is fundamentally backwards. Using a stronger judge model helps but increases cost.

### DeepEval Faithfulness Is Broken

DeepEval's built-in `faithfulness` metric only checks for contradictions, not fabrications. A completely fabricated output that doesn't contradict context scores 1.0 faithful. This is why we built the custom `grounding` metric — use it instead.

### Task Completeness Is Fuzzy

Requirement extraction from natural language task descriptions is inherently non-deterministic. Two runs may extract different requirement counts from the same task. Mark borderline cases as `unstable` in test fixtures.

### Hallucination Metric Is Non-Deterministic on Subtle Cases

Outputs with partial hallucination (mix of grounded and fabricated claims) produce inconsistent hallucination scores across runs. The `partial_hallucination` fixture is marked unstable for this reason.

## Integration Test Results

38 passed, 2 skipped (known unstable), 0 failed across 8 fixtures × 5 test categories.

Unstable cases:
- `partial_hallucination` / hallucination: LLM judge inconsistent on mixed-quality output
- `unfaithful_feature` / task_completeness: Measures coverage not truthfulness; unfaithful output that partially addresses requirements scores borderline (0.75)

## Cost and Performance

- Integration test suite: ~4.5 minutes, 32 LLM judge calls
- Single evaluation (4 metrics): ~30-60 seconds depending on output length
- Each metric call sends full context + output to the judge model

## When to Use This Tool

### Good Use Cases

- **CI regression gate for skill/prompt changes**: After modifying agent prompts, run eval against known-good fixtures to catch regressions. Strongest use case.
- **Bulk screening**: Processing 50+ agent outputs where you can't review each one. Use as a first filter, human-review the failures.
- **Baseline tracking**: Log scores over time via SQLite store. Detect drift when switching models or changing system prompts.

### Bad Use Cases

- **Replacing human review for important outputs**: The metrics don't assess reasoning quality, only surface correctness.
- **Evaluating creative or open-ended tasks**: No ground truth to check grounding against.
- **Fine-grained quality ranking**: Two outputs scoring 0.85 vs 0.90 grounding is noise, not signal.

## Recommendation

Keep it in the toolbox. Use it narrowly for CI gates and bulk screening. Don't invest more time improving metrics — the fundamental limitation is LLM-as-judge, not implementation quality. For actual quality assessment of important agent outputs, human review remains irreplaceable.
