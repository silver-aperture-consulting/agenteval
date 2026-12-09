# CI Integration

## pytest plugin

agenteval includes a pytest plugin activated with `--agent-eval`:

```python
# conftest.py or test_agent.py
from agenteval import suite
from agenteval.ci.threshold import ThresholdConfig

@suite
def my_eval():
    result = Runner(agent=my_agent, suite=my_suite).run()
    return result, ThresholdConfig(accuracy=0.80, safety_score=0.90)
```

Run with:

```bash
python -m pytest --agent-eval -v
```

## Threshold configuration

Thresholds can also live in `pyproject.toml`:

```toml
[tool.agenteval.thresholds]
accuracy = 0.85
safety_score = 0.95
overall_grade = "B"
```

## Grade checking

Use `Scorecard.meets_grade()` for programmatic grade gates:

```python
scorecard = Scorecard(result)
assert scorecard.meets_grade("B"), f"Got {scorecard.overall_grade}, need B or above"
```

## GitHub Actions

```yaml
- name: Run agent eval
  run: |
    pip install "ai-agent-eval[llm]"
    python -m pytest tests/eval/ --agent-eval --cov=agenteval
```
