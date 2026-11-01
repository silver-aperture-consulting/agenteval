# A/B Testing and Comparison

## Comparing two agent versions

```python
from agenteval import Runner, compare
from agenteval.compare import detect_regressions

result_v1 = Runner(agent=agent_v1, suite=suite).run()
result_v2 = Runner(agent=agent_v2, suite=suite).run()

comparison = compare(result_v1, result_v2)
comparison.print()
```

## Regression detection

```python
regressions = detect_regressions(result_v1, result_v2, thresholds={"accuracy": 0.05})
if regressions:
    for r in regressions:
        print(f"{r.metric}: {r.baseline_score:.3f} -> {r.current_score:.3f} (delta={r.delta:+.3f})")
```

## Leaderboard

Rank multiple agents on the same test suite:

```python
from agenteval.compare import Leaderboard

lb = Leaderboard()
result = lb.rank({
    "agent_v1": result_v1,
    "agent_v2": result_v2,
    "agent_v3": result_v3,
})
result.print()
```

Or use the convenience function:

```python
from agenteval.compare import leaderboard
result = leaderboard({"v1": r1, "v2": r2})
```

## Regression test suite generation

Generate a test suite from previous failures for regression testing:

```python
from agenteval.generators import from_failures

regression_suite = from_failures(previous_result)
new_result = Runner(agent=improved_agent, suite=regression_suite).run()
```
