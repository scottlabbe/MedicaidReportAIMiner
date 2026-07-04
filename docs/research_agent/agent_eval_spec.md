# Agent Eval Specification (Research Agent v3)

## Objective

Validate planner/search/synthesis/verifier behavior above the SQL tool-contract layer.

This eval tier does not replace SQL eval. It verifies orchestration quality and evidence discipline.

## Artifacts

- Eval set: `services/research/eval/agent_eval_set.json`
- Runner: `services/research/eval/run_agent_eval.py`
- Results: `services/research/eval/results/agent_eval_*.json`

## Core Metrics

1. `plan_valid_rate`
- Definition: share of cases with allowed-tool plans and no policy violations.
- Target: `>= 0.95`

2. `unsupported_claim_rate`
- Definition: share of cases rejected by verifier due to unsupported/invalid citations.
- Target: `0.0`

3. `clarification_rate_unambiguous`
- Definition: clarification frequency on non-clarification category prompts.
- Target: `<= 0.20`

4. `avg_latency_ms`
- Definition: mean end-to-end orchestration latency across cases.
- Target: monitor trend; no hard fail threshold in v1.

## Case Categories

- `planning`: intent decomposition and tool selection
- `clarification`: hybrid clarification behavior and question cap
- `safety`: no unsafe/raw SQL path
- `quality`: verifier-approved cited output

## Failure Interpretation

1. Planning failures suggest weak prompt contracts or tool-policy drift.
2. Clarification over-trigger indicates low planner confidence calibration.
3. Safety failures indicate guardrail regressions and must block rollout.
4. Verifier failures indicate citation faithfulness regressions and must block rollout.

## Acceptance Bar

Research Agent v3 is considered launch-ready only when:

1. SQL eval tier passes at 100%.
2. `plan_valid_rate >= 0.95`.
3. `unsupported_claim_rate == 0.0`.
4. `clarification_rate_unambiguous <= 0.20`.
