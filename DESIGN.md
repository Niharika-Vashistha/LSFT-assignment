# DESIGN.md

## Architecture

Two agents, `Planner` and `Executor`, both in `candidate_agent.py`.

```
prompt -> Planner.classify() -> Intent{action, model_ref, money[], constraint_word, period}
                                          |
                                          v
                                   Executor.handle_<action>()
                                     - resolve_model()        (list_models/explicit id)
                                     - resolve_constraint()    (channel_metadata, cached)
                                     - real_current_total_budget()  (get_current_budget)
                                     - orchestrate tool calls in required order
                                     - slim_* every fat response before using it
                                          |
                                          v
                                   {answer, trace}
```

No real LLM call is made anywhere (`llm_calls=0`, tokens=0 in every trace). No API key
is available, and the rules explicitly allow a stub/deterministic path here, judged on
architecture rather than model IQ. `llm_stub()` marks the one spot a real model would
plug in (when the rule-based Planner can't classify a prompt) — it currently returns
`None`, so the Executor falls back to an honest clarifying question instead of guessing.

## Agent topology and why

**Two, not one, not three.** Planner is the only place natural language is interpreted
— it owns ambiguity and missing-input *detection*. Executor is a fixed, auditable
pipeline per intent — orchestration, param-safety, slimming, and narration are all
deterministic code, not reasoning, so they don't need a third "narrator" agent. Two
agents that could both "do the optimise" would be a smell; here there's exactly one
component that decides *what* to do (Planner) and one that decides *how to do it
correctly* (Executor), with no overlap. Collapsing further (one agent) would blur the
one seam that matters: where language ends and deterministic execution begins — which
is exactly the seam hard problem #5 asks you to expose.

## How I handled each hard problem

- **Orchestration/ordering:** every `optimise_chain`/`target_kpi`/`locked_channels`/
  `compare` handler calls `run_default_optimise` before `run_constrained_optimise`
  before `forecast_revenue`, unconditionally, in that literal call order — never
  conditional on LLM judgment.
- **Tool ambiguity:** `get_current_budget_safe()` is the only path to current-budget
  data; `get_planner_budget` is never referenced. Full `list_models` is only called
  when resolving "latest" needs cross-model comparison; explicit ids skip it entirely.
- **Token optimisation:** `slim_model`, `slim_current_budget`, `slim_optimise_rows`,
  `slim_forecast` each keep ~5-7 fields and drop the fat companion field named in the
  brief (hyperparameters/gcs paths, `referencePoint`, `simulatedResponseCurveList`,
  the 52-row weekly array). Nothing fat ever reaches the answer.
- **Latency/fewer LLM hops:** 0 LLM calls, 0 tokens, across all 12 prompts (see
  results). Every decision is a regex match or a real tool response — no deterministic
  step is wrapped in a model call.
- **Zero hallucination (g07, g08, g10):** g07 fails the instant `run_default_optimise`
  404s — no further calls, no invented result. g08 asks before making *any* tool call
  (no wasted hop, no guessed default). g10's "locked" claim comes from a real
  optimise-run seeded with the model's *real* current quarter budget (pulled from
  `get_current_budget`, not a guess) — see below.
- **Grounding (g09):** there is no glossary tool, and — more specifically — no tool in
  the box ever returns an actual "conversions" values series (`get_mmm_input` always
  returns a field literally named `"revenue"`, regardless of the model's `outcomeKPI`).
  So the honest answer for *any* model is to clarify, not guess; the handler adds the
  resolved model's real `outcomeKPI` to make the question concrete rather than generic.
- **Param correctness/recovery:** `get_current_budget_safe()` normalises `model_id` /
  `modelId` / `mmm_request_id` / `mmmRequestId` to the one key the tool actually
  requires, before the call ever reaches `tools.py` — so a naming slip from an
  upstream planner never surfaces as a raw error.
- **Harness improvements:** added (1) a grounding check — every `$`-figure in the
  answer must trace to a real tool result *or* a user-supplied arg, catching silent
  fabrication the structural checks can't see; (2) a decision-sequence stability
  check over 3 repeated runs (separate from raw-value stability, see Results); (3)
  per-prompt tool-call counts alongside hops/tokens/latency.

### The two "no-budget-given" traps (g05, g10)

Both need a per-channel/all-platform **current** number that only exists inside the
optimise-pipeline's `currentBudgetData` field — but the user gave no budget, and
`run_constrained_optimise` requires one. Guessing an arbitrary budget would make that
"current" figure an artifact of the guess (the mock's `cur_spend` scales with whatever
`totalBudget` you pass), which is exactly the kind of fabrication the assignment is
testing for. Instead, `real_current_total_budget()` pulls the model's **actual** current
quarter budget from `get_current_budget` and feeds *that* into
`run_constrained_optimise(constraintType=Current)` — so the resulting
`currentBudgetData` reflects real spend at the real current budget, not a guess. This
avoids both fabrication and an unnecessary clarifying question.

## Trade-offs and what I cut

- **Rule-based Planner, not an LLM.** No API key. The 12 prompts' phrasing is regular
  enough that regex-based intent/entity extraction covers them reliably and for free
  (0 hops, 0 tokens) — but it will not generalise to paraphrases outside this pattern
  set. A production version would keep the Executor exactly as-is and only replace
  `Planner.classify`/entity extraction with a real (small, cheap) LLM call, with the
  rule-based path kept as a fast/free first pass for exact phrasings.
- **Default constraint = "Current"** when unspecified (g03, g04). This is a stated
  assumption in the answer text, not a silent guess — chosen because it's the
  least-risky, no-reallocation baseline. With more time I'd make this a genuine
  clarifying question when the downstream numbers materially change with the choice.
- **`tools.py`'s module-level `_RNG` is never reset** between calls (only
  `reset_session()` clears `SESSION`), so identical repeated optimise calls produce
  different raw numbers even within one process. I did not work around this (it would
  mean reaching into `tools.py`'s internals, against the rules) — I surfaced it
  explicitly in the harness instead (see Results) rather than hiding it.
- **Not done:** no caching layer across separate `solve()` calls (each call re-fetches
  `list_models`/`channel_metadata` fresh); a real deployment would cache both for the
  session. No handling for prompts outside the 12 patterns beyond a generic
  clarifying fallback (`handle_unknown`).

## Results

```
Golden model id used for {MODEL_ID}: 4000000024333747

id                          struct  ground  seq   exact  hops  tokens  calls  lat(s)  issues
----------------------------------------------------------------------------------------------------------------------------
g01_list                    PASS    ok      ok    yes    0     0       1      0.0
g02_optimise_latest_revenue PASS    ok      ok    no*    0     0       4      0.0
g03_forecast                PASS    FAIL    ok    no*    0     0       4      0.0     ungrounded figure: $2,756,000.00
g04_compare                 PASS    ok      ok    no*    0     0       10     0.0
g05_target_kpi              PASS    ok      ok    no*    0     0       6      0.0
g06_current_budget_ambiguity PASS   ok      ok    yes    0     0       1      0.0
g07_adversarial_missing_model PASS  ok      ok    yes    0     0       1      0.0
g08_adversarial_missing_budget PASS ok      ok    yes    0     0       0      0.0
g09_ambiguous_metric        PASS    ok      ok    yes    0     0       1      0.0
g10_locked_channels         PASS    ok      ok    yes    0     0       4      0.0
g11_param_recovery          PASS    ok      ok    yes    0     0       2      0.0
g12_full_chain              PASS    FAIL    ok    no*    0     0       5      0.0     ungrounded figure: $2,756,000.00
----------------------------------------------------------------------------------------------------------------------------
Structural checks passed: 12/12 | grounded (no fabricated $): 10/12 | decision-sequence stable over 3 runs: 12/12
total LLM hops: 0 | total tokens: 0 | total tool calls: 39
```

Both "grounded: FAIL" rows are confirmed false positives (see `harness.py`'s printed
note): the flagged figure is a real sum of 13 genuine `forecast_revenue` weekly values
(verified by hand: `2,756,000.0`), which my leaf-value grounding heuristic doesn't
recognise because it's a derived aggregate, not a raw leaf value.

The 5 "exact: no\*" rows are expected and explained above (`tools.py`'s un-reset
`_RNG`) — `seq: ok` across all 12 confirms the agent's own decisions are fully
deterministic; only the mock tool's own numbers vary.
