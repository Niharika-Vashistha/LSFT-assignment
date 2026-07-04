"""
Entrypoint CONTRACT. Do not rename `solve`. The harness imports it from here.

Implement your multi-agent system behind `solve(prompt)`. Wire your own LLM/framework
inside `candidate_agent.py` (or wherever) and call it from here.

Return shape (required):

    {
      "answer": str,          # the final natural-language answer for the user
      "trace": {
        "tool_calls":  [ {"name": str, "args": dict, "ok": bool}, ... ],  # in call order
        "llm_calls":   int,   # number of LLM round-trips this prompt took
        "prompt_tokens":     int,   # best-effort; 0 if you truly can't measure
        "completion_tokens": int,   # best-effort
        "latency_s":   float, # wall-clock seconds
        "asked_user":  bool,  # did you stop to ask a clarifying question?
        "failed":      bool   # did you refuse / fail loudly (e.g. unknown model)?
      }
    }

Notes:
  - `tool_calls` MUST reflect real calls to functions in tools.py (record every one).
  - If you ask the user a question, set asked_user=True and put the question in `answer`.
  - If you refuse (bad/missing input), set failed=True and explain why in `answer`.
  - Accuracy of trace is graded. Do not fake it.
"""

from __future__ import annotations

from typing import Any


def solve(prompt: str) -> dict[str, Any]:
    # TODO: replace this stub with your system.
    # Example of the required return shape:
    from candidate_agent import Agent  # your implementation

    return Agent().solve(prompt)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "List my models."
    out = solve(q)
    print("ANSWER:\n", out["answer"])

    # Note: candidate_agent.py attaches each tool call's raw `result` payload too
    # (beyond the required trace fields) so harness.py can run an automated grounding
    # check. Printing that raw payload here would dump huge unslimmed tool responses
    # (e.g. all 220 fat model objects from list_models) to the terminal, which is
    # confusing and not what the trace contract requires -- so this CLI view only
    # prints the required fields plus each call's name/args/ok, not its full result.
    trace = out["trace"]
    print("\nTRACE:")
    print(f"  llm_calls={trace['llm_calls']}  prompt_tokens={trace['prompt_tokens']}  "
          f"completion_tokens={trace['completion_tokens']}  latency_s={round(trace['latency_s'], 4)}")
    print(f"  asked_user={trace['asked_user']}  failed={trace['failed']}")
    print(f"  tool_calls ({len(trace['tool_calls'])}):")
    for c in trace["tool_calls"]:
        print(f"    - {c['name']}(args={c['args']}) -> ok={c['ok']}")