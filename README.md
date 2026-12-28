# Spec2Sim

Spec2Sim compiles system specifications (`SimSpec` YAML/JSON) into a sandboxed discrete-event state machine, attacks them with bounded model checking and adversarial fault simulation, and emits verified, minimized counterexample traces, Mermaid sequence diagrams, and runnable `pytest` regression tests.

## Design principles

- **Deterministic verifier owns correctness:** Optional LLM tooling (Gemini via `spec2sim[llm]`) only *drafts* `SimSpec` IR with verbatim clause citations or *proposes* search hints. It never decides whether a system is safe or buggy.
- **Zero-cost offline core:** `spec2sim check`, `spec2sim verify`, and `spec2sim bench` require only `pydantic` and `PyYAML` — no API key, no paid services, no Docker.
- **Sandboxed expression evaluation:** Expressions run through a strict, total, side-effect-free AST evaluator (`src/spec2sim/expr.py`) with no `eval()`/`exec()`, no dunder/attribute traversal, strict typing (`True == 1` is `False`), duplicate dict-key rejection, and explicit node/depth/size/integer bounds.
- **Honest bounds & vacuous checks:** Even `exhausted` results report `bounded=True` plus exact `limits_hit`. Truncation, state caps, and timeouts return `limit_reached`/`timeout` (CLI exit code `3`), never `0`. Exhausted runs executing `0` actions emit an explicit `VACUOUS CHECK` warning.

## Install

```bash
# Core offline engine + CLI (pydantic + PyYAML only)
pip install -e ".[dev]"

# Optional Gemini prose compiler & CEGIS hint proposer
pip install -e ".[llm]"
```

## CLI usage

```bash
# Validate schema, expressions, references, and ambiguities
spec2sim check src/spec2sim/corpus/payment_idempotency_buggy.yaml

# Verify with bounded BFS/novelty hybrid search and emit artifacts
spec2sim verify src/spec2sim/corpus/payment_idempotency_buggy.yaml \
  --strategy hybrid \
  --out artifacts/report.json \
  --mermaid artifacts/trace.mmd \
  --markdown artifacts/report.md \
  --emit-pytest artifacts/test_repro.py

# Run the built-in 15-spec corpus (13 hybrid + 2 novelty shrink-stress cases)
spec2sim bench --max-depth 14

# Optional LLM prose -> grounded SimSpec draft (requires GEMINI_API_KEY and [llm])
cp .env.example .env && chmod 600 .env
spec2sim compile design.md --out draft_spec.yaml --model gemini-3.5-flash-lite
```

Exit codes for `spec2sim verify`: `0` = bounded `exhausted`, `1` = `violated`, `2` = invalid input/config, `3` = inconclusive (`limit_reached` / `timeout`).

## Executed benchmark results

Run locally with `spec2sim bench`:

- **`hybrid` default (with `novelty` on 2 shrink-stress cases), `max_states=10000`, `max_depth=14`, `seed=0`** (`236.8 ms` total):
  - `total=15` (`caught=9`, `missed=0`, `clean=6`, `false_positives=0`, `inconclusive=0`, `wrong_inv=0`).
  - Covers payment idempotency, webhook retry/reorder races, distributed lease expiry/fencing tokens, approval-gate payload mutation, rate-limiter check-then-act burst, escrow deadlock liveness, an 11-step retry-storm depth case, and 2 noisy novelty-search shrink cases:
    - `noisy_payment_shrink_buggy` (`novelty`): shrunk **`12->4`** steps (`409` states, `22.6 ms`).
    - `noisy_approval_shrink_buggy` (`novelty`): shrunk **`8->4`** steps (`97` states, `11.9 ms`).
  - On the 7 BFS/hybrid buggy specs, BFS finds minimal-depth witnesses directly (`4->4`, `3->3`, `6->6`, `11->11`).
- **`bfs`, `max_states=500`, `max_depth=4`, `seed=0`** (`66.7 ms` total):
  - `total=15` (`caught=5`, `missed=3`, `clean=6`, `false_positives=0`, `inconclusive=1`, `wrong_inv=0`).
  - Honestly missed `lease_expiry_stale_write_buggy` (depth 6), `rate_limiter_burst_buggy` (depth 6), and `deep_retry_storm_buggy` (depth 11) due to `max_depth=4`, and hit `inconclusive` (`max_states=500`) on `noisy_approval_shrink_buggy`.

## Live Gemini smoke test (`gemini-3.5-flash-lite`, `google-genai==3.12.0`, `store=False`)

Tested on 2 short Markdown design docs (webhook race + expense approval workflow):

- **Pass 1** (before fixing schema/prompt):
  - `PROSE_DRAFT_SCHEMA` used empty `"type": "object"` entries, causing Gemini constrained decoding to emit `{}` objects and fail validation (0/2 compiled).
  - Removing empty-object schema constraints fixed decoding; next run surfaced `payload` int-vs-expr-string errors on doc 1 (failed after 3 attempts, `12.6 s`) and `initial: "'draft'"` double-quoting on doc 2 (`1` attempt, `36.1 s`, yielding a vacuous `0`-transition `exhausted` report).
- **Pass 2** (after adding explicit JSON-literal vs. expression-string rules to the compiler prompt and vacuous-check warnings to reports):
  - `prose_webhook.md`: compiled in **`1` attempt (`4.8 s`)**, passed `check`, flagged the clause ambiguity, and `verify` hit `limit_reached` (`2000` states, `3468` transitions, `327` reorders, exit `3`) because the LLM omitted a single-order `sent` guard so `send_event` looped.
  - `prose_approval.md`: compiled in **`1` attempt (`4.7 s`)**, passed `check`, flagged the missing actor-identity state gap, and `verify` reported `violated` in `2` steps — **note:** this was a spurious violation caused by the LLM omitting `stage != 'executed' or (...)` on the invariant, *not* the intended `edit_request` bypass bug.
- **Takeaway:** `spec2sim compile` reliably enforces JSON validity and verbatim source-quote grounding, **not** semantic fidelity. Always inspect compiled YAML specs, invariants, and `actions_unhit` coverage manually.

## Optional Gemini setup

- Core commands ignore `.env` and make zero network calls.
- Model priority: `--model` > `SPEC2SIM_MODEL` > `gemini-3.5-flash-lite` (override with e.g. `--model gemini-helium`).
- Calls use `store=False`, enforce a hard `max_calls` cap, redact API keys from exception text, and warn on permissive `.env` file modes (recommend `chmod 600 .env`).

## Security hardening (self-audit fixes)

An adversarial self-audit reproduced and fixed:
- Python docstring breakout/injection in generated `pytest` files (now static docstring + control-char-stripped `#` comments).
- Mermaid directive/comment/arrow/Unicode-newline injection and participant ID collisions.
- Uncaught `ValueError` on >4300-digit integer strings in YAML/JSON parsing.
- Silent `bool` -> `int` coercion in `SpecLimits`, channel bounds, and `ParamSpec.int_range`.
- Duplicate string keys in expression dict literals.
- Canonical state-key merge bug equating distinct redelivery-budget `root_id` groups (now canonicalized by root-group signature).
- Incomplete `TraceStep` message metadata when `CandidateStep` only passed `msg_id` (broke shrinking on programmatic traces).
- Empty/whitespace quote bypass, spoofed `line_start`/`line_end`, unchecked actor/ambiguity quotes, and silent >4000-char paragraph truncation in prose grounding.

## Limitations

- Bounded exploration proves safety *only* up to configured `max_states`, `max_depth`, `max_clock`, `max_inflight`, and `max_redeliveries` bounds.
- Simulates the *specification*, not OS/TCP/database kernel behavior or real production code.
- LLM prose-to-IR drafts still require human review of invariants, guards, `inferred` items, and `ambiguities`.
- No web UI, Z3/SMT unbounded proving, or AgentReplay exporter in v0.1 (deferred to v0.2).

## Development checks

```bash
ruff format --check src tests
ruff check .
mypy src tests
pytest -v
spec2sim bench --max-depth 14
```
