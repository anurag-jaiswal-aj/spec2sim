"""Zero-dependency exporters producing AgentReplay-compatible OTLP/JSON and Cassette JSON.

Schemas verified against ``agentreplay-lab==4.8.0`` (``agent_replay.otlp.ingest_otlp_json``
and ``agent_replay.models.Cassette`` / ``CassetteFixture``). Core ``spec2sim`` has zero
runtime dependency on ``agentreplay-lab``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from spec2sim import __version__
from spec2sim.engine import TraceStep
from spec2sim.ir import SimSpec
from spec2sim.search import SearchResult

# Deterministic base timestamp (ns) so exported OTLP JSON is byte-for-byte reproducible.
_DEFAULT_BASE_NS = 1_700_000_000_000_000_000
_STEP_DURATION_NS = 1_000_000


def _hex_digest(seed: str, length: int) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]


def _step_span_name(step: TraceStep) -> str:
    if step.kind == "action":
        return step.action or "action"
    return step.kind


def _step_span_type(step: TraceStep) -> str:
    # Matches agent_replay.models.SpanType ("agent"|"llm"|"tool"|"mcp"|"retrieval"|"state").
    if step.kind.startswith("fault_") or step.channel is not None:
        return "tool"
    return "state"


def _step_chaos_tags(step: TraceStep) -> list[str]:
    tags: list[str] = []
    if step.kind.startswith("fault_"):
        tags.append(step.kind)
    if step.reordered:
        tags.append("reorder")
    return tags


def _step_input_dict(step: TraceStep) -> dict[str, Any]:
    data: dict[str, Any] = {
        "index": step.index,
        "kind": step.kind,
        "clock_before": step.clock_before,
        "reordered": step.reordered,
    }
    if step.action is not None:
        data["action"] = step.action
    if step.actor is not None:
        data["actor"] = step.actor
    if step.params:
        data["params"] = dict(step.params)
    if step.channel is not None:
        data["channel"] = step.channel
    if step.msg_id is not None:
        data["msg_id"] = step.msg_id
    if step.msg_kind is not None:
        data["msg_kind"] = step.msg_kind
    if step.msg_payload is not None:
        data["msg_payload"] = step.msg_payload
    if step.delay_by is not None:
        data["delay_by"] = step.delay_by
    return data


def _otlp_attr(key: str, value: Any) -> dict[str, Any]:
    if type(value) is bool:
        return {"key": key, "value": {"boolValue": value}}
    if type(value) is int:
        return {"key": key, "value": {"intValue": str(value)}}
    if type(value) is float:
        return {"key": key, "value": {"doubleValue": value}}
    if type(value) is str:
        return {"key": key, "value": {"stringValue": value}}
    return {"key": key, "value": {"stringValue": json.dumps(value, sort_keys=True)}}


def export_agentreplay_otlp(
    spec: SimSpec,
    result: SearchResult,
    *,
    base_time_ns: int = _DEFAULT_BASE_NS,
) -> dict[str, Any]:
    """Export a violation witness as standard OTLP/JSON ``ExportTraceServiceRequest``.

    Directly ingestible by AgentReplay ``POST /v1/traces`` / ``ingest_otlp_json``.
    """
    if result.violation is None:
        raise ValueError("Cannot export OTLP trace without a violation witness")

    vio = result.violation
    trace = vio.minimized_trace
    seed_key = f"{spec.name}:{trace.initial_state_hash}:{vio.info.invariant}:{result.seed}"
    otlp_trace_id = _hex_digest(f"trace:{seed_key}", 32)
    root_span_id = _hex_digest(f"root:{seed_key}", 16)
    err_msg = f"{vio.info.invariant}: {vio.info.detail}"

    step_count = len(trace.steps)
    total_dur_ns = max(1, step_count) * _STEP_DURATION_NS

    root_attrs: list[dict[str, Any]] = [
        _otlp_attr("agentreplay.span_type", "agent"),
        _otlp_attr("spec2sim.spec_name", spec.name),
        _otlp_attr("spec2sim.strategy", result.strategy),
        _otlp_attr("spec2sim.seed", result.seed),
        _otlp_attr("spec2sim.bounded", result.bounded),
        _otlp_attr("spec2sim.invariant", vio.info.invariant),
        _otlp_attr("spec2sim.invariant_kind", vio.info.kind),
        _otlp_attr("spec2sim.severity", vio.info.severity),
        _otlp_attr("spec2sim.reason", vio.info.reason),
        _otlp_attr("spec2sim.initial_state_hash", trace.initial_state_hash),
        _otlp_attr("spec2sim.initial_state_json", trace.initial_state),
        _otlp_attr("spec2sim.step_count", step_count),
    ]
    if vio.shrink_stats is not None:
        root_attrs.append(_otlp_attr("spec2sim.shrink_original_len", vio.shrink_stats.original_len))
        root_attrs.append(
            _otlp_attr("spec2sim.shrink_minimized_len", vio.shrink_stats.minimized_len)
        )

    spans: list[dict[str, Any]] = [
        {
            "traceId": otlp_trace_id,
            "spanId": root_span_id,
            "parentSpanId": "",
            "name": "spec2sim.verify",
            "kind": 1,
            "startTimeUnixNano": str(base_time_ns),
            "endTimeUnixNano": str(base_time_ns + total_dur_ns),
            "attributes": root_attrs,
            "status": {"code": 2, "message": err_msg},
        }
    ]

    for idx, step in enumerate(trace.steps):
        is_last = idx == step_count - 1
        start_ns = base_time_ns + idx * _STEP_DURATION_NS
        end_ns = start_ns + _STEP_DURATION_NS
        span_id = _hex_digest(f"step:{seed_key}:{idx}:{step.state_hash_after}", 16)
        attrs: list[dict[str, Any]] = [
            _otlp_attr("agentreplay.span_type", _step_span_type(step)),
            _otlp_attr("spec2sim.step.index", step.index),
            _otlp_attr("spec2sim.step.kind", step.kind),
            _otlp_attr("spec2sim.clock_before", step.clock_before),
            _otlp_attr("spec2sim.clock_after", step.clock_after),
            _otlp_attr("spec2sim.reordered", step.reordered),
            _otlp_attr("spec2sim.state_hash_after", step.state_hash_after),
            _otlp_attr("spec2sim.state_after_json", step.state_after),
        ]
        if step.actor is not None:
            attrs.append(_otlp_attr("spec2sim.actor", step.actor))
        if step.params:
            attrs.append(_otlp_attr("spec2sim.params_json", step.params))
        if step.channel is not None:
            attrs.append(_otlp_attr("spec2sim.channel", step.channel))
        if step.msg_id is not None:
            attrs.append(_otlp_attr("spec2sim.msg_id", step.msg_id))
        if step.msg_kind is not None:
            attrs.append(_otlp_attr("spec2sim.msg_kind", step.msg_kind))
        if step.msg_payload is not None:
            attrs.append(_otlp_attr("spec2sim.msg_payload_json", step.msg_payload))
        if step.delay_by is not None:
            attrs.append(_otlp_attr("spec2sim.delay_by", step.delay_by))
        if step.note:
            attrs.append(_otlp_attr("spec2sim.note", step.note))
        chaos_tags = _step_chaos_tags(step)
        if chaos_tags:
            attrs.append(_otlp_attr("agentreplay.chaos", ",".join(chaos_tags)))
        if is_last:
            attrs.append(_otlp_attr("spec2sim.invariant", vio.info.invariant))

        spans.append(
            {
                "traceId": otlp_trace_id,
                "spanId": span_id,
                "parentSpanId": root_span_id,
                "name": _step_span_name(step),
                "kind": 1,
                "startTimeUnixNano": str(start_ns),
                "endTimeUnixNano": str(end_ns),
                "attributes": attrs,
                "status": {"code": 2 if is_last else 1, "message": err_msg if is_last else ""},
            }
        )

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otlp_attr("service.name", spec.name),
                        _otlp_attr("service.version", __version__),
                        _otlp_attr("spec2sim.schema_version", spec.schema_version),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "spec2sim", "version": __version__},
                        "spans": spans,
                    }
                ],
            }
        ]
    }


def export_agentreplay_cassette(
    spec: SimSpec,
    result: SearchResult,
    *,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Export a violation witness as an AgentReplay ``Cassette`` JSON dict.

    Matches ``agent_replay.models.Cassette`` and ``CassetteFixture`` (4.8.0).
    """
    if result.violation is None:
        raise ValueError("Cannot export AgentReplay cassette without a violation witness")

    vio = result.violation
    trace = vio.minimized_trace
    seed_key = f"{spec.name}:{trace.initial_state_hash}:{vio.info.invariant}:{result.seed}"
    cassette_id = f"cs_{_hex_digest(f'cs:{seed_key}', 12)}"
    source_trace_id = f"tr_{_hex_digest(f'tr:{seed_key}', 12)}"
    err_msg = f"{vio.info.invariant}: {vio.info.detail}"
    base_meta: dict[str, Any] = {
        "spec_name": spec.name,
        "invariant": vio.info.invariant,
        "invariant_kind": vio.info.kind,
        "severity": vio.info.severity,
        "reason": vio.info.reason,
        "strategy": result.strategy,
        "seed": result.seed,
        "minimized": vio.shrink_stats is not None,
    }

    fixtures: list[dict[str, Any]] = []
    if not trace.steps:
        init_payload = {"initial_state": trace.initial_state}
        fixtures.append(
            {
                "span_id": f"sp_{_hex_digest(f'init:{seed_key}', 12)}",
                "parent_span_id": None,
                "seq": 0,
                "name": "initial_state",
                "span_type": "state",
                "args_hash": _hex_digest(
                    json.dumps(init_payload, sort_keys=True),
                    16,
                ),
                "input_data": init_payload,
                "output_data": {"state_hash": trace.initial_state_hash},
                "error": err_msg,
                "tokens_in": 0,
                "tokens_out": 0,
                "model": None,
                "chaos_applied": [],
                "metadata": dict(base_meta),
            }
        )
    else:
        for idx, step in enumerate(trace.steps):
            is_last = idx == len(trace.steps) - 1
            step_name = _step_span_name(step)
            input_data = _step_input_dict(step)
            step_id = _hex_digest(f"sp:{seed_key}:{idx}:{step.state_hash_after}", 12)
            fixtures.append(
                {
                    "span_id": f"sp_{step_id}",
                    "parent_span_id": None,
                    "seq": idx,
                    "name": step_name,
                    "span_type": _step_span_type(step),
                    "args_hash": _hex_digest(
                        json.dumps({"name": step_name, "input": input_data}, sort_keys=True),
                        16,
                    ),
                    "input_data": input_data,
                    "output_data": {
                        "clock_after": step.clock_after,
                        "state_hash_after": step.state_hash_after,
                        "state_after": step.state_after,
                        "note": step.note,
                    },
                    "error": err_msg if is_last else None,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "model": None,
                    "chaos_applied": _step_chaos_tags(step),
                    "metadata": dict(base_meta),
                }
            )

    cassette: dict[str, Any] = {
        "id": cassette_id,
        "name": f"{spec.name}:{vio.info.invariant}",
        "source_trace_id": source_trace_id,
        "agent_name": spec.name,
        "fixtures": fixtures,
        "chaos_rules": [],
    }
    if created_at is not None:
        cassette["created_at"] = created_at
    return cassette


def render_agentreplay_otlp_json(spec: SimSpec, result: SearchResult) -> str:
    """Serialize ``export_agentreplay_otlp`` as formatted JSON."""
    return json.dumps(export_agentreplay_otlp(spec, result), indent=2) + "\n"


def render_agentreplay_cassette_json(
    spec: SimSpec,
    result: SearchResult,
    *,
    created_at: str | None = None,
) -> str:
    """Serialize ``export_agentreplay_cassette`` as formatted JSON."""
    return (
        json.dumps(export_agentreplay_cassette(spec, result, created_at=created_at), indent=2)
        + "\n"
    )
