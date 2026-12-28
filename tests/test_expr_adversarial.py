"""Adversarial security and semantics tests for spec2sim.expr."""

from __future__ import annotations

import pytest

from spec2sim.expr import EvalLimits, ExprError, compile_expr, eval_expr


def _ev(
    expr: str, env: dict[str, object] | None = None, limits: EvalLimits | None = None
) -> object:
    return eval_expr(compile_expr(expr), env or {}, limits=limits)


@pytest.mark.parametrize(
    "payload",
    [
        "().__class__.__base__.__subclasses__()",
        "__import__('os').system('id')",
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd')",
        "getattr(x, '__dict__')",
        "x.__class__",
        "x._secret",
        "_hidden + 1",
        "d.items()",
        "''.join(['a', 'b'])",
        "(lambda a: a)(1)",
        "(y := 1)",
        "f'{x}'",
        "[i for i in xs]",
        "{i: i for i in xs}",
        "{1, 2, 3}",
        "(i for i in xs)",
        "xs[0:2]",
        "fn(a=1)",
        "len(*xs)",
        "{**d}",
        "9 ** 9 ** 9",
        "1 << 100",
        "1 & 2",
        "x is None",
        "x is not None",
        "~1",
        "10000001",
        "float('nan')",
        "''",
    ],
)
def test_sandbox_rejects_unsafe_syntax_and_calls(payload: str) -> None:
    if payload == "''":
        assert _ev(payload) == ""
        return
    with pytest.raises(ExprError):
        compile_expr(payload)


def test_dos_bounds_rejected() -> None:
    # AST node count bomb (wide shallow list expression).
    with pytest.raises(ExprError, match="node count"):
        compile_expr("[" + ", ".join(["1 + 2"] * 50) + "]")

    # AST depth bomb (nested list nodes, since parens are stripped by ast.parse).
    with pytest.raises(ExprError, match="depth"):
        compile_expr("[" * 25 + "1" + "]" * 25)

    # Expression length bomb.
    with pytest.raises(ExprError, match="length"):
        compile_expr("1 + " * 600 + "1")

    # Sequence repetition DoS.
    with pytest.raises(ExprError, match="numeric"):
        _ev("'a' * 10000")
    with pytest.raises(ExprError, match="numeric"):
        _ev("[0] * 10000")

    # Integer multiplication overflow guard.
    with pytest.raises(ExprError, match="multiplication"):
        _ev("a * b", {"a": 100_000, "b": 100_000}, limits=EvalLimits(max_int_abs=1_000_000))

    # String & list concatenation bounds.
    with pytest.raises(ExprError, match="String concatenation"):
        _ev("s + s", {"s": "abcdef"}, limits=EvalLimits(max_str_len=10))
    with pytest.raises(ExprError, match="List concatenation"):
        _ev("xs + xs", {"xs": [1, 2, 3]}, limits=EvalLimits(max_collection_len=5))


def test_strict_type_coercion_traps() -> None:
    assert _ev("true == 1") is False
    assert _ev("false == 0") is False
    assert _ev("true != 1") is True
    assert _ev("false == false") is True
    assert _ev("true in [1, 2]") is False
    assert _ev("1 in [true, false]") is False
    assert _ev("count([1, true, 1], true)") == 1
    assert _ev("1 == 1.0") is True
    assert _ev("-0.0") == 0.0
    assert str(_ev("-0.0")) == "0.0"

    for bad in [
        "true + 1",
        "-true",
        "+false",
        "not 1",
        "1 and true",
        "false or 0",
        "true if 1 else false",
        "1 < '2'",
        "true < 2",
        "sum([1, true])",
        "all([1])",
        "any([0])",
        "abs(true)",
        "sorted([1, 'a'])",
        "min(1, true)",
        "1 / 0",
        "1 // 0",
        "1 % 0",
        "xs[-1]",
        "xs[true]",
        "d['missing']",
        "d.missing",
    ]:
        with pytest.raises(ExprError):
            _ev(bad, {"xs": [10, 20], "d": {"a": 1}})


def test_non_finite_floats_rejected() -> None:
    with pytest.raises(ExprError, match="Non-finite"):
        _ev("x + 1", {"x": float("nan")})
    with pytest.raises(ExprError, match="Non-finite"):
        _ev("x", {"x": float("inf")})
    with pytest.raises(ExprError, match="Float literal magnitude"):
        _ev("1e308 * 1e308")
    with pytest.raises(ExprError, match="Float magnitude"):
        _ev("x * x", {"x": 1e7})


def test_mutation_isolation_and_short_circuit() -> None:
    env: dict[str, object] = {"xs": [1, 2], "d": {"a": 10}}
    out = _ev("xs", env)
    assert isinstance(out, list)
    out.append(999)
    assert env["xs"] == [1, 2]

    # Short-circuiting prevents missing-key errors when guarded.
    assert _ev("has_key(d, 'missing') and d.missing == 1", env) is False
    assert _ev("not has_key(d, 'a') or d.a == 10", env) is True

    # Safe functions & chaining.
    assert _ev("1 < x <= 5 and x in [2, 3]", {"x": 3}) is True
    assert _ev("coalesce(null, none, 'ok')") == "ok"
    assert _ev("clamp(15, 0, 10)") == 10
    assert _ev("keys(d)", {"d": {"b": 2, "a": 1}}) == ["a", "b"]
    assert _ev("values(d)", {"d": {"b": 2, "a": 1}}) == [1, 2]
    assert _ev("distinct([1, true, 1, 2, true])") == [1, True, 2]
    assert _ev("startswith('pay_1', 'pay_') and endswith('pay_1', '_1')") is True
