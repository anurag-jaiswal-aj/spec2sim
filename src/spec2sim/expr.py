"""Total, side-effect-free AST expression evaluator for Spec2Sim.

Never calls Python ``eval``/``exec``, ``getattr``, or arbitrary object methods.
All expressions are parsed once, checked against strict structural/size bounds,
and evaluated over canonical JSON-compatible values with strict typing
(no ``bool == int`` coercion, no non-finite floats, no sequence-multiply DoS).
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_MAX_EXPR_LEN = 2048
DEFAULT_MAX_AST_NODES = 128
DEFAULT_MAX_AST_DEPTH = 16
DEFAULT_MAX_INT_ABS = 10_000_000
DEFAULT_MAX_FLOAT_ABS = 1e12
DEFAULT_MAX_STR_LEN = 4096
DEFAULT_MAX_COLLECTION_LEN = 128
DEFAULT_MAX_TOTAL_ELEMENTS = 4096

_LITERAL_NAMES: dict[str, Any] = {
    "true": True,
    "false": False,
    "null": None,
    "none": None,
    "True": True,
    "False": False,
    "None": None,
}

RESERVED_EXPR_NAMES: frozenset[str] = frozenset(
    {
        "true",
        "false",
        "null",
        "none",
        "True",
        "False",
        "None",
        "clock",
        "prev",
        "state",
        "actor",
        "action",
        "params",
        "msg",
        "msg_id",
        "msg_deliveries",
        "msg_sent_at",
    }
)


class ExprError(ValueError):
    """Raised on unsafe, malformed, or runtime-failing expressions."""


@dataclass(frozen=True, slots=True)
class EvalLimits:
    max_int_abs: int = DEFAULT_MAX_INT_ABS
    max_float_abs: float = DEFAULT_MAX_FLOAT_ABS
    max_str_len: int = DEFAULT_MAX_STR_LEN
    max_collection_len: int = DEFAULT_MAX_COLLECTION_LEN
    max_total_elements: int = DEFAULT_MAX_TOTAL_ELEMENTS


@dataclass(frozen=True, slots=True)
class CompiledExpr:
    source: str
    tree: ast.Expression
    referenced_names: frozenset[str]
    attr_accesses: frozenset[tuple[str, str]]
    node_count: int
    depth: int


def is_exact_int(value: Any) -> bool:
    return type(value) is int


def is_exact_num(value: Any) -> bool:
    return type(value) in (int, float)


def is_exact_bool(value: Any) -> bool:
    return type(value) is bool


def check_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ExprError(f"Non-finite float value is disallowed: {value!r}")
    return 0.0 if value == 0.0 else value


def _check_float_bound(value: float, limits: EvalLimits) -> float:
    out = check_finite(value)
    if abs(out) > limits.max_float_abs:
        raise ExprError(f"Float magnitude exceeds limit {limits.max_float_abs}: {out}")
    return out


def _check_int_bound(value: int, limits: EvalLimits) -> int:
    if abs(value) > limits.max_int_abs:
        raise ExprError(f"Integer magnitude exceeds limit {limits.max_int_abs}: {value}")
    return value


def _check_str_bound(value: str, limits: EvalLimits) -> str:
    if len(value) > limits.max_str_len:
        raise ExprError(f"String length {len(value)} exceeds limit {limits.max_str_len}")
    return value


def _check_seq_bound(value: list[Any], limits: EvalLimits) -> list[Any]:
    if len(value) > limits.max_collection_len:
        raise ExprError(f"Collection length {len(value)} exceeds limit {limits.max_collection_len}")
    return value


def strict_eq(left: Any, right: Any) -> bool:
    """Strict equality that never treats bool as int or crosses container types."""
    lt = type(left)
    rt = type(right)
    if lt is bool or rt is bool:
        return lt is rt and bool(left) is bool(right)
    if left is None or right is None:
        return left is right
    if lt in (int, float) and rt in (int, float):
        if lt is float and not math.isfinite(left):
            raise ExprError("Non-finite float in comparison")
        if rt is float and not math.isfinite(right):
            raise ExprError("Non-finite float in comparison")
        return bool(left == right)
    if lt is not rt:
        return False
    if lt is str:
        return bool(left == right)
    if lt is list or lt is tuple:
        if len(left) != len(right):
            return False
        return all(strict_eq(a, b) for a, b in zip(left, right, strict=True))
    if lt is dict:
        if left.keys() != right.keys():
            return False
        return all(strict_eq(left[k], right[k]) for k in left)
    raise ExprError(f"Unsupported value type in equality check: {lt.__name__}")


def _strict_ord(left: Any, right: Any) -> int:
    lt = type(left)
    rt = type(right)
    if lt in (int, float) and rt in (int, float):
        if lt is float:
            check_finite(left)
        if rt is float:
            check_finite(right)
        if left < right:
            return -1
        if left > right:
            return 1
        return 0
    if lt is str and rt is str:
        if left < right:
            return -1
        if left > right:
            return 1
        return 0
    raise ExprError(f"Cannot order values of types {lt.__name__} and {rt.__name__}")


def _strict_in(item: Any, container: Any) -> bool:
    ct = type(container)
    if ct is list or ct is tuple:
        return any(strict_eq(item, elem) for elem in container)
    if ct is dict:
        if type(item) is not str:
            raise ExprError(f"Dict membership key must be str, got {type(item).__name__}")
        return item in container
    if ct is str:
        if type(item) is not str:
            raise ExprError(f"String membership item must be str, got {type(item).__name__}")
        return item in container
    raise ExprError(f"Operator 'in' unsupported for container type {ct.__name__}")


def _clone_value(
    value: Any,
    limits: EvalLimits,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> Any:
    if _budget is None:
        _budget = [limits.max_total_elements]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise ExprError(f"Value total element count exceeds limit {limits.max_total_elements}")
    if _depth > 32:
        raise ExprError("Value nesting depth exceeds limit (32)")
    vt = type(value)
    if value is None or vt is bool:
        return value
    if vt is int:
        return _check_int_bound(value, limits)
    if vt is float:
        return _check_float_bound(value, limits)
    if vt is str:
        return _check_str_bound(value, limits)
    if vt is list:
        _check_seq_bound(value, limits)
        return [_clone_value(item, limits, _depth + 1, _budget) for item in value]
    if vt is tuple:
        if len(value) > limits.max_collection_len:
            raise ExprError(
                f"Collection length {len(value)} exceeds limit {limits.max_collection_len}"
            )
        return [_clone_value(item, limits, _depth + 1, _budget) for item in value]
    if vt is dict:
        if len(value) > limits.max_collection_len:
            raise ExprError(f"Mapping size {len(value)} exceeds limit {limits.max_collection_len}")
        out: dict[str, Any] = {}
        for k, v in value.items():
            if type(k) is not str:
                raise ExprError(f"Dict keys must be str, got {type(k).__name__}")
            out[_check_str_bound(k, limits)] = _clone_value(v, limits, _depth + 1, _budget)
        return out
    raise ExprError(f"Unsupported value type: {vt.__name__}")


def _fn_len(args: list[Any], _limits: EvalLimits) -> int:
    if len(args) != 1:
        raise ExprError("len() expects exactly 1 argument")
    arg = args[0]
    if type(arg) not in (list, tuple, dict, str):
        raise ExprError(f"len() unsupported for {type(arg).__name__}")
    return len(arg)


def _fn_min_max(is_max: bool, args: list[Any], _limits: EvalLimits) -> Any:
    if len(args) == 1 and type(args[0]) in (list, tuple):
        items = list(args[0])
    elif len(args) >= 2:
        items = args
    else:
        name = "max" if is_max else "min"
        raise ExprError(f"{name}() expects a non-empty list or >= 2 arguments")
    if not items:
        name = "max" if is_max else "min"
        raise ExprError(f"{name}() received empty collection")
    best = items[0]
    for item in items[1:]:
        cmp = _strict_ord(item, best)
        if (is_max and cmp > 0) or (not is_max and cmp < 0):
            best = item
    return best


def _fn_min(args: list[Any], limits: EvalLimits) -> Any:
    return _fn_min_max(False, args, limits)


def _fn_max(args: list[Any], limits: EvalLimits) -> Any:
    return _fn_min_max(True, args, limits)


def _fn_sum(args: list[Any], limits: EvalLimits) -> int | float:
    if len(args) != 1 or type(args[0]) not in (list, tuple):
        raise ExprError("sum() expects exactly 1 list argument")
    total: int | float = 0
    for item in args[0]:
        if not is_exact_num(item):
            raise ExprError(f"sum() elements must be numeric, got {type(item).__name__}")
        if type(item) is float:
            _check_float_bound(item, limits)
        total = total + item
        if type(total) is int:
            _check_int_bound(total, limits)
        else:
            total = _check_float_bound(total, limits)
    return total


def _fn_abs(args: list[Any], limits: EvalLimits) -> int | float:
    if len(args) != 1 or not is_exact_num(args[0]):
        raise ExprError("abs() expects exactly 1 numeric argument")
    val = abs(args[0])
    if type(val) is int:
        return _check_int_bound(val, limits)
    return _check_float_bound(val, limits)


def _fn_all(args: list[Any], _limits: EvalLimits) -> bool:
    if len(args) != 1 or type(args[0]) not in (list, tuple):
        raise ExprError("all() expects exactly 1 list argument")
    for item in args[0]:
        if not is_exact_bool(item):
            raise ExprError(f"all() elements must be bool, got {type(item).__name__}")
        if not item:
            return False
    return True


def _fn_any(args: list[Any], _limits: EvalLimits) -> bool:
    if len(args) != 1 or type(args[0]) not in (list, tuple):
        raise ExprError("any() expects exactly 1 list argument")
    for item in args[0]:
        if not is_exact_bool(item):
            raise ExprError(f"any() elements must be bool, got {type(item).__name__}")
        if item:
            return True
    return False


def _fn_has_key(args: list[Any], _limits: EvalLimits) -> bool:
    if len(args) != 2:
        raise ExprError("has_key() expects (dict, key)")
    mapping, key = args
    if type(mapping) is not dict:
        raise ExprError(f"has_key() first argument must be dict, got {type(mapping).__name__}")
    if type(key) is not str:
        raise ExprError(f"has_key() key must be str, got {type(key).__name__}")
    return key in mapping


def _fn_get(args: list[Any], _limits: EvalLimits) -> Any:
    if len(args) not in (2, 3):
        raise ExprError("get() expects (dict, key[, default])")
    mapping, key = args[0], args[1]
    default = args[2] if len(args) == 3 else None
    if type(mapping) is not dict:
        raise ExprError(f"get() first argument must be dict, got {type(mapping).__name__}")
    if type(key) is not str:
        raise ExprError(f"get() key must be str, got {type(key).__name__}")
    return mapping.get(key, default)


def _fn_keys(args: list[Any], _limits: EvalLimits) -> list[str]:
    if len(args) != 1 or type(args[0]) is not dict:
        raise ExprError("keys() expects exactly 1 dict argument")
    return sorted(args[0].keys())


def _fn_values(args: list[Any], _limits: EvalLimits) -> list[Any]:
    if len(args) != 1 or type(args[0]) is not dict:
        raise ExprError("values() expects exactly 1 dict argument")
    return [args[0][k] for k in sorted(args[0].keys())]


def _fn_count(args: list[Any], _limits: EvalLimits) -> int:
    if len(args) != 2 or type(args[0]) not in (list, tuple):
        raise ExprError("count() expects (list, item)")
    return sum(1 for item in args[0] if strict_eq(item, args[1]))


def _fn_sorted(args: list[Any], _limits: EvalLimits) -> list[Any]:
    if len(args) != 1 or type(args[0]) not in (list, tuple):
        raise ExprError("sorted() expects exactly 1 list argument")
    items = list(args[0])
    if len(items) <= 1:
        return items
    # Validate all elements are mutually orderable (all numeric or all str).
    first = items[0]
    for item in items[1:]:
        _strict_ord(item, first)
    return sorted(items)


def _fn_clamp(args: list[Any], limits: EvalLimits) -> int | float:
    if len(args) != 3 or not all(is_exact_num(a) for a in args):
        raise ExprError("clamp() expects (num, lo, hi)")
    x, lo, hi = args
    if _strict_ord(lo, hi) > 0:
        raise ExprError("clamp() requires lo <= hi")
    if _strict_ord(x, lo) < 0:
        out = lo
    elif _strict_ord(x, hi) > 0:
        out = hi
    else:
        out = x
    return _check_int_bound(out, limits) if type(out) is int else _check_float_bound(out, limits)


def _fn_startswith(args: list[Any], _limits: EvalLimits) -> bool:
    if len(args) != 2 or type(args[0]) is not str or type(args[1]) is not str:
        raise ExprError("startswith() expects (str, str)")
    return args[0].startswith(args[1])


def _fn_endswith(args: list[Any], _limits: EvalLimits) -> bool:
    if len(args) != 2 or type(args[0]) is not str or type(args[1]) is not str:
        raise ExprError("endswith() expects (str, str)")
    return args[0].endswith(args[1])


def _fn_coalesce(args: list[Any], _limits: EvalLimits) -> Any:
    for arg in args:
        if arg is not None:
            return arg
    return None


def _fn_distinct(args: list[Any], _limits: EvalLimits) -> list[Any]:
    if len(args) != 1 or type(args[0]) not in (list, tuple):
        raise ExprError("distinct() expects exactly 1 list argument")
    out: list[Any] = []
    for item in args[0]:
        if not any(strict_eq(item, existing) for existing in out):
            out.append(item)
    return out


SafeFn = Callable[[list[Any], EvalLimits], Any]

SAFE_FUNCTIONS: dict[str, SafeFn] = {
    "len": _fn_len,
    "min": _fn_min,
    "max": _fn_max,
    "sum": _fn_sum,
    "abs": _fn_abs,
    "all": _fn_all,
    "any": _fn_any,
    "has_key": _fn_has_key,
    "get": _fn_get,
    "keys": _fn_keys,
    "values": _fn_values,
    "count": _fn_count,
    "sorted": _fn_sorted,
    "clamp": _fn_clamp,
    "startswith": _fn_startswith,
    "endswith": _fn_endswith,
    "coalesce": _fn_coalesce,
    "distinct": _fn_distinct,
}

_ALLOWED_BOOL_OPS = (ast.And, ast.Or)
_ALLOWED_UNARY_OPS = (ast.Not, ast.UAdd, ast.USub)
_ALLOWED_BIN_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
_ALLOWED_CMP_OPS = (
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
)


def compile_expr(
    source: str,
    *,
    max_length: int = DEFAULT_MAX_EXPR_LEN,
    max_nodes: int = DEFAULT_MAX_AST_NODES,
    max_depth: int = DEFAULT_MAX_AST_DEPTH,
) -> CompiledExpr:
    """Parse and statically validate an expression against the strict AST allowlist."""
    if type(source) is not str:
        raise ExprError(f"Expression must be a string, got {type(source).__name__}")
    if not source.strip():
        raise ExprError("Expression must not be empty")
    if len(source) > max_length:
        raise ExprError(f"Expression length {len(source)} exceeds limit {max_length}")

    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as exc:
        raise ExprError(f"Invalid expression syntax in {source!r}: {exc.msg}") from exc
    except RecursionError as exc:
        raise ExprError("Expression nesting exceeds parser recursion limit") from exc

    referenced: set[str] = set()
    attr_accesses: set[tuple[str, str]] = set()
    node_count = 0
    max_seen_depth = 0

    def visit(node: ast.AST, depth: int, *, is_call_func: bool = False) -> None:
        nonlocal node_count, max_seen_depth
        node_count += 1
        if node_count > max_nodes:
            raise ExprError(f"Expression AST exceeds max node count ({max_nodes})")
        if depth > max_depth:
            raise ExprError(f"Expression AST exceeds max depth ({max_depth})")
        if depth > max_seen_depth:
            max_seen_depth = depth

        if isinstance(node, ast.Expression):
            visit(node.body, depth + 1)
            return

        if isinstance(node, ast.Constant):
            val = node.value
            if val is None or type(val) in (bool, int, str):
                if type(val) is int and abs(val) > DEFAULT_MAX_INT_ABS:
                    raise ExprError(
                        f"Integer literal magnitude exceeds limit {DEFAULT_MAX_INT_ABS}: {val}"
                    )
                if type(val) is str and len(val) > DEFAULT_MAX_STR_LEN:
                    raise ExprError(f"String literal exceeds limit {DEFAULT_MAX_STR_LEN}")
                return
            if type(val) is float:
                finite = check_finite(val)
                if abs(finite) > DEFAULT_MAX_FLOAT_ABS:
                    raise ExprError(
                        f"Float literal magnitude exceeds limit {DEFAULT_MAX_FLOAT_ABS}: {finite}"
                    )
                return
            raise ExprError(f"Disallowed literal type: {type(val).__name__}")

        if isinstance(node, ast.Name):
            name = node.id
            if name.startswith("_"):
                raise ExprError(f"Identifiers starting with '_' are forbidden: {name!r}")
            if is_call_func:
                if name not in SAFE_FUNCTIONS:
                    raise ExprError(f"Call to disallowed function: {name!r}")
                return
            if name in _LITERAL_NAMES:
                return
            referenced.add(name)
            return

        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOL_OPS):
                raise ExprError(f"Disallowed boolean operator: {type(node.op).__name__}")
            for bool_val in node.values:
                visit(bool_val, depth + 1)
            return

        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARY_OPS):
                raise ExprError(f"Disallowed unary operator: {type(node.op).__name__}")
            visit(node.operand, depth + 1)
            return

        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BIN_OPS):
                raise ExprError(f"Disallowed binary operator: {type(node.op).__name__}")
            visit(node.left, depth + 1)
            visit(node.right, depth + 1)
            return

        if isinstance(node, ast.Compare):
            visit(node.left, depth + 1)
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMP_OPS):
                    raise ExprError(f"Disallowed comparison operator: {type(op).__name__}")
            for comp in node.comparators:
                visit(comp, depth + 1)
            return

        if isinstance(node, ast.IfExp):
            visit(node.test, depth + 1)
            visit(node.body, depth + 1)
            visit(node.orelse, depth + 1)
            return

        if isinstance(node, ast.List | ast.Tuple):
            if len(node.elts) > DEFAULT_MAX_COLLECTION_LEN:
                raise ExprError(
                    f"Literal collection length exceeds limit {DEFAULT_MAX_COLLECTION_LEN}"
                )
            for elt in node.elts:
                visit(elt, depth + 1)
            return

        if isinstance(node, ast.Dict):
            if len(node.keys) > DEFAULT_MAX_COLLECTION_LEN:
                raise ExprError(f"Literal dict size exceeds limit {DEFAULT_MAX_COLLECTION_LEN}")
            seen_keys: set[str] = set()
            for key, dict_val in zip(node.keys, node.values, strict=True):
                if key is None:
                    raise ExprError("Dict unpacking (**x) is disallowed")
                if not (isinstance(key, ast.Constant) and type(key.value) is str):
                    raise ExprError("Dict literal keys must be string constants")
                if key.value in seen_keys:
                    raise ExprError(f"Duplicate key in dict literal: {key.value!r}")
                seen_keys.add(key.value)
                visit(key, depth + 1)
                visit(dict_val, depth + 1)
            return

        if isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                raise ExprError("Slice expressions are disallowed")
            visit(node.value, depth + 1)
            visit(node.slice, depth + 1)
            return

        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ExprError(f"Attribute access starting with '_' is forbidden: {node.attr!r}")
            if isinstance(node.value, ast.Name) and node.value.id not in _LITERAL_NAMES:
                attr_accesses.add((node.value.id, node.attr))
            visit(node.value, depth + 1)
            return

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ExprError("Only direct calls to allowlisted functions are permitted")
            if node.keywords:
                raise ExprError("Keyword arguments are not supported in expressions")
            visit(node.func, depth + 1, is_call_func=True)
            if len(node.args) > DEFAULT_MAX_COLLECTION_LEN:
                raise ExprError("Too many function arguments")
            for arg in node.args:
                if isinstance(arg, ast.Starred):
                    raise ExprError("Starred arguments (*args) are disallowed")
                visit(arg, depth + 1)
            return

        raise ExprError(f"Disallowed syntax construct: {type(node).__name__}")

    visit(tree, 0)
    return CompiledExpr(
        source=source,
        tree=tree,
        referenced_names=frozenset(referenced),
        attr_accesses=frozenset(attr_accesses),
        node_count=node_count,
        depth=max_seen_depth,
    )


def eval_expr(
    compiled: CompiledExpr,
    env: Mapping[str, Any],
    *,
    limits: EvalLimits | None = None,
) -> Any:
    """Evaluate a pre-compiled expression in ``env`` with strict safety checks."""
    eff_limits = limits or EvalLimits()
    _budget = [eff_limits.max_total_elements]

    def _spend(amount: int = 1) -> None:
        _budget[0] -= amount
        if _budget[0] < 0:
            raise ExprError(
                f"Value total element count exceeds limit {eff_limits.max_total_elements}"
            )

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)

        if isinstance(node, ast.Constant):
            val = node.value
            if type(val) is float:
                return _check_float_bound(val, eff_limits)
            if type(val) is int:
                return _check_int_bound(val, eff_limits)
            if type(val) is str:
                return _check_str_bound(val, eff_limits)
            return val

        if isinstance(node, ast.Name):
            if node.id in _LITERAL_NAMES:
                return _LITERAL_NAMES[node.id]
            if node.id not in env:
                raise ExprError(f"Unknown identifier: {node.id!r}")
            return _clone_value(env[node.id], eff_limits, _budget=_budget)

        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for val_node in node.values:
                    res = _eval(val_node)
                    if not is_exact_bool(res):
                        raise ExprError(f"'and' requires bool operands, got {type(res).__name__}")
                    if not res:
                        return False
                return True
            if isinstance(node.op, ast.Or):
                for val_node in node.values:
                    res = _eval(val_node)
                    if not is_exact_bool(res):
                        raise ExprError(f"'or' requires bool operands, got {type(res).__name__}")
                    if res:
                        return True
                return False

        if isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            if isinstance(node.op, ast.Not):
                if not is_exact_bool(operand):
                    raise ExprError(f"'not' requires bool operand, got {type(operand).__name__}")
                return not operand
            if isinstance(node.op, ast.UAdd):
                if not is_exact_num(operand):
                    raise ExprError(
                        f"Unary '+' requires numeric operand, got {type(operand).__name__}"
                    )
                return operand
            if isinstance(node.op, ast.USub):
                if not is_exact_num(operand):
                    raise ExprError(
                        f"Unary '-' requires numeric operand, got {type(operand).__name__}"
                    )
                out = -operand
                return (
                    _check_int_bound(out, eff_limits)
                    if type(out) is int
                    else _check_float_bound(out, eff_limits)
                )

        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                if is_exact_num(left) and is_exact_num(right):
                    res = left + right
                    return (
                        _check_int_bound(res, eff_limits)
                        if type(res) is int
                        else _check_float_bound(res, eff_limits)
                    )
                if type(left) is str and type(right) is str:
                    if len(left) + len(right) > eff_limits.max_str_len:
                        raise ExprError(
                            f"String concatenation exceeds limit {eff_limits.max_str_len}"
                        )
                    return left + right
                if type(left) is list and type(right) is list:
                    if len(left) + len(right) > eff_limits.max_collection_len:
                        raise ExprError(
                            f"List concatenation exceeds limit {eff_limits.max_collection_len}"
                        )
                    _spend(1 + len(left) + len(right))
                    return [*left, *right]
                raise ExprError(
                    f"Operator '+' unsupported for {type(left).__name__} and {type(right).__name__}"
                )

            if not (is_exact_num(left) and is_exact_num(right)):
                raise ExprError(
                    f"Arithmetic operator {type(node.op).__name__} requires numeric operands, "
                    f"got {type(left).__name__} and {type(right).__name__}"
                )

            if isinstance(node.op, ast.Sub):
                res = left - right
            elif isinstance(node.op, ast.Mult):
                # Reject huge products before allocating giant ints.
                if (
                    type(left) is int
                    and type(right) is int
                    and (
                        abs(left) > eff_limits.max_int_abs
                        or abs(right) > eff_limits.max_int_abs
                        or (left != 0 and abs(right) > eff_limits.max_int_abs // abs(left))
                    )
                ):
                    raise ExprError(
                        f"Integer multiplication exceeds limit {eff_limits.max_int_abs}"
                    )
                res = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise ExprError("Division by zero")
                res = left / right
            elif isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ExprError("Floor division by zero")
                res = left // right
            elif isinstance(node.op, ast.Mod):
                if right == 0:
                    raise ExprError("Modulo by zero")
                res = left % right
            else:
                raise ExprError(f"Disallowed binary operator: {type(node.op).__name__}")

            if type(res) is int:
                return _check_int_bound(res, eff_limits)
            return _check_float_bound(res, eff_limits)

        if isinstance(node, ast.Compare):
            left = _eval(node.left)
            for op, comp_node in zip(node.ops, node.comparators, strict=True):
                right = _eval(comp_node)
                if isinstance(op, ast.Eq):
                    ok = strict_eq(left, right)
                elif isinstance(op, ast.NotEq):
                    ok = not strict_eq(left, right)
                elif isinstance(op, ast.Lt):
                    ok = _strict_ord(left, right) < 0
                elif isinstance(op, ast.LtE):
                    ok = _strict_ord(left, right) <= 0
                elif isinstance(op, ast.Gt):
                    ok = _strict_ord(left, right) > 0
                elif isinstance(op, ast.GtE):
                    ok = _strict_ord(left, right) >= 0
                elif isinstance(op, ast.In):
                    ok = _strict_in(left, right)
                elif isinstance(op, ast.NotIn):
                    ok = not _strict_in(left, right)
                else:
                    raise ExprError(f"Disallowed comparison operator: {type(op).__name__}")
                if not ok:
                    return False
                left = right
            return True

        if isinstance(node, ast.IfExp):
            cond = _eval(node.test)
            if not is_exact_bool(cond):
                raise ExprError(
                    f"Conditional expression test must be bool, got {type(cond).__name__}"
                )
            return _eval(node.body) if cond else _eval(node.orelse)

        if isinstance(node, ast.List | ast.Tuple):
            items = [_eval(elt) for elt in node.elts]
            _spend(1 + len(items))
            return _check_seq_bound(items, eff_limits)

        if isinstance(node, ast.Dict):
            out_dict: dict[str, Any] = {}
            _spend(1)
            for key_node, val_node in zip(node.keys, node.values, strict=True):
                assert key_node is not None
                key_val = _eval(key_node)
                if type(key_val) is not str:
                    raise ExprError("Dict literal keys must be strings")
                out_dict[key_val] = _eval(val_node)
                _spend(1)
                if len(out_dict) > eff_limits.max_collection_len:
                    raise ExprError(
                        f"Mapping size {len(out_dict)} exceeds limit "
                        f"{eff_limits.max_collection_len}"
                    )
            return out_dict

        if isinstance(node, ast.Subscript):
            container = _eval(node.value)
            idx = _eval(node.slice)
            if type(container) is dict:
                if type(idx) is not str:
                    raise ExprError(f"Dict subscript must be str, got {type(idx).__name__}")
                if idx not in container:
                    raise ExprError(f"Missing dict key: {idx!r}")
                return container[idx]
            if type(container) is list:
                if not is_exact_int(idx):
                    raise ExprError(f"List index must be int, got {type(idx).__name__}")
                if idx < 0 or idx >= len(container):
                    raise ExprError(f"List index out of bounds: {idx} (len={len(container)})")
                return container[idx]
            raise ExprError(f"Subscript unsupported for type {type(container).__name__}")

        if isinstance(node, ast.Attribute):
            # Strict dict-only field access; never invokes Python getattr().
            container = _eval(node.value)
            if type(container) is not dict:
                raise ExprError(
                    f"Field access '.{node.attr}' requires dict value, "
                    f"got {type(container).__name__}"
                )
            if node.attr not in container:
                raise ExprError(f"Missing field '.{node.attr}'")
            return container[node.attr]

        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            fn = SAFE_FUNCTIONS[node.func.id]
            args = [_eval(arg) for arg in node.args]
            return _clone_value(fn(args, eff_limits), eff_limits, _budget=_budget)

        raise ExprError(f"Unsupported AST node at evaluation time: {type(node).__name__}")

    return _eval(compiled.tree)
