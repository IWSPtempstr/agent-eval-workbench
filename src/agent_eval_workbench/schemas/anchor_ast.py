"""Closed AST allowlist shared by behavior-spec schemas and the anchor sandbox.

Pure standard-library module (no project imports) to keep schema validation
free of import cycles.
"""

from __future__ import annotations

import ast

ALLOWED_BUILTINS: frozenset[str] = frozenset(
    {
        "len",
        "range",
        "enumerate",
        "any",
        "all",
        "isinstance",
        "min",
        "max",
        "sorted",
        "set",
        "dict",
        "list",
        "tuple",
        "str",
        "int",
        "float",
        "bool",
        "abs",
        "round",
        "sum",
        "zip",
    }
)

PREBOUND_MODULES: frozenset[str] = frozenset({"re", "json", "math"})

ALLOWED_METHODS: frozenset[str] = frozenset(
    {
        "search",
        "match",
        "findall",
        "fullmatch",
        "loads",
        "dumps",
        "isnan",
        "isinf",
        "floor",
        "ceil",
        "get",
        "items",
        "keys",
        "values",
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "startswith",
        "endswith",
        "replace",
        "find",
        "count",
        "join",
        "append",
        "extend",
        "add",
        "update",
    }
)

_ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.If,
    ast.Expr,
    ast.Break,
    ast.Continue,
    ast.Pass,
    ast.Compare,
    ast.BoolOp,
    ast.BinOp,
    ast.UnaryOp,
    ast.IfExp,
    ast.Call,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Subscript,
    ast.Slice,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.comprehension,
    ast.Attribute,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.UAdd,
    ast.USub,
)


class AnchorAstViolation(ValueError):
    """Structured closed-AST validation violation shared across callers."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def _validate_func_def(node: ast.FunctionDef) -> None:
    if node.name.startswith("_"):
        raise AnchorAstViolation("ast_forbidden_name", "function name cannot start with _")
    if node.decorator_list:
        raise AnchorAstViolation("ast_forbidden_decorator", "decorators are forbidden")
    if node.returns is not None:
        raise AnchorAstViolation("ast_forbidden_annotation", "annotations are forbidden")
    args = node.args
    if (
        args.posonlyargs
        or args.kwonlyargs
        or args.vararg is not None
        or args.kwarg is not None
        or args.defaults
        or args.kw_defaults
    ):
        raise AnchorAstViolation(
            "ast_forbidden_signature",
            "only plain positional parameters without defaults are allowed",
        )
    for arg in args.args:
        if arg.arg.startswith("_") or arg.annotation is not None:
            raise AnchorAstViolation(
                "ast_forbidden_signature",
                "invalid parameter name or annotation",
            )
    if node.name == "find_candidates" and len(args.args) != 1:
        raise AnchorAstViolation(
            "ast_invalid_entry", "find_candidates must accept exactly 1 argument"
        )


def _validate_call(node: ast.Call, local_funcs: set[str]) -> None:
    func = node.func
    if isinstance(func, ast.Name):
        if func.id not in ALLOWED_BUILTINS and func.id not in local_funcs:
            raise AnchorAstViolation(
                "ast_forbidden_call",
                f"call target not in allowlist: {func.id}",
            )
    elif isinstance(func, ast.Attribute):
        if func.attr not in ALLOWED_METHODS:
            raise AnchorAstViolation(
                "ast_forbidden_call",
                f"method call not in allowlist: {func.attr}",
            )
    else:
        raise AnchorAstViolation(
            "ast_forbidden_indirect_call",
            "indirect calls are forbidden",
        )


def validate_anchor_code(code: str) -> None:
    """Validate anchor code against the closed AST allowlist."""

    if not isinstance(code, str) or not code.strip():
        raise AnchorAstViolation("ast_invalid", "anchor code must be a non-empty string")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        raise AnchorAstViolation("ast_syntax_error", "anchor code has syntax error") from None
    local_funcs = {stmt.name for stmt in tree.body if isinstance(stmt, ast.FunctionDef)}
    if "find_candidates" not in local_funcs:
        raise AnchorAstViolation(
            "ast_missing_entry", "anchor code must define find_candidates(trace)"
        )
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise AnchorAstViolation(
                "ast_forbidden_node",
                f"forbidden AST node: {type(node).__name__}",
            )
        if isinstance(node, ast.FunctionDef):
            _validate_func_def(node)
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise AnchorAstViolation(
                    "ast_forbidden_name",
                    "underscore-prefixed names are forbidden",
                )
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise AnchorAstViolation(
                    "ast_forbidden_attr",
                    "underscore-prefixed attributes are forbidden",
                )
            if node.attr not in ALLOWED_METHODS:
                raise AnchorAstViolation(
                    "ast_forbidden_attr",
                    f"attribute not in allowlist: {node.attr}",
                )
        elif isinstance(node, ast.Call):
            _validate_call(node, local_funcs)


__all__ = [
    "ALLOWED_BUILTINS",
    "ALLOWED_METHODS",
    "PREBOUND_MODULES",
    "AnchorAstViolation",
    "validate_anchor_code",
]
