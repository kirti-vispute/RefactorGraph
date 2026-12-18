# -*- coding: utf-8 -*-
"""Rule-based (NOT model-predicted) detectors for two extra code smells.

The trained RefactorGraph model only knows three smells (Long Method,
Feature Envy, God Class); adding a smell to it would need new labels and a
retrain, which is deliberately out of scope for the frozen checkpoint. These
two smells are instead measured directly from the AST with well-known,
published thresholds, and are reported separately from the model's output
(`rule_smells`, `detector: "rule"`) so the "Model Score" semantics of the
three model smells stay untouched:

  * Long Parameter List  -> refactoring: Introduce Parameter Object
      flagged when a def takes MORE THAN 5 parameters (pylint R0913's default
      `max-args=5`), counting positional-only, positional, keyword-only,
      *args and **kwargs, but not a leading `self`/`cls`.
  * Complex Method       -> refactoring: Decompose Conditional / Extract Method
      flagged when McCabe cyclomatic complexity is MORE THAN 10 (McCabe's own
      recommended ceiling, and the usual flake8 `max-complexity` value).

Counting is done on the stdlib `ast` of each def's own body; nested
defs/classes are separate units (they get their own finding), so a closure's
branches never inflate its parent's score.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import List, Optional

LONG_PARAM_THRESHOLD = 5  # flagged when param_count > this
COMPLEXITY_THRESHOLD = 10  # flagged when cyclomatic complexity > this

SMELL_LONG_PARAMETER_LIST = "long_parameter_list"
SMELL_COMPLEX_METHOD = "complex_method"

RULE_SMELL_LABELS = {
    SMELL_LONG_PARAMETER_LIST: "Long Parameter List",
    SMELL_COMPLEX_METHOD: "Complex Method",
}
RULE_SMELL_REFACTORINGS = {
    SMELL_LONG_PARAMETER_LIST: "Introduce Parameter Object",
    SMELL_COMPLEX_METHOD: "Decompose Conditional / Extract Method",
}

_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPE_BARRIERS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


@dataclass
class RuleFinding:
    smell: str
    label: str
    name: str  # qualified name, e.g. "Order.compute_total" or "helper"
    node_type: str  # "method" | "function"
    class_name: Optional[str]
    line_start: int
    line_end: int
    metric: str  # "parameters" | "cyclomatic_complexity"
    value: int
    threshold: int
    explanation: str
    refactoring: str
    detector: str = "rule"
    node_id: Optional[str] = None  # filled in by the caller once graph ids are known

    def to_dict(self) -> dict:
        return asdict(self)


def parameter_count(fn: ast.AST, is_method: bool) -> int:
    a = fn.args
    names = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args]
    if is_method and names and names[0] in ("self", "cls"):
        names = names[1:]
    count = len(names) + len(a.kwonlyargs)
    if a.vararg:
        count += 1
    if a.kwarg:
        count += 1
    return count


def cyclomatic_complexity(fn: ast.AST) -> int:
    """McCabe complexity of one def: 1 + decision points in its own body
    (nested defs/classes excluded -- they are scored on their own)."""
    points = 0
    # Only the def's own body counts: decorators, defaults and annotations
    # are not part of its control flow.
    stack: List[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPE_BARRIERS):
            continue
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While)):
            points += 1
        elif isinstance(node, ast.ExceptHandler):
            points += 1
        elif isinstance(node, ast.BoolOp):
            points += len(node.values) - 1
        elif isinstance(node, ast.comprehension):
            points += 1 + len(node.ifs)
        elif hasattr(ast, "match_case") and isinstance(node, ast.match_case):
            points += 1
        stack.extend(ast.iter_child_nodes(node))
    return 1 + points


def _walk(node: ast.AST, scope: List[tuple], out: List[RuleFinding]) -> None:
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            _walk(child, scope + [("class", child.name, child.name)], out)
        elif isinstance(child, _DEF_TYPES):
            is_method = bool(scope) and scope[-1][0] == "class"
            class_name = scope[-1][1] if is_method else None
            # Same naming scheme as ml/preprocessing/ast_parser.py so findings
            # line up with the model's node names.
            if is_method:
                qualname = f"{class_name}.{child.name}"
            elif scope and scope[-1][0] == "function":
                qualname = f"{scope[-1][2]}.<locals>.{child.name}"
            else:
                qualname = child.name
            end = getattr(child, "end_lineno", child.lineno)
            n_params = parameter_count(child, is_method)
            if n_params > LONG_PARAM_THRESHOLD:
                out.append(RuleFinding(
                    smell=SMELL_LONG_PARAMETER_LIST, label=RULE_SMELL_LABELS[SMELL_LONG_PARAMETER_LIST],
                    name=qualname, node_type="method" if is_method else "function", class_name=class_name,
                    line_start=child.lineno, line_end=end, metric="parameters", value=n_params,
                    threshold=LONG_PARAM_THRESHOLD,
                    explanation=f"{n_params} parameters (limit {LONG_PARAM_THRESHOLD})",
                    refactoring=RULE_SMELL_REFACTORINGS[SMELL_LONG_PARAMETER_LIST],
                ))
            cc = cyclomatic_complexity(child)
            if cc > COMPLEXITY_THRESHOLD:
                out.append(RuleFinding(
                    smell=SMELL_COMPLEX_METHOD, label=RULE_SMELL_LABELS[SMELL_COMPLEX_METHOD],
                    name=qualname, node_type="method" if is_method else "function", class_name=class_name,
                    line_start=child.lineno, line_end=end, metric="cyclomatic_complexity", value=cc,
                    threshold=COMPLEXITY_THRESHOLD,
                    explanation=f"cyclomatic complexity {cc} (limit {COMPLEXITY_THRESHOLD})",
                    refactoring=RULE_SMELL_REFACTORINGS[SMELL_COMPLEX_METHOD],
                ))
            _walk(child, scope + [("function", child.name, qualname)], out)
        else:
            _walk(child, scope, out)


def detect_rule_smells(source: str, filename: str = "<string>") -> List[RuleFinding]:
    """Never raises: an unparseable file simply yields no rule findings (the
    model path reports the parse error for that file separately)."""
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    out: List[RuleFinding] = []
    _walk(tree, [], out)
    return out
