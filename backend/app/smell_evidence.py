# -*- coding: utf-8 -*-
"""Metric corroboration for the three model smells.

The frozen model *approximates* the project's own smell definition
(`ml/preprocessing/label_rules.py`, thresholds in `configs/label_thresholds.json`)
from CodeBERT embeddings + graph structure. Measured on the local VAL repos
that approximation is good but not exact, and it moves when code is merely
reformatted or its docstrings are removed (the metrics do not).

This module re-computes those exact metrics for every definition in a file,
with the *same* parser and rule code the labels were built from, and attaches
the result next to the model's output. Nothing the model says is changed:

* `verdict == "confirmed"`    model flagged it AND the metrics meet the definition
* `verdict == "unconfirmed"`  model flagged it but the metrics are below the definition
* `verdict == "metrics_only"` metrics meet the definition but the model did not flag it
                              (listed under `metric_findings`, detector "metrics")

Every verdict carries the measured value vs. threshold so a reader can check it.
The model's own scores, thresholds and `predicted` flags are untouched.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ml.preprocessing.ast_parser import ClassInfo, FunctionInfo, ModuleInfo, parse_source
from ml.preprocessing.label_rules import LabelThresholds
from ml.preprocessing.metrics import class_metrics, function_metrics

_THRESHOLDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "label_thresholds.json"
_DEFAULTS = {
    "long_method_statements": 15,
    "god_class_method_count": 10,
    "god_class_loc": 192,
    "feature_envy_min_external_calls": 3,
    "god_class_min_fields": 1,
    "god_class_min_methods_for_field_branch": 3,
}

METRIC_SMELLS = ("long_method", "feature_envy", "god_class")


def load_thresholds() -> LabelThresholds:
    data = dict(_DEFAULTS)
    try:
        data.update(json.loads(_THRESHOLDS_PATH.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        pass  # fall back to the documented defaults
    return LabelThresholds(**{k: data[k] for k in _DEFAULTS})


def _check(label: str, value, op: str, threshold, met: bool) -> dict:
    return {"label": label, "value": value, "op": op, "threshold": threshold, "met": bool(met)}


def _long_method(fn: FunctionInfo, mod: ModuleInfo, th: LabelThresholds) -> dict:
    m = function_metrics(fn, mod)
    met = m.statement_count >= th.long_method_statements
    return {"hit": met, "checks": [_check("Statements", m.statement_count, ">=", th.long_method_statements, met)]}


def _feature_envy(fn: FunctionInfo, mod: ModuleInfo, th: LabelThresholds) -> dict:
    # Same exclusions as label_rules.is_feature_envy: constructors, static and
    # class methods are never Feature Envy by definition.
    if not fn.is_method or fn.name in ("__init__", "__new__") or "staticmethod" in fn.decorators or "classmethod" in fn.decorators:
        return {"hit": False, "checks": [], "excluded": True}
    m = function_metrics(fn, mod)
    enough = m.dominant_external_count >= th.feature_envy_min_external_calls
    more_than_own = m.dominant_external_count > m.self_access_count
    who = m.dominant_external_receiver or "another object"
    return {
        "hit": enough and more_than_own,
        "checks": [
            _check(f"Accesses to `{who}`", m.dominant_external_count, ">=", th.feature_envy_min_external_calls, enough),
            _check("Own (`self`) accesses", m.self_access_count, "<", m.dominant_external_count, more_than_own),
        ],
    }


def _god_class(cls: ClassInfo, th: LabelThresholds) -> dict:
    m = class_metrics(cls)
    big = m.loc >= th.god_class_loc
    many = m.method_count >= th.god_class_method_count
    stateful = m.field_count >= th.god_class_min_fields and m.method_count >= th.god_class_min_methods_for_field_branch
    return {
        "hit": big and (many or stateful),
        "checks": [
            _check("Lines of code", m.loc, ">=", th.god_class_loc, big),
            _check("Methods", m.method_count, ">=", th.god_class_method_count, many),
            _check("Fields (with >= 3 methods)", m.field_count, ">=", th.god_class_min_fields, stateful),
        ],
        "note": "Smell when LOC is large AND (many methods OR it holds state with a few methods).",
    }


def collect(mod: ModuleInfo, th: Optional[LabelThresholds] = None) -> Dict[Tuple[str, int], Dict[str, dict]]:
    """(node_type, lineno) -> {smell: {hit, checks}} for every class/method/function."""
    th = th or load_thresholds()
    table: Dict[Tuple[str, int], Dict[str, dict]] = {}
    for cls in mod.classes:
        table[("class", cls.lineno)] = {"god_class": _god_class(cls, th)}
        for fn in cls.methods:
            table[("method", fn.lineno)] = {
                "long_method": _long_method(fn, mod, th),
                "feature_envy": _feature_envy(fn, mod, th),
            }
    for fn in mod.functions:
        table[("function", fn.lineno)] = {"long_method": _long_method(fn, mod, th)}
    return table


def verdict_for(predicted: bool, hit: bool) -> Optional[str]:
    if predicted and hit:
        return "confirmed"
    if predicted:
        return "unconfirmed"
    if hit:
        return "metrics_only"
    return None


def apply(result: dict, source: str, path: str, refactorings: Dict[str, str], labels: Dict[str, str]) -> None:
    """Annotate `result` (output of `ModelBundle.predict`) in place with `evidence`
    and `verdict` on every model item and a `metric_findings` list. Never raises:
    on any problem the result is left exactly as the model produced it."""
    result["metric_findings"] = []
    summary = result.get("summary", {})
    summary.update({"n_confirmed": 0, "n_unconfirmed": 0, "n_metric_only": 0})
    try:
        mod = parse_source(source, path=path)
        if not mod.ok:
            return
        table = collect(mod)
    except Exception:  # noqa: BLE001 - evidence is additive, never fatal
        return

    for task in METRIC_SMELLS:
        for p in result.get(task, []):
            ev = table.get((p["node_type"], p["line_start"]), {}).get(task)
            if ev is None:
                continue
            p["evidence"] = ev["checks"]
            p["verdict"] = verdict_for(bool(p["predicted"]), ev["hit"])
            if p["verdict"] == "confirmed":
                summary["n_confirmed"] += 1
            elif p["verdict"] == "unconfirmed":
                summary["n_unconfirmed"] += 1
            elif p["verdict"] == "metrics_only":
                summary["n_metric_only"] += 1
                result["metric_findings"].append({
                    "smell": task, "label": labels[task], "detector": "metrics",
                    "name": p["name"], "node_type": p["node_type"], "node_id": p["node_id"],
                    "class_name": p["class_name"], "line_start": p["line_start"], "line_end": p["line_end"],
                    "probability": p["probability"], "file": p.get("file", path),
                    "evidence": ev["checks"], "refactoring": refactorings[task],
                    "explanation": "Meets the project's smell definition by measurement (the model score is below its threshold): "
                    + "; ".join(f"{c['label']} {c['value']} {c['op']} {c['threshold']}" for c in ev["checks"] if c["met"]),
                })
