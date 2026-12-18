"""Metric corroboration layer (backend/app/smell_evidence.py). Model-free: the
model output is faked so the verdict logic is tested on its own, and the
metric side is cross-checked against the exact label rules it must mirror."""
import json
from pathlib import Path

import pytest

from backend.app import smell_evidence as se
from backend.app.repo_analysis import MODEL_SMELL_LABELS, MODEL_SMELL_REFACTORINGS, flagged_items
from ml.preprocessing.ast_parser import parse_source
from ml.preprocessing.label_rules import is_feature_envy, is_god_class, is_long_method

TH = se.load_thresholds()


def _long_fn(n: int, name: str = "work") -> str:
    body = "\n".join(f"    x{i} = {i}" for i in range(n))
    return f"def {name}():\n{body}\n    return 0\n"


def _fake_result(source: str, flags: dict) -> dict:
    """Shape of ModelBundle.predict() output, with `flags[(task, name)] = (prob, predicted)`."""
    mod = parse_source(source, path="m.py")
    res = {"summary": {}, "long_method": [], "feature_envy": [], "god_class": []}

    def item(rec_name, ntype, fn_or_cls, cls_name):
        return {
            "node_id": f"{ntype}:{rec_name}", "name": rec_name, "node_type": ntype, "file": "m.py",
            "class_name": cls_name, "line_start": fn_or_cls.lineno, "line_end": fn_or_cls.end_lineno,
            "explanation": "x",
        }

    for c in mod.classes:
        prob, pred = flags.get(("god_class", c.name), (0.01, False))
        res["god_class"].append({**item(c.name, "class", c, c.name), "probability": prob, "predicted": pred})
        for fn in c.methods:
            for task in ("long_method", "feature_envy"):
                prob, pred = flags.get((task, fn.qualname), (0.01, False))
                res[task].append({**item(fn.qualname, "method", fn, c.name), "probability": prob, "predicted": pred})
    for fn in mod.functions:
        prob, pred = flags.get(("long_method", fn.name), (0.01, False))
        res["long_method"].append({**item(fn.name, "function", fn, None), "probability": prob, "predicted": pred})
    return res


def _apply(source, flags):
    res = _fake_result(source, flags)
    se.apply(res, source, "m.py", MODEL_SMELL_REFACTORINGS, MODEL_SMELL_LABELS)
    return res


def test_thresholds_match_the_label_config():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "label_thresholds.json").read_text())
    assert TH.long_method_statements == cfg["long_method_statements"]
    assert TH.god_class_loc == cfg["god_class_loc"]
    assert TH.god_class_method_count == cfg["god_class_method_count"]


@pytest.mark.parametrize("n_stmts,expected", [(TH.long_method_statements - 2, False), (TH.long_method_statements, True), (TH.long_method_statements + 10, True)])
def test_long_method_boundary(n_stmts, expected):
    # the function body = n_stmts assignments + 1 return
    src = _long_fn(n_stmts - 1)
    mod = parse_source(src, path="m.py")
    ev = se.collect(mod)[("function", 1)]["long_method"]
    assert ev["hit"] is expected
    assert ev["hit"] == is_long_method(mod.functions[0], mod, TH)
    assert ev["checks"][0]["threshold"] == TH.long_method_statements


def test_verdict_table():
    assert se.verdict_for(True, True) == "confirmed"
    assert se.verdict_for(True, False) == "unconfirmed"
    assert se.verdict_for(False, True) == "metrics_only"
    assert se.verdict_for(False, False) is None


def test_confirmed_unconfirmed_and_metrics_only():
    src = _long_fn(30, "big") + "\n" + _long_fn(3, "small") + "\n" + _long_fn(30, "missed")
    res = _apply(src, {("long_method", "big"): (0.9, True), ("long_method", "small"): (0.8, True), ("long_method", "missed"): (0.2, False)})
    by = {p["name"]: p for p in res["long_method"]}
    assert by["big"]["verdict"] == "confirmed"
    assert by["small"]["verdict"] == "unconfirmed"
    assert by["missed"]["verdict"] == "metrics_only"
    assert [f["name"] for f in res["metric_findings"]] == ["missed"]
    mf = res["metric_findings"][0]
    assert mf["detector"] == "metrics" and mf["smell"] == "long_method" and mf["probability"] == 0.2
    assert mf["evidence"][0]["met"] is True
    assert res["summary"]["n_confirmed"] == 1 and res["summary"]["n_unconfirmed"] == 1 and res["summary"]["n_metric_only"] == 1


def test_model_output_is_never_altered():
    src = _long_fn(30, "big") + "\n" + _long_fn(3, "small")
    flags = {("long_method", "big"): (0.9, True), ("long_method", "small"): (0.8, True)}
    before = _fake_result(src, flags)
    after = _apply(src, flags)
    for task in ("long_method", "feature_envy", "god_class"):
        for b, a in zip(before[task], after[task]):
            assert (b["probability"], b["predicted"], b["name"]) == (a["probability"], a["predicted"], a["name"])


def test_feature_envy_matches_label_rule_and_exclusions():
    src = '''
class Order:
    def __init__(self):
        self.items = []
        self.tax = 0
    def total(self):
        return 1

class Invoice:
    def __init__(self, order):
        self.a = order.tax; self.b = order.items; self.c = order.tax; self.d = order.items
    def compute(self, order):
        t = order.total()
        t += order.tax
        t += order.tax
        t += order.items
        return t
    @staticmethod
    def helper(order):
        return order.tax + order.items + order.tax + order.items
'''
    mod = parse_source(src, path="m.py")
    table = se.collect(mod)
    for c in mod.classes:
        for fn in c.methods:
            ev = table[("method", fn.lineno)]["feature_envy"]
            assert ev["hit"] == is_feature_envy(fn, mod, TH), fn.qualname
    inv = next(c for c in mod.classes if c.name == "Invoice")
    by = {fn.name: table[("method", fn.lineno)]["feature_envy"] for fn in inv.methods}
    assert by["compute"]["hit"] is True
    assert by["__init__"]["hit"] is False and by["__init__"].get("excluded")
    assert by["helper"]["hit"] is False and by["helper"].get("excluded")


def test_god_class_matches_label_rule():
    methods = "\n".join(f"    def m{i}(self):\n        self.f = {i}\n        return self.f + {i}\n" for i in range(max(TH.god_class_method_count, TH.god_class_loc // 3) + 20))
    big = f"class Big:\n{methods}\n"
    small = "class Small:\n    def a(self):\n        return 1\n"
    for src, expected in ((big, True), (small, False)):
        mod = parse_source(src, path="m.py")
        ev = se.collect(mod)[("class", 1)]["god_class"]
        assert ev["hit"] is expected and ev["hit"] == is_god_class(mod.classes[0], TH)


def test_metric_only_items_flow_into_flagged_items():
    src = _long_fn(30, "missed")
    res = _apply(src, {("long_method", "missed"): (0.2, False)})
    res["rule_smells"] = []
    items = flagged_items(res)
    assert len(items) == 1
    assert items[0]["detector"] == "metrics" and items[0]["verdict"] == "metrics_only"


def test_never_raises_on_unparsable_source():
    res = {"summary": {}, "long_method": [], "feature_envy": [], "god_class": []}
    se.apply(res, "def (:\n", "bad.py", MODEL_SMELL_REFACTORINGS, MODEL_SMELL_LABELS)
    assert res["metric_findings"] == []
