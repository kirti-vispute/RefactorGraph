"""Repository-level analysis: unified graph (imports + calls + inheritance),
cycles / coupling / hubs, duplicated logic, severity and the consolidated report.
Model-free: everything runs on small synthetic repositories."""
import pytest

from backend.app import repo_clones, repo_graph
from backend.app.repo_graph import build_repo_graph
from backend.app.repo_report import build_findings, build_report, severity_for_arch, severity_for_clone, severity_for_smell
from backend.app.repo_scan import RepoFile


def repo(**files):
    return [RepoFile(path.replace("__", "/").replace("_py", ".py"), src) for path, src in files.items()]


def R(d):
    return [RepoFile(p, s) for p, s in d.items()]


def graph_of(d):
    files = R(d)
    return build_repo_graph(files, {f.path: {"loc": f.source.count("\n") + 1, "n_flagged": 0} for f in files})


def edge(g, a, b):
    return next((e for e in g["edges"] if e["source"] == a and e["target"] == b), None)


# ------------------------------------------------------------------ edges


def test_call_edges_from_direct_import_alias_and_module_attribute():
    g = graph_of({
        "pkg/__init__.py": "",
        "pkg/util.py": "def helper():\n    return 1\n\nclass Tool:\n    pass\n",
        "pkg/a.py": "from pkg.util import helper\n\ndef run():\n    helper()\n    helper()\n",
        "pkg/b.py": "from pkg import util\n\ndef run():\n    return util.helper() + util.helper() + util.helper()\n",
        "pkg/c.py": "import pkg.util as u\n\ndef run():\n    return u.Tool()\n",
        "pkg/d.py": "import pkg.util\n\ndef run():\n    return pkg.util.helper()\n",
    })
    a = edge(g, "pkg/a.py", "pkg/util.py")
    assert a["kinds"] == ["import", "call"] and a["calls"] == 2 and a["call_names"][0] == {"name": "helper", "count": 2}
    assert edge(g, "pkg/b.py", "pkg/util.py")["calls"] == 3
    assert edge(g, "pkg/c.py", "pkg/util.py")["call_names"][0]["name"] == "Tool"
    assert edge(g, "pkg/d.py", "pkg/util.py")["calls"] == 1


def test_relative_imports_and_reexports_are_followed_to_the_defining_file():
    g = graph_of({
        "lib/__init__.py": "from .impl import work\n",
        "lib/impl.py": "def work():\n    return 1\n",
        "app.py": "from lib import work\n\nwork()\n",
        "lib/other.py": "from .impl import work\n\ndef go():\n    work()\n",
    })
    # app -> lib/__init__ (import) and app -> lib/impl (call resolved through the re-export)
    assert edge(g, "app.py", "lib/impl.py")["kinds"] == ["call"]
    assert edge(g, "lib/other.py", "lib/impl.py")["calls"] == 1


def test_inheritance_edge_and_no_edge_for_unresolvable_calls():
    g = graph_of({
        "base.py": "class Base:\n    pass\n",
        "child.py": "from base import Base\nimport os\n\nclass Child(Base):\n    def f(self, other):\n        other.run()\n        os.getcwd()\n        undefined()\n",
    })
    e = edge(g, "child.py", "base.py")
    assert "inherit" in e["kinds"] and e["inherits"] == ["Child(Base)"]
    assert len(g["edges"]) == 1  # os / other.run / undefined() create nothing


def test_self_calls_do_not_create_edges():
    g = graph_of({"a.py": "def f():\n    return 1\n\ndef g():\n    return f()\n"})
    assert g["edges"] == []


# ------------------------------------------------------------------ structure


def test_cycles_isolated_entry_leaf_and_metrics():
    g = graph_of({
        "a.py": "import b\n",
        "b.py": "import c\n",
        "c.py": "import a\n",
        "main.py": "import a\n",
        "lonely.py": "x = 1\n",
        "leaf.py": "y = 1\n",
        "user.py": "import leaf\n",
    })
    nodes = {n["id"]: n for n in g["nodes"]}
    assert g["summary"]["n_cycles"] == 1 and g["summary"]["n_files_in_cycles"] == 3
    assert all(nodes[p]["in_cycle"] for p in ("a.py", "b.py", "c.py")) and not nodes["main.py"]["in_cycle"]
    assert "isolated" in nodes["lonely.py"]["roles"]
    assert "entry" in nodes["main.py"]["roles"] and "leaf" in nodes["leaf.py"]["roles"]
    assert nodes["a.py"]["fan_in"] == 2 and nodes["a.py"]["fan_out"] == 1 and nodes["a.py"]["instability"] == 0.33
    cyc = [a for a in g["arch_smells"] if a["kind"] == "circular_dependency"]
    assert len(cyc) == 1 and cyc[0]["files"] == ["a.py", "b.py", "c.py"]
    assert cyc[0]["cycle_path"][0] == cyc[0]["cycle_path"][-1] == "a.py"


def test_excessive_coupling_and_hub_thresholds(monkeypatch):
    monkeypatch.setattr(repo_graph, "COUPLING_FAN_OUT", 3)
    monkeypatch.setattr(repo_graph, "HUB_FAN_IN", 2)
    monkeypatch.setattr(repo_graph, "HUB_FAN_OUT", 2)
    d = {f"m{i}.py": "x = 1\n" for i in range(3)}
    d["big.py"] = "import m0, m1, m2\n"
    d["hub.py"] = "import m0, m1\n"
    d["u1.py"] = "import hub\n"
    d["u2.py"] = "import hub\n"
    g = graph_of(d)
    kinds = {(a["kind"], a["files"][0]) for a in g["arch_smells"]}
    assert ("excessive_coupling", "big.py") in kinds
    assert ("hub_like_dependency", "hub.py") in kinds
    assert not any(a["files"][0].startswith("m") for a in g["arch_smells"])


def test_tests_are_excluded_from_coupling_smells(monkeypatch):
    monkeypatch.setattr(repo_graph, "COUPLING_FAN_OUT", 2)
    d = {"a.py": "x=1\n", "b.py": "x=1\n", "tests/test_all.py": "import a, b\n"}
    g = graph_of(d)
    assert g["arch_smells"] == []


def test_module_rollup_and_cohesion():
    g = graph_of({"p/a.py": "import p.b\n", "p/b.py": "x=1\n", "q/c.py": "import p.a\n"})
    mods = {m["module"]: m for m in g["modules"]}
    assert mods["p"]["internal_edges"] == 1 and mods["p"]["in_edges"] == 1 and mods["p"]["cohesion"] == 1.0
    assert mods["q"]["depends_on"] == ["p"]


def test_graph_never_fabricates_nodes_or_edges_for_missing_files():
    g = graph_of({"a.py": "import does_not_exist\nfrom nowhere import thing\nthing()\n"})
    assert g["edges"] == [] and [n["id"] for n in g["nodes"]] == ["a.py"]


# ------------------------------------------------------------------ clones

BODY = """
def {name}(items, limit):
    result = []
    total = 0
    for item in items:
        if item is None:
            continue
        value = item.price * item.qty
        if value > limit:
            result.append(value)
        total += value
    if total > 100:
        total = 100
    return result, total
"""


def test_exact_clone_across_files_ignores_names_and_literals():
    a = BODY.format(name="compute_a")
    b = BODY.format(name="compute_b").replace("100", "250").replace("price", "cost")
    groups = repo_clones.find_clones(R({"x/one.py": a, "y/two.py": b, "z/other.py": "def f():\n    return 1\n"}))
    assert len(groups) == 1
    g = groups[0]
    assert g["kind"] == "exact" and g["cross_file"] and g["n_copies"] == 2 and g["n_files"] == 2
    assert {m["file"] for m in g["members"]} == {"x/one.py", "y/two.py"}


def test_near_clone_with_one_extra_statement_is_found_but_unrelated_code_is_not():
    a = BODY.format(name="a")
    b = BODY.format(name="b").replace("    return result, total", "    log(total)\n    audit(result)\n    return result, total")
    other = '''
def parse(text):
    out = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        key, _, val = line.partition("=")
        out[key.strip()] = val.strip()
    if "debug" in out:
        out["debug"] = out["debug"] == "1"
    try:
        out["port"] = int(out["port"])
    except KeyError:
        out["port"] = 80
    return out
'''
    groups = repo_clones.find_clones(R({"a.py": a, "b.py": b, "c.py": other}))
    assert len(groups) == 1 and groups[0]["kind"] == "near" and 0.75 <= groups[0]["similarity"] < 1
    assert {m["file"] for m in groups[0]["members"]} == {"a.py", "b.py"}


def test_tiny_functions_and_methods_in_same_class_are_handled():
    tiny = "def get(self):\n    return self._x\n"
    assert repo_clones.find_clones(R({"a.py": tiny, "b.py": tiny})) == []
    cls = "class A:\n" + "\n".join("    " + line for line in BODY.format(name="m1").splitlines()) + "\n" + "\n".join("    " + line for line in BODY.format(name="m2").splitlines()) + "\n"
    groups = repo_clones.find_clones(R({"a.py": cls}))
    assert len(groups) == 1 and not groups[0]["cross_file"]
    assert [m["name"] for m in groups[0]["members"]] == ["A.m1", "A.m2"]


# ------------------------------------------------------------------ severity & report


def test_severity_rules():
    assert severity_for_smell({"detector": "model", "verdict": "confirmed", "score": 0.95}) == "high"
    assert severity_for_smell({"detector": "model", "verdict": "confirmed", "score": 0.7}) == "medium"
    assert severity_for_smell({"detector": "model", "verdict": "unconfirmed", "score": 0.99}) == "low"
    assert severity_for_smell({"detector": "metrics", "verdict": "metrics_only", "score": 0.1}) == "low"
    ev = lambda v: {"detector": "rule", "evidence": [{"value": v, "threshold": 10}]}  # noqa: E731
    assert [severity_for_smell(ev(v)) for v in (11, 15, 20)] == ["low", "medium", "high"]
    base = {"all_tests": False, "cross_file": True, "n_copies": 2, "duplicated_lines": 20}
    assert severity_for_clone(base) == "medium"
    assert severity_for_clone({**base, "n_copies": 4}) == "high"
    assert severity_for_clone({**base, "cross_file": False, "duplicated_lines": 5}) == "low"
    assert severity_for_clone({**base, "all_tests": True, "n_copies": 9}) == "low"
    assert severity_for_arch({"kind": "circular_dependency", "size": 2}) == "medium"
    assert severity_for_arch({"kind": "circular_dependency", "size": 4}) == "high"
    assert severity_for_arch({"kind": "excessive_coupling", "value": 20, "threshold": 10}) == "high"


def test_report_rolls_up_all_three_sources_consistently():
    g = graph_of({"p/a.py": "import p.b\n", "p/b.py": "import p.a\n", "q/c.py": "x = 1\n"})
    flagged = [
        {"smell": "long_method", "label": "Long Method", "detector": "model", "file": "q/c.py", "name": "f", "line_start": 3, "line_end": 40,
         "detail": "d", "refactoring": "Extract Method", "score": 0.97, "verdict": "confirmed", "evidence": []},
    ]
    clones = [{"kind": "exact", "similarity": 1.0, "n_copies": 2, "n_files": 2, "cross_file": True, "all_tests": False, "duplicated_lines": 45, "statements": 9,
               "members": [{"file": "p/a.py", "name": "x", "line_start": 1, "line_end": 9, "statements": 9}, {"file": "q/c.py", "name": "y", "line_start": 5, "line_end": 13, "statements": 9}]}]
    findings = build_findings(flagged, clones, g["arch_smells"])
    report = build_report(findings, g, n_files=3, total_loc=20)
    t = report["totals"]
    assert t["findings"] == 3 == sum(t["by_severity"].values()) == sum(t["by_category"].values())
    assert t["by_category"] == {"code_smell": 1, "duplication": 1, "architecture": 1}
    assert t["files_affected"] == 3 and t["files_total"] == 3
    assert {f["category"] for f in findings} == {"code_smell", "duplication", "architecture"}
    assert all(f["locations"] and f["files"] and f["modules"] for f in findings)
    mods = {m["module"]: m for m in report["modules"]}
    assert mods["q"]["n_findings"] == 2 and mods["p"]["n_findings"] == 2
    assert [f["id"] for f in findings] == [0, 1, 2]
    assert findings[0]["severity"] == "high"  # sorted most severe first


def test_type_checking_imports_are_not_import_time_cycles():
    g = graph_of({
        "a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from b import B\n\ndef f(x: 'B'):\n    return x\n",
        "b.py": "import a\n\nclass B:\n    pass\n\ndef g():\n    return a.f(B())\n",
    })
    e = edge(g, "a.py", "b.py")
    assert e is not None and e["weak"] is True       # still visible in the graph
    assert edge(g, "b.py", "a.py")["weak"] is False
    assert g["summary"]["n_cycles"] == 0                   # but not a cycle
    assert g["summary"]["n_weak_edges"] == 1


def test_real_runtime_cycle_still_detected_next_to_type_only_import():
    g = graph_of({"a.py": "import b\n", "b.py": "import a\n"})
    assert g["summary"]["n_cycles"] == 1


def test_function_level_imports_do_not_form_import_time_cycles():
    g = graph_of({
        "a.py": "import b\n\ndef f():\n    return b.g()\n",
        "b.py": "def g():\n    import a\n    return a.f\n",
    })
    assert edge(g, "b.py", "a.py")["weak"] is True and edge(g, "a.py", "b.py")["weak"] is False
    assert g["summary"]["n_cycles"] == 0


def test_inheritance_from_a_type_checking_import_is_not_a_runtime_cycle():
    # requests/_types.py pattern: a class defined under `if TYPE_CHECKING:` subclassing an import from that block
    g = graph_of({
        "a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from b import B\n    class A(B):\n        pass\n",
        "b.py": "import a\n\nclass B:\n    pass\n",
    })
    e = edge(g, "a.py", "b.py")
    assert "inherit" in e["kinds"] and e["weak"] is True
    assert g["summary"]["n_cycles"] == 0


def test_runtime_inheritance_edge_is_strong():
    g = graph_of({"a.py": "from b import B\n\nclass A(B):\n    pass\n", "b.py": "class B:\n    pass\n"})
    assert edge(g, "a.py", "b.py")["weak"] is False
