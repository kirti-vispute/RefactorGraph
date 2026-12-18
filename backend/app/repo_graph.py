# -*- coding: utf-8 -*-
"""One unified dependency graph for a whole repository.

Nodes are Python files. Edges merge three kinds of real, statically detectable
cross-file relations (nothing is guessed or mocked):

* ``import``   -- from the existing `repo_scan.resolve_imports`
* ``call``     -- a call to a function/class that an import binds to another
                  repo file (`f()`, `mod.f()`, `pkg.mod.f()`, `Cls()`),
                  followed through `__init__` re-exports
* ``inherit``  -- a class whose base is an imported repo class

Not detectable without type inference, and therefore not counted: method calls
on instances (`obj.method()`), dynamic imports, `getattr`, and calls through
a local variable that shadows an imported name.

On top of the graph it computes per-file coupling metrics (fan-in / fan-out,
instability), strongly connected components (import cycles) and structural
roles (hub / entry / leaf / isolated), and derives three architectural smells
from fixed, documented thresholds.
"""
from __future__ import annotations

import ast
import os
from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

from .repo_scan import RepoFile, _is_test_path, build_module_index, module_name_for, resolve_imports

EDGE_KINDS = ("import", "call", "inherit")

# Architectural-smell thresholds (documented in the README; heuristics, not
# measured against labelled data).
COUPLING_FAN_OUT = int(os.environ.get("REPO_COUPLING_FAN_OUT", "10"))  # Excessive Coupling: depends on >= N files
HUB_FAN_IN = int(os.environ.get("REPO_HUB_FAN_IN", "8"))               # Hub-like Dependency: >= N dependants ...
HUB_FAN_OUT = int(os.environ.get("REPO_HUB_FAN_OUT", "8"))             # ... and >= N dependencies
MAX_CALL_NAMES = 8
_REEXPORT_DEPTH = 4


def module_of(path: str) -> str:
    """Package (directory) a file lives in; '(root)' for top-level files."""
    d = os.path.dirname(path)
    return d or "(root)"


# --------------------------------------------------------------------------- symbols


class _FileFacts:
    """Names a file defines and what its imports bind, derived from one AST."""

    __slots__ = ("defs", "classes", "module_binds", "symbol_binds", "tree")

    def __init__(self) -> None:
        self.defs: Set[str] = set()                       # top-level function / class names
        self.classes: Set[str] = set()
        self.module_binds: Dict[str, str] = {}            # local name -> repo path of a module
        self.symbol_binds: Dict[str, Tuple[str, str]] = {}  # local name -> (repo path, original name)
        self.tree: Optional[ast.AST] = None


def _pkg_parts(path: str) -> List[str]:
    name = module_name_for(path)
    parts = name.split(".") if name else []
    is_init = path.endswith("/__init__.py") or path == "__init__.py"
    return parts if is_init else parts[:-1]


def _collect_facts(files: List[RepoFile], index: Dict[str, str]) -> Dict[str, _FileFacts]:
    facts: Dict[str, _FileFacts] = {}
    for f in files:
        try:
            tree = ast.parse(f.source, filename=f.path)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        ff = _FileFacts()
        ff.tree = tree
        pkg = _pkg_parts(f.path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ff.defs.add(node.name)
            elif isinstance(node, ast.ClassDef):
                ff.defs.add(node.name)
                ff.classes.add(node.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        hit = _longest(alias.name, index)
                        if hit and hit[1] == "":
                            ff.module_binds[alias.asname] = hit[0]
                    else:
                        # `import a.b.c` binds `a`; chains are resolved at the call site
                        top = alias.name.split(".")[0]
                        hit = index.get(top)
                        if hit:
                            ff.module_binds.setdefault(top, hit)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    up = node.level - 1
                    if up > len(pkg):
                        continue
                    base = pkg[: len(pkg) - up]
                    base_name = ".".join(base + ([node.module] if node.module else []))
                else:
                    base_name = node.module or ""
                base_path = index.get(base_name) if base_name else None
                for alias in node.names:
                    local = alias.asname or alias.name
                    sub = index.get(f"{base_name}.{alias.name}" if base_name else alias.name)
                    if sub:
                        ff.module_binds[local] = sub          # from pkg import submodule
                    elif base_path:
                        ff.symbol_binds[local] = (base_path, alias.name)  # from mod import name
                    elif base_name:
                        hit = _longest(base_name, index)
                        if hit:
                            ff.symbol_binds[local] = (hit[0], alias.name)
        facts[f.path] = ff
    return facts


def _longest(dotted: str, index: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """Longest module prefix of `dotted` -> (path, remainder)."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        hit = index.get(".".join(parts[:i]))
        if hit:
            return hit, ".".join(parts[i:])
    return None


def _resolve_symbol(facts: Dict[str, _FileFacts], path: str, name: str, depth: int = 0) -> Optional[Tuple[str, str, bool]]:
    """Where is `name` really defined? Follows `from .x import name` re-exports.
    Returns (defining_path, name, is_class)."""
    ff = facts.get(path)
    if ff is None or depth > _REEXPORT_DEPTH:
        return None
    if name in ff.defs:
        return path, name, name in ff.classes
    bound = ff.symbol_binds.get(name)
    if bound:
        return _resolve_symbol(facts, bound[0], bound[1], depth + 1)
    return None


def _dotted(node: ast.AST) -> Optional[List[str]]:
    parts: List[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return parts[::-1]
    return None


def _target_of(chain: List[str], ff: _FileFacts, facts: Dict[str, _FileFacts], index: Dict[str, str]) -> Optional[Tuple[str, str, bool]]:
    """Resolve a dotted reference (`f`, `mod.f`, `pkg.mod.f`) to a repo symbol."""
    head = chain[0]
    if len(chain) == 1:
        bound = ff.symbol_binds.get(head)
        return _resolve_symbol(facts, bound[0], bound[1]) if bound else None
    if head in ff.module_binds:
        # walk `pkg.sub.f`: extend the module as long as it names another repo module
        path = ff.module_binds[head]
        i = 1
        dotted = module_name_for(path)
        while i < len(chain) - 1:
            nxt = index.get(f"{dotted}.{chain[i]}") if dotted else None
            if not nxt:
                break
            path, dotted, i = nxt, f"{dotted}.{chain[i]}", i + 1
        if i == len(chain) - 1:
            return _resolve_symbol(facts, path, chain[i])
        return None
    if head in ff.symbol_binds and len(chain) == 2:
        return None  # attribute of an imported symbol (`Cls.method`): needs types
    return None


# --------------------------------------------------------------------------- edges


def _merge_edges(files: List[RepoFile], facts: Dict[str, _FileFacts], index: Dict[str, str]) -> List[dict]:
    import_edges, _ = resolve_imports(files)
    edges: Dict[Tuple[str, str], dict] = {}

    def edge(src: str, dst: str) -> dict:
        return edges.setdefault((src, dst), {
            "source": src, "target": dst, "kinds": [], "import_names": [], "calls": 0,
            "call_names": {}, "inherits": [], "weak": False,
        })

    def add_kind(e: dict, kind: str) -> None:
        if kind not in e["kinds"]:
            e["kinds"].append(kind)

    for ie in import_edges:
        e = edge(ie["source"], ie["target"])
        add_kind(e, "import")
        e["import_names"] = ie["names"][:10]
        e["import_line"] = ie["lineno"]
        e["weak"] = ie["weak"]

    for f in files:
        ff = facts.get(f.path)
        if ff is None or ff.tree is None:
            continue
        for node in ast.walk(ff.tree):
            if isinstance(node, ast.Call):
                chain = _dotted(node.func)
                if not chain:
                    continue
                hit = _target_of(chain, ff, facts, index)
                if hit and hit[0] != f.path:
                    e = edge(f.path, hit[0])
                    add_kind(e, "call")
                    e["calls"] += 1
                    e["call_names"][hit[1]] = e["call_names"].get(hit[1], 0) + 1
            elif isinstance(node, ast.ClassDef):
                for base in node.bases:
                    chain = _dotted(base)
                    if not chain:
                        continue
                    hit = _target_of(chain, ff, facts, index)
                    if hit and hit[2] and hit[0] != f.path:
                        e = edge(f.path, hit[0])
                        add_kind(e, "inherit")
                        label = f"{node.name}({hit[1]})"
                        if label not in e["inherits"]:
                            e["inherits"].append(label)

    out = []
    for e in edges.values():
        names = sorted(e["call_names"].items(), key=lambda kv: (-kv[1], kv[0]))
        e["call_names"] = [{"name": n, "count": c} for n, c in names[:MAX_CALL_NAMES]]
        e["inherits"] = e["inherits"][:MAX_CALL_NAMES]
        # A weak import stays weak even if the file calls or subclasses something from it: such a use can
        # only run in the same deferred scope (under TYPE_CHECKING / inside a function) as the import itself.
        if "import" not in e["kinds"] and not e["inherits"]:
            e["weak"] = True  # call reached through a re-export: the import-time link is the edge to the re-exporting package
        e["weight"] = (1 if "import" in e["kinds"] else 0) + e["calls"] + len(e["inherits"])
        out.append(e)
    return sorted(out, key=lambda e: (e["source"], e["target"]))


# --------------------------------------------------------------------------- analysis


def _sccs(nodes: List[str], adj: Dict[str, Set[str]]) -> List[List[str]]:
    """Iterative Tarjan (no recursion limit on deep graphs)."""
    index_of: Dict[str, int] = {}
    low: Dict[str, int] = {}
    on_stack: Set[str] = set()
    stack: List[str] = []
    out: List[List[str]] = []
    counter = 0
    for root in nodes:
        if root in index_of:
            continue
        work = [(root, iter(sorted(adj.get(root, ()))))]
        index_of[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index_of:
                    index_of[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(sorted(adj.get(w, ())))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index_of[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index_of[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(sorted(comp))
    return out


def _cycle_path(members: List[str], adj: Dict[str, Set[str]]) -> List[str]:
    """A shortest concrete cycle through the alphabetically first member."""
    start = members[0]
    inside = set(members)
    prev: Dict[str, Optional[str]] = {start: None}
    q = deque([start])
    while q:
        v = q.popleft()
        for w in sorted(adj.get(v, ())):
            if w not in inside:
                continue
            if w == start:
                path = [v]
                while prev[path[-1]] is not None:
                    path.append(prev[path[-1]])
                return path[::-1] + [start]
            if w not in prev:
                prev[w] = v
                q.append(w)
    return members + [members[0]]


def build_repo_graph(files: List[RepoFile], entries: Dict[str, dict]) -> dict:
    """`files`: the analysed (parsed OK) repo files. `entries`: path -> per-file
    summary (loc, n_flagged, status, ...) from `analyze_repo`.

    Returns {nodes, edges, modules, arch_smells, summary}."""
    paths = [f.path for f in files]
    index = build_module_index(paths)
    facts = _collect_facts(files, index)
    edges = _merge_edges(files, facts, index)

    out_adj: Dict[str, Set[str]] = defaultdict(set)
    in_adj: Dict[str, Set[str]] = defaultdict(set)
    for e in edges:
        out_adj[e["source"]].add(e["target"])
        in_adj[e["target"]].add(e["source"])

    # Cycles are an import-time concern: weak imports (under `if TYPE_CHECKING:` or inside a function body) are ignored here.
    rt_adj: Dict[str, Set[str]] = defaultdict(set)
    for e in edges:
        if not e["weak"]:
            rt_adj[e["source"]].add(e["target"])
    comps = [c for c in _sccs(sorted(paths), rt_adj) if len(c) > 1]
    cycle_of: Dict[str, int] = {}
    for i, comp in enumerate(comps):
        for p in comp:
            cycle_of[p] = i

    nodes: List[dict] = []
    for p in sorted(paths):
        fo, fi = len(out_adj.get(p, ())), len(in_adj.get(p, ()))
        is_test = _is_test_path(p)
        entry = entries.get(p, {})
        calls_out = sum(e["calls"] for e in edges if e["source"] == p)
        calls_in = sum(e["calls"] for e in edges if e["target"] == p)
        roles = []
        if fi == 0 and fo == 0:
            roles.append("isolated")
        elif fi == 0:
            roles.append("entry")
        elif fo == 0:
            roles.append("leaf")
        if not is_test and fi >= HUB_FAN_IN and fo >= HUB_FAN_OUT:
            roles.append("hub")
        n_flagged = entry.get("n_flagged", 0)
        in_cycle = p in cycle_of
        nodes.append({
            "id": p, "label": os.path.basename(p), "module": module_of(p), "is_test": is_test,
            "loc": entry.get("loc", 0), "n_flagged": n_flagged,
            "fan_in": fi, "fan_out": fo, "calls_in": calls_in, "calls_out": calls_out,
            "instability": round(fo / (fi + fo), 2) if (fi + fo) else None,
            "in_cycle": in_cycle, "cycle_id": cycle_of.get(p), "roles": roles,
            # dependency hotspot: connected, smelly and/or inside a cycle
            "hotspot_score": fi + fo + 2 * n_flagged + (4 if in_cycle else 0),
        })

    by_id = {n["id"]: n for n in nodes}
    arch: List[dict] = []
    for i, comp in enumerate(comps):
        arch.append({
            "kind": "circular_dependency", "label": "Circular Dependency", "files": comp,
            "size": len(comp), "cycle_path": _cycle_path(comp, rt_adj)[:12],
            "explanation": f"{len(comp)} files depend on each other at import time in a cycle: " + " → ".join(os.path.basename(x) for x in _cycle_path(comp, rt_adj)[:8]),
            "refactoring": "Break the cycle: extract the shared piece into a new module, or invert one dependency",
            "metric": "files in cycle", "value": len(comp), "threshold": 1,
        })
    for n in nodes:
        if n["is_test"]:
            continue
        if n["fan_out"] >= COUPLING_FAN_OUT:
            arch.append({
                "kind": "excessive_coupling", "label": "Excessive Coupling", "files": [n["id"]],
                "explanation": f"Depends on {n['fan_out']} other repository files (threshold {COUPLING_FAN_OUT}); a change in any of them can ripple here.",
                "refactoring": "Introduce a facade/interface, or split the module by responsibility",
                "metric": "fan-out", "value": n["fan_out"], "threshold": COUPLING_FAN_OUT,
            })
        if "hub" in n["roles"]:
            arch.append({
                "kind": "hub_like_dependency", "label": "Hub-like Dependency", "files": [n["id"]],
                "explanation": f"Used by {n['fan_in']} files and depends on {n['fan_out']} (thresholds {HUB_FAN_IN}/{HUB_FAN_OUT}); a bottleneck that is both hard to change and easy to break.",
                "refactoring": "Split into smaller, focused modules; depend on abstractions instead of this hub",
                "metric": "fan-in / fan-out", "value": min(n["fan_in"], n["fan_out"]), "threshold": min(HUB_FAN_IN, HUB_FAN_OUT),
            })

    modules = _module_rollup(nodes, edges, by_id)
    summary = {
        "n_nodes": len(nodes), "n_edges": len(edges),
        "n_import_edges": sum(1 for e in edges if "import" in e["kinds"]),
        "n_weak_edges": sum(1 for e in edges if e["weak"]),
        "n_call_edges": sum(1 for e in edges if "call" in e["kinds"]),
        "n_inherit_edges": sum(1 for e in edges if "inherit" in e["kinds"]),
        "n_calls_resolved": sum(e["calls"] for e in edges),
        "n_isolated": sum(1 for n in nodes if "isolated" in n["roles"]),
        "n_cycles": len(comps), "n_files_in_cycles": len(cycle_of),
        "n_hubs": sum(1 for n in nodes if "hub" in n["roles"]),
        "most_depended_on": [{"id": n["id"], "fan_in": n["fan_in"]} for n in sorted(nodes, key=lambda x: (-x["fan_in"], x["id"]))[:5] if n["fan_in"]],
        "most_dependent": [{"id": n["id"], "fan_out": n["fan_out"]} for n in sorted(nodes, key=lambda x: (-x["fan_out"], x["id"]))[:5] if n["fan_out"]],
        "hotspots": [{"id": n["id"], "score": n["hotspot_score"], "fan_in": n["fan_in"], "fan_out": n["fan_out"], "n_flagged": n["n_flagged"], "in_cycle": n["in_cycle"]}
                     for n in sorted(nodes, key=lambda x: (-x["hotspot_score"], x["id"])) if n["hotspot_score"] > 0][:10],
        "thresholds": {"coupling_fan_out": COUPLING_FAN_OUT, "hub_fan_in": HUB_FAN_IN, "hub_fan_out": HUB_FAN_OUT},
        "limits": "Detected: imports, calls to imported functions/classes (incl. via module attributes and __init__ re-exports), class inheritance. Not detected: method calls on instances, dynamic imports.",
    }
    return {"nodes": nodes, "edges": edges, "modules": modules, "arch_smells": arch, "summary": summary}


def _module_rollup(nodes: List[dict], edges: List[dict], by_id: Dict[str, dict]) -> List[dict]:
    mods: Dict[str, dict] = {}
    for n in nodes:
        m = mods.setdefault(n["module"], {"module": n["module"], "n_files": 0, "loc": 0, "n_flagged": 0, "internal_edges": 0, "out_edges": 0, "in_edges": 0, "depends_on": set()})
        m["n_files"] += 1
        m["loc"] += n["loc"]
        m["n_flagged"] += n["n_flagged"]
    for e in edges:
        a, b = by_id[e["source"]]["module"], by_id[e["target"]]["module"]
        if a == b:
            mods[a]["internal_edges"] += 1
        else:
            mods[a]["out_edges"] += 1
            mods[b]["in_edges"] += 1
            mods[a]["depends_on"].add(b)
    out = []
    for m in mods.values():
        total = m["internal_edges"] + m["out_edges"]
        m["cohesion"] = round(m["internal_edges"] / total, 2) if total else None
        m["depends_on"] = sorted(m["depends_on"])
        out.append(m)
    return sorted(out, key=lambda m: m["module"])
