# -*- coding: utf-8 -*-
"""Whole-repository analysis: run the (unchanged) model on every Python file,
add the rule-based smells, build a verified syntax tree, resolve imports.

The model path per file is exactly `ModelBundle.predict` -- the same code the
single-file `/analyze` endpoint runs -- so a file analysed as part of a repo
gets the same predictions as when pasted alone (repo mode only adds
embedding chunking for big files, which bounds memory).
"""
from __future__ import annotations

import logging
import os
from typing import Callable, Dict, List, Optional

from . import smell_evidence
from .repo_clones import find_clones
from .repo_graph import build_repo_graph
from .repo_report import MAX_FINDINGS, build_findings, build_report
from .extra_smells import RULE_SMELL_LABELS, SMELL_COMPLEX_METHOD, SMELL_LONG_PARAMETER_LIST, detect_rule_smells
from .repo_scan import (
    RepoFile, ScanResult, build_dir_tree, count_defs, count_defs_flat, file_def_tree, resolve_imports,
)

log = logging.getLogger("refactorgraph.repo")

MODEL_SMELLS = ("long_method", "feature_envy", "god_class")
MODEL_SMELL_LABELS = {"long_method": "Long Method", "feature_envy": "Feature Envy", "god_class": "God Class"}
MODEL_SMELL_REFACTORINGS = {"long_method": "Extract Method", "feature_envy": "Move Method", "god_class": "Split Class"}
ALL_SMELLS = MODEL_SMELLS + (SMELL_LONG_PARAMETER_LIST, SMELL_COMPLEX_METHOD)
EMBED_CHUNK = 32
# Model cost scales with the number of classes/defs (every one is embedded by
# CodeBERT on CPU), not with file size, so repo runs are budgeted by that.
MAX_DEFS = int(os.environ.get("REPO_MAX_DEFS", "1800"))

Progress = Callable[[int, int, str], None]


def smell_label(smell: str) -> str:
    return MODEL_SMELL_LABELS.get(smell) or RULE_SMELL_LABELS.get(smell, smell)


def analyze_source_full(bundle, source: str, path: str, embed_chunk: Optional[int] = EMBED_CHUNK) -> dict:
    """Model predictions + rule findings for one file. Raises ValueError on a
    parse error (same contract as `ModelBundle.predict`). Single-file
    `/analyze` passes embed_chunk=None to keep its original one-batch path."""
    result = bundle.predict(source, path, embed_chunk=embed_chunk)
    smell_evidence.apply(result, source, path, MODEL_SMELL_REFACTORINGS, MODEL_SMELL_LABELS)
    node_by_line: Dict[tuple, str] = {}
    for n in result["graph"]["nodes"]:
        if n["type"] in ("method", "function") and n["line_start"] is not None:
            node_by_line[(n["type"], n["line_start"])] = n["id"]
    findings = []
    for f in detect_rule_smells(source, path):
        d = f.to_dict()
        d["node_id"] = node_by_line.get((f.node_type, f.line_start))
        d["file"] = path
        findings.append(d)
    result["rule_smells"] = findings
    result["summary"]["n_rule_detected"] = len(findings)
    return result


def flagged_items(result: dict) -> List[dict]:
    """Every smell flagged in one file's result (model `predicted` + rules),
    in one flat shape."""
    items: List[dict] = []
    for task in MODEL_SMELLS:
        for p in result[task]:
            if p["predicted"]:
                items.append({
                    "smell": task, "label": MODEL_SMELL_LABELS[task], "detector": "model",
                    "name": p["name"], "node_type": p["node_type"], "node_id": p["node_id"],
                    "class_name": p["class_name"], "line_start": p["line_start"], "line_end": p["line_end"],
                    "score": p["probability"], "detail": p["explanation"],
                    "refactoring": MODEL_SMELL_REFACTORINGS[task],
                    "verdict": p.get("verdict"), "evidence": p.get("evidence", []),
                })
    for f in result.get("metric_findings", []):
        items.append({
            "smell": f["smell"], "label": f["label"], "detector": "metrics",
            "name": f["name"], "node_type": f["node_type"], "node_id": f["node_id"],
            "class_name": f["class_name"], "line_start": f["line_start"], "line_end": f["line_end"],
            "score": f["probability"], "detail": f["explanation"], "refactoring": f["refactoring"],
            "verdict": "metrics_only", "evidence": f["evidence"],
        })
    for f in result.get("rule_smells", []):
        items.append({
            "smell": f["smell"], "label": f["label"], "detector": "rule",
            "name": f["name"], "node_type": f["node_type"], "node_id": f["node_id"],
            "class_name": f["class_name"], "line_start": f["line_start"], "line_end": f["line_end"],
            "score": None, "detail": f["explanation"], "refactoring": f["refactoring"],
            "evidence": [{"label": f["metric"], "value": f["value"], "op": ">", "threshold": f["threshold"], "met": True}],
        })
    return items


def _tag_tree(nodes: List[dict], flagged_by_line: Dict[tuple, List[dict]], node_ids: Dict[tuple, str], path: str) -> None:
    for n in nodes:
        key = (n["kind"], n["line_start"])
        n["id"] = f"{path}:{n['line_start']}"
        n["node_id"] = node_ids.get(key)
        n["smells"] = [
            {"smell": f["smell"], "label": f["label"], "detector": f["detector"], "score": f["score"]}
            for f in flagged_by_line.get(key, [])
        ]
        _tag_tree(n["children"], flagged_by_line, node_ids, path)


def _integrity(source: str, result: Optional[dict], tree: Optional[List[dict]]) -> dict:
    """Cross-check three independent counters: a flat ast.walk count, the
    scope-aware tree, and the ML graph. All three must agree."""
    flat = count_defs_flat(source)
    if flat is None or tree is None or result is None:
        return {"checked": False, "ok": None}
    tree_counts = count_defs(tree)
    s = result["summary"]
    model = {"class": s["n_classes"], "method": s["n_methods"], "function": s["n_functions"]}
    problems = []
    if flat["class"] != model["class"]:
        problems.append(f"classes: ast={flat['class']} graph={model['class']}")
    if flat["def"] != model["method"] + model["function"]:
        problems.append(f"defs: ast={flat['def']} graph={model['method'] + model['function']}")
    for kind in ("class", "method", "function"):
        if tree_counts[kind] != model[kind]:
            problems.append(f"{kind}: tree={tree_counts[kind]} graph={model[kind]}")
    return {
        "checked": True, "ok": not problems, "problems": problems,
        "ast_classes": flat["class"], "ast_defs": flat["def"],
        "graph_classes": model["class"], "graph_defs": model["method"] + model["function"],
    }


def analyze_repo(bundle, scan: ScanResult, meta: dict, progress: Optional[Progress] = None):
    """Returns (overview, per_file_results). `overview` is the JSON the UI
    renders; `per_file_results` maps path -> full single-file result (served
    on demand so the overview stays small)."""
    files = scan.files
    file_results: Dict[str, dict] = {}
    entries: List[dict] = []
    all_flagged: List[dict] = []
    totals = {"classes": 0, "methods": 0, "functions": 0, "loc": 0}
    smell_totals = {s: 0 for s in ALL_SMELLS}
    n_parse_errors = 0

    detector_totals = {"model": 0, "confirmed": 0, "unconfirmed": 0, "metrics": 0, "rule": 0}
    defs_spent = 0
    over_budget = False
    for i, rf in enumerate(files):
        if progress:
            progress(i, len(files), rf.path)
        entry = {"path": rf.path, "loc": rf.source.count("\n") + 1 if rf.source else 0}
        tree, tree_err = file_def_tree(rf.source, rf.path)
        result = None
        flat = count_defs_flat(rf.source)
        cost = (flat["class"] + flat["def"]) if flat else 0
        if flat and defs_spent + cost > MAX_DEFS:
            over_budget = True
            entry.update(status="skipped", error=f"analysis budget of {MAX_DEFS} classes/functions reached")
            entry.update(smells={s: 0 for s in ALL_SMELLS}, n_flagged=0, defs=[], integrity={"checked": False, "ok": None})
            entries.append(entry)
            continue
        defs_spent += cost
        try:
            result = analyze_source_full(bundle, rf.source, rf.path)
        except ValueError as e:
            entry.update(status="parse_error", error=str(e).replace("parse error: ", ""))
            n_parse_errors += 1
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the repo job
            log.exception("analysis failed for %s", rf.path)
            entry.update(status="error", error=f"{type(e).__name__}: {e}")

        if result is not None:
            flagged = flagged_items(result)
            by_line: Dict[tuple, List[dict]] = {}
            for f in flagged:
                kind = "class" if f["node_type"] == "class" else f["node_type"]
                by_line.setdefault((kind, f["line_start"]), []).append(f)
            node_ids = {}
            for n in result["graph"]["nodes"]:
                if n["type"] in ("class", "method", "function") and n["line_start"] is not None:
                    node_ids[(n["type"], n["line_start"])] = n["id"]
            if tree is not None:
                _tag_tree(tree, by_line, node_ids, rf.path)
            counts = {s: sum(1 for f in flagged if f["smell"] == s) for s in ALL_SMELLS}
            s = result["summary"]
            entry.update(
                status="ok", n_classes=s["n_classes"], n_methods=s["n_methods"], n_functions=s["n_functions"],
                smells=counts, n_flagged=len(flagged), defs=tree or [],
                integrity=_integrity(rf.source, result, tree),
            )
            totals["classes"] += s["n_classes"]
            totals["methods"] += s["n_methods"]
            totals["functions"] += s["n_functions"]
            totals["loc"] += entry["loc"]
            for k, v in counts.items():
                smell_totals[k] += v
            for f in flagged:
                all_flagged.append({**f, "file": rf.path})
                if f["detector"] == "model":
                    detector_totals["model"] += 1
                    detector_totals["confirmed" if f.get("verdict") == "confirmed" else "unconfirmed"] += 1
                else:
                    detector_totals[f["detector"]] += 1
            file_results[rf.path] = result
        else:
            entry.update(smells={s: 0 for s in ALL_SMELLS}, n_flagged=0, defs=[], integrity={"checked": False, "ok": None})
            if tree_err and "error" not in entry:
                entry["error"] = tree_err
        entries.append(entry)

    if progress:
        progress(len(files), len(files), "")

    edges, external = resolve_imports(files)
    ok_paths = {e["path"] for e in entries if e.get("status") == "ok"}
    n_parse_errors = sum(1 for e in entries if e.get("status") == "parse_error")
    edges = [e for e in edges if e["source"] in ok_paths and e["target"] in ok_paths]

    checked = [e for e in entries if e["integrity"]["checked"]]
    mismatched = [e["path"] for e in checked if not e["integrity"]["ok"]]

    # ---- repository-level view: one graph, cross-file smells, one consolidated report
    ok_files = [rf for rf in files if rf.path in ok_paths]
    if progress:
        progress(len(files), len(files), "building repository graph")
    graph = build_repo_graph(ok_files, {e["path"]: e for e in entries})
    clones = find_clones(ok_files)
    findings = build_findings(all_flagged, clones, graph["arch_smells"])
    report = build_report(findings, graph, len(ok_paths), totals["loc"])
    per_file: Dict[str, Dict[str, int]] = {}
    for f in findings:
        for p in f["files"]:
            c = per_file.setdefault(p, {"n": 0, "high": 0, "medium": 0, "low": 0})
            c["n"] += 1
            c[f["severity"]] += 1
    for node in graph["nodes"]:
        c = per_file.get(node["id"], {"n": 0, "high": 0, "medium": 0, "low": 0})
        node["n_findings"] = c["n"]
        node["severity"] = {s: c[s] for s in ("high", "medium", "low")}
        node["max_severity"] = "high" if c["high"] else "medium" if c["medium"] else "low" if c["low"] else None
    graph_out = {k: v for k, v in graph.items() if k != "arch_smells"}

    all_flagged.sort(key=lambda f: (f["detector"] != "model", -(f["score"] or 0), f["file"], f["line_start"] or 0))
    hotspots = sorted(
        (e for e in entries if e.get("n_flagged")), key=lambda e: (-e["n_flagged"], e["path"])
    )[:10]

    overview = {
        "meta": meta,
        "summary": {
            "n_py_found": scan.n_py_found, "n_files_analyzed": len(ok_paths), "n_parse_errors": n_parse_errors,
            "n_skipped": len(scan.skipped), "truncated": scan.truncated or over_budget,
            "budget_defs": MAX_DEFS, "n_budget_skipped": sum(1 for e in entries if e.get("status") == "skipped"),
            "n_classes": totals["classes"], "n_methods": totals["methods"], "n_functions": totals["functions"],
            "total_loc": totals["loc"], "n_import_edges": len(edges),
            "smell_totals": smell_totals,
            "n_model_detected": detector_totals["model"],
            "n_model_confirmed": detector_totals["confirmed"],
            "n_model_unconfirmed": detector_totals["unconfirmed"],
            "n_metric_only": detector_totals["metrics"],
            "n_rule_detected": detector_totals["rule"],
        },
        "integrity": {
            "files_checked": len(checked), "files_ok": len(checked) - len(mismatched),
            "ok": not mismatched, "mismatched_files": mismatched[:20],
            "method": "flat ast.walk definition count == scope-aware syntax tree == ML graph nodes, per file",
        },
        # defs live only inside the tree (below) so they are not serialised twice
        "files": [{k: v for k, v in e.items() if k != "defs"} for e in entries],
        "tree": build_dir_tree(entries),
        "import_edges": edges,
        "external_imports": external[:60],
        "skipped": scan.skipped[:200],
        "graph": graph_out,
        "report": report,
        "findings": findings[:MAX_FINDINGS],
        "findings_truncated": len(findings) > MAX_FINDINGS,
        "n_clone_groups": len(clones),
        "top_findings": all_flagged[:40],
        "hotspots": [{"path": e["path"], "n_flagged": e["n_flagged"], "smells": e["smells"]} for e in hotspots],
    }
    return overview, file_results
