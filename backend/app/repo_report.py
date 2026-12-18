# -*- coding: utf-8 -*-
"""Consolidated repository report.

Turns four sources into ONE findings list with a common shape and severity,
then rolls it up by smell, file and module:

* per-file code smells        (model / rule / metrics detectors, from `flagged_items`)
* duplicated logic            (`repo_clones`)
* architectural smells        (`repo_graph`: cycles, coupling, hubs)

Severity is a transparent heuristic, not a measured risk:

  model smell    high   confirmed by metrics and score >= 0.9
                 medium confirmed by metrics (or score >= 0.9 without a verdict)
                 low    otherwise (lower-confidence / metrics-only)
  rule smell     ratio = measured value / threshold:  >= 2 high, >= 1.5 medium, else low
  duplication    high   >= 4 copies, or >= 40 duplicated lines across files
                 medium cross-file (or >= 15 duplicated lines)
                 low    same-file, small, or test-only
  architecture   circular dependency: >= 4 files high, else medium
                 excessive coupling / hub: >= 2x threshold high, else medium
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from .repo_clones import SIMILARITY
from .repo_graph import module_of

SEVERITIES = ("high", "medium", "low")
_SEV_RANK = {"high": 0, "medium": 1, "low": 2}
MAX_FINDINGS = 1500

CATEGORY_LABELS = {"code_smell": "Code smells", "duplication": "Duplicated logic", "architecture": "Architecture"}


def severity_for_smell(f: dict) -> str:
    if f["detector"] == "rule":
        ev = f.get("evidence") or []
        value, threshold = (ev[0]["value"], ev[0]["threshold"]) if ev else (f.get("value"), f.get("threshold"))
        if value and threshold:
            ratio = value / threshold
            return "high" if ratio >= 2 else "medium" if ratio >= 1.5 else "low"
        return "low"
    verdict = f.get("verdict")
    score = f.get("score") or 0.0
    if f["detector"] == "metrics" or verdict in ("unconfirmed", "metrics_only"):
        return "low"
    if verdict == "confirmed":
        return "high" if score >= 0.9 else "medium"
    return "medium" if score >= 0.9 else "low"


def severity_for_clone(g: dict) -> str:
    if g["all_tests"] or (not g["cross_file"] and g["duplicated_lines"] < 15):
        return "low"
    if g["n_copies"] >= 4 or (g["cross_file"] and g["duplicated_lines"] >= 40):
        return "high"
    return "medium"


def severity_for_arch(a: dict) -> str:
    if a["kind"] == "circular_dependency":
        return "high" if a["size"] >= 4 else "medium"
    return "high" if a["value"] >= 2 * a["threshold"] else "medium"


def _smell_finding(f: dict) -> dict:
    loc = {"file": f["file"], "line_start": f["line_start"], "line_end": f["line_end"], "name": f["name"]}
    return {
        "category": "code_smell", "kind": f["smell"], "label": f["label"], "detector": f["detector"],
        "severity": severity_for_smell(f), "title": f["name"], "explanation": f["detail"],
        "refactoring": f["refactoring"], "locations": [loc], "files": [f["file"]],
        "score": f.get("score"), "verdict": f.get("verdict"), "evidence": f.get("evidence", []),
    }


def _clone_finding(g: dict) -> dict:
    first = g["members"][0]
    where = ", ".join(f"{m['name']} ({os.path.basename(m['file'])}:{m['line_start']})" for m in g["members"][:4])
    more = f" and {g['n_copies'] - 4} more" if g["n_copies"] > 4 else ""
    kind = "exact" if g["kind"] == "exact" else f"{int(g['similarity'] * 100)}% similar"
    return {
        "category": "duplication", "kind": "duplicated_logic", "label": "Duplicated Logic", "detector": "ast-clone",
        "severity": severity_for_clone(g), "title": f"{g['n_copies']} copies of {first['name']}",
        "explanation": f"{g['n_copies']} structurally identical ({kind}) definitions across {g['n_files']} file(s), ~{g['duplicated_lines']} duplicated lines: {where}{more}.",
        "refactoring": "Extract the shared logic into one function/class and call it from each place",
        "locations": [{"file": m["file"], "line_start": m["line_start"], "line_end": m["line_end"], "name": m["name"]} for m in g["members"]],
        "files": sorted({m["file"] for m in g["members"]}), "score": g["similarity"], "verdict": None,
        "evidence": [{"label": "Similarity", "value": int(g["similarity"] * 100), "op": ">=", "threshold": int(SIMILARITY * 100), "met": True}],
    }


def _arch_finding(a: dict) -> dict:
    return {
        "category": "architecture", "kind": a["kind"], "label": a["label"], "detector": "repo-graph",
        "severity": severity_for_arch(a), "title": ", ".join(os.path.basename(p) for p in a["files"][:3]) + ("…" if len(a["files"]) > 3 else ""),
        "explanation": a["explanation"], "refactoring": a["refactoring"],
        "locations": [{"file": p, "line_start": None, "line_end": None, "name": os.path.basename(p)} for p in a["files"]],
        "files": list(a["files"]), "score": None, "verdict": None,
        "evidence": [{"label": a["metric"], "value": a["value"], "op": ">=", "threshold": a["threshold"], "met": True}],
        **({"cycle_path": a["cycle_path"]} if "cycle_path" in a else {}),
    }


def build_findings(flagged: Iterable[dict], clones: List[dict], arch: List[dict]) -> List[dict]:
    findings = [_smell_finding(f) for f in flagged] + [_clone_finding(g) for g in clones] + [_arch_finding(a) for a in arch]
    for f in findings:
        f["modules"] = sorted({module_of(p) for p in f["files"]})
    findings.sort(key=lambda f: (_SEV_RANK[f["severity"]], f["category"] != "architecture", -(f["score"] or 0) if f["category"] == "code_smell" else 0, f["files"][0], f["locations"][0]["line_start"] or 0))
    for i, f in enumerate(findings):
        f["id"] = i
    return findings


def build_report(findings: List[dict], graph: dict, n_files: int, total_loc: int) -> dict:
    by_sev = Counter(f["severity"] for f in findings)
    by_cat = Counter(f["category"] for f in findings)
    by_kind: Dict[str, dict] = {}
    for f in findings:
        k = by_kind.setdefault(f["kind"], {"kind": f["kind"], "label": f["label"], "category": f["category"], "count": 0, "high": 0, "medium": 0, "low": 0})
        k["count"] += 1
        k[f["severity"]] += 1
    sev_by_cat = {c: {s: 0 for s in SEVERITIES} for c in CATEGORY_LABELS}
    for f in findings:
        sev_by_cat[f["category"]][f["severity"]] += 1

    file_stats: Dict[str, Counter] = defaultdict(Counter)
    mod_stats: Dict[str, Counter] = defaultdict(Counter)
    for f in findings:
        for p in f["files"]:
            file_stats[p][f["severity"]] += 1
            file_stats[p]["total"] += 1
        for m in f["modules"]:
            mod_stats[m][f["severity"]] += 1
            mod_stats[m]["total"] += 1

    affected_files = [
        {"path": p, "module": module_of(p), "total": c["total"], **{s: c[s] for s in SEVERITIES}}
        for p, c in file_stats.items()
    ]
    affected_files.sort(key=lambda r: (-r["high"], -r["medium"], -r["total"], r["path"]))

    modules = []
    for m in graph["modules"]:
        c = mod_stats.get(m["module"], Counter())
        modules.append({**m, "n_findings": c["total"], **{s: c[s] for s in SEVERITIES},
                        "density": round(1000 * c["total"] / m["loc"], 1) if m["loc"] else None})
    modules.sort(key=lambda m: (-m["high"], -m["n_findings"], m["module"]))

    return {
        "totals": {
            "findings": len(findings), "by_severity": {s: by_sev[s] for s in SEVERITIES},
            "by_category": {c: by_cat[c] for c in CATEGORY_LABELS},
            "severity_by_category": sev_by_cat,
            "files_total": n_files, "files_affected": len(file_stats),
            "modules_total": len(graph["modules"]), "modules_affected": len(mod_stats),
            "findings_per_kloc": round(1000 * len(findings) / total_loc, 1) if total_loc else None,
        },
        "by_kind": sorted(by_kind.values(), key=lambda k: (-k["count"], k["label"])),
        "affected_files": affected_files[:25],
        "modules": modules,
        "severity_method": "Heuristic: model smells by score and metric agreement, rule smells by measured value vs threshold, duplication by copies/lines, architecture by size vs threshold.",
    }
