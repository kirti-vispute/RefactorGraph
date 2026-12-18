# -*- coding: utf-8 -*-
"""Pull-request smell analysis: which code smells does THIS PR introduce or
touch?

For every changed `.py` file we analyse the version at the PR head, and (for
modified/renamed files) the version at the base commit, then classify each
flagged smell:

  introduced  - flagged at head, not flagged (same smell, same qualified name)
                at base, or the file is new in the PR
  touched     - was already flagged at base, but the PR modified lines inside it
  existing    - pre-existing smell the PR does not touch (reported separately,
                not counted against the PR)

File contents come from GitHub's contents API at the exact commit SHAs, so the
analysis reflects the PR as proposed, never the default branch.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional, Set, Tuple

from .github_client import COMMENT_MARKER, GitHubClient, GitHubError, PRFile
from .repo_analysis import ALL_SMELLS, analyze_source_full, flagged_items, smell_label

MAX_PR_PY_FILES = int(os.environ.get("PR_MAX_PY_FILES", "40"))
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")

Progress = Callable[[int, int, str], None]


def added_lines_from_patch(patch: Optional[str]) -> Set[int]:
    """New-file line numbers of every added line in a unified-diff patch."""
    added: Set[int] = set()
    if not patch:
        return added
    new_line = 0
    for raw in patch.splitlines():
        m = _HUNK_RE.match(raw)
        if m:
            new_line = int(m.group(1))
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            added.add(new_line)
            new_line += 1
        elif raw.startswith("-") and not raw.startswith("---"):
            continue
        elif raw.startswith("\\"):
            continue
        else:
            new_line += 1
    return added


def _overlaps(lines: Set[int], start: Optional[int], end: Optional[int]) -> bool:
    if start is None or end is None:
        return False
    return any(start <= n <= end for n in lines)


def _key(item: dict) -> Tuple[str, str]:
    return item["smell"], item["name"]


def _fetch_text(client: GitHubClient, owner: str, repo: str, path: str, sha: str, fallback_repo: Optional[Tuple[str, str]]):
    text = client.get_file_text(owner, repo, path, sha)
    if text is None and fallback_repo:
        text = client.get_file_text(fallback_repo[0], fallback_repo[1], path, sha)
    return text


def analyze_pr(client: GitHubClient, bundle, owner: str, repo: str, number: int,
               progress: Optional[Progress] = None) -> Tuple[dict, dict]:
    """Returns (report, ctx). `report` is JSON for the UI/comment; `ctx` keeps
    the raw material (diffs, sources, check runs) for the PR assistant."""
    pr = client.get_pr(owner, repo, number)
    head_sha, base_sha = pr["head"]["sha"], pr["base"]["sha"]
    head_repo = (pr["head"].get("repo") or {}).get("full_name")
    fallback = tuple(head_repo.split("/", 1)) if head_repo and head_repo.lower() != f"{owner}/{repo}".lower() else None
    files: List[PRFile] = client.list_pr_files(owner, repo, number)

    py_files = [f for f in files if f.filename.endswith(".py") and f.status != "removed"]
    skipped: List[dict] = []
    if len(py_files) > MAX_PR_PY_FILES:
        for f in py_files[MAX_PR_PY_FILES:]:
            skipped.append({"path": f.filename, "reason": f"PR has more than {MAX_PR_PY_FILES} changed Python files"})
        py_files = py_files[:MAX_PR_PY_FILES]

    head_sources: Dict[str, str] = {}
    file_reports: List[dict] = []
    totals = {"introduced": 0, "touched": 0, "existing": 0}
    by_smell = {s: 0 for s in ALL_SMELLS}
    n_parse_errors = 0

    for i, f in enumerate(py_files):
        if progress:
            progress(i, len(py_files), f.filename)
        entry = {
            "path": f.filename, "status": f.status, "additions": f.additions, "deletions": f.deletions,
            "flagged": [],
        }
        head_src = _fetch_text(client, owner, repo, f.filename, head_sha, fallback)
        if head_src is None:
            entry["error"] = "could not read this file at the PR head (missing or larger than the size limit)"
            skipped.append({"path": f.filename, "reason": entry["error"]})
            file_reports.append(entry)
            continue
        head_sources[f.filename] = head_src

        try:
            head_result = analyze_source_full(bundle, head_src, f.filename)
        except ValueError as e:
            entry["error"] = str(e).replace("parse error: ", "")
            entry["parse_error"] = True
            n_parse_errors += 1
            file_reports.append(entry)
            continue

        base_keys: Optional[Set[Tuple[str, str]]]
        if f.status == "added":
            base_keys = set()
        else:
            base_path = f.previous_filename or f.filename
            base_src = _fetch_text(client, owner, repo, base_path, base_sha, None)
            base_keys = None
            if base_src is not None:
                try:
                    base_keys = {_key(it) for it in flagged_items(analyze_source_full(bundle, base_src, base_path))}
                except ValueError:
                    base_keys = None  # base didn't parse (e.g. PR fixes a syntax error)

        added = added_lines_from_patch(f.patch)
        for item in flagged_items(head_result):
            touches = True if f.status == "added" else (_overlaps(added, item["line_start"], item["line_end"]) if f.patch else None)
            if base_keys is None:
                new_in_pr = None
            else:
                new_in_pr = _key(item) not in base_keys
            if new_in_pr:
                category = "introduced"
            elif touches:
                category = "touched"
            else:
                category = "existing"
            totals[category] += 1
            if category != "existing":
                by_smell[item["smell"]] += 1
            entry["flagged"].append({**item, "file": f.filename, "new_in_pr": new_in_pr, "touches_diff": touches, "category": category})
        entry["summary"] = head_result["summary"]
        file_reports.append(entry)

    if progress:
        progress(len(py_files), len(py_files), "")

    checks: List[dict] = []
    try:
        checks = client.get_check_runs(owner, repo, head_sha)
    except GitHubError:
        checks = []  # CI info is a bonus; never fail the analysis for it

    report = {
        "pr": {
            "owner": owner, "repo": repo, "number": number, "title": pr.get("title", ""),
            "url": pr.get("html_url") or f"https://github.com/{owner}/{repo}/pull/{number}",
            "author": (pr.get("user") or {}).get("login"), "state": pr.get("state"), "draft": bool(pr.get("draft")),
            "head_ref": pr["head"].get("ref"), "base_ref": pr["base"].get("ref"),
            "head_sha": head_sha, "base_sha": base_sha, "mergeable": pr.get("mergeable"),
            "mergeable_state": pr.get("mergeable_state"),
            "additions": pr.get("additions"), "deletions": pr.get("deletions"), "changed_files": pr.get("changed_files"),
        },
        "summary": {
            "n_files_changed": len(files), "n_py_files": len(py_files) + len([s for s in skipped if "more than" in s["reason"]]),
            "n_py_analyzed": len(head_sources) - n_parse_errors, "n_parse_errors": n_parse_errors,
            "introduced": totals["introduced"], "touched": totals["touched"], "existing": totals["existing"],
            "n_in_pr": totals["introduced"] + totals["touched"], "by_smell": by_smell,
        },
        "files": file_reports,
        "skipped": skipped,
    }
    ctx = {"pr": pr, "files": files, "head_sources": head_sources, "check_runs": checks, "report": report}
    return report, ctx


def render_markdown(report: dict, max_rows: int = 30) -> str:
    """The PR comment body (also shown in the UI)."""
    pr, s = report["pr"], report["summary"]
    lines = [COMMENT_MARKER, f"### RefactorGraph - code smells in this PR", ""]
    rows = [
        f for file in report["files"] for f in file["flagged"] if f["category"] != "existing"
    ]
    rows.sort(key=lambda f: (f["category"] != "introduced", f["file"], f["line_start"] or 0))
    if not rows:
        lines.append(f"No new code smells in the {s['n_py_analyzed']} changed Python file(s). :white_check_mark:")
    else:
        lines.append(
            f"**{s['introduced']} introduced**, {s['touched']} touched (already present, modified here) "
            f"across {s['n_py_analyzed']} changed Python file(s)."
        )
        lines += ["", "| | Smell | Where | Detector | Suggested refactoring |", "|---|---|---|---|---|"]
        for f in rows[:max_rows]:
            badge = "new" if f["category"] == "introduced" else "touched"
            where = f"`{f['file']}:{f['line_start']}` `{f['name']}`"
            if f["detector"] == "model":
                det = f"model {f['score'] * 100:.0f}%"
                if f.get("verdict") == "confirmed":
                    det += ", metrics agree"
                elif f.get("verdict") == "unconfirmed":
                    det += ", metrics below definition"
            elif f["detector"] == "metrics":
                det = "metrics (model " + f"{f['score'] * 100:.0f}%" + " below threshold)"
            else:
                det = f"rule ({f['detail']})"
            lines.append(f"| {badge} | {f['label']} | {where} | {det} | {f['refactoring']} |")
        if len(rows) > max_rows:
            lines.append(f"\n...and {len(rows) - max_rows} more.")
    if s["n_parse_errors"]:
        bad = [f["path"] for f in report["files"] if f.get("parse_error")]
        lines += ["", f":warning: {s['n_parse_errors']} file(s) could not be parsed: " + ", ".join(f"`{p}`" for p in bad[:5])]
    lines += [
        "", "<sub>Model score is the model's raw output, not a calibrated probability or accuracy. "
        "Long Parameter List / Complex Method are rule-based (thresholds shown). RefactorGraph only "
        "suggests refactorings; it never edits your code.</sub>",
    ]
    return "\n".join(lines)
