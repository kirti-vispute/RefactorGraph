# -*- coding: utf-8 -*-
"""Duplicated-logic detection across a whole repository.

Every function / method is reduced to the sequence of its AST node types with
identifiers, attribute names and literal values abstracted away, so code that
differs only in naming or constants still matches ("Type-2" clones):

* exact group  -- identical normalised sequence
* near group   -- >= SIMILARITY (default 0.75) Jaccard overlap of 4-token shingles (edited
                  copies: a statement added/removed/changed)

This is structural, not semantic: two differently written implementations of
the same idea are not found, and tiny functions are ignored (MIN_TOKENS /
MIN_STATEMENTS) because small getters/setters look alike by nature.
Candidate pairs for the near match come from a bottom-k MinHash-style sketch,
so the cost stays near-linear in the number of definitions.
"""
from __future__ import annotations

import ast
import hashlib
import os
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

from .repo_scan import RepoFile, _is_test_path

MIN_TOKENS = int(os.environ.get("CLONE_MIN_TOKENS", "60"))
MIN_STATEMENTS = int(os.environ.get("CLONE_MIN_STATEMENTS", "6"))
SIMILARITY = float(os.environ.get("CLONE_SIMILARITY", "0.75"))
MAX_DEFS = 3000
MAX_GROUPS = 200
_SHINGLE = 4
_SKETCH = 6

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


class _Def:
    __slots__ = ("path", "name", "line_start", "line_end", "statements", "tokens", "shingles", "sketch", "digest", "is_test")

    def __init__(self, path, name, line_start, line_end, statements, tokens):
        self.path, self.name, self.line_start, self.line_end = path, name, line_start, line_end
        self.statements = statements
        self.tokens = tokens
        self.is_test = _is_test_path(path)
        self.digest = hashlib.sha1("\x1f".join(tokens).encode()).hexdigest()
        self.shingles: Optional[Set[int]] = None
        self.sketch: List[int] = []


def _tokens(fn: ast.AST) -> Tuple[List[str], int]:
    """Normalised pre-order node-type sequence of the body (docstring skipped)
    and the number of statements."""
    body = list(fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    toks: List[str] = []
    stmts = 0
    stack: List[ast.AST] = list(reversed(body))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.stmt):
            stmts += 1
        if isinstance(node, _DEFS) or isinstance(node, ast.ClassDef) or isinstance(node, ast.Lambda):
            toks.append(type(node).__name__)  # nested scope: count it, don't descend (it is its own unit)
            continue
        toks.append(type(node).__name__)
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return toks, stmts


def _collect(files: List[RepoFile]) -> List[_Def]:
    defs: List[_Def] = []
    for f in files:
        try:
            tree = ast.parse(f.source, filename=f.path)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue

        def visit(node: ast.AST, cls: Optional[str]) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    visit(child, child.name if cls is None else f"{cls}.{child.name}")
                elif isinstance(child, _DEFS):
                    toks, stmts = _tokens(child)
                    if len(toks) >= MIN_TOKENS and stmts >= MIN_STATEMENTS:
                        name = f"{cls}.{child.name}" if cls else child.name
                        defs.append(_Def(f.path, name, child.lineno, child.end_lineno or child.lineno, stmts, toks))
                    # methods of top-level functions/classes only; nested defs belong to their parent
                elif not isinstance(child, (ast.Lambda,)):
                    visit(child, cls)

        visit(tree, None)
        if len(defs) > MAX_DEFS:
            break
    return defs[:MAX_DEFS]


def _shingles(d: _Def) -> Set[int]:
    if d.shingles is None:
        t = d.tokens
        d.shingles = {
            int.from_bytes(hashlib.blake2b("|".join(t[i:i + _SHINGLE]).encode(), digest_size=8).digest(), "big")
            for i in range(0, max(len(t) - _SHINGLE + 1, 1))
        }
        d.sketch = sorted(d.shingles)[:_SKETCH]
    return d.shingles


def _jaccard(a: Set[int], b: Set[int]) -> float:
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter) if (a or b) else 0.0


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def find_clones(files: List[RepoFile]) -> List[dict]:
    defs = _collect(files)
    n = len(defs)
    if n < 2:
        return []
    uf = _UF(n)

    # exact (normalised) duplicates
    by_digest: Dict[str, List[int]] = defaultdict(list)
    for i, d in enumerate(defs):
        by_digest[d.digest].append(i)
    exact_members: Set[int] = set()
    for idxs in by_digest.values():
        if len(idxs) > 1:
            exact_members.update(idxs)
            for j in idxs[1:]:
                uf.union(idxs[0], j)

    # near duplicates: candidate pairs share a sketch shingle, verified by full Jaccard
    buckets: Dict[int, List[int]] = defaultdict(list)
    for i, d in enumerate(defs):
        _shingles(d)
        for h in d.sketch:
            buckets[h].append(i)
    sims: Dict[Tuple[int, int], float] = {}
    seen: Set[Tuple[int, int]] = set()
    for idxs in buckets.values():
        if len(idxs) < 2 or len(idxs) > 60:  # a shingle shared by dozens of defs is boilerplate, not a clone signal
            continue
        for ai in range(len(idxs)):
            for bi in range(ai + 1, len(idxs)):
                a, b = idxs[ai], idxs[bi]
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                da, db = defs[a], defs[b]
                if da.digest == db.digest:
                    continue
                if min(len(da.tokens), len(db.tokens)) / max(len(da.tokens), len(db.tokens)) < 0.7:
                    continue
                s = _jaccard(da.shingles, db.shingles)
                if s >= SIMILARITY:
                    sims[(a, b)] = s
                    uf.union(a, b)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)

    out: List[dict] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        ds = [defs[i] for i in members]
        # a def nested in / overlapping another member of the same file is not a second copy
        ds.sort(key=lambda d: (d.path, d.line_start))
        kept: List[_Def] = []
        for d in ds:
            if kept and kept[-1].path == d.path and d.line_start <= kept[-1].line_end:
                continue
            kept.append(d)
        if len(kept) < 2:
            continue
        is_exact = all(i in exact_members for i in members) and len({defs[i].digest for i in members}) == 1
        pair_sims = [s for (a, b), s in sims.items() if a in members and b in members]
        similarity = 1.0 if is_exact else round(min(pair_sims), 2) if pair_sims else round(SIMILARITY, 2)
        files = sorted({d.path for d in kept})
        loc_each = [d.line_end - d.line_start + 1 for d in kept]
        out.append({
            "kind": "exact" if is_exact else "near", "similarity": similarity,
            "members": [
                {"file": d.path, "name": d.name, "line_start": d.line_start, "line_end": d.line_end, "statements": d.statements}
                for d in kept
            ],
            "n_copies": len(kept), "n_files": len(files), "cross_file": len(files) > 1,
            "all_tests": all(d.is_test for d in kept),
            "duplicated_lines": sum(loc_each) - max(loc_each),
            "statements": max(d.statements for d in kept),
        })
    out.sort(key=lambda g: (-g["duplicated_lines"], -g["n_copies"], g["members"][0]["file"], g["members"][0]["line_start"]))
    return out[:MAX_GROUPS]
