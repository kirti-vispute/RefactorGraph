# -*- coding: utf-8 -*-
"""Repository ingestion: turn a ZIP archive (an uploaded zip, or a GitHub
zipball) into a list of Python source files, build a verified syntax tree of
the repo, and resolve imports between its modules.

Safety notes (this runs on user-supplied archives):
  * nothing is ever extracted to disk -- entries are read in memory, so a
    malicious path (`../../x`, absolute paths) can never be written anywhere;
    such entries are skipped and reported.
  * the archive size, entry count, per-file size, total source size and the
    number of analysed files are all capped (env-tunable, see `Limits`).
  * a file that cannot be decoded/parsed never aborts the scan; it is
    reported in the result instead.
"""
from __future__ import annotations

import ast
import io
import os
import posixpath
import sys
import tokenize
import zipfile
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Limits:
    max_zip_bytes: int = field(default_factory=lambda: _env_int("REPO_MAX_ZIP_MB", 1024) * 1024 * 1024)
    max_entries: int = field(default_factory=lambda: _env_int("REPO_MAX_ENTRIES", 100000))
    max_file_bytes: int = field(default_factory=lambda: _env_int("REPO_MAX_FILE_KB", 1000) * 1024)
    max_total_py_bytes: int = field(default_factory=lambda: _env_int("REPO_MAX_TOTAL_PY_MB", 60) * 1024 * 1024)
    max_files: int = field(default_factory=lambda: _env_int("REPO_MAX_FILES", 400))


SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "venv", ".venv", "env", ".env", "__pycache__",
    "site-packages", "dist", "build", ".tox", ".nox", ".eggs", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".idea", ".vscode", "migrations_old",
}


@dataclass
class RepoFile:
    path: str  # posix path relative to the repo root
    source: str


@dataclass
class ScanResult:
    files: List[RepoFile]
    skipped: List[dict]
    n_py_found: int
    truncated: bool


class RepoScanError(Exception):
    """Archive is unusable (too big, not a zip, ...). Message is user-safe."""


def decode_source(raw: bytes) -> str:
    """Decode honoring a PEP 263 coding cookie / BOM; fall back to latin-1
    (never fails) so one oddly-encoded file can't break a whole scan."""
    try:
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    except (SyntaxError, LookupError):
        encoding = "utf-8"
    try:
        return raw.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        return raw.decode("latin-1")


def _clean_member_path(name: str) -> Optional[str]:
    """Normalise a zip member name; None if it is unsafe or not a file path."""
    name = name.replace("\\", "/")
    if name.startswith("/") or (len(name) > 1 and name[1] == ":"):
        return None
    norm = posixpath.normpath(name)
    if norm.startswith("../") or norm == ".." or norm == ".":
        return None
    return norm


def _is_test_path(path: str) -> bool:
    parts = path.lower().split("/")
    return any(p in ("test", "tests", "testing") for p in parts[:-1]) or parts[-1].startswith("test_") or parts[-1].endswith("_test.py")


def _strip_common_root(paths: Iterable[str]) -> str:
    """GitHub zipballs wrap everything in `owner-repo-sha/`. Return that
    prefix (with trailing slash) when every entry shares one top dir."""
    tops: Set[str] = set()
    for p in paths:
        if "/" not in p:
            return ""
        tops.add(p.split("/", 1)[0])
        if len(tops) > 1:
            return ""
    return f"{tops.pop()}/" if tops else ""


def scan_zip(data: bytes, limits: Optional[Limits] = None) -> ScanResult:
    limits = limits or Limits()
    if len(data) > limits.max_zip_bytes:
        raise RepoScanError(f"Archive is {len(data) // (1024 * 1024)} MB; the limit is {limits.max_zip_bytes // (1024 * 1024)} MB.")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise RepoScanError("That file is not a valid ZIP archive.")

    infos = zf.infolist()
    if len(infos) > limits.max_entries:
        raise RepoScanError(f"Archive has {len(infos)} entries; the limit is {limits.max_entries}.")

    members: List[Tuple[str, zipfile.ZipInfo]] = []
    skipped: List[dict] = []
    for info in infos:
        if info.is_dir():
            continue
        clean = _clean_member_path(info.filename)
        if clean is None:
            skipped.append({"path": info.filename, "reason": "unsafe path"})
            continue
        members.append((clean, info))

    root = _strip_common_root(p for p, _ in members)
    candidates: List[Tuple[str, zipfile.ZipInfo]] = []
    for path, info in members:
        rel = path[len(root):] if root else path
        if not rel.endswith(".py"):
            continue
        parts = rel.split("/")
        if any(seg in SKIP_DIRS or seg.endswith(".egg-info") for seg in parts[:-1]):
            continue
        candidates.append((rel, info))

    n_py_found = len(candidates)
    # non-test sources first, so a size cap drops tests before real code
    candidates.sort(key=lambda t: (_is_test_path(t[0]), t[0]))

    files: List[RepoFile] = []
    total = 0
    truncated = False
    for rel, info in candidates:
        if len(files) >= limits.max_files:
            skipped.append({"path": rel, "reason": f"file limit ({limits.max_files}) reached"})
            truncated = True
            continue
        if info.file_size > limits.max_file_bytes:
            skipped.append({"path": rel, "reason": f"larger than {limits.max_file_bytes // 1024} KB"})
            continue
        if total + info.file_size > limits.max_total_py_bytes:
            skipped.append({"path": rel, "reason": "total source size limit reached"})
            truncated = True
            continue
        try:
            with zf.open(info) as fh:
                raw = fh.read(limits.max_file_bytes + 1)
        except (zipfile.BadZipFile, RuntimeError, OSError) as e:
            skipped.append({"path": rel, "reason": f"unreadable ({type(e).__name__})"})
            continue
        if len(raw) > limits.max_file_bytes:
            skipped.append({"path": rel, "reason": f"larger than {limits.max_file_bytes // 1024} KB"})
            continue
        total += len(raw)
        files.append(RepoFile(path=rel, source=decode_source(raw)))

    files.sort(key=lambda f: f.path)
    return ScanResult(files=files, skipped=skipped, n_py_found=n_py_found, truncated=truncated)


# --------------------------------------------------------------------------
# Syntax tree
# --------------------------------------------------------------------------

_DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _def_nodes(node: ast.AST, scope: List[Tuple[str, str]]) -> List[dict]:
    """Nested def/class structure of one parsed module, straight from the
    stdlib AST -- independent of the ML parser, so it can be used to
    cross-check it (see `count_defs`)."""
    out: List[dict] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.ClassDef):
            out.append({
                "kind": "class", "name": child.name, "line_start": child.lineno,
                "line_end": getattr(child, "end_lineno", child.lineno),
                "children": _def_nodes(child, scope + [("class", child.name)]),
            })
        elif isinstance(child, _DEFS):
            is_method = bool(scope) and scope[-1][0] == "class"
            out.append({
                "kind": "method" if is_method else "function", "name": child.name,
                "async": isinstance(child, ast.AsyncFunctionDef),
                "line_start": child.lineno, "line_end": getattr(child, "end_lineno", child.lineno),
                "children": _def_nodes(child, scope + [("function", child.name)]),
            })
        else:
            out.extend(_def_nodes(child, scope))
    return out


def file_def_tree(source: str, filename: str = "<string>") -> Tuple[Optional[List[dict]], Optional[str]]:
    try:
        tree = ast.parse(source, filename=filename)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        return None, f"{type(e).__name__}: {e}"
    return _def_nodes(tree, []), None


def count_defs(nodes: List[dict]) -> Dict[str, int]:
    counts = {"class": 0, "method": 0, "function": 0}
    stack = list(nodes)
    while stack:
        n = stack.pop()
        counts[n["kind"]] += 1
        stack.extend(n["children"])
    return counts


def count_defs_flat(source: str) -> Optional[Dict[str, int]]:
    """Ground truth for the integrity check: a flat `ast.walk` count of every
    class and every def in the file, with no scope logic at all, so it cannot
    share a bug with either tree builder (the ML parser or `_def_nodes`)."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    classes = sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree))
    defs = sum(isinstance(n, _DEFS) for n in ast.walk(tree))
    return {"class": classes, "def": defs}


def build_dir_tree(file_entries: List[dict]) -> dict:
    """Nested directory tree: {type:'dir', name, path, children:[...]} with
    file leaves taken from `file_entries` (each must have 'path')."""
    root = {"type": "dir", "name": "", "path": "", "children": []}
    index: Dict[str, dict] = {"": root}
    for entry in sorted(file_entries, key=lambda e: e["path"]):
        parts = entry["path"].split("/")
        parent = root
        for i, seg in enumerate(parts[:-1]):
            dpath = "/".join(parts[: i + 1])
            node = index.get(dpath)
            if node is None:
                node = {"type": "dir", "name": seg, "path": dpath, "children": []}
                index[dpath] = node
                parent["children"].append(node)
            parent = node
        parent["children"].append({"type": "file", "name": parts[-1], **entry})
    return root


# --------------------------------------------------------------------------
# Import resolution
# --------------------------------------------------------------------------

STDLIB = getattr(sys, "stdlib_module_names", frozenset())


def module_name_for(path: str) -> str:
    base = path[:-3] if path.endswith(".py") else path
    parts = base.split("/")
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def build_module_index(paths: List[str]) -> Dict[str, str]:
    """dotted module name -> repo path. Also registers the name with a leading
    `src`/`lib` layout dir stripped, so `src/pkg/mod.py` resolves as `pkg.mod`."""
    index: Dict[str, str] = {}
    for p in paths:
        name = module_name_for(p)
        if name:
            index.setdefault(name, p)
        parts = name.split(".")
        if len(parts) > 1 and parts[0] in ("src", "lib"):
            index.setdefault(".".join(parts[1:]), p)
    return index


def _resolve_dotted(dotted: str, index: Dict[str, str]) -> Optional[str]:
    """Longest-prefix match: `a.b.c.d` -> module `a.b.c` if `a.b.c.d` isn't one."""
    parts = dotted.split(".")
    while parts:
        hit = index.get(".".join(parts))
        if hit:
            return hit
        parts.pop()
    return None


def _weak_import_nodes(tree: ast.AST) -> set:
    """ids of every node that sits under `if TYPE_CHECKING:` or inside a function body.
    Imports there are "weak": type-hint-only, or deferred until call time (the usual
    way to break an import-time cycle), so they are not import-time dependencies."""
    out: set = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in node.body:
                out.update(id(n) for n in ast.walk(stmt))
        elif isinstance(node, ast.If):
            t = node.test
            name = t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else None
            if name == "TYPE_CHECKING":
                for stmt in node.body:
                    out.update(id(n) for n in ast.walk(stmt))
    return out


def resolve_imports(files: List[RepoFile]) -> Tuple[List[dict], List[dict]]:
    """Return (internal_edges, external_imports) for the whole repo.

    internal edge: {source, target, names, lineno}   (repo paths)
    external:      {name, kind: 'stdlib'|'third_party', count}
    """
    index = build_module_index([f.path for f in files])
    edges: Dict[Tuple[str, str], dict] = {}
    external: Dict[str, int] = {}

    def add_edge(src: str, dst: str, name: str, lineno: int, weak: bool = False):
        if src == dst:
            return
        e = edges.setdefault((src, dst), {"source": src, "target": dst, "names": [], "lineno": lineno, "weak": True})
        # weak = every import of this module is type-hint-only or deferred into a function body
        e["weak"] = e["weak"] and weak
        if name and name not in e["names"]:
            e["names"].append(name)
        e["lineno"] = min(e["lineno"], lineno)

    def add_external(top: str):
        external[top] = external.get(top, 0) + 1

    for f in files:
        try:
            tree = ast.parse(f.source, filename=f.path)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        is_pkg_init = f.path.endswith("/__init__.py") or f.path == "__init__.py"
        cur_parts = module_name_for(f.path).split(".") if module_name_for(f.path) else []
        pkg_parts = cur_parts if is_pkg_init else cur_parts[:-1]

        tc_nodes = _weak_import_nodes(tree)
        for node in ast.walk(tree):
            to = id(node) in tc_nodes
            if isinstance(node, ast.Import):
                for alias in node.names:
                    hit = _resolve_dotted(alias.name, index)
                    if hit:
                        add_edge(f.path, hit, alias.name, node.lineno, to)
                    else:
                        add_external(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    up = node.level - 1
                    if up > len(pkg_parts):
                        continue  # relative import escapes the repo root
                    base = pkg_parts[: len(pkg_parts) - up]
                    base_name = ".".join(base + ([node.module] if node.module else []))
                else:
                    base_name = node.module or ""
                if not base_name:
                    # `from . import x` at the repo root: names are modules
                    for alias in node.names:
                        hit = index.get(alias.name)
                        if hit:
                            add_edge(f.path, hit, alias.name, node.lineno, to)
                    continue
                resolved_any = False
                for alias in node.names:
                    # `from pkg import submodule` targets the submodule file
                    sub = index.get(f"{base_name}.{alias.name}")
                    if sub:
                        add_edge(f.path, sub, alias.name, node.lineno, to)
                        resolved_any = True
                if not resolved_any:
                    hit = _resolve_dotted(base_name, index)
                    if hit:
                        add_edge(f.path, hit, ", ".join(a.name for a in node.names)[:80], node.lineno, to)
                    elif not node.level:
                        add_external(base_name.split(".")[0])

    ext_list = [
        {"name": n, "kind": "stdlib" if n in STDLIB else "third_party", "count": c}
        for n, c in sorted(external.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return sorted(edges.values(), key=lambda e: (e["source"], e["target"])), ext_list
