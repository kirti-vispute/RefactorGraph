# -*- coding: utf-8 -*-
"""Model-free tests for the repo / PR features: rule smells, ZIP scanning,
syntax-tree integrity, import resolution, GitHub client (mock transport),
PR diff parsing, the PR assistant (fake Anthropic client) and webhook
signatures. The end-to-end tests with the real model are in
test_repo_api.py."""
import hashlib
import hmac
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app import github_client as gh
from backend.app.extra_smells import detect_rule_smells
from backend.app.pr_agent import preflight, run_agent
from backend.app.pr_analysis import added_lines_from_patch, render_markdown
from backend.app.repo_scan import (
    Limits, RepoFile, RepoScanError, build_dir_tree, count_defs, count_defs_flat, decode_source,
    file_def_tree, resolve_imports, scan_zip,
)


def make_zip(files: dict, root: str = "owner-repo-abc/") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path, content in files.items():
            z.writestr(root + path, content)
    return buf.getvalue()


# ------------------------------------------------------------- rule smells

def test_long_parameter_list_counts_all_param_kinds_and_skips_self():
    src = (
        "class A:\n"
        "    def ok(self, a, b, c, d, e): pass\n"            # 5 -> fine
        "    def bad(self, a, b, /, c, *, d, e, **kw): pass\n"  # a,b,c,d,e,kw = 6
        "def starred(a, b, c, d, *args, **kwargs): pass\n"    # 6
    )
    found = {f.name: f.value for f in detect_rule_smells(src) if f.smell == "long_parameter_list"}
    assert found == {"A.bad": 6, "starred": 6}


def test_complex_method_threshold_and_nested_defs_not_double_counted():
    branches = "\n".join(f"    if x == {i}: pass" for i in range(11))  # 1 + 11 = 12
    src = f"def big(x):\n{branches}\n    def inner(y):\n        if y: pass\n        return y\n"
    findings = [f for f in detect_rule_smells(src) if f.smell == "complex_method"]
    assert [(f.name, f.value) for f in findings] == [("big", 12)]  # inner's `if` is not in big's score

    ten = "def ten(x):\n" + "\n".join(f"    if x == {i}: pass" for i in range(9)) + "\n"  # cc == 10: not flagged
    assert detect_rule_smells(ten) == []


def test_rule_smells_never_raise_on_bad_source():
    assert detect_rule_smells("def broken(:\n") == []


# ------------------------------------------------------------ zip scanning

def test_scan_zip_strips_root_skips_junk_and_orders_tests_last():
    data = make_zip({
        "pkg/__init__.py": "",
        "pkg/mod.py": "x = 1\n",
        "tests/test_mod.py": "def test(): pass\n",
        "node_modules/x/y.py": "bad = 1\n",
        "venv/lib/z.py": "bad = 1\n",
        "README.md": "hi",
    })
    scan = scan_zip(data)
    assert [f.path for f in scan.files] == ["pkg/__init__.py", "pkg/mod.py", "tests/test_mod.py"]
    assert scan.n_py_found == 3


def test_scan_zip_limits_and_bad_archives():
    with pytest.raises(RepoScanError):
        scan_zip(b"not a zip")
    big = make_zip({"a.py": "x=1\n"})
    with pytest.raises(RepoScanError):
        scan_zip(big, Limits(max_zip_bytes=10))
    many = make_zip({f"m{i}.py": "x=1\n" for i in range(5)})
    scan = scan_zip(many, Limits(max_files=3))
    assert len(scan.files) == 3 and scan.truncated
    assert any("file limit" in s["reason"] for s in scan.skipped)
    huge = make_zip({"h.py": "x = 1\n" * 100})
    assert scan_zip(huge, Limits(max_file_bytes=50)).files == []


def test_scan_zip_rejects_path_traversal_entries():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.py", "x=1\n")
        z.writestr("/abs.py", "x=1\n")
        z.writestr("ok.py", "x=1\n")
    scan = scan_zip(buf.getvalue())
    assert [f.path for f in scan.files] == ["ok.py"]
    assert {s["reason"] for s in scan.skipped} == {"unsafe path"}


def test_decode_source_handles_bom_cookie_and_garbage():
    assert decode_source(b"\xef\xbb\xbfx = 1\n") == "x = 1\n"
    assert "é" in decode_source("# -*- coding: latin-1 -*-\nx = 'é'\n".encode("latin-1"))
    assert isinstance(decode_source(b"x = '\xff\xfe'\n"), str)  # invalid utf-8 never raises


# ---------------------------------------------------------- syntax tree

TREE_SRC = '''
import os

class Outer:
    def method(self):
        def helper():
            return 1
        return helper()

    class Inner:
        def deep(self): pass

async def top():
    pass

def other():
    class Local:
        def lm(self): pass
    return Local
'''


def test_def_tree_matches_flat_ast_count_on_nested_code():
    tree, err = file_def_tree(TREE_SRC)
    assert err is None
    counts = count_defs(tree)
    flat = count_defs_flat(TREE_SRC)
    assert counts["class"] == flat["class"] == 3
    assert counts["method"] + counts["function"] == flat["def"] == 6
    outer = next(n for n in tree if n["name"] == "Outer")
    assert {c["name"] for c in outer["children"]} == {"method", "Inner"}
    assert next(n for n in tree if n["name"] == "top")["async"] is True


def test_def_tree_reports_syntax_errors_instead_of_raising():
    tree, err = file_def_tree("def f(:\n")
    assert tree is None and "SyntaxError" in err


def test_dir_tree_nests_files_under_directories():
    t = build_dir_tree([{"path": "a/b/c.py"}, {"path": "a/d.py"}, {"path": "e.py"}])
    assert [c["name"] for c in t["children"]] == ["a", "e.py"]
    a = t["children"][0]
    assert [c["name"] for c in a["children"]] == ["b", "d.py"]


# ----------------------------------------------------- import resolution

def test_resolve_imports_absolute_relative_package_and_external():
    files = [
        RepoFile("pkg/__init__.py", "from . import util\nfrom .core import Engine\n"),
        RepoFile("pkg/core.py", "from .util import helper\nimport os, requests\nfrom pkg.sub import thing\n"),
        RepoFile("pkg/util.py", "def helper(): pass\n"),
        RepoFile("pkg/sub/__init__.py", ""),
        RepoFile("pkg/sub/thing.py", "from .. import util\nfrom ... import nowhere\n"),
        RepoFile("main.py", "import pkg\nfrom pkg import core\nimport pkg.sub.thing\n"),
    ]
    edges, ext = resolve_imports(files)
    pairs = {(e["source"], e["target"]) for e in edges}
    assert ("pkg/__init__.py", "pkg/util.py") in pairs
    assert ("pkg/__init__.py", "pkg/core.py") in pairs
    assert ("pkg/core.py", "pkg/util.py") in pairs
    assert ("pkg/core.py", "pkg/sub/__init__.py") in pairs or ("pkg/core.py", "pkg/sub/thing.py") in pairs
    assert ("pkg/sub/thing.py", "pkg/util.py") in pairs  # `from .. import util`
    assert ("main.py", "pkg/__init__.py") in pairs
    assert ("main.py", "pkg/core.py") in pairs
    assert ("main.py", "pkg/sub/thing.py") in pairs
    kinds = {e["name"]: e["kind"] for e in ext}
    assert kinds["os"] == "stdlib" and kinds["requests"] == "third_party"
    assert "nowhere" not in kinds  # relative import beyond the root is dropped, not reported external


# ------------------------------------------------- GitHub parsing / client

@pytest.mark.parametrize("text,expected", [
    ("owner/repo", ("owner", "repo", None)),
    ("https://github.com/owner/repo", ("owner", "repo", None)),
    ("https://github.com/owner/repo.git", ("owner", "repo", None)),
    ("github.com/owner/my.repo/tree/feature/x", ("owner", "my.repo", "feature/x")),
])
def test_parse_repo_ref_ok(text, expected):
    assert gh.parse_repo_ref(text) == expected


@pytest.mark.parametrize("bad", [
    "", "justaword", "https://evil.com/owner/repo", "owner/repo/../x", "-owner/repo ", "o/r?x=http://169.254.169.254",
])
def test_parse_repo_ref_rejects_junk(bad):
    with pytest.raises(gh.GitHubError):
        gh.parse_repo_ref(bad)


def test_parse_ref_rejects_traversal():
    with pytest.raises(gh.GitHubError):
        gh.parse_repo_ref("o/r", ref="../../etc")


def test_parse_pr_ref():
    assert gh.parse_pr_ref("https://github.com/o/r/pull/42/files") == ("o", "r", 42)
    assert gh.parse_pr_ref("o/r#7") == ("o", "r", 7)
    with pytest.raises(gh.GitHubError):
        gh.parse_pr_ref("https://github.com/o/r/issues/4")


def test_webhook_signature_constant_time_verify():
    body = b'{"a":1}'
    good = "sha256=" + hmac.new(b"s3", body, hashlib.sha256).hexdigest()
    assert gh.verify_webhook_signature("s3", body, good)
    assert not gh.verify_webhook_signature("s3", body + b" ", good)
    assert not gh.verify_webhook_signature("wrong", body, good)
    assert not gh.verify_webhook_signature("s3", body, None)
    assert not gh.verify_webhook_signature("s3", body, "sha1=abc")
    assert not gh.verify_webhook_signature("", body, good)


def _client(handler, token=None):
    return gh.GitHubClient(token=token, transport=httpx.MockTransport(handler))


def test_client_sends_token_only_to_api_and_maps_errors():
    seen = {}

    def handler(req: httpx.Request):
        seen["auth"] = req.headers.get("authorization")
        seen["host"] = req.url.host
        if req.url.path.endswith("/missing"):
            return httpx.Response(404, json={})
        if req.url.path.endswith("/limited"):
            return httpx.Response(403, headers={"x-ratelimit-remaining": "0"}, json={})
        return httpx.Response(200, json={"default_branch": "main"})

    c = _client(handler, token="tok")
    assert c.get_repo("o", "r")["default_branch"] == "main"
    assert seen == {"auth": "Bearer tok", "host": "api.github.com"}
    with pytest.raises(gh.GitHubError) as e:
        c._get_json("/repos/o/missing")
    assert e.value.status == 404
    with pytest.raises(gh.GitHubError) as e:
        c._get_json("/repos/o/limited")
    assert e.value.status == 429
    assert _client(handler).get_repo("o", "r") and seen["auth"] is None


def test_download_zipball_enforces_size_cap():
    def handler(req):
        return httpx.Response(200, content=b"x" * 5000)

    c = gh.GitHubClient(token=None, transport=httpx.MockTransport(handler), max_download_bytes=1000)
    with pytest.raises(gh.GitHubError) as e:
        c.download_zipball("o", "r", "main")
    assert e.value.status == 413
    ok = gh.GitHubClient(token=None, transport=httpx.MockTransport(handler), max_download_bytes=10_000)
    assert len(ok.download_zipball("o", "r", "main")) == 5000


def test_upsert_comment_updates_existing_marker_comment():
    calls = []

    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path))
        if req.method == "GET":
            return httpx.Response(200, json=[{"id": 1, "body": "hi"}, {"id": 9, "body": gh.COMMENT_MARKER + " old"}])
        return httpx.Response(200, json={"html_url": "u"})

    _client(handler, token="t").upsert_pr_comment("o", "r", 3, gh.COMMENT_MARKER + " new")
    assert calls[-1] == ("PATCH", "/repos/o/r/issues/comments/9")


# -------------------------------------------------------------- PR diff

def test_added_lines_from_patch_tracks_new_file_numbers():
    patch = (
        "@@ -1,3 +1,4 @@\n"
        " keep\n"
        "-removed\n"
        "+added1\n"
        "+added2\n"
        " keep2\n"
        "@@ -20,2 +21,3 @@\n"
        " ctx\n"
        "+added3\n"
        "\\ No newline at end of file\n"
    )
    assert added_lines_from_patch(patch) == {2, 3, 22}
    assert added_lines_from_patch(None) == set()


# ------------------------------------------------------- PR assistant

def _ctx(mergeable_state="clean", src=None, checks=None, body="desc"):
    files = [SimpleNamespace(filename="a.py", patch="@@ -1 +1 @@\n+x", status="modified")]
    pr = {"state": "open", "draft": False, "mergeable_state": mergeable_state, "mergeable": mergeable_state != "dirty",
          "base": {"ref": "main"}, "head": {"ref": "feat"}, "body": body, "additions": 1, "deletions": 0}
    report = {"pr": {"owner": "o", "repo": "r", "number": 1, "title": "t", "state": "open", "draft": False,
                     "head_ref": "feat", "base_ref": "main", "mergeable_state": mergeable_state},
              "summary": {"introduced": 0, "touched": 0, "existing": 0, "n_py_analyzed": 1, "n_parse_errors": 0},
              "files": []}
    return {"pr": pr, "files": files, "head_sources": src or {"a.py": "x = 1\n"}, "check_runs": checks or [], "report": report}


def test_preflight_flags_conflicts_markers_syntax_and_failed_ci():
    ctx = _ctx("dirty", src={"a.py": "<<<<<<< HEAD\nx=1\n=======\nx=2\n>>>>>>> b\n", "b.py": "def f(:\n"},
               checks=[{"name": "tests", "conclusion": "failure", "output": {"title": "2 failed"}}])
    cats = {(i["category"], i["severity"]) for i in preflight(ctx)}
    assert ("merge", "error") in cats
    assert ("conflict-markers", "error") in cats
    assert ("syntax", "error") in cats
    assert ("ci", "error") in cats
    assert preflight(ctx)[0]["severity"] == "error"  # errors sorted first


def test_preflight_clean_pr_has_no_errors():
    assert not [i for i in preflight(_ctx()) if i["severity"] == "error"]


class _FakeMessages:
    def __init__(self, script):
        self.script, self.calls = list(script), []

    def create(self, **kw):
        self.calls.append(kw)
        return self.script.pop(0)


def _resp(blocks, stop):
    return SimpleNamespace(content=blocks, stop_reason=stop, usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def test_agent_runs_tool_loop_and_returns_answer():
    tool = SimpleNamespace(type="tool_use", id="t1", name="get_file_diff", input={"path": "a.py"})
    fake = SimpleNamespace(messages=_FakeMessages([
        _resp([tool], "tool_use"),
        _resp([SimpleNamespace(type="text", text="Fix: rebase.")], "end_turn"),
    ]))
    out = run_agent(_ctx(), [], question="why?", client=fake)
    assert out["answer"] == "Fix: rebase." and out["enabled"] is True
    assert out["steps"] == [{"tool": "get_file_diff", "input": {"path": "a.py"}}]
    second = fake.messages.calls[1]["messages"]
    result = second[-1]["content"][0]
    assert result["type"] == "tool_result" and "+x" in result["content"]  # tool really executed on PR data
    assert "tools" in fake.messages.calls[0]


def test_agent_bounds_turns_and_handles_tool_errors_and_refusal():
    loop = SimpleNamespace(type="tool_use", id="t", name="nope", input={})
    fake = SimpleNamespace(messages=_FakeMessages([_resp([loop], "tool_use") for _ in range(20)]))
    out = run_agent(_ctx(), [], client=fake)
    assert len(fake.messages.calls) == 8 and "maximum number of tool steps" in out["answer"]

    refused = SimpleNamespace(messages=_FakeMessages([_resp([], "refusal")]))
    assert run_agent(_ctx(), [], client=refused)["answer"] is None


def test_agent_disabled_without_key_and_no_tools_without_pr(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "PR_AGENT_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    out = run_agent(_ctx(), [], question="x")
    assert out["enabled"] is False and "GROQ_API_KEY" in out["message"] and "ANTHROPIC_API_KEY" in out["message"]

    fake = SimpleNamespace(messages=_FakeMessages([_resp([SimpleNamespace(type="text", text="ok")], "end_turn")]))
    run_agent(None, [], question="what is this error", error_log="Traceback...", client=fake)
    assert "tools" not in fake.messages.calls[0]
    prompt = fake.messages.calls[0]["messages"][0]["content"]
    assert "untrusted" in prompt and "Traceback..." in prompt


def _clear_keys(monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "PR_AGENT_PROVIDER", "PR_AGENT_MODEL"):
        monkeypatch.delenv(k, raising=False)


def test_provider_detection_prefers_forced_then_first_key(monkeypatch):
    from backend.app.pr_agent import agent_enabled, agent_model, provider
    _clear_keys(monkeypatch)
    assert provider() is None and not agent_enabled()
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert provider() == "groq" and agent_enabled() and agent_model() == "llama-3.3-70b-versatile"
    monkeypatch.setenv("GEMINI_API_KEY", "m")
    monkeypatch.setenv("PR_AGENT_PROVIDER", "gemini")
    assert provider() == "gemini"
    monkeypatch.setenv("PR_AGENT_PROVIDER", "openrouter")  # forced but no key -> off, never silently another
    assert provider() is None
    monkeypatch.setenv("PR_AGENT_PROVIDER", "gemini")
    monkeypatch.setenv("PR_AGENT_MODEL", "custom-model")
    assert agent_model() == "custom-model"


def test_free_provider_tool_loop_runs_tools_on_pr_data(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GROQ_API_KEY", "secret-key")
    calls = []
    script = [
        {"choices": [{"message": {"content": None, "tool_calls": [{"id": "c1", "type": "function",
          "function": {"name": "get_file_diff", "arguments": '{"path": "a.py"}'}}]}, "finish_reason": "tool_calls"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 3}},
        {"choices": [{"message": {"content": "Fix: rebase."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
    ]

    def post(url, headers, body):
        calls.append((url, headers, body))
        return script.pop(0)

    out = run_agent(_ctx(), [], question="why?", http_post=post)
    assert out["answer"] == "Fix: rebase." and out["provider"] == "groq" and out["usage"] == {"input_tokens": 30, "output_tokens": 7}
    assert out["steps"] == [{"tool": "get_file_diff", "input": {"path": "a.py"}}]
    url, headers, body = calls[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions" and headers["Authorization"] == "Bearer secret-key"
    assert body["tools"][0]["function"]["name"] == "get_file_diff" and body["messages"][0]["role"] == "system"
    tool_msg = calls[1][2]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1" and "+x" in tool_msg["content"]  # tool really ran
    assert "secret-key" not in str(out)


def test_free_provider_errors_are_reported_not_raised(monkeypatch):
    _clear_keys(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def limited(url, headers, body):
        e = RuntimeError("HTTP 429")
        e.status_code = 429
        raise e

    out = run_agent(None, [], question="x", http_post=limited)
    assert out["enabled"] is True and out["answer"] is None and "rate limit" in out["message"]

    def loop(url, headers, body):  # never stops calling a bad tool -> bounded
        return {"choices": [{"message": {"content": "", "tool_calls": [{"id": "t", "function": {"name": "nope", "arguments": "not json"}}]}, "finish_reason": "tool_calls"}]}

    out = run_agent(_ctx(), [], http_post=loop)
    assert "maximum number of tool steps" in out["answer"]
    # no PR loaded -> no tools offered
    seen = {}
    run_agent(None, [], question="e", error_log="Traceback", http_post=lambda u, h, b: seen.update(b) or {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
    assert "tools" not in seen and "Traceback" in seen["messages"][1]["content"]


def test_markdown_report_lists_new_smells_and_disclaims_scores():
    report = {
        "pr": {}, "summary": {"introduced": 1, "touched": 0, "existing": 2, "n_py_analyzed": 1, "n_parse_errors": 0},
        "files": [{"path": "a.py", "flagged": [
            {"file": "a.py", "category": "introduced", "label": "God Class", "name": "Big", "line_start": 3,
             "detector": "model", "score": 0.9, "detail": "x", "refactoring": "Split Class"},
            {"file": "a.py", "category": "existing", "label": "Long Method", "name": "old", "line_start": 90,
             "detector": "model", "score": 0.8, "detail": "x", "refactoring": "Extract Method"},
        ]}],
    }
    md = render_markdown(report)
    assert gh.COMMENT_MARKER in md and "God Class" in md and "Long Method" not in md
    assert "not a calibrated probability" in md
