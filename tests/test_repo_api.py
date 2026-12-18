# -*- coding: utf-8 -*-
"""End-to-end API tests for repo / PR / webhook features with the REAL model
(same philosophy as test_backend_api.py), but GitHub itself is faked -- the
tests never touch the network."""
import hashlib
import hmac
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from backend.app import github_client
from backend.app.main import app

MODEL_SRC = '''
class Course:
    def get_marks(self):
        return 1

class Student:
    def __init__(self, name):
        self.name = name

    def calculate_result(self, course):
        course.get_marks()
        course.get_marks()
        return self.name
'''

RULE_SRC = '''
def many(a, b, c, d, e, f, g):
    return a

def branchy(x):
''' + "".join(f"    if x == {i}:\n        return {i}\n" for i in range(12)) + "    return -1\n"


def make_zip(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for path, content in files.items():
            z.writestr("owner-repo-sha1234/" + path, content)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    # fp32 CodeBERT keeps this file fast on CPUs without native bf16 (~10x);
    # these tests compare the repo path against /analyze on the same loaded
    # model, so the dtype only affects speed. Restored afterwards so other
    # test modules still load the deployed (bf16) configuration.
    import os
    old = os.environ.get("CODEBERT_DTYPE")
    os.environ["CODEBERT_DTYPE"] = "float32"
    try:
        with TestClient(app) as c:
            yield c
    finally:
        if old is None:
            os.environ.pop("CODEBERT_DTYPE", None)
        else:
            os.environ["CODEBERT_DTYPE"] = old


def wait_job(client, prefix, job_id, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        body = client.get(f"/{prefix}/jobs/{job_id}").json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.5)
    raise AssertionError("job did not finish")


def test_analyze_includes_rule_smells_and_is_backward_compatible(client):
    resp = client.post("/analyze", json={"source": RULE_SRC, "filename": "r.py"})
    assert resp.status_code == 200
    body = resp.json()
    kinds = {(f["smell"], f["name"]) for f in body["rule_smells"]}
    assert kinds == {("long_parameter_list", "many"), ("complex_method", "branchy")}
    assert body["summary"]["n_rule_detected"] == 2
    # original fields untouched
    assert {"summary", "graph", "long_method", "feature_envy", "god_class"} <= body.keys()
    for f in body["rule_smells"]:
        assert f["node_id"] and f["detector"] == "rule"


def test_edgeless_module_no_longer_crashes(client):
    for src in ("", "x = 1\n", "# only a comment\n"):
        resp = client.post("/analyze", json={"source": src})
        assert resp.status_code == 200, src
        body = resp.json()
        assert body["long_method"] == [] and body["god_class"] == []


def test_config_exposes_capabilities_not_secrets(client, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_supersecret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-supersecret")
    body = client.get("/config").json()
    assert body["github_token"] is True and body["ai_assistant"] is True
    assert body["pr_comments"] is False  # opt-in only
    monkeypatch.setenv("ALLOW_UI_PR_COMMENTS", "1")
    assert client.get("/config").json()["pr_comments"] is True
    assert "supersecret" not in json.dumps(body)


def test_repo_zip_end_to_end(client):
    data = make_zip({
        "pkg/__init__.py": "",
        "pkg/models.py": MODEL_SRC,
        "pkg/rules.py": RULE_SRC + "\nfrom .models import Student\n",
        "pkg/broken.py": "def oops(:\n    pass\n",
        "README.md": "ignored",
    })
    r = client.post("/repo/upload?name=demo.zip", content=data, headers={"Content-Type": "application/zip"})
    assert r.status_code == 202
    job = wait_job(client, "repo", r.json()["job_id"])
    assert job["status"] == "done", job
    ov = job["result"]
    s = ov["summary"]
    assert s["n_py_found"] == 4 and s["n_files_analyzed"] == 3 and s["n_parse_errors"] == 1
    assert s["n_classes"] == 2 and s["n_methods"] == 3 and s["n_functions"] == 2
    assert s["smell_totals"]["long_parameter_list"] == 1 and s["smell_totals"]["complex_method"] == 1
    # tree integrity: flat AST count == scope-aware tree == ML graph, for every parsed file
    assert ov["integrity"]["ok"] is True and ov["integrity"]["files_checked"] == 3
    files = {f["path"]: f for f in ov["files"]}
    assert files["pkg/broken.py"]["status"] == "parse_error" and "invalid syntax" in files["pkg/broken.py"]["error"]
    assert files["pkg/__init__.py"]["status"] == "ok"
    # directory tree + import edge from relative import
    assert ov["tree"]["children"][0]["name"] == "pkg"
    assert {(e["source"], e["target"]) for e in ov["import_edges"]} == {("pkg/rules.py", "pkg/models.py")}
    # defs are tagged with their smells inside the tree
    rules_defs = {d["name"]: d for d in next(c for c in ov["tree"]["children"][0]["children"] if c["name"] == "rules.py")["defs"]}
    assert [x["smell"] for x in rules_defs["many"]["smells"]] == ["long_parameter_list"]

    # per-file detail == what /analyze returns for the same source
    jid = job["id"]
    detail = client.get(f"/repo/jobs/{jid}/file", params={"path": "pkg/models.py"})
    assert detail.status_code == 200
    single = client.post("/analyze", json={"source": MODEL_SRC, "filename": "pkg/models.py"}).json()
    got = detail.json()
    for task in ("long_method", "feature_envy", "god_class"):
        assert [(p["name"], round(p["probability"], 4)) for p in got[task]] == \
               [(p["name"], round(p["probability"], 4)) for p in single[task]]
    assert client.get(f"/repo/jobs/{jid}/file", params={"path": "pkg/broken.py"}).status_code == 404
    assert client.get("/repo/jobs/nope").status_code == 404


DUP = """
def {name}(rows, cap):
    out = []
    total = 0
    for row in rows:
        if row is None:
            continue
        v = row.price * row.qty
        if v > cap:
            out.append(v)
        total += v
    if total > 100:
        total = 100
    return out, total
"""


def test_repo_unified_view_is_built_from_real_repository_data(client):
    """One graph + one consolidated report for the whole repo; every number
    must be derivable from the uploaded files (no mock data)."""
    data = make_zip({
        "app/__init__.py": "",
        "app/a.py": "from app import b\n\ndef run():\n    return b.work()\n" + DUP.format(name="calc_a"),
        "app/b.py": "import app.a\n\ndef work():\n    return app.a.run\n" + DUP.format(name="calc_b"),
        "app/lonely.py": "x = 1\n",
        "app/rules.py": RULE_SRC,
    })
    r = client.post("/repo/upload?name=unified.zip", content=data, headers={"Content-Type": "application/zip"})
    job = wait_job(client, "repo", r.json()["job_id"])
    assert job["status"] == "done", job
    ov = job["result"]
    g, rep, findings = ov["graph"], ov["report"], ov["findings"]

    # ONE graph: exactly the analysed files, edges only between them, merged kinds
    assert {n["id"] for n in g["nodes"]} == {"app/__init__.py", "app/a.py", "app/b.py", "app/lonely.py", "app/rules.py"}
    ids = {n["id"] for n in g["nodes"]}
    assert all(e["source"] in ids and e["target"] in ids for e in g["edges"])
    ab = next(e for e in g["edges"] if (e["source"], e["target"]) == ("app/a.py", "app/b.py"))
    assert set(ab["kinds"]) == {"import", "call"} and ab["call_names"][0]["name"] == "work"
    nodes = {n["id"]: n for n in g["nodes"]}
    assert "isolated" in nodes["app/lonely.py"]["roles"]
    assert nodes["app/a.py"]["in_cycle"] and nodes["app/b.py"]["in_cycle"]

    # cross-file findings were produced and are consistent with the graph
    kinds = {f["kind"] for f in findings}
    assert {"circular_dependency", "duplicated_logic", "long_parameter_list", "complex_method"} <= kinds
    dup = next(f for f in findings if f["kind"] == "duplicated_logic")
    assert {l["file"] for l in dup["locations"]} == {"app/a.py", "app/b.py"} and all(l["line_start"] for l in dup["locations"])
    cyc = next(f for f in findings if f["kind"] == "circular_dependency")
    assert set(cyc["files"]) == {"app/a.py", "app/b.py"}

    # consolidated report adds up
    t = rep["totals"]
    assert t["findings"] == len(findings) == sum(t["by_severity"].values()) == sum(t["by_category"].values())
    assert t["files_total"] == 5 and 0 < t["files_affected"] <= 5
    assert {f["path"] for f in rep["affected_files"]} <= ids
    assert sum(m["n_findings"] for m in rep["modules"]) >= t["findings"]  # a finding spanning modules counts in each
    assert nodes["app/rules.py"]["n_findings"] == sum(1 for f in findings if "app/rules.py" in f["files"])
    # file-level findings are still drill-down details with file + line + explanation
    smell = next(f for f in findings if f["kind"] == "complex_method")
    assert smell["locations"][0]["file"] == "app/rules.py" and smell["locations"][0]["line_start"] and smell["explanation"]
    # old keys stay for compatibility
    assert ov["import_edges"] and "top_findings" in ov and "hotspots" in ov


def test_repo_upload_rejects_bad_input(client):
    r = client.post("/repo/upload", content=b"not a zip", headers={"Content-Type": "application/zip"})
    job = wait_job(client, "repo", r.json()["job_id"])
    assert job["status"] == "error" and "ZIP" in job["error"]

    empty = make_zip({"README.md": "no python"})
    r = client.post("/repo/upload", content=empty)
    job = wait_job(client, "repo", r.json()["job_id"])
    assert job["status"] == "error" and "No Python files" in job["error"]

    assert client.post("/repo/upload", content=b"").status_code == 400


def test_repo_github_validates_input_before_any_network(client):
    for bad in ("", "https://evil.example/owner/repo", "a/b/../../etc"):
        assert client.post("/repo/github", json={"repo": bad}).status_code == 400


class FakeGitHub:
    """Stands in for GitHubClient: serves a tiny PR without any network."""
    token = None
    HEAD = {"pkg/new.py": MODEL_SRC + RULE_SRC, "pkg/old.py": "def keep(a):\n    return a\n"}
    BASE = {"pkg/old.py": "def keep(a):\n    return a\n"}

    def __init__(self, *a, **k):
        pass

    def close(self):
        pass

    def get_pr(self, owner, repo, n):
        return {"title": "Add new module", "state": "open", "draft": False, "mergeable": False, "mergeable_state": "dirty",
                "head": {"sha": "h" * 40, "ref": "feat", "repo": {"full_name": f"{owner}/{repo}"}},
                "base": {"sha": "b" * 40, "ref": "main"}, "user": {"login": "dev"}, "body": "", "additions": 50, "deletions": 0,
                "changed_files": 2, "html_url": f"https://github.com/{owner}/{repo}/pull/{n}"}

    def list_pr_files(self, owner, repo, n, max_files=300):
        lines = MODEL_SRC.count("\n") + RULE_SRC.count("\n") + 1
        return [
            github_client.PRFile("pkg/new.py", "added", f"@@ -0,0 +1,{lines} @@\n" + "\n".join("+x" for _ in range(lines)), None, lines, 0),
            github_client.PRFile("pkg/old.py", "modified", "@@ -1,2 +1,2 @@\n-x\n+y\n", None, 1, 1),
            github_client.PRFile("docs.md", "modified", None, None, 1, 0),
        ]

    def get_file_text(self, owner, repo, path, ref, max_bytes=0):
        return (self.HEAD if ref.startswith("h") else self.BASE).get(path)

    def get_check_runs(self, owner, repo, sha):
        return [{"name": "tests", "conclusion": "failure", "output": {"title": "3 failed"}}]


def test_pr_analysis_classifies_new_smells_and_runs_preflight(client, monkeypatch):
    monkeypatch.setattr(github_client, "GitHubClient", FakeGitHub)
    r = client.post("/pr/analyze", json={"pr": "https://github.com/o/r/pull/7"})
    assert r.status_code == 202
    job = wait_job(client, "pr", r.json()["job_id"])
    assert job["status"] == "done", job
    res = job["result"]
    rep = res["report"]
    assert rep["pr"]["number"] == 7 and rep["summary"]["n_py_analyzed"] == 2
    new_flags = {(f["smell"], f["name"]) for f in rep["files"][0]["flagged"] if f["category"] == "introduced"}
    assert ("long_parameter_list", "many") in new_flags and ("complex_method", "branchy") in new_flags
    assert rep["summary"]["introduced"] >= 2
    cats = {i["category"] for i in res["preflight"]}
    assert {"merge", "ci", "smell"} <= cats
    assert "RefactorGraph" in res["markdown"] and github_client.COMMENT_MARKER in res["markdown"]
    assert res["comment"] is None

    # assistant without an API key degrades gracefully
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    out = client.post(f"/pr/jobs/{job['id']}/assist", json={"question": "why blocked?"}).json()
    assert out["enabled"] is False and out["answer"] is None


def test_pr_rejects_bad_reference(client):
    assert client.post("/pr/analyze", json={"pr": "https://github.com/o/r/issues/1"}).status_code == 400
    assert client.post("/assistant", json={}).status_code == 400


def _sign(secret, body):
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def test_webhook_security_and_dispatch(client, monkeypatch):
    monkeypatch.setattr(github_client, "GitHubClient", FakeGitHub)
    body = json.dumps({"action": "opened", "number": 3, "repository": {"full_name": "o/r"}}).encode()

    monkeypatch.delenv("GITHUB_WEBHOOK_SECRET", raising=False)
    assert client.post("/webhooks/github", content=body).status_code == 503  # disabled until configured

    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "s3cret")
    hdr = {"x-github-event": "pull_request", "content-type": "application/json"}
    assert client.post("/webhooks/github", content=body, headers=hdr).status_code == 401  # no signature
    assert client.post("/webhooks/github", content=body, headers={**hdr, "x-hub-signature-256": _sign("wrong", body)}).status_code == 401
    assert client.post("/webhooks/github", content=body + b" ", headers={**hdr, "x-hub-signature-256": _sign("s3cret", body)}).status_code == 401

    good = {**hdr, "x-hub-signature-256": _sign("s3cret", body)}
    ok = client.post("/webhooks/github", content=body, headers=good)
    assert ok.status_code == 202 and ok.json()["job_id"]
    assert wait_job(client, "pr", ok.json()["job_id"])["status"] == "done"

    ping = client.post("/webhooks/github", content=b"{}", headers={"x-github-event": "ping", "x-hub-signature-256": _sign("s3cret", b"{}")})
    assert ping.status_code == 202 and ping.json()["message"] == "pong"
    closed = json.dumps({"action": "closed", "number": 3, "repository": {"full_name": "o/r"}}).encode()
    r = client.post("/webhooks/github", content=closed, headers={**hdr, "x-hub-signature-256": _sign("s3cret", closed)})
    assert r.status_code == 202 and "ignored" in r.json()
    evil = json.dumps({"action": "opened", "number": 3, "repository": {"full_name": "../../x"}}).encode()
    r = client.post("/webhooks/github", content=evil, headers={**hdr, "x-hub-signature-256": _sign("s3cret", evil)})
    assert r.status_code == 400
