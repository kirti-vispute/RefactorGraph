# -*- coding: utf-8 -*-
"""FastAPI service: single-file smell prediction (`/analyze`), whole-repository
analysis from a ZIP or a GitHub repo, pull-request smell reports + a PR
assistant, and a GitHub webhook.

Serving only -- the model, thresholds and checkpoints are the frozen ones.
Optional server-side secrets (all read from the environment, never returned):
  GITHUB_TOKEN          raises GitHub rate limits, enables private repos and PR comments
  GITHUB_WEBHOOK_SECRET enables POST /webhooks/github (signature required)
  GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY (free tiers) or
  ANTHROPIC_API_KEY     enables the AI PR assistant
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import github_client as gh
from .inference import ModelBundle
from .pr_agent import agent_enabled, preflight, provider, run_agent
from .repo_analysis import analyze_source_full
from .repo_jobs import Job, JobStore, QueueFull, run_pr_job, run_repo_job
from .repo_scan import Limits
from .schemas import AnalyzeRequest, AnalyzeResponse, AssistRequest, GithubRepoRequest, PRRequest

_bundle: ModelBundle | None = None
_jobs = JobStore()


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _bundle
    _bundle = ModelBundle()
    yield


app = FastAPI(title="Code Smell Detector API", version="0.2.0", lifespan=_lifespan)

# Local demo tool, no auth/cookies -- open CORS so the Vite dev server (or a
# static build served from anywhere) can call the API directly.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


def _ui_comments_allowed() -> bool:
    """Posting PR comments from the (unauthenticated) UI endpoint would let any
    visitor spend the server's GitHub token on any repo it can write to, so it
    is opt-in. The signed webhook path is not affected."""
    return bool(os.environ.get("GITHUB_TOKEN")) and os.environ.get("ALLOW_UI_PR_COMMENTS") == "1"


def _need_model() -> ModelBundle:
    if _bundle is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return _bundle


def _submit(kind: str, label: str, fn) -> dict:
    try:
        job = _jobs.submit(kind, label, fn)
    except QueueFull:
        raise HTTPException(status_code=429, detail="The server is busy with other analyses. Try again in a minute.")
    return {"job_id": job.id}


def _job_or_404(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found (it may have expired). Run the analysis again.")
    return job


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _bundle is not None}


@app.get("/config")
def config():
    """What this deployment can do -- the UI uses it to enable/disable features
    (never returns any secret, only whether one is set)."""
    lim = Limits()
    return {
        "github_token": bool(os.environ.get("GITHUB_TOKEN")),
        "ai_assistant": agent_enabled(),
        "ai_provider": provider(),
        "webhook": bool(os.environ.get("GITHUB_WEBHOOK_SECRET")),
        "pr_comments": _ui_comments_allowed(),
        "limits": {"max_zip_mb": lim.max_zip_bytes // (1024 * 1024), "max_files": lim.max_files,
                   "max_file_kb": lim.max_file_bytes // 1024},
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    bundle = _need_model()
    try:
        return analyze_source_full(bundle, req.source, req.filename, embed_chunk=None)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ---------------------------------------------------------------- repository

@app.post("/repo/upload", status_code=202)
async def repo_upload(request: Request, name: str = "repository.zip"):
    """Body = the raw bytes of a .zip (Content-Type: application/zip)."""
    bundle = _need_model()
    cap = Limits().max_zip_bytes
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > cap:
        raise HTTPException(status_code=413, detail=f"Archive is larger than the {cap // (1024 * 1024)} MB limit.")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > cap:
            raise HTTPException(status_code=413, detail=f"Archive is larger than the {cap // (1024 * 1024)} MB limit.")
    if not buf:
        raise HTTPException(status_code=400, detail="Empty upload.")
    data = bytes(buf)
    del buf  # free the second copy; matters at the 1 GB cap
    label = os.path.basename(name)[:120] or "repository.zip"
    meta = {"source": "zip", "name": label}
    return _submit("repo", label, lambda job: run_repo_job(bundle, job, lambda: data, meta))


@app.post("/repo/github", status_code=202)
def repo_github(req: GithubRepoRequest):
    bundle = _need_model()
    try:
        owner, repo, ref = gh.parse_repo_ref(req.repo, req.ref)
    except gh.GitHubError as e:
        raise HTTPException(status_code=e.status, detail=e.message)

    def fetch_and_meta(job: Job):
        client = gh.GitHubClient()
        try:
            info = client.get_repo(owner, repo)
            use_ref = ref or info.get("default_branch") or "HEAD"
            job.progress = {"done": 0, "total": 0, "current": f"downloading {owner}/{repo}@{use_ref}"}
            data = client.download_zipball(owner, repo, use_ref)
        finally:
            client.close()
        meta = {"source": "github", "name": f"{owner}/{repo}", "owner": owner, "repo": repo, "ref": use_ref,
                "url": f"https://github.com/{owner}/{repo}", "description": info.get("description"),
                "stars": info.get("stargazers_count"), "private": bool(info.get("private"))}
        run_repo_job(bundle, job, lambda: data, meta)

    return _submit("repo", f"{owner}/{repo}", fetch_and_meta)


@app.get("/repo/jobs/{job_id}")
def repo_job(job_id: str):
    return _job_or_404(job_id).public()


@app.get("/repo/jobs/{job_id}/file")
def repo_job_file(job_id: str, path: str):
    job = _job_or_404(job_id)
    if job.status != "done":
        raise HTTPException(status_code=409, detail="Analysis is not finished yet.")
    result = job.files.get(path)
    if result is None:
        raise HTTPException(status_code=404, detail="That file was not analysed (parse error, skipped or unknown path).")
    return AnalyzeResponse(**result)


# -------------------------------------------------------------- pull request

@app.post("/pr/analyze", status_code=202)
def pr_analyze(req: PRRequest):
    bundle = _need_model()
    try:
        owner, repo, number = gh.parse_pr_ref(req.pr)
    except gh.GitHubError as e:
        raise HTTPException(status_code=e.status, detail=e.message)
    return _submit("pr", f"{owner}/{repo}#{number}",
                   lambda job: run_pr_job(bundle, job, owner, repo, number, post_comment=req.post_comment and _ui_comments_allowed()))


@app.get("/pr/jobs/{job_id}")
def pr_job(job_id: str):
    return _job_or_404(job_id).public()


@app.post("/pr/jobs/{job_id}/assist")
def pr_assist(job_id: str, req: AssistRequest):
    """Ask the PR assistant about an analysed PR (optionally with a pasted CI
    log / error). Sync on purpose: it is a user-initiated chat turn."""
    job = _job_or_404(job_id)
    if job.status != "done" or job.ctx is None:
        raise HTTPException(status_code=409, detail="PR analysis is not finished yet.")
    return run_agent(job.ctx, job.ctx.get("preflight", []), req.question, req.error_log)


@app.post("/assistant")
def assistant(req: AssistRequest):
    """Assistant without a PR loaded: paste an error/log and/or ask a question."""
    if not (req.question or req.error_log):
        raise HTTPException(status_code=400, detail="Provide a question or paste an error log.")
    return run_agent(None, [], req.question, req.error_log)


# ------------------------------------------------------------------- webhook

_HANDLED_PR_ACTIONS = {"opened", "reopened", "synchronize", "ready_for_review"}


@app.post("/webhooks/github", status_code=202)
async def github_webhook(request: Request):
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "")
    if not secret:
        raise HTTPException(status_code=503, detail="Webhook is not configured on this server.")
    body = await request.body()
    if len(body) > 5 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Payload too large.")
    if not gh.verify_webhook_signature(secret, body, request.headers.get("x-hub-signature-256")):
        raise HTTPException(status_code=401, detail="Invalid signature.")
    event = request.headers.get("x-github-event", "")
    if event == "ping":
        return {"ok": True, "message": "pong"}
    if event != "pull_request":
        return {"ok": True, "ignored": f"event '{event}'"}
    try:
        payload = json.loads(body)
        action = payload["action"]
        repo_full = payload["repository"]["full_name"]
        number = int(payload["number"])
        owner, repo = repo_full.split("/", 1)
        gh.parse_pr_ref(f"{owner}/{repo}#{number}")  # re-validate before use
    except (KeyError, ValueError, TypeError, gh.GitHubError):
        raise HTTPException(status_code=400, detail="Malformed pull_request payload.")
    if action not in _HANDLED_PR_ACTIONS:
        return {"ok": True, "ignored": f"action '{action}'"}
    bundle = _need_model()
    post = os.environ.get("WEBHOOK_POST_COMMENTS", "1") != "0" and bool(os.environ.get("GITHUB_TOKEN"))
    out = _submit("pr", f"{owner}/{repo}#{number}",
                  lambda job: run_pr_job(bundle, job, owner, repo, number, post_comment=post))
    return {"ok": True, **out, "will_comment": post}


# Serve the built frontend when present (container deploy). Keep last: API routes win.
_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _DIST.is_dir():
    app.mount("/", StaticFiles(directory=_DIST, html=True), name="frontend")
