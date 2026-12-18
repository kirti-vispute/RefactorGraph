# -*- coding: utf-8 -*-
"""In-memory background jobs for repo and PR analysis.

Repo/PR analysis takes seconds to minutes on CPU, far past what one HTTP
request should hold open (and past free-tier proxy timeouts), so the API
returns a job id immediately and the UI polls. One worker thread runs jobs
serially: the model is CPU-bound and the host has little RAM, so parallel
jobs would only make each slower and risk an OOM kill.

State is process-local on purpose (no DB on the free tier): jobs expire after
`JOB_TTL_SECONDS`, and only the most recent `MAX_JOBS` are kept, so memory is
bounded. A restart drops them; the UI shows "job not found" and the user
re-runs.
"""
from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Optional

log = logging.getLogger("refactorgraph.jobs")

JOB_TTL_SECONDS = 60 * 60
MAX_JOBS = 8
MAX_QUEUED = 4  # refuse new work when this many jobs are already waiting/running


class QueueFull(Exception):
    pass


class Job:
    def __init__(self, kind: str, label: str):
        self.id = uuid.uuid4().hex[:16]
        self.kind = kind
        self.label = label
        self.status = "queued"  # queued | running | done | error
        self.progress = {"done": 0, "total": 0, "current": ""}
        self.error: Optional[str] = None
        self.error_status = 500
        self.result: Optional[dict] = None
        self.files: Dict[str, dict] = {}  # repo jobs: path -> full per-file analysis
        self.ctx: Optional[dict] = None  # PR jobs: raw material for the assistant
        self.created = time.time()
        self.finished: Optional[float] = None

    def public(self, include_result: bool = True) -> dict:
        out = {
            "id": self.id, "kind": self.kind, "label": self.label, "status": self.status,
            "progress": dict(self.progress), "error": self.error, "created": self.created,
        }
        if include_result and self.status == "done":
            out["result"] = self.result
        return out


class JobStore:
    def __init__(self):
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rg-job")

    def _evict(self) -> None:
        now = time.time()
        for jid in [j for j, job in self._jobs.items() if job.finished and now - job.finished > JOB_TTL_SECONDS]:
            del self._jobs[jid]
        while len(self._jobs) > MAX_JOBS:
            oldest_done = next((j for j, job in self._jobs.items() if job.status in ("done", "error")), None)
            if oldest_done is None:
                break
            del self._jobs[oldest_done]

    def submit(self, kind: str, label: str, fn: Callable[[Job], None]) -> Job:
        with self._lock:
            self._evict()
            active = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
            if active >= MAX_QUEUED:
                raise QueueFull()
            job = Job(kind, label)
            self._jobs[job.id] = job
        self._pool.submit(self._run, job, fn)
        return job

    def _run(self, job: Job, fn: Callable[[Job], None]) -> None:
        job.status = "running"
        try:
            fn(job)
            job.status = "done"
        except Exception as e:  # noqa: BLE001 - surfaced to the user via job.error
            status = getattr(e, "status", None)
            message = getattr(e, "message", None) or str(e) or type(e).__name__
            if status is None:
                log.exception("job %s failed", job.id)
                message = f"Analysis failed unexpectedly ({type(e).__name__})."
            job.error, job.error_status = message, status or 500
            job.status = "error"
        finally:
            job.finished = time.time()

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)


def progress_setter(job: Job) -> Callable[[int, int, str], None]:
    def _set(done: int, total: int, current: str) -> None:
        job.progress = {"done": done, "total": total, "current": current}
    return _set


def run_repo_job(bundle, job: Job, zip_provider: Callable[[], bytes], meta: dict) -> None:
    from .repo_analysis import analyze_repo
    from .repo_scan import RepoScanError, scan_zip

    job.progress = {"done": 0, "total": 0, "current": "reading archive"}
    data = zip_provider()
    try:
        scan = scan_zip(data)
    except RepoScanError as e:
        e.status, e.message = 400, str(e)  # type: ignore[attr-defined]
        raise
    del data
    if not scan.files:
        err = RepoScanError("No Python files found in that repository.")
        err.status, err.message = 422, str(err)  # type: ignore[attr-defined]
        raise err
    overview, files = analyze_repo(bundle, scan, meta, progress_setter(job))
    job.files = files
    job.result = overview


def run_pr_job(bundle, job: Job, owner: str, repo: str, number: int, post_comment: bool = False) -> None:
    from .github_client import GitHubClient
    from .pr_agent import preflight
    from .pr_analysis import analyze_pr, render_markdown

    client = GitHubClient()
    try:
        report, ctx = analyze_pr(client, bundle, owner, repo, number, progress_setter(job))
        items = preflight(ctx)
        markdown = render_markdown(report)
        comment = None
        if post_comment:
            if not client.token:
                comment = {"posted": False, "reason": "GITHUB_TOKEN is not set on the server"}
            else:
                try:
                    c = client.upsert_pr_comment(owner, repo, number, markdown)
                    comment = {"posted": True, "url": c.get("html_url")}
                except Exception as e:  # noqa: BLE001
                    comment = {"posted": False, "reason": getattr(e, "message", None) or type(e).__name__}
    finally:
        client.close()
    ctx["preflight"] = items
    job.ctx = ctx
    job.result = {"report": report, "preflight": items, "markdown": markdown, "comment": comment}
