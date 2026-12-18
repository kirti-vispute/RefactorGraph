# -*- coding: utf-8 -*-
"""Minimal, read-mostly GitHub REST client + webhook verification.

Security properties:
  * every request goes to the fixed host api.github.com; owner / repo / ref /
    PR number are validated against strict patterns before being placed in a
    URL, so user input can never redirect a request elsewhere (no SSRF);
  * the token (env `GITHUB_TOKEN`) is only ever sent to api.github.com --
    httpx drops the Authorization header on the cross-origin redirect to
    codeload.github.com -- and is never returned to a caller;
  * downloads are streamed with a hard byte cap;
  * webhook signatures are checked with a constant-time compare.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple
from urllib.parse import quote

import httpx

GITHUB_API = "https://api.github.com"
_OWNER_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")
_REF_RE = re.compile(r"^[A-Za-z0-9_.\-/]{1,200}$")
COMMENT_MARKER = "<!-- refactorgraph-pr-report -->"


class GitHubError(Exception):
    """`status` is the HTTP status to surface to our own caller."""

    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.message = message
        self.status = status


def _clean_owner_repo(owner: str, repo: str) -> Tuple[str, str]:
    repo = repo[:-4] if repo.endswith(".git") else repo
    if not _OWNER_RE.match(owner) or not _REPO_RE.match(repo) or repo in (".", ".."):
        raise GitHubError("That does not look like a valid GitHub owner/repository.", 400)
    return owner, repo


def _clean_ref(ref: str) -> str:
    if not _REF_RE.match(ref) or ".." in ref or ref.startswith("/") or ref.endswith("/"):
        raise GitHubError("That does not look like a valid branch, tag or commit.", 400)
    return ref


_REPO_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([^/\s]+)/([^/\s#?]+)(?:/tree/([^\s#?]+))?/?(?:[#?].*)?$", re.I
)
_SHORT_RE = re.compile(r"^([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)$")


def parse_repo_ref(text: str, ref: Optional[str] = None) -> Tuple[str, str, Optional[str]]:
    """'owner/repo', 'https://github.com/owner/repo[.git]' or a `/tree/<ref>` URL."""
    text = (text or "").strip()
    m = _REPO_URL_RE.match(text)
    url_ref = None
    if m:
        owner, repo, url_ref = m.group(1), m.group(2), m.group(3)
    else:
        m = _SHORT_RE.match(text)
        if not m:
            raise GitHubError("Enter a GitHub repository as 'owner/repo' or a github.com URL.", 400)
        owner, repo = m.group(1), m.group(2)
    owner, repo = _clean_owner_repo(owner, repo)
    chosen = (ref or url_ref or "").strip() or None
    return owner, repo, _clean_ref(chosen) if chosen else None


_PR_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/([^/\s]+)/([^/\s]+)/pull/(\d{1,9})(?:[/?#].*)?$", re.I
)
_PR_SHORT_RE = re.compile(r"^([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)(?:#|/pull/)(\d{1,9})$")


def parse_pr_ref(text: str) -> Tuple[str, str, int]:
    text = (text or "").strip()
    m = _PR_URL_RE.match(text) or _PR_SHORT_RE.match(text)
    if not m:
        raise GitHubError("Enter a pull request as a github.com/.../pull/N URL or 'owner/repo#N'.", 400)
    owner, repo = _clean_owner_repo(m.group(1), m.group(2))
    return owner, repo, int(m.group(3))


def verify_webhook_signature(secret: str, body: bytes, header: Optional[str]) -> bool:
    if not secret or not header or not header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


@dataclass
class PRFile:
    filename: str
    status: str  # added | modified | removed | renamed | ...
    patch: Optional[str]
    previous_filename: Optional[str]
    additions: int
    deletions: int


class GitHubClient:
    def __init__(self, token: Optional[str] = None, transport: Optional[httpx.BaseTransport] = None,
                 max_download_bytes: Optional[int] = None):
        self.token = token if token is not None else (os.environ.get("GITHUB_TOKEN") or None)
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "RefactorGraph",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        self._http = httpx.Client(
            base_url=GITHUB_API, headers=headers, timeout=httpx.Timeout(30.0, connect=10.0),
            follow_redirects=True, transport=transport,
        )
        # same cap as uploads (REPO_MAX_ZIP_MB), so one env var governs both
        from .repo_scan import Limits
        self.max_download_bytes = max_download_bytes or Limits().max_zip_bytes

    def close(self) -> None:
        self._http.close()

    # -- helpers -----------------------------------------------------------
    def _raise_for(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        remaining = resp.headers.get("x-ratelimit-remaining")
        if resp.status_code in (403, 429) and remaining == "0":
            hint = "" if self.token else " Set GITHUB_TOKEN on the server to raise the limit."
            raise GitHubError("GitHub API rate limit reached." + hint, 429)
        if resp.status_code == 404:
            hint = "" if self.token else " (private repositories need GITHUB_TOKEN on the server)"
            raise GitHubError("GitHub could not find that repository / pull request" + hint + ".", 404)
        if resp.status_code in (401, 403):
            raise GitHubError("GitHub rejected the request (check GITHUB_TOKEN permissions).", 502)
        raise GitHubError(f"GitHub returned HTTP {resp.status_code}.", 502)

    def _get_json(self, path: str, params: Optional[dict] = None):
        try:
            resp = self._http.get(path, params=params)
        except httpx.HTTPError as e:
            raise GitHubError(f"Could not reach GitHub ({type(e).__name__}).", 502)
        self._raise_for(resp)
        return resp.json()

    # -- repo --------------------------------------------------------------
    def get_repo(self, owner: str, repo: str) -> dict:
        return self._get_json(f"/repos/{owner}/{repo}")

    def download_zipball(self, owner: str, repo: str, ref: str) -> bytes:
        path = f"/repos/{owner}/{repo}/zipball/{quote(ref, safe='/')}"
        try:
            with self._http.stream("GET", path) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    self._raise_for(resp)
                declared = resp.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > self.max_download_bytes:
                    raise GitHubError(
                        f"Repository archive is {int(declared) // (1024 * 1024)} MB; the limit is "
                        f"{self.max_download_bytes // (1024 * 1024)} MB.", 413)
                buf = bytearray()
                for chunk in resp.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > self.max_download_bytes:
                        raise GitHubError(
                            f"Repository archive exceeds the {self.max_download_bytes // (1024 * 1024)} MB limit.", 413)
                return bytes(buf)
        except httpx.HTTPError as e:
            raise GitHubError(f"Could not download the repository ({type(e).__name__}).", 502)

    # -- pull requests -----------------------------------------------------
    def get_pr(self, owner: str, repo: str, number: int) -> dict:
        return self._get_json(f"/repos/{owner}/{repo}/pulls/{number}")

    def list_pr_files(self, owner: str, repo: str, number: int, max_files: int = 300) -> List[PRFile]:
        out: List[PRFile] = []
        page = 1
        while len(out) < max_files:
            batch = self._get_json(f"/repos/{owner}/{repo}/pulls/{number}/files", {"per_page": 100, "page": page})
            if not batch:
                break
            for f in batch:
                out.append(PRFile(
                    filename=f["filename"], status=f.get("status", "modified"), patch=f.get("patch"),
                    previous_filename=f.get("previous_filename"),
                    additions=f.get("additions", 0), deletions=f.get("deletions", 0),
                ))
            if len(batch) < 100:
                break
            page += 1
        return out[:max_files]

    def get_file_text(self, owner: str, repo: str, path: str, ref: str, max_bytes: int = 400 * 1024) -> Optional[str]:
        """Raw text of one file at a commit; None if it doesn't exist there."""
        _clean_ref(ref)
        try:
            resp = self._http.get(
                f"/repos/{owner}/{repo}/contents/{quote(path, safe='/')}", params={"ref": ref},
                headers={"Accept": "application/vnd.github.raw+json"},
            )
        except httpx.HTTPError as e:
            raise GitHubError(f"Could not reach GitHub ({type(e).__name__}).", 502)
        if resp.status_code == 404:
            return None
        self._raise_for(resp)
        if len(resp.content) > max_bytes:
            return None
        from .repo_scan import decode_source  # local import: avoid a cycle at module load
        return decode_source(resp.content)

    def get_check_runs(self, owner: str, repo: str, sha: str) -> List[dict]:
        _clean_ref(sha)
        data = self._get_json(f"/repos/{owner}/{repo}/commits/{sha}/check-runs", {"per_page": 100})
        return data.get("check_runs", [])

    # -- comments ----------------------------------------------------------
    def upsert_pr_comment(self, owner: str, repo: str, number: int, body: str) -> dict:
        """Create the RefactorGraph report comment, or update our previous one
        (found by its hidden marker) instead of spamming the PR."""
        comments = self._get_json(f"/repos/{owner}/{repo}/issues/{number}/comments", {"per_page": 100})
        existing = next((c for c in comments if COMMENT_MARKER in (c.get("body") or "")), None)
        try:
            if existing:
                resp = self._http.patch(f"/repos/{owner}/{repo}/issues/comments/{existing['id']}", json={"body": body})
            else:
                resp = self._http.post(f"/repos/{owner}/{repo}/issues/{number}/comments", json={"body": body})
        except httpx.HTTPError as e:
            raise GitHubError(f"Could not post the comment ({type(e).__name__}).", 502)
        self._raise_for(resp)
        return resp.json()
