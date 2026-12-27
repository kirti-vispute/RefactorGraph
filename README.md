<div align="center">

# RefactorGraph

**Find what to refactor, and how.**

A Python code-smell detector that reads your code as a graph. Paste a file,
point it at a GitHub repository, or review a pull request, and it flags the
smells that hurt and names the refactoring for each.

![RefactorGraph home page](docs/screenshots/home.png)

</div>

## Try It

- **[Live demo](https://forstudyuse01.github.io/refactorgraph-demo/)**: the real
  interface with saved results from real runs (always online; it does not
  analyze new code).
- **Full app in [GitHub Codespaces](https://codespaces.new/kirti-vispute/RefactorGraph)**:
  create a codespace, wait for the first install, and port 8000 opens with the
  app. To share the link, set the port to *Public* in the **Ports** tab. Free
  accounts get a monthly quota.

The demo is rebuilt by hand: `VITE_DEMO=1 npm --prefix frontend run build -- --base=/refactorgraph-demo/`.

## Contents

- [What It Does](#what-it-does)
- [Screenshots](#screenshots)
- [Quick Start](#quick-start)
- [Target Smells](#target-smells)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Results](#results)
- [Running It](#running-it) and [API](#api)
- [Metric Cross-check of the Model Smells](#metric-cross-check-of-the-model-smells)
- [Repositories, Pull Requests and the PR Assistant](#repositories-pull-requests-and-the-pr-assistant)
- [Design and Frontend Notes](#design-and-frontend-notes)
- [Deployment](#deployment) and [Testing](#testing)
- [What This Project Does Not Do](#what-this-project-does-not-do)

## What It Does

RefactorGraph analyzes Python code (a single file, a whole GitHub repository
or ZIP, or a pull request) and detects code smells. Three are predicted by a
model that combines a class's/method's *structure* (via a code graph) with its
*semantics* (via frozen CodeBERT embeddings): **Long Method**, **Large/God
Class** and **Feature Envy**. Two more, **Long Parameter List** and
**Complex Method**, are measured by rules. Each finding comes with a
recommended refactoring technique; RefactorGraph never edits your code.

- **Single file**: paste or upload one `.py` file; get smell predictions, an
  interactive code graph and per-smell details.
- **Whole repository**: GitHub `owner/repo` (any branch/tag/commit) or a ZIP:
  verified syntax tree, import dependency graph, per-file smell analysis,
  hotspots, and drill-down into any file.
- **Pull requests**: which smells a PR *introduced* vs merely *touched*,
  pre-merge checks (conflicts, failing CI, syntax errors), a PR assistant
  (needs one LLM key; free tiers work: Groq, Gemini or OpenRouter), optional
  PR comment and signed webhook.
- **2D / 3D graphs**: both the code graph and the repository graph have a
  2D/3D toggle; 3D is an orbitable view of the same data (three.js, loaded on
  demand).
- **Metric cross-check**: every model flag is checked against the project's
  own smell definition and marked confirmed / lower confidence; smells the
  model missed but the metrics catch are listed separately.
- **Light, responsive UI**: a paper-white interface with one olive accent, a
  dark code editor, a "Try a sample" button and a headline summary of every
  result.

## Screenshots

All screenshots are real output from the running app (the repository shots
analyze [`pallets/itsdangerous`](https://github.com/pallets/itsdangerous)).

### Single file

Paste Python or upload a file. "Try a sample" loads a snippet with a Feature
Envy method and two long parameter lists.

| Results | Code structure graph (2D) |
|---|---|
| ![Single-file results](docs/screenshots/results.png) | ![2D code graph](docs/screenshots/graph-2d.png) |

The same graph in 3D: drag to orbit, scroll to zoom, click a node to inspect
it. A red ring marks a detected smell.

![3D code graph](docs/screenshots/graph-3d.png)

### Repository

Enter `owner/repo`, a GitHub URL or a ZIP. Archives up to 1 GB are accepted
by default.

![Repository input](docs/screenshots/repo-input.png)

The overview summarizes findings by severity and type, how much of the
repository is affected, and the hotspot files.

![Repository overview](docs/screenshots/repo-overview.png)

The dependency graph shows file-level imports, calls and inheritance, coloured
by each file's worst finding.

![Repository dependency graph](docs/screenshots/repo-graph.png)

### Pull request

Paste a PR URL (or `owner/repo#12`). The assistant tab needs one LLM key; the
automatic checks work without it.

![Pull request review](docs/screenshots/pull-request.png)

### Mobile

<img src="docs/screenshots/mobile.png" alt="Mobile layout" width="260">

## Quick Start

Python 3.11+ and Node.js 20.19+ (or 22.12+). From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The first backend start downloads
`microsoft/codebert-base` from Hugging Face. See [Running It](#running-it) for
details and [Deployment](#deployment) for hosting.

## Why

Code that works correctly can still be hard to maintain, extend, or
understand. Long methods, bloated classes, and misplaced logic (a method
that leans more on another class's data than its own) are well-known
signs of this. RefactorGraph detects these patterns automatically
and points at the standard refactoring technique for each.

## Target Smells

| Smell | Detector | Recommended Refactoring |
|---|---|---|
| Long Method | model | Extract Method |
| Feature Envy | model | Move Method |
| God Class | model | Split Class |
| Long Parameter List | rule (> 5 parameters) | Introduce Parameter Object |
| Complex Method | rule (cyclomatic complexity > 10) | Decompose Conditional / Extract Method |

The first three are predicted by the trained model. Adding a fourth model
smell would need labels and a retrain, which the frozen checkpoint rules
out, so the last two are **rule-based**: they are measured directly from the
syntax tree against fixed, published thresholds (pylint's `max-args=5`,
McCabe's 10) and are always shown with a "rule" badge and the measured
value, never as a Model Score.

## How It Works

Python source → **AST parsing**
(`ml/preprocessing/ast_parser.py`) → a **heterogeneous code graph**
(module / class / method / function / attribute / parameter / import
nodes — `ml/graph/graph_builder.py`) → per-node
**structural features** (LOC, statement counts, method/field counts,
self-access and dominant external-access counts) fused with **frozen CodeBERT
embeddings** of each node's own source snippet (`microsoft/codebert-base`,
never fine-tuned) → a **2-layer HeteroGAT** (`ml/models/gat_baseline.py`)
→ three independent prediction heads, one per smell. The God Class head
uses **Design B**: it reads a class's own embedding concatenated with a
mean-pool of its methods' embeddings (`class_method_pool=True`), giving
it visibility into its methods that the plain message-passing schema
doesn't otherwise provide. The deployed GAT uses 14 configured relation
types; the graph builder also records additional relationships for nested
entities and the interactive graph.

### Live Analysis (what `/analyze` actually does)

```
Source Code → AST/Graph Construction → Model Inference → Smell Predictions → Refactoring Recommendations
```

Each prediction includes a **Model Score** — the model's raw sigmoid
output, not a calibrated probability or an accuracy figure — and a
structural-metrics explanation (the node's own LOC/statement/access
counts), returned alongside every prediction.

### Offline Explainability (GNNExplainer)

GNNExplainer (`torch_geometric.explain`) is used **separately, offline**,
to analyze model behavior on the validation set and identify which graph
nodes/edges and structural features contributed most to specific
predictions. The existing report, `docs/explainability_report_candidate.md`,
evaluates the earlier `hybrid_class_pool_tuned_fixed_data` checkpoint;
it is historical evidence, not an attribution study of the final deployed
dominant-feature checkpoint. **It is not
invoked by the live `/analyze` endpoint** — the live explanation field is
the structural-metrics summary described above, not a GNNExplainer
attribution. PGExplainer was considered and deliberately not used (see
`scripts/explain.py`'s module docstring for why).

## Architecture

- **Backend**: FastAPI (`backend/app/`) — loads the frozen model checkpoint
  once at startup.

  | Module | Role |
  |---|---|
  | `main.py` | HTTP API, request validation, background-job endpoints |
  | `inference.py` | Frozen model: graph → CodeBERT → HeteroGAT → scores |
  | `extra_smells.py` | Rule-based Long Parameter List / Complex Method |
  | `smell_evidence.py` | Metric cross-check of the model flags |
  | `repo_scan.py` | Safe in-memory ZIP scan, syntax tree, import resolution |
  | `repo_analysis.py` | Per-file + repository analysis and integrity check |
  | `github_client.py` | GitHub API client (fixed host, validated refs, webhook HMAC) |
  | `pr_analysis.py` / `pr_agent.py` | PR smell diff, pre-merge checks, assistant |
  | `repo_jobs.py` | In-memory job queue (one worker, 1 h TTL) |

- **Frontend**: React + Tailwind CSS + Cytoscape.js (`frontend/`) — the three
  modes above, an interactive code graph, and an explorer tree and
  dependency graph for repositories. The API address comes from
  `VITE_API_BASE_URL` (default `http://localhost:8000`).
- **ML pipeline**: `ml/` (AST parsing, graph construction, model),
  `scripts/` (dataset build, training, hyperparameter search,
  evaluation, promotion — see individual script docstrings for the
  project's phase-by-phase history).

## Results

Repository-level train/val/test split (9/3/3 repos, zero overlap), all
labels rule-derived ("silver") from real, cloned open-source repositories
— see [the current documentation guide](docs/README.md) for the dataset,
label rules, final results, and historical report index.

**Final corrected TEST evaluation of the deployed seed-43 model**
(`docs/final_test_evaluation_AB_report.md`):

| Task | F1 |
|---|---|
| Long Method | 0.7740 |
| Feature Envy | 0.5272 |
| God Class | 0.8075 |
| **Macro-F1** | **0.7029** |

The historical production result was Long Method 0.740, Feature Envy
0.525, God Class 0.767, and Macro-F1 0.677, measured on the earlier
TEST representation (`docs/final_test_evaluation_report.md`). It is
preserved for reference and is not directly comparable to the corrected
evaluation above. The current deployed checkpoint is
`models/experiment_fe_dominant/seed_43/`; live Feature Envy predictions
use a 0.65 decision threshold, while the reported offline TEST metrics
used 0.50 for all three smells. The TEST split is closed. Evaluation
methodology and deployment status are recorded in
`docs/final_test_evaluation_AB_report.md` and `docs/PROJECT_FREEZE_REPORT.md`.

## Running It

Tested with Python 3.11 and 3.13 and Node.js 24. Vite requires Node.js 20.19+
(20.x) or 22.12+. Run the following from the repository root in one terminal:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --port 8000
```

```bash
cd frontend
npm install
npm run dev
```

Run the frontend commands in a second terminal. The frontend
(default `http://localhost:5173`) talks to the backend at
`http://localhost:8000`.

The deployed checkpoint, normalization statistics, and configuration are
included under `models/experiment_fe_dominant/seed_43/`. First backend
startup requires internet access to download `microsoft/codebert-base`
from Hugging Face; later runs can use the local cache. Source datasets,
generated graph tensors, old checkpoints, and local rollback backups are
excluded from GitHub. Repository commit IDs are recorded in
`configs/repos.lock.yaml`. Historical scripts that depend on excluded
artifacts require those artifacts separately. TEST remains closed;
evaluation scripts are retained as an audit trail.

### API

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /config` | Liveness; which optional features are enabled (never returns secrets) |
| `POST /analyze` | One file → predictions, graph, rule smells, metric cross-check |
| `POST /repo/github`, `POST /repo/upload` | Start a repository job (JSON `{repo, ref}` or raw ZIP body) → `202` + job id |
| `GET /repo/jobs/{id}`, `GET /repo/jobs/{id}/file?path=` | Poll a job; full analysis of one file from it |
| `POST /pr/analyze`, `GET /pr/jobs/{id}` | Start / poll a pull-request analysis |
| `POST /pr/jobs/{id}/assist`, `POST /assistant` | PR assistant (needs an LLM key, see Configuration) |
| `POST /webhooks/github` | Signed `pull_request` webhook (needs `GITHUB_WEBHOOK_SECRET`) |

CORS is open (`*`) because this is a demo API without cookies or auth.

## Metric Cross-check of the Model Smells

The model learned to approximate the project's own smell definitions
(`ml/preprocessing/label_rules.py`, thresholds in
`configs/label_thresholds.json`). On every analysis the backend also
re-computes those exact metrics with the same parser and rule code
(`backend/app/smell_evidence.py`) and attaches the result next to the model
output. The model's score, threshold and `predicted` flag are never changed.

| Verdict | Meaning |
|---|---|
| `confirmed` | model flagged it and the measured metrics meet the definition |
| `unconfirmed` | model flagged it but the metrics are below the definition (e.g. 14 statements vs the 15 needed); shown as lower confidence |
| `metrics_only` | metrics meet the definition although the model score is below its threshold; listed as "Metric-confirmed Smells" (`metric_findings`, detector `metrics`) |

Each verdict lists the measured value vs threshold (`Statements 16 >= 15`).
Why: on a diagnostic sample of 1,491 definitions from the local VAL repos
(starlette, sphinx; VAL was used for tuning, so this is optimistic) the model
agreed with the definition at Long Method precision 0.80 / recall 0.93, and
its scores moved when code was only reformatted, comments/docstrings removed,
or locals renamed (15 of 1,473 predictions flipped, a few from >0.8 to <0.1).
The metrics do not depend on formatting or identifier names.

Limits: the definitions are rule-based *silver* labels, so agreeing with them
shows the model is consistent with the project's own definition, not that
the definition matches human judgement. The God Class definition counts
docstring and comment lines in its LOC floor (192), so deleting docstrings can
legitimately take a class below it. Feature Envy and God Class had too few
positives in the sample (5 and 2) to report meaningful precision or recall.

## Repositories, Pull Requests and the PR Assistant

The UI has three modes: **Single file**, **Repository** and **Pull request**.

**Repository mode** takes a GitHub repo (`owner/repo`, a URL, or a
`/tree/<branch>` URL) or an uploaded ZIP. Archives are read in memory
(nothing is extracted to disk) and capped on size, entry count and file
count. Every `.py` file is parsed into a syntax tree
(directories → files → classes → methods/functions, including nested defs,
with exact line ranges), imports are resolved to the repository's own
modules (absolute, relative, `from pkg import submodule`, `__init__.py`
packages), and each file gets the same model analysis as `/analyze`. The
UI shows the explorer tree with smell badges, a file-level import
dependency graph, and a findings list; "Open full analysis" reuses the
normal single-file results page for any file.

"Syntax tree is verified" is a concrete check, not a claim of
perfection: for every parsed file the number of classes and functions is
counted three independent ways (a flat `ast.walk`, the scope-aware tree,
and the nodes of the model graph) and the page says so if they ever
disagree. Files that fail to parse are listed with the error. The parser
is the server's Python (3.11 on Render), so code using newer syntax can be
reported as a parse error.

**Pull-request mode** takes a PR URL (or `owner/repo#N`), analyses only the
changed `.py` files at the PR head (and base), and labels each smell
**introduced** (flagged at head, not at base), **touched** (already there,
but the diff changes it) or **pre-existing**. It also runs pre-merge checks:
merge conflicts / behind base / blocked (GitHub's `mergeable_state`),
leftover conflict markers, syntax errors, failing CI check runs, and a few
hygiene hints. The **PR assistant** is a bounded tool-use agent (Claude, via
the Anthropic API) with read-only tools over the fetched PR (diffs, file
source, smell findings, CI failures). Paste an error or CI log and it
diagnoses it and proposes the fix; it cannot push, comment or merge.
Everything coming from a PR is treated as untrusted data in its prompt.

**Webhook.** Point a GitHub `pull_request` webhook at `POST /webhooks/github`
(content type `application/json`). With `GITHUB_WEBHOOK_SECRET` set the
signature (`X-Hub-Signature-256`) is verified in constant time; unsigned or
wrongly signed requests are rejected, and the endpoint is off (503) while
the secret is unset. On `opened`/`reopened`/`synchronize`/`ready_for_review`
it queues the analysis and, if `GITHUB_TOKEN` is set, posts (and later
updates) a single comment on the PR (`WEBHOOK_POST_COMMENTS=0` disables
that).

Server settings (all optional, environment variables, never sent to the
browser):

| Variable | Effect |
|---|---|
| `GITHUB_TOKEN` | Higher GitHub rate limit, private repos, PR comments. Needs read access to contents/PRs/checks, and write access to issues/PRs only for comments. |
| `GITHUB_WEBHOOK_SECRET` | Enables `/webhooks/github`. |
| `ALLOW_UI_PR_COMMENTS=1` | Lets the UI's "post as a PR comment" checkbox work (needs `GITHUB_TOKEN`). Off by default because the endpoint is unauthenticated: anyone reaching it could otherwise post comments with your token. The signed webhook is unaffected. |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `OPENROUTER_API_KEY` | Enable the PR assistant on a **free tier** (create the key yourself at console.groq.com, aistudio.google.com or openrouter.ai). Defaults: `llama-3.3-70b-versatile`, `gemini-3.5-flash-lite`, `meta-llama/llama-3.3-70b-instruct:free`. |
| `ANTHROPIC_API_KEY` | Enables the PR assistant with Claude (default `claude-opus-5-5`). |
| `PR_AGENT_PROVIDER`, `PR_AGENT_MODEL` | Force a provider (`groq`, `gemini`, `openrouter`, `anthropic`) / override its model. With several keys set, the first in that order is used. Without any key everything else still works. |
| `REPO_MAX_ZIP_MB` / `REPO_MAX_FILES` / `REPO_MAX_FILE_KB` / `REPO_MAX_TOTAL_PY_MB` | Archive limits (defaults 1024 / 400 / 1000 / 60). `REPO_MAX_ENTRIES` (default 100000) caps files inside the archive. |
| `REPO_MAX_DEFS` | Budget of classes+functions embedded per repo run (default 1800; roughly 1 min per 200 classes/functions on a CPU). |
| `CODEBERT_DTYPE=float32` | Run CodeBERT in fp32 instead of bf16: ~10x faster on CPUs without native bf16 (measured 1.4 s vs 15 s for the same file locally) for ~250 MB more RAM. Default stays bf16 (fits the 512 MB free tier), which makes big repos slow there. |

The repo/PR/assistant endpoints are unauthenticated like the rest of the
demo API; deploy behind your own access control before exposing a server
that holds a `GITHUB_TOKEN` or an LLM API key.

## Design and Frontend Notes

React 19 + Tailwind 4 + Vite. Three modes share one top bar: **Single file**,
**Repository** and **Pull request**.

- **Look.** Light paper ground (`#F6F4EE`), white panels, ink text. Colour roles:
  primary olive `#4F7A0A`, secondary deep teal `#0F6B78`, tertiary terracotta
  `#B5532F`. Type: Instrument Serif for headlines, Geist for UI, JetBrains Mono
  for code. Tokens live in `frontend/src/constants.js` and `frontend/src/index.css`;
  the rules are written up in [docs/brand-guidelines.md](docs/brand-guidelines.md).
- **Graphs.** The code graph and the repository graph both have a **2D / 3D**
  toggle. 2D is Cytoscape (fcose layout; rounded squares for code units, circles
  for members, hover fades everything but the neighbourhood). 3D uses
  `3d-force-graph` / three.js, loaded only when you press 3D; drag to orbit,
  scroll to zoom, click a node to inspect it. The input page also shows a small
  decorative 3D graph (still frame under reduced motion; nothing if WebGL is off).
- **Limits.** Archives up to 1 GB are accepted by default (`REPO_MAX_ZIP_MB`; the
  archive is held in memory, so budget about twice its size in RAM). GitHub
  downloads and ZIP uploads share that one limit.

## Deployment

`render.yaml` deploys the backend as a free-plan Render web service
(Python 3.11.9, 512 MB RAM). That is why CodeBERT runs in bf16 by default and
why `render.yaml` pins small repository limits (the code defaults are larger:
see the `REPO_MAX_*` variables): on that tier large repositories are slow. For local or bigger hosts set `CODEBERT_DTYPE=float32`.
Set secrets (`GITHUB_TOKEN`, `GITHUB_WEBHOOK_SECRET`, and your LLM key) in
the host's environment settings, never in the repository. Build the frontend
with `npm run build` and set `VITE_API_BASE_URL` to the backend's URL.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests/       # backend/ML — 148 tests
cd frontend && npx vitest run # frontend unit tests — 44 tests
cd frontend && npx playwright test # browser smoke tests, desktop + mobile — 6 tests (uses installed Chrome)
```

Tests never call GitHub or Anthropic: the GitHub client is exercised through
a mock transport / fake, the agent loop through a fake client. The agent was
therefore not exercised against the live Anthropic API.

## What This Project Does Not Do

- It does not automatically rewrite or refactor source code — it
  recommends a refactoring technique per detected smell.
- Model Score is not a calibrated probability and not an accuracy
  figure — no reliability/calibration study backs it.
- It does not integrate PyExamine as a component (its known false-positive
  pattern was used only as a reference while fixing this project's own
  metric code).
- Long Parameter List and Complex Method are rule-based, not learned; a new
  model-predicted smell would need labels and a retrain, which the frozen
  checkpoint rules out.
- The metric cross-check compares the model with the project's own rule-based
  (silver) definitions; it does not measure agreement with human judgement.
- Repository mode analyses Python only, within the size and definition caps
  above; other languages and files over the limits are skipped and listed.
- The PR assistant has not been exercised against the live Anthropic API
  (tests use a fake client), and the webhook has only been tested with signed
  sample payloads.
- It does not use PGExplainer.
- It does not run GNNExplainer as part of a live request.
