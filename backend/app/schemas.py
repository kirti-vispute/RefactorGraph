# -*- coding: utf-8 -*-
"""Request/response models for the /analyze endpoint.

Phase 17 extends the Phase 16 response with the actual graph the backend
already builds (previously computed and discarded) and per-prediction
identity/location fields, while keeping every original field
(name/node_type/probability/predicted) unchanged for backward compatibility."""
from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


class AnalyzeRequest(BaseModel):
    source: str
    filename: str = "input.py"


class GraphNode(BaseModel):
    id: str
    type: str
    name: str
    line_start: Optional[int] = None
    line_end: Optional[int] = None


class GraphEdge(BaseModel):
    source: str
    target: str
    type: str


class Graph(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class EvidenceCheck(BaseModel):
    """One measured metric vs the project's smell-definition threshold."""
    label: str
    value: int
    op: str
    threshold: int
    met: bool


class Prediction(BaseModel):
    node_id: str
    name: str
    node_type: str
    probability: float
    predicted: bool
    file: str
    class_name: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    explanation: str
    # Metric corroboration (smell_evidence.py). Additive: the model's own
    # `probability` / `predicted` are never altered by it.
    verdict: Optional[str] = None  # confirmed | unconfirmed | metrics_only | None
    evidence: List[EvidenceCheck] = []


class AnalysisSummary(BaseModel):
    filename: str
    n_classes: int
    n_methods: int
    n_functions: int
    n_nodes: int
    n_edges: int
    n_detected: int
    n_rule_detected: int = 0  # rule-based findings (Long Parameter List / Complex Method)
    n_confirmed: int = 0  # model flags that the metrics also meet
    n_unconfirmed: int = 0  # model flags whose metrics are below the definition
    n_metric_only: int = 0  # metrics meet the definition, model below threshold


class RuleSmell(BaseModel):
    """Rule-based finding. NOT a model score: `value` is the measured metric
    (parameter count or cyclomatic complexity) compared against `threshold`."""
    smell: str
    label: str
    name: str
    node_type: str
    class_name: Optional[str] = None
    line_start: int
    line_end: int
    metric: str
    value: int
    threshold: int
    explanation: str
    refactoring: str
    detector: str = "rule"
    node_id: Optional[str] = None
    file: Optional[str] = None


class MetricFinding(BaseModel):
    """Meets the project's smell definition by measurement; the model score is
    below its threshold. Detector is "metrics", not a model score."""
    smell: str
    label: str
    name: str
    node_type: str
    class_name: Optional[str] = None
    line_start: Optional[int] = None
    line_end: Optional[int] = None
    probability: float
    evidence: List[EvidenceCheck] = []
    explanation: str
    refactoring: str
    detector: str = "metrics"
    node_id: Optional[str] = None
    file: Optional[str] = None


class AnalyzeResponse(BaseModel):
    summary: AnalysisSummary
    graph: Graph
    long_method: List[Prediction]
    feature_envy: List[Prediction]
    god_class: List[Prediction]
    rule_smells: List[RuleSmell] = []
    metric_findings: List[MetricFinding] = []


class GithubRepoRequest(BaseModel):
    repo: str  # "owner/repo" or a github.com URL
    ref: Optional[str] = None  # branch / tag / commit; default branch when omitted


class PRRequest(BaseModel):
    pr: str  # pull request URL or "owner/repo#N"
    post_comment: bool = False  # only honoured when GITHUB_TOKEN is set on the server


class AssistRequest(BaseModel):
    question: Optional[str] = None
    error_log: Optional[str] = None
