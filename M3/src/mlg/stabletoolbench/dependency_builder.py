from __future__ import annotations

import math
import re
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Mapping

from mlg.graph import EdgeType, Node, NodeLevel, NodeStatus, TaskGraph
from mlg.stabletoolbench.ablation import CHANNELS
from mlg.stabletoolbench.hybrid_recall import DenseIndex


@dataclass(frozen=True)
class DependencyConfig:
    """Per-channel retrieval budgets. The optional shortlist excludes hard prerequisites."""

    dense_top_k: int = field(default_factory=lambda: int(os.getenv("M3_DENSE_TOP_K", "8")))
    lexical_top_k: int = field(default_factory=lambda: int(os.getenv("M3_LEXICAL_TOP_K", "8")))
    activity_limit: int = 100
    max_candidates: int | None = None
    candidate_levels: tuple[NodeLevel, ...] = (
        NodeLevel.L2,
        NodeLevel.L3,
        NodeLevel.L4,
    )
    excluded_subtypes: tuple[str, ...] = (
        "Thought",
        "ToolCall",
        "ToolArgument",
        "ToolCapability",
    )

    def __post_init__(self) -> None:
        if not 0 <= self.activity_limit <= 100:
            raise ValueError("activity_limit must be between 0 and 100")
        if min(self.dense_top_k, self.lexical_top_k) < 0 or (
            self.max_candidates is not None and self.max_candidates < 0
        ):
            raise ValueError("candidate limits must be non-negative")


@dataclass(frozen=True)
class CandidateDiagnostic:
    node_id: str
    hard: bool
    structural: bool
    semantic: bool
    referenced_or_active: bool
    semantic_score: float
    ref_count: int
    turn_distance: int
    selected: bool
    dense_score: float
    lexical_score: float
    activity_score: float

    @property
    def sources(self) -> tuple[str, ...]:
        sources = []
        if self.hard:
            sources.append("hard")
        if self.structural:
            sources.append("Vc")
        if self.semantic:
            sources.append("Cdep")
        if self.referenced_or_active:
            sources.append("Vr")
        return tuple(sources)


@dataclass(frozen=True)
class DependencyCandidates:
    target_id: str
    hard_dependencies: tuple[str, ...]
    structural_candidates: tuple[str, ...]
    semantic_candidates: tuple[str, ...]
    reference_candidates: tuple[str, ...]
    fusion_pool: tuple[str, ...]
    fused_candidates: tuple[str, ...]
    diagnostics: tuple[CandidateDiagnostic, ...]
    semantic_backend: str
    dense_candidates: tuple[str, ...]
    lexical_candidates: tuple[str, ...]

    def diagnostic(self, node_id: str) -> CandidateDiagnostic:
        return next(item for item in self.diagnostics if item.node_id == node_id)


@dataclass(frozen=True)
class DependencyState:
    source_id: str
    status: str
    blocking: bool
    hard: bool
    outcome: str


@dataclass(frozen=True)
class DependencyReadiness:
    target_id: str
    ready: bool
    satisfied: tuple[str, ...]
    waiting: tuple[str, ...]
    blocked: tuple[str, ...]
    informational: tuple[str, ...]
    details: tuple[DependencyState, ...]


def build_dependency_candidates(
    graph: TaskGraph,
    target_id: str,
    *,
    hard_dependency_ids: tuple[str, ...] | list[str] = (),
    semantic_scores: Mapping[str, float] | None = None,
    config: DependencyConfig | None = None,
    new_state_ids: tuple[str, ...] | list[str] = (),
    channels: tuple[str, ...] = CHANNELS,
    dense_index: DenseIndex | None = None,
    current_turn: int | None = None,
) -> DependencyCandidates:
    """Recall from available history. Supplied dense scores replace only the encoder."""

    policy = config or DependencyConfig()
    if not set(channels).issubset(CHANNELS):
        raise ValueError(f"Unknown dependency channel in {channels}")
    target = _require_node(graph, target_id)
    hard = _validated_hard(graph, target_id, hard_dependency_ids)
    history = _eligible_history(graph, target_id, policy)
    history_ids = {node.node_id for node in history}
    for node_id in new_state_ids:
        node = _require_node(graph, node_id)
        if node.level != NodeLevel.L4 or node.status == NodeStatus.DROPPED:
            raise ValueError("Write-back candidates must be available L4 states")
        if node.sub_type in policy.excluded_subtypes or node.level not in policy.candidate_levels:
            continue
        if current_turn is not None and node.turn_index > current_turn:
            raise ValueError("A write-back cannot be from a future turn")
        if node_id not in history_ids:
            history.append(node)
            history_ids.add(node_id)
    turn = max([target.turn_index, current_turn or 0, *(n.turn_index for n in history)])
    structural = _same_stage(graph, target, history) if "structural" in channels else set()
    dense, lexical = {}, {}
    backend = "disabled_by_ablation"
    if "semantic" in channels:
        backend = "lexical"
        if policy.dense_top_k:
            if semantic_scores is None:
                encoder = dense_index or DenseIndex()
                semantic_scores = encoder.scores(
                    f"{target.content} {target.value}".strip(),
                    {n.node_id: f"{n.content} {n.value}".strip() for n in history},
                )
                backend = f"dense:{os.path.basename(os.path.normpath(encoder.source))}"
            else:
                backend = "provided"
            dense = {n.node_id: _safe_score(semantic_scores[n.node_id])
                     for n in history if n.node_id in semantic_scores}
        if policy.lexical_top_k:
            query = _node_terms(target)
            norm = _norm(query)
            lexical = {n.node_id: _sparse_cosine(n, query, norm) for n in history}
            if policy.dense_top_k:
                backend += "+lexical"
        elif not policy.dense_top_k:
            backend = "disabled_by_budget"
    dense_ids = _top(dense, policy.dense_top_k)
    lexical_ids = _top(lexical, policy.lexical_top_k)
    semantic = set(dense_ids).union(lexical_ids)
    activity = ({n.node_id: activity_score(n, turn) for n in history}
                if "activity" in channels else {})
    active_ids = _top(activity, policy.activity_limit)
    active = set(active_ids)
    fused = structural | semantic | active | set(hard)

    def similarity(key: str) -> float:
        return max(dense.get(key, 0.0), lexical.get(key, 0.0))

    # Stable graph order breaks ties without allowing a disabled channel to affect ranks.
    optional = _graph_order(graph, fused.difference(hard))
    ranked = sorted(optional, key=lambda k: (
        -similarity(k), -activity.get(k, 0.0), -graph.nodes[k].turn_index,
    ))
    selected = hard + tuple(ranked[:policy.max_candidates])
    selected_set = set(selected)
    diagnostics = tuple(
        CandidateDiagnostic(
            node_id=k, hard=k in hard, structural=k in structural,
            semantic=k in semantic, referenced_or_active=k in active,
            semantic_score=similarity(k), dense_score=dense.get(k, 0.0),
            lexical_score=lexical.get(k, 0.0), activity_score=activity.get(k, 0.0),
            ref_count=_uses(graph.nodes[k]),
            turn_distance=max(0, turn - graph.nodes[k].turn_index),
            selected=k in selected_set,
        )
        for k in _graph_order(graph, history_ids.union(hard))
    )
    return DependencyCandidates(
        target_id=target_id, hard_dependencies=hard,
        structural_candidates=_graph_order(graph, structural),
        semantic_candidates=_graph_order(graph, semantic),
        dense_candidates=dense_ids, lexical_candidates=lexical_ids,
        reference_candidates=active_ids, fusion_pool=hard + optional,
        fused_candidates=selected, diagnostics=diagnostics, semantic_backend=backend,
    )


def candidate_edge_metadata(
    candidate: CandidateDiagnostic,
    *,
    relation_type: str = "support",
    confidence: float | None = None,
    blocking: bool | None = None,
) -> dict[str, object]:
    """Create auditable metadata after a caller confirms a candidate relation."""

    metadata: dict[str, object] = {
        "reason": "progressive_dependency",
        "relation_type": relation_type,
        "sources": list(candidate.sources),
        "hard": candidate.hard,
        "blocking": candidate.hard if blocking is None else bool(blocking),
        "semantic_score": candidate.semantic_score,
        "dense_score": candidate.dense_score,
        "lexical_score": candidate.lexical_score,
        "activity_score": candidate.activity_score,
        "ref_count": candidate.ref_count,
    }
    if confidence is not None:
        metadata["confidence"] = _safe_score(confidence)
    return metadata


def evaluate_dependency_readiness(
    graph: TaskGraph,
    target_id: str,
    dependency_ids: tuple[str, ...] | list[str] | None = None,
) -> DependencyReadiness:
    """Evaluate blocking prerequisites without treating support edges as gates."""

    _require_node(graph, target_id)
    specifications: dict[str, tuple[bool, bool]] = {}
    if dependency_ids is not None:
        for source_id in dict.fromkeys(dependency_ids):
            specifications[source_id] = (True, True)
    else:
        for edge in graph.edges:
            if edge.target_id != target_id or edge.edge_type != EdgeType.DEPENDENCY:
                continue
            source = graph.nodes.get(edge.source_id)
            hard = bool(edge.metadata.get("hard", False))
            default_blocking = hard or bool(
                source and source.level in {NodeLevel.L2, NodeLevel.L3}
            )
            blocking = hard or bool(edge.metadata.get("blocking", default_blocking))
            prior = specifications.get(edge.source_id, (False, False))
            specifications[edge.source_id] = (prior[0] or hard, prior[1] or blocking)

    details = []
    satisfied: list[str] = []
    waiting: list[str] = []
    blocked: list[str] = []
    informational: list[str] = []
    for source_id, (hard, blocking) in specifications.items():
        source = graph.nodes.get(source_id)
        if source is None:
            outcome = "blocked"
            blocked.append(source_id)
            status = "Missing"
        elif _is_available(source):
            outcome = "satisfied"
            satisfied.append(source_id)
            status = source.status.value
        elif not blocking:
            outcome = "informational"
            informational.append(source_id)
            status = source.status.value
        elif source.status == NodeStatus.DROPPED:
            outcome = "blocked"
            blocked.append(source_id)
            status = source.status.value
        else:
            outcome = "waiting"
            waiting.append(source_id)
            status = source.status.value
        details.append(DependencyState(source_id, status, blocking, hard, outcome))
    return DependencyReadiness(
        target_id=target_id,
        ready=not waiting and not blocked,
        satisfied=tuple(satisfied),
        waiting=tuple(waiting),
        blocked=tuple(blocked),
        informational=tuple(informational),
        details=tuple(details),
    )


def _require_node(graph: TaskGraph, node_id: str) -> Node:
    try:
        return graph.nodes[node_id]
    except KeyError as exc:
        raise KeyError(f"Unknown TaskGraph node: {node_id}") from exc


def _validated_hard(
    graph: TaskGraph,
    target_id: str,
    dependency_ids: tuple[str, ...] | list[str],
) -> tuple[str, ...]:
    hard = tuple(dict.fromkeys(str(item) for item in dependency_ids))
    for source_id in hard:
        _require_node(graph, source_id)
        if source_id == target_id:
            raise ValueError("A node cannot be its own hard dependency")
    return hard


def _eligible_history(
    graph: TaskGraph,
    target_id: str,
    policy: DependencyConfig,
) -> list[Node]:
    node_ids = list(graph.nodes)
    target_index = node_ids.index(target_id)
    target = graph.nodes[target_id]
    return [
        graph.nodes[node_id]
        for node_id in node_ids[:target_index]
        if graph.nodes[node_id].level in policy.candidate_levels
        and graph.nodes[node_id].sub_type not in policy.excluded_subtypes
        and graph.nodes[node_id].status != NodeStatus.DROPPED
        and graph.nodes[node_id].turn_index <= target.turn_index
    ]


def _same_stage(graph: TaskGraph, target: Node, history: list[Node]) -> set[str]:
    # Use actual inclusion ancestry. Distinct stages can share a root path.
    parents = {e.target_id: e.source_id for e in graph.edges
               if e.edge_type == EdgeType.INCLUSION}

    def stage(node: Node) -> str | None:
        while node.level in (NodeLevel.L3, NodeLevel.L4):
            parent = graph.nodes.get(parents.get(node.node_id, ""))
            if parent is None or parent.level.value >= node.level.value:
                return None
            node = parent
        return node.node_id if node.level == NodeLevel.L2 else None

    owner = stage(target)
    return {n.node_id for n in history
            if owner and n.level != NodeLevel.L2 and stage(n) == owner}


def _uses(node: Node) -> int:
    return max(0, int(_safe_score(node.metadata.get("ref_count", 0))))


def activity_score(node: Node, turn: int) -> float:
    """Supplement S1, Eq. S2, evaluated at the current logical turn."""
    unresolved = node.status in (NodeStatus.PENDING, NodeStatus.ACTIVE)
    freq = min(1.0, math.log2(1 + _uses(node)) / 3)
    importance = min(5.0, max(1.0, _safe_score(node.metadata.get("importance", 3))))
    last = max(node.turn_index, int(_safe_score(node.metadata.get("last_use_turn", 0))))
    age = max(0, turn - last)
    return (0.45 * unresolved + 0.30 * freq + 0.25 * importance / 5) * 2 ** (-age / 40)


def record_dependency_use(graph: TaskGraph, step_id: str, turn: int) -> None:
    """Count retained sources once when the selected step starts executing."""
    for node_id in {n.node_id for n in graph.dependencies(step_id)}:
        node = graph.nodes[node_id]
        node.metadata.update(ref_count=_uses(node) + 1, last_use_turn=turn)


def _top(scores: dict[str, float], k: int) -> tuple[str, ...]:
    # Python's stable sort resolves ties in graph insertion order.
    return tuple(sorted(scores, key=scores.get, reverse=True)[:k])


def _node_terms(node: Node) -> Counter[str]:
    text = f"{node.content} {node.value}".lower()
    terms: list[str] = []
    for token in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", token):
            terms.extend(token)
            terms.extend(token[index:index + 2] for index in range(len(token) - 1))
        else:
            terms.append(token)
    return Counter(terms)


def _norm(terms: Counter[str]) -> float:
    return math.sqrt(sum(value * value for value in terms.values()))


def _sparse_cosine(left: Node, right_terms: Counter[str], right_norm: float) -> float:
    left_terms = _node_terms(left)
    if not left_terms or not right_norm:
        return 0.0
    numerator = sum(count * right_terms.get(key, 0) for key, count in left_terms.items())
    return numerator / (_norm(left_terms) * right_norm) if numerator else 0.0


def _safe_score(value: object) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def _graph_order(graph: TaskGraph, node_ids: set[str]) -> tuple[str, ...]:
    return tuple(node_id for node_id in graph.nodes if node_id in node_ids)


def _is_available(node: Node) -> bool:
    return node.status == NodeStatus.DONE or (
        node.level == NodeLevel.L4
        and node.status == NodeStatus.ACTIVE
        and bool(node.value)
    )
