"""Reuse the trajectory graph for page lookup, state changes and action traces."""
import hashlib
import json
import re
from pathlib import Path

from mlg.config import PROCESSED_DIR, RESULTS_DIR
from mlg.graph import NodeLevel, TaskGraph
from mlg.methods.base import token_encoder
from mlg.methods.ours import (
    build_longmemeval_graph_index, longmemeval_retrieval_query,
    prepare_longmemeval_candidates, retrieve_longmemeval_graph_context,
)
from mlg.methods.transitions import TransitionIndex, TransitionMethod, _terms

ARCHIVE = RESULTS_DIR / "dynamic_pair_luna" / "graphs"


def _stem(question):
    return re.split(r"\s+A[.)]\s", longmemeval_retrieval_query(question), maxsplit=1)[0]


def route(question):
    """Quoted controls and answer choices are evidence anchors, not intent cues."""
    stem = re.sub(r'"[^"]*"|‘[^’]*’|“[^”]*”| +\x60[^\x60]*\x60', " ", _stem(question)).lower()
    if re.search(r"\b(workflows?|procedures?|sequence|steps?|action space|how (do|can|should|would|to)|"
                 r"how many (?:\w+ ){0,3}(actions?|clicks?)|minimum|fewest|shortest|"
                 r"typically|usually|normally|need to (visit|open|use|click)|"
                 r"what (?:should|do) i do|navigate to|accomplish|complete the task)\b", stem):
        return "workflow"
    if re.search(r"\b(before|after|upon|once|if|when|while|then|until|previous(?:ly)?|"
                 r"appears?|disappears?|click(?:ing|ed)?|select(?:ing|ed)?|"
                 r"switch(?:ing)?|changes?|changed|newly|remain\w*|automatically)\b", stem):
        return "transition"
    return "fact"


def frozen_graph(history, signature, directory=ARCHIVE):
    """Validate the recorded source and the caller's visible turns before reuse."""
    if not re.fullmatch(r"[0-9a-f]{20}", signature):
        raise ValueError("Expected a prepared LongMemEval history signature")
    base = Path(directory) / signature
    meta = json.loads(base.with_suffix(".meta.json").read_text(encoding="utf8"))
    digest = hashlib.sha256()
    with (PROCESSED_DIR / "m1" / "histories" / f"{signature}.jsonl").open("rb") as stream:
        for line, turn in zip(stream, history, strict=True):
            digest.update(line)
            src = json.loads(line)
            if any(turn[k] != src[k] for k in ("turn_index", "role", "content")):
                raise ValueError("History differs from the frozen graph source")
    if meta["history_key"] != signature or digest.hexdigest() != meta["source_identity"]["history_sha256"]:
        raise ValueError("Frozen graph source hash mismatch")
    graph = TaskGraph.from_dict(json.loads(base.with_suffix(".json").read_text(encoding="utf8")))
    if len(graph.nodes) != sum(meta["nodes_by_level"].values()) or len(graph.edges) != sum(meta["edges_by_type"].values()):
        raise ValueError("Incomplete archived graph")
    return graph


def action_step(head):
    """Only recorded actions count as steps. Omit next-action intentions."""
    lines = head.splitlines()
    step = re.search(r"state_index=(\d+)", lines[0])
    action = next((s[8:] for s in lines if s.startswith("Action: ")), "")
    target = next((s[15:] for s in lines if s.startswith("Action target: ")), "")
    title = next((s for s in lines if s.startswith("RootWebArea")), "")
    return f"{step[1] if step else '?'} | {action[:180]} {target[:140]} | {title[:110]}"


class HybridIndex(TransitionIndex):
    router = staticmethod(route)

    def __init__(self, history, *, graph):
        from sklearn.feature_extraction.text import TfidfVectorizer

        super().__init__(history, graph=graph)
        self.graph = graph
        self.source = build_longmemeval_graph_index(graph)
        self.goals = {node.metadata["trajectory_id"]: node for node in graph.nodes.values()
                      if node.level == NodeLevel.L3 and node.metadata.get("trajectory_id")}
        self.traces = {tid: [] for tid in self.goals}
        for _, tid, head, _, _ in self.states:
            self.traces[tid].append(action_step(head))
        self.workflow = TfidfVectorizer(tokenizer=_terms, token_pattern=None,
                                        binary=True, ngram_range=(1, 2))
        self.trace_matrix = self.workflow.fit_transform(
            [g.value for g in self.goals.values()] + ["\n".join(t) for t in self.traces.values()])

    def _workflows(self, question):
        import numpy as np

        query = longmemeval_retrieval_query(question)
        stem = _stem(question)
        q = self.workflow.transform([stem, query])
        goals, actions = np.split((self.trace_matrix @ q.T).toarray(), 2)
        scores = (goals + actions) @ [2, 1]
        tids = list(self.goals)
        for i in (-scores).argsort(kind="stable")[:5]:
            if scores[i] <= 0:
                break
            tid = tids[i]
            parent = self.goals[tid]
            steps = "\n".join(self.traces[tid])
            yield parent.node_id, f"[{parent.node_id}] {parent.value}\nState | recorded action and target | resulting page\n{steps}"

    def _facts(self, question):
        # Shortlist by screen and event matches, then use the original graph
        # lookup for exact labels, scope coverage, trajectory and neighbor selection.
        _, event, page, _, lengths = self._matches(question)
        rank = (page.sum(axis=1) + event.sum(axis=1)) / (1 + lengths / 1300)
        seeds = [self.states[i][0] for i in (-rank).argsort(kind="stable")[:96] if rank[i] > 0]
        positions = [p for node in seeds for p in self.source.fragment_positions_by_node[node]]
        pool = prepare_longmemeval_candidates(
            self.graph, question, self.source, candidate_mode="lexical_scope",
            lexical_limit=40, lexical_positions=positions)
        blocks, meta = retrieve_longmemeval_graph_context(
            self.graph, question, self.source, prepared_candidates=pool)
        return zip(meta["expanded_node_ids"], blocks, strict=True)

    def retrieve(self, question, cap=12_000):
        mode = self.router(question)
        if mode == "transition":
            return super().retrieve(question, cap)
        primary = self._workflows(question) if mode == "workflow" else self._facts(question)
        encoder = token_encoder()
        evidence = {}
        remaining = cap
        reserve = cap // 3 if mode == "workflow" else cap // 2
        for node, block in primary:
            budget = remaining - reserve
            if budget < 200:
                break
            tokens = encoder.encode_ordinary(block)
            if len(tokens) + 2 > budget:
                block = encoder.decode(tokens[:budget - 8]).rsplit("\n", 1)[0] + "\n..."
            evidence[node] = block
            remaining -= len(encoder.encode_ordinary(block)) + 2
        # Use the remaining budget for on-screen context, without repeating states.
        for node, block in super().retrieve(question, remaining).items():
            evidence.setdefault(node, block)
        return evidence


class HybridMethod(TransitionMethod):
    name = "ours_hybrid"
    index_type = HybridIndex

    def _index(self, history, signature):
        return self.index_type(history, graph=frozen_graph(history, signature))

    def _predict_from_payload(self, payload):
        result = super()._predict_from_payload(payload)
        result[-1]["retrieval_route"] = self.index_type.router(payload["query"])
        return result
