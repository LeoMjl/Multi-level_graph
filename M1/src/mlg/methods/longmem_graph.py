"""Load a frozen LongMemEval graph and verify its model and source history."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from mlg.config import PROJECT_ROOT, PROCESSED_DIR, RESULTS_DIR
from mlg.graph import TaskGraph

ARCHIVE = RESULTS_DIR / "longmemeval" / "graphs"
PROMPTS = PROJECT_ROOT / "prompts"


def graph_prompts():
    return tuple((PROMPTS / f"LongMemEval-{kind}.txt").read_text(encoding="utf8")
                 for kind in ("system", "user"))


def prompt_digest():
    return hashlib.sha256("\0".join(graph_prompts()).encode()).hexdigest()


def frozen_graph(history, signature, directory=ARCHIVE):
    if not re.fullmatch(r"[0-9a-f]{20}", signature):
        raise ValueError("Expected a prepared LongMemEval history signature")
    base = Path(directory) / signature
    meta = json.loads(base.with_suffix(".meta.json").read_bytes())
    if (meta.get("model") != "deepseek/deepseek-v4-flash"
            or meta.get("prompt_sha256") != prompt_digest() or not meta.get("requests")):
        raise ValueError("Missing or mismatched graph extraction provenance")
    digest = hashlib.sha256()
    with (PROCESSED_DIR / "m1" / "histories" / f"{signature}.jsonl").open("rb") as stream:
        for line, turn in zip(stream, history, strict=True):
            digest.update(line)
            src = json.loads(line)
            if any(turn[k] != src[k] for k in ("turn_index", "role", "content")):
                raise ValueError("History differs from the frozen graph source")
    if meta["history_key"] != signature or digest.hexdigest() != meta["source_identity"]["history_sha256"]:
        raise ValueError("Frozen graph source hash mismatch")
    data = base.with_suffix(".json").read_bytes()
    if hashlib.sha256(data).hexdigest() != meta["graph_sha256"]:
        raise ValueError("Frozen graph hash mismatch")
    graph = TaskGraph.from_dict(json.loads(data))
    if (Counter(n.level.value for n in graph.nodes.values()) != meta["nodes_by_level"]
            or Counter(e.edge_type.value for e in graph.edges) != meta["edges_by_type"]):
        raise ValueError("Incomplete archived graph")
    return graph


def build_longmemeval_v2_graph(payload):
    return frozen_graph(payload["history"], payload.get("history_ref", {}).get("signature", ""))
