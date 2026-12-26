"""Materialize the history-only graphs consumed by the routed reader."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from mlg.config import PROCESSED_DIR
from mlg.methods.hybrid import ARCHIVE, frozen_graph
from mlg.methods.ours import build_longmemeval_v2_graph


def freeze(source: Path, directory: Path) -> None:
    raw = source.read_bytes()
    history = [
        {key: turn[key] for key in ("turn_index", "role", "content")}
        for turn in map(json.loads, raw.splitlines())
    ]
    graph_path = directory / source.with_suffix(".json").name
    metadata_path = graph_path.with_suffix(".meta.json")
    if graph_path.exists() or metadata_path.exists():
        frozen_graph(history, source.stem, directory)
        return
    graph = build_longmemeval_v2_graph({"history": history})
    metadata = {
        "history_key": source.stem,
        "source_identity": {"history_sha256": hashlib.sha256(raw).hexdigest()},
        "nodes_by_level": Counter(node.level.value for node in graph.nodes.values()),
        "edges_by_type": Counter(edge.edge_type.value for edge in graph.edges),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for path, data in ((graph_path, graph.to_dict()), (metadata_path, metadata)):
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, ensure_ascii=False)


if __name__ == "__main__":
    histories = sorted((PROCESSED_DIR / "m1" / "histories").glob("*.jsonl"))
    if not histories:
        raise SystemExit("Prepare the histories with python run.py prepare")
    for history_path in histories:
        freeze(history_path, ARCHIVE)
    print(f"Verified or built {len(histories)} frozen graphs in {ARCHIVE}")
