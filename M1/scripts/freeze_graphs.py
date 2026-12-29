"""Freeze the DeepSeek trajectory records used by all LongMemEval readers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from extract_trajectories import model_records
from flash_client import MODEL, digest, save
from mlg.config import PROCESSED_DIR
from mlg.methods.longmem_graph import ARCHIVE, frozen_graph, prompt_digest
from mlg.methods.trajectory_records import from_model_records


def freeze(source: Path, directory: Path, *, generate=False) -> None:
    key = source.stem
    if not re.fullmatch(r"[0-9a-f]{20}", key):
        raise ValueError("Expected a prepared LongMemEval history signature")
    raw = source.read_bytes()
    history = [
        {k: turn[k] for k in ("turn_index", "role", "content")}
        for turn in map(json.loads, raw.splitlines())
    ]
    graph_path = directory / f"{key}.json"
    metadata_path = directory / f"{key}.meta.json"
    if graph_path.exists() or metadata_path.exists():
        frozen_graph(history, key, directory)
        return

    records = model_records(history, directory.parent / "calls" / key, generate)
    graph, requests = from_model_records(history, records)
    metadata = {
        "history_key": key, "model": MODEL, "prompt_sha256": prompt_digest(),
        "requests": requests, "source_identity": {"history_sha256": digest(raw)},
        "nodes_by_level": Counter(n.level.value for n in graph.nodes.values()),
        "edges_by_type": Counter(e.edge_type.value for e in graph.edges),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        data = Path(tmp) / graph_path.name
        manifest = Path(tmp) / metadata_path.name
        save(data, graph.to_dict())
        metadata["graph_sha256"] = digest(data.read_bytes())
        save(manifest, metadata)
        data.rename(graph_path)
        manifest.rename(metadata_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="Request missing model records from OpenRouter (billable)")
    args = parser.parse_args()
    histories = sorted((PROCESSED_DIR / "m1" / "histories").glob("*.jsonl"))
    if not histories:
        raise SystemExit("Prepare the histories with python run.py prepare")
    for history_path in histories:
        freeze(history_path, ARCHIVE, generate=args.generate)
    print(f"Verified or built {len(histories)} frozen graphs in {ARCHIVE}")
