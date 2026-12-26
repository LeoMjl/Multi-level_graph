"""Offline, one independent reader per question. Run from M1 with PYTHONPATH=src."""
import argparse
import hashlib
import json
from pathlib import Path

from mlg.methods.transitions import READER, TransitionIndex, prompt, token_encoder

DATA = Path("data/processed/m1")


def dynamic():
    with (DATA / "episodes.jsonl").open(encoding="utf-8") as stream:
        return [e for e in map(json.loads, stream)
                if e["metadata"]["memory_category"] == "dynamic-environment"]


def write(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(text)


def prepare(out, episodes=None):
    prepare_groups({out: dynamic() if episodes is None else episodes})


def prepare_groups(groups, *, method="ours_transition"):
    """Index each history once, even when producing multiple evaluation splits."""
    from mlg.methods import METHODS
    from mlg.methods.hybrid import frozen_graph
    use_graph = method != "ours_transition"
    Index = METHODS[method].index_type if use_graph else TransitionIndex
    manifests = {out: [] for out in groups}
    for out in groups:
        (out / "prompts").mkdir(parents=True, exist_ok=True)
        (out / "answers").mkdir(exist_ok=True)
    work = [(out, i, e) for out, rows in groups.items() for i, e in enumerate(rows, 1)]
    for path in sorted({e["history_ref"]["path"] for _, _, e in work}, reverse=True):
        with (DATA / path).open(encoding="utf-8") as stream:
            history = list(map(json.loads, stream))
        index = (Index(history, graph=frozen_graph(history, Path(path).stem))
                 if use_graph else TransitionIndex(history))
        del history
        print(path, "indexed", flush=True)
        for out, i, e in work:
            if e["history_ref"]["path"] != path:
                continue
            evidence = index.retrieve(e["query"])
            records = "\n\n".join(evidence.values())
            tokens = len(token_encoder().encode_ordinary(records))
            if not 0 < tokens <= (6400 if method == "ours_focused" else 12_000):
                raise ValueError(f"Invalid evidence length for {i}: {tokens}")
            text = READER + "\n\n" + prompt(e["query"], evidence)
            target = out / "prompts" / f"{i:02}.txt"
            if not target.exists():
                write(target, text)
            elif target.read_bytes() != text.encode():
                raise ValueError(f"Stale prompt at {target}")
            row = dict(number=i, episode_id=e["episode_id"], nodes=list(evidence),
                       tokens=tokens, sha256=hashlib.sha256(text.encode()).hexdigest())
            if use_graph:
                row.update(method=method, route=Index.router(e["query"]), graph=Path(path).stem)
            manifests[out].append(row)
        del index
    for out, manifest in manifests.items():
        write(out / "manifest.json", json.dumps(sorted(manifest, key=lambda x: x["number"]), indent=2))


def score(out, episodes=None, protocol="independent reader diagnostic", allow_truncation=False):
    from mlg.metrics.evaluate import longmemeval_v2_official_score
    from mlg.schemas import Episode, Prediction

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    predictions = []
    for i, row in enumerate(manifest, 1):
        data = (out / "prompts" / f"{i:02}.txt").read_bytes()
        if row["number"] != i or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Prompt mismatch at {i}")
        raw = (out / "answers" / f"{i:02}.json").read_text(encoding="utf-8")
        record = json.loads(raw)
        answer = record["answer"]
        truncated = allow_truncation and record.get("finish") == "length" and answer == ""
        if not isinstance(answer, str) or (not answer.strip() and not truncated):
            raise ValueError(f"Invalid answer at {i}")
        predictions.append(Prediction(row["episode_id"], row.get("method", "ours_transition"), answer=answer))

    rows = []
    for p, e in zip(predictions, dynamic() if episodes is None else episodes, strict=True):
        if p.episode_id != e["episode_id"]:
            raise ValueError("Episode mismatch")
        value, rule, _ = longmemeval_v2_official_score(p, Episode.from_dict(e), runtime=None)
        rows.append(dict(episode_id=p.episode_id, domain=e["metadata"]["domain"],
                         answer=p.answer, rule=rule, correct=bool(value)))
    count = sum(row["correct"] for row in rows)
    result = dict(protocol=protocol, correct=count, total=len(rows),
                  accuracy=count / len(rows), rows=rows)
    report = json.dumps(result, ensure_ascii=False, indent=2)
    target = out / "summary.json"
    if target.exists():
        if target.read_text(encoding="utf-8") != report:
            raise ValueError("Existing scores differ")
    else:
        write(target, report)
    print(f"{count}/{len(rows)} ({count / len(rows):.2%})")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    (score if args.score else prepare)(args.out)
