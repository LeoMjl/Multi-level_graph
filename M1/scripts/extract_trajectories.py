"""Request ordered, evidence-backed trajectory records from DeepSeek."""

import json
import re

from flash_client import call
from mlg.methods.longmem_graph import graph_prompts


def batches(history):
    """Bound request size while keeping the visible trajectory header with its states."""
    tid, header, states = None, None, {}
    for turn in history:
        text = turn["content"]
        head = re.match(r"^\[trajectory_id=([^\s\]]+)(?: state_index=(\d+))?(?:\s|\])", text)
        if not head:
            raise ValueError("Missing trajectory identifier in visible history")
        if head[2] is None:
            if tid is not None:
                if not states:
                    raise ValueError(f"Empty trajectory {tid}")
                yield tid, header, states
            tid, header, states = head[1], text, {}
            continue
        index = int(head[2])
        if tid != head[1] or index in states:
            raise ValueError("Misaligned trajectory state")
        if states and (len(states) >= 16 or sum(map(len, states.values())) + len(text) > 350_000):
            yield tid, header, states
            states = {}
        states[index] = text
    if not states:
        raise ValueError("Expected at least one state per trajectory")
    yield tid, header, states


def decode(record, tid, ids):
    if record["finish"] != "stop":
        raise ValueError("Incomplete graph response")
    (trajectory,) = json.loads(record["text"])["trajectories"]
    rows = trajectory["states"]
    if (trajectory["trajectory_id"] != tid or not isinstance(rows, list)
            or [int(str(row["state_index"])) for row in rows] != ids):
        raise ValueError("Model response changed the source trajectory or state order")
    if not all(isinstance(row[k], str) and row[k].strip()
               for row in rows for k in ("summary", "evidence")):
        raise ValueError("Missing state summary or evidence")
    return trajectory


def extract(folder, tid, header, states, generate):
    """Replay an exact request or submit it when generation is explicitly enabled."""
    if not re.fullmatch(r"[\w-]+", tid):
        raise ValueError("Invalid trajectory ID")
    system, template = graph_prompts()
    ids = list(states)
    user = template.replace("{history}", "\n\n".join([header, *states.values()]))
    for attempt in range(2):
        path = folder / f"{tid}_{ids[0]}_{ids[-1]}.{attempt}.json"
        if not generate and not path.is_file():
            raise FileNotFoundError(f"Missing model response {path}. Use --generate to request it.")
        record = call(path, system, user, 512 + 160 * len(ids))
        try:
            trajectory = decode(record, tid, ids)
        except (KeyError, TypeError, ValueError) as exc:
            if len(ids) > 1:
                mid = len(ids) // 2
                for half in (ids[:mid], ids[mid:]):
                    yield from extract(folder, tid, header, {i: states[i] for i in half}, generate)
                return
            if attempt:
                raise ValueError(f"Invalid model output for {tid}/{ids[0]}") from exc
            user += "\nReturn the exact trajectory_id and state_index with nonempty summary and evidence."
            continue
        yield trajectory, record["request_sha256"]
        return


def model_records(history, folder, generate):
    for tid, header, states in batches(history):
        yield from extract(folder, tid, header, states, generate)
