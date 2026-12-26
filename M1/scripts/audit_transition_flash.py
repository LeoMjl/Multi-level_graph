"""Offline cross-check of the raw M1 questions, Flash responses and per-question scores."""
import argparse
import json
import sys
from pathlib import Path

from flash_client import digest, save

RAW = Path("data/raw/repos/longmemeval_v2")
sys.path.insert(0, str(RAW / "repository/evaluation"))
import qa_eval_metrics as official


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def audit(folder, source):
    rows = read(folder / "summary.json")["rows"]
    recovery = "preserve LaTeX escapes" in read(folder / "summary.json")["protocol"]
    manifest = read(folder / "manifest.json")
    category = source[rows[0]["episode_id"]]["question_type"]
    ids = {key for key, question in source.items() if question["question_type"] == category}
    if ids != {r["episode_id"] for r in rows} or len(ids) != len(rows):
        raise ValueError("Incomplete sample")
    checks, tokens, generations = [], 0, set()
    for i, (r, item) in enumerate(zip(rows, manifest, strict=True), 1):
        q = source[r["episode_id"]]
        data = (folder / "prompts" / f"{i:02}.txt").read_bytes()
        if (item["episode_id"] != q["id"] or i != item["number"] or
                digest(data) != item["sha256"] or q["question"].strip() not in data.decode()):
            raise ValueError(f"Prompt mismatch at {i}")
        rec = read(folder / "calls" / f"{i:02}.json")
        if rec["model"] != "deepseek-v4-flash-0731" or rec["id"] in generations:
            raise ValueError(f"Model or generation mismatch at {i}")
        tokens += rec["usage"]["total_tokens"]
        generations.add(rec["id"])
        if recovery and rec["finish"] == "length" and not (rec["text"] or "").strip():
            rec = read(folder / "recovery" / f"{i:02}.json")
            if (rec["model"] != "deepseek-v4-flash-0731" or rec["id"] in generations
                    or rec.get("thinking_used", False)):
                raise ValueError(f"Unexpected cutoff recovery at {i}")
            tokens += rec["usage"]["total_tokens"]
            generations.add(rec["id"])
        truncated = rec["finish"] == "length"
        item_json = {"answer": ""} if truncated else json.loads(rec["text"])
        if isinstance(item_json, list) and len(item_json) == 1:
            item_json = item_json[0]
        if isinstance(item_json, dict) and ("answer" in item_json or "final_answer" in item_json):
            answer = str(item_json.get("answer", item_json.get("final_answer"))).strip()
        else:
            answer = rec["text"].strip()
        # A single backslash before 'boxed' in raw JSON decodes to a backspace.
        # Keep the original score intact and audit that case separately.
        escaped = answer.startswith("\x08oxed{") and answer.endswith("}")
        recovered = official.extract_boxed_answer(rec["text"]) if escaped else answer
        if escaped and recovered != answer[len("\x08oxed{"):-1].strip():
            raise ValueError(f"Ambiguous answer wrapper at {i}")
        if recovery:
            answer = answer.replace("\x08oxed{", r"\boxed{")

        def evaluate(text):
            prediction = official.extract_boxed_answer(text)
            value = official.eval_from_spec(q["eval_function"], prediction, q["answer"])
            return bool(official.score_to_bool(value)) and not official.is_unknown(prediction)

        if answer != r["answer"] or evaluate(answer) != r["correct"]:
            raise ValueError(f"Scoring mismatch at {i}")
        checks.append(dict(episode_id=q["id"], domain=q["domain"], rule=r["rule"],
                           correct=r["correct"], backspace=escaped, decoded=evaluate(recovered)))
        if truncated:
            checks[-1]["truncated"] = True
    result = {"category": category, "total": len(rows), "tokens": tokens,
              **{k: sum(row[k] for row in checks) for k in ("correct", "backspace", "decoded")}}
    if any(row.get("truncated") for row in checks):
        result["truncated"] = sum(bool(row.get("truncated")) for row in checks)
    if recovery:
        result["recovery_calls"] = len(generations) - len(rows)
    print(result)
    target = folder / "audit.json"
    result["rows"] = checks
    if not target.exists():
        save(target, result)
    elif result != read(target):
        raise ValueError("Existing audit differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    with (RAW / "dataset/questions.jsonl").open(encoding="utf8") as f:
        source = {q["id"]: q for q in map(json.loads, f) if not q["image"]}
    for folder in parser.parse_args().folders:
        audit(folder, source)
