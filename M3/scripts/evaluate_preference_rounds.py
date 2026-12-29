"""Drive the pinned StableToolBench preference evaluator with alternating order."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import mkdtemp

from import_official_results import PREFERENCE_PROTOCOL, validate_preference_artifact


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(args, subset, official):
    judge = os.environ["EVAL_MODEL"]
    ref, candidate = args.reference_model, args.output_model
    rounds = int(args.evaluate_times)
    if rounds < 1 or ref == candidate or not judge.strip():
        raise ValueError("Expected a judge, two different methods and at least one round")
    root = Path(args.save_path)
    root.mkdir(parents=True, exist_ok=True)
    converted = Path(args.converted_answer_path)
    expected = set(read(Path(args.test_ids) / f"{subset}.json"))
    inputs = [read(converted / name / f"{subset}.json") for name in (ref, candidate)]
    if not expected or any(set(rows) != expected for rows in inputs):
        raise ValueError(f"Missing or extra {subset} query IDs")
    pass_root = Path(args.pass_rate_result_path)
    for name in (ref, candidate):
        if not (pass_root / name / f"{subset}_{name}.csv").is_file():
            raise FileNotFoundError(f"Evaluate SoPR for {name} on {subset} before SoWR")
    reference_summary = pass_root.parent / f"{ref}_summary.json"
    if reference_summary.exists():
        meta = read(reference_summary).get("evaluators", {}).get("SoPR_SoWR", {})
        if meta.get("judge_model") and meta["judge_model"] != judge:
            raise ValueError(f"Re-evaluate the reference SoPR with {judge} before SoWR")

    results = {
        qid: {ref: 0, candidate: 0, "_protocol": PREFERENCE_PROTOCOL, "judge_model": judge}
        for qid in sorted(expected)
    }
    archive = Path(mkdtemp(dir=root, prefix=f"{subset}_{candidate}_rounds_"))
    (archive / "judge.json").write_text(json.dumps({
        "judge_model": judge, "reference": ref, "output": candidate, "rounds": rounds,
    }), encoding="utf-8")
    for i in range(rounds):
        first, second = (candidate, ref) if i % 2 else (ref, candidate)
        # A fresh single-round directory prevents reuse of another judge's votes.
        folder = archive / str(i)
        folder.mkdir()
        subprocess.run([
            sys.executable, official.__file__,
            "--converted_answer_path", str(converted),
            "--reference_model", first, "--output_model", second,
            "--test_ids", args.test_ids, "--save_path", str(folder),
            "--pass_rate_result_path", str(pass_root),
            "--use_pass_rate", args.use_pass_rate, "--evaluator", args.evaluator,
            "--max_eval_threads", str(args.max_eval_threads),
            "--evaluate_times", "1", "--test_set", subset,
        ], check=True)
        rows = read(folder / f"{subset}_{first}_{second}.json")
        if set(rows) != expected:
            raise ValueError(f"Incomplete preference round {i} on {subset}")
        for qid, row in rows.items():
            votes = (row[ref], row[candidate])
            if row.get("round_0") != "complete" or votes not in ((1, 0), (0, 1), (0, 0)):
                raise ValueError(f"Invalid vote for {qid} in round {i}")
            target = results[qid]
            target[ref] += row[ref]
            target[candidate] += row[candidate]
            target[f"round_{i}"] = "complete"
            target[f"round_{i}_order"] = "output_first" if i % 2 else "reference_first"

    dest = root / f"{subset}_{ref}_{candidate}.json"
    validate_preference_artifact(results, dest)
    official.write_results(str(dest.with_suffix(".csv")), results, ref, candidate, *inputs)
    dest.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Both launchers enter the pinned toolbench/tooleval directory first.
    sys.path.insert(0, str(Path.cwd()))
    import eval_preference

    options = eval_preference.parse_args()
    for group in options.test_set:
        evaluate(options, group, eval_preference)
