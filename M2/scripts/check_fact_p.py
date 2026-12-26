"""Audit all six LoCoMo quality metrics and mean reader tokens offline."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mlg.metrics.locomo import _atomic_prediction_facts, _valid_fact_pairs, official_rouge_scores


def checked_scores(row, pred, episode):
    trace = row["metadata"]["locomo_factscore_trace"]
    if (row["run_mode"] != "llm" or row.get("fallback") or row.get("failure") or
            trace.get("evaluation_mode") != "locomo_adapted_factscore_llm"):
        raise ValueError("Expected the complete model-based evaluation without failed targets.")
    n, m = trace["predicted_fact_count"], trace["reference_fact_count"]
    if (n <= 0 or m <= 0 or n != len(_atomic_prediction_facts(pred["answer"])) or
            m != len(episode["metadata"]["gold_events"])):
        raise ValueError("Empty or inconsistent prediction or reference.")
    pairs = _valid_fact_pairs(trace["matched_pairs"], n, m)
    if len(pairs) != len(trace["matched_pairs"]):
        raise ValueError("Duplicate or invalid judge matches.")
    hits = len({p for p, _ in pairs})
    covered = len({r for _, r in pairs})
    p, r = hits/n, covered/m
    scores = p, r, 2*p*r/(p+r) if p+r else 0.0
    if hits != trace["supported_predicted_count"] or covered != trace["covered_reference_count"]:
        raise ValueError("Fact counts disagree with the saved matches.")
    for k, v in zip(("precision", "recall", "f1"), scores):
        if not math.isclose(v, row["metrics"]["factscore_" + k], abs_tol=1e-8):
            raise ValueError(f"Inconsistent {k} for {row['episode_id']}")
    rouge = official_rouge_scores(pred["answer"], episode["answers"][0])
    if any(not math.isclose(v, row["metrics"][k], abs_tol=1e-8) for k, v in rouge.items()):
        raise ValueError(f"ROUGE mismatch for {row['episode_id']}")
    return {**rouge, "factscore_p": p, "factscore_r": r, "factscore_f1": scores[2]}


def reader_tokens(row, pred):
    usage = pred["api_usage"]["reader_generation"]
    calls = [x for x in pred["metadata"]["api_calls"] if x["phase"] == "reader_generation"]
    if (pred["status"] != "ok" or any(pred[k] != row[k] for k in ("seed", "model_profile")) or
            not calls or len(calls) != usage["call_count"] or usage["usage_missing_call_count"] or
            usage["total_tokens"] <= 0 or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]):
        raise ValueError("Invalid reader usage or prediction from a different run.")
    if any(c["model"] != row["metadata"]["locomo_factscore_trace"]["model"] or
           c.get("error") or not c.get("usage") for c in calls):
        raise ValueError("Invalid reader model or missing call usage.")
    if any(usage[k] != sum(c["usage"][k] for c in calls)
           for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
        raise ValueError("Reader totals disagree with individual calls.")
    return usage["total_tokens"]


def check(metrics, method):
    data = ROOT / "data/processed/m2/episodes.jsonl"
    with data.open(encoding="utf-8-sig") as f:
        episodes = {x["episode_id"]: x for x in map(json.loads, f)}
    with metrics.open(encoding="utf-8-sig") as f:
        rows = [row for row in map(json.loads, f) if row["method"] == method and row["experiment"] == "m2"]
    with metrics.with_name("predictions.jsonl").open(encoding="utf-8-sig") as f:
        preds = [x for x in map(json.loads, f) if x["method"] == method]
    predictions = {x["episode_id"]: x for x in preds}
    if method == "ours_full" and len({x["metadata"]["context_policy"] for x in preds}) != 1:
        raise ValueError("Cannot mix TaskGraph reader implementations.")
    if (len(episodes) != 20 or len(rows) != 20 or len(preds) != 20 or predictions.keys() != episodes.keys()
            or {r["episode_id"] for r in rows} != episodes.keys()):
        raise ValueError("Expected exactly one record for each of the 20 official speakers.")
    profiles = {(r["model_profile"], r["seed"], r["metadata"]["locomo_factscore_trace"].get("model"))
                for r in rows}
    if len(profiles) != 1 or next(iter(profiles))[2] != "deepseek-v4-flash":
        raise ValueError("Expected one profile, one seed and the fixed DeepSeek-V4-Flash judge.")
    with Path(__file__).with_name("locomo_baselines.csv").open(encoding="utf-8-sig") as f:
        archive = {r["method"]: r for r in csv.DictReader(f)}
    if len(archive) != 4:
        raise ValueError("Incomplete set of archived baselines.")
    quality, tokens = [], []
    for row in rows:
        key = row["episode_id"]
        tokens.append(reader_tokens(row, predictions[key]))
        quality.append(checked_scores(row, predictions[key], episodes[key]))
    values = {k: 100*statistics.mean(s[k] for s in quality) for k in quality[0]}
    values["avg_tokens_per_task"] = statistics.mean(tokens)
    comparisons = {}
    for metric, value in values.items():
        lower = metric == "avg_tokens_per_task"
        best = (min if lower else max)(archive.values(), key=lambda x: float(x[metric]))
        target = float(best[metric])
        margin = target-value if lower else value-target
        # A difference within half a unit of the CSV's sixth decimal can be a rounding tie.
        comparisons[metric] = dict(value=value, baseline=best["method"], target=target,
                                   passed=margin > 5e-7)
    return dict(method=method, targets=len(rows), profile=next(iter(profiles)), metrics=comparisons,
                quality_passed=all(comparisons[k]["passed"] for k in quality[0]),
                all_passed=all(x["passed"] for x in comparisons.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("metrics", type=Path, help="Single-run metrics.jsonl with judge traces")
    cli.add_argument("--method", default="ours_full")
    args = cli.parse_args()
    print(json.dumps(check(args.metrics, args.method), indent=2))
