"""Run the paper's non-abstention text split with the frozen transition reader."""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from mlg.methods.base import parse_json_response
from flash_client import digest, save
from transition_diagnostic import DATA, READER, prepare_groups, score

SPLITS = {"dynamic": ("dynamic-environment", 86), "static": ("static-environment", 134),
          "procedure": ("procedure", 74)}
MODEL = "deepseek-v4-flash-0731"
URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
PROTOCOL = f"Plan C / ours_transition / {MODEL} / DashScope / no thinking / T=0"
PREFIX = READER + "\n\n"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def cohort(split):
    category, count = SPLITS[split]
    with (DATA / "episodes.jsonl").open(encoding="utf8") as f:
        rows = [x for x in map(json.loads, f) if x["metadata"]["memory_category"] == category]
    if len(rows) != count or len({r["episode_id"] for r in rows}) != count:
        raise ValueError("Unexpected cohort")
    return rows


def inputs(out, rows):
    manifest = load(out / "manifest.json")
    users = []
    for i, (entry, e) in enumerate(zip(manifest, rows, strict=True), 1):
        data = (out / "prompts" / f"{i:02}.txt").read_bytes()
        text = data.decode("utf8")
        if (entry["number"] != i or entry["episode_id"] != e["episode_id"]
                or digest(data) != entry["sha256"] or not 0 < entry["tokens"] <= 12000
                or not text.startswith(PREFIX + "Question:\n" + e["query"] + "\n\nRecords:\n")
                or not text.endswith("\n\nQuestion:\n" + e["query"])):
            raise ValueError(f"Input mismatch at {i}")
        users.append((i, text[len(PREFIX):]))
    return users


def request(client, path, user, thinking, reuse=None):
    body = dict(model=MODEL, messages=[dict(role="system", content=READER),
                                      dict(role="user", content=user)],
                response_format=dict(type="json_object"), enable_thinking=thinking,
                temperature=0, max_tokens=16384 if thinking else 2048)
    signature = digest(json.dumps(body, sort_keys=True, ensure_ascii=False).encode())
    if path.is_file():
        rec = load(path)
        if rec["request_sha256"] != signature or rec["model"] != MODEL:
            raise ValueError(f"Stale generation at {path}")
        return rec
    if reuse is not None and (reuse / path.name).is_file():
        rec = load(reuse / path.name)
        if (rec["request_sha256"] == signature and rec["model"] == MODEL
                and rec["provider"] == "DashScope"):
            save(path, dict(rec, reused=True))
            return rec
    if client is None:
        raise FileNotFoundError(path)
    headers = {"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]}
    for attempt in range(12):
        try:
            r = client.post(URL, headers=headers, json=body)
            if r.status_code not in (408, 429) and 400 <= r.status_code < 500:
                code = " (Arrearage)" if b"Arrearage" in r.content else ""
                raise RuntimeError(f"HTTP {r.status_code}{code} at {path.name}")
            r.raise_for_status()
            data = r.json()
            if data["model"] != MODEL:
                raise RuntimeError(f"Model mismatch at {path}")
            choice = data["choices"][0]
            rec = dict(request_sha256=signature, model=data["model"], provider="DashScope",
                       id=data["id"], usage=data["usage"], finish=choice["finish_reason"],
                       text=choice["message"]["content"],
                       thinking_used=bool(choice["message"].get("reasoning_content")))
            save(path, rec)
            return rec
        except httpx.HTTPError as exc:
            if attempt == 11 or (attempt >= 5 and not isinstance(exc, httpx.ConnectError)):
                raise RuntimeError(f"{type(exc).__name__} at {path}") from None
            time.sleep(min(8, 2 ** attempt))


def read_one(out, item, client, thinking, reuse=None, recover=False):
    i, user = item
    path = out / "calls" / f"{i:02}.json"
    rec = request(client, path, user, thinking, reuse)
    if rec["provider"] != "DashScope" or rec["finish"] not in ("stop", "length"):
        raise ValueError(f"Invalid generation at {i}")
    retry = recover and thinking and rec["finish"] == "length" and not (rec["text"] or "").strip()
    if retry:
        direct = request(client, out / "recovery" / path.name, user, False,
                         reuse.parent / "recovery" if reuse else None)
        if direct["finish"] not in ("stop", "length"):
            raise ValueError(f"Invalid recovery at {i}")
        # Preserve both raw calls. Count the original reasoning cost as well.
        usage = {k: rec["usage"][k] + direct["usage"][k]
                 for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        rec = dict(direct, usage=usage)
    if rec["finish"] == "length":
        obj = {"answer": "", "finish": "length"}
    else:
        parsed = parse_json_response(rec["text"])
        value = parsed.get("answer", parsed.get("final_answer", rec["text"]))
        if value is None or not str(value).strip():
            raise ValueError(f"Missing answer at {i}")
        obj = {"answer": str(value).strip()}
    if recover:
        # JSON interprets a single backslash before 'boxed' as a backspace.
        obj.update(answer=obj["answer"].replace("\x08oxed{", r"\boxed{"), recovery=retry)
    answer_path = out / "answers" / path.name
    if answer_path.exists():
        if load(answer_path) != obj:
            raise ValueError(f"Stored answer mismatch at {i}")
    else:
        save(answer_path, obj)
    return rec


def run(args, split):
    out, rows = args.root / split, cohort(split)
    method = args.method
    if any(r.get("method", "ours_transition") != method for r in load(out / "manifest.json")):
        raise ValueError(f"Wrong method for {out}")
    work = inputs(out, rows)
    if args.prepare_only:
        print(split, len(work), "inputs verified")
        return
    cache = args.reuse / split / "calls" if args.reuse else None
    if args.reuse_only:
        missing = []
        for item in work:
            try:
                read_one(out, item, None, args.thinking, cache, args.recover)
            except FileNotFoundError as exc:
                if exc.args != (out / "calls" / f"{item[0]:02}.json",):
                    raise
                missing.append(item[0])
        print(split, len(work) - len(missing), "verified,", len(missing), "pending")
        return
    limits = httpx.Limits(max_connections=args.workers, keepalive_expiry=60)
    with httpx.Client(timeout=httpx.Timeout(420, connect=12), trust_env=False, limits=limits) as http, \
            ThreadPoolExecutor(args.workers) as pool:
        results = []
        client = None if args.offline else http
        for rec in pool.map(lambda item: read_one(out, item, client, args.thinking, cache, args.recover), work):
            results.append(rec)
            if len(results) % 20 == 0:
                print(split, len(results), "/", len(rows), flush=True)
    if len({r["id"] for r in results}) != len(rows):
        raise ValueError("Duplicate generation IDs")
    print(split, flush=True)
    label = {"ours_hybrid": "Hybrid", "ours_focused": "Compact hybrid",
             "ours_semantic": "Semantic workflows", "ours_transition": "Plan C",
             "ours_manual": "Knowledge articles", "ours_paths": "Full paths",
             "ours_steps": "Action counting", "ours_routed": "Question-directed retrieval"}[method]
    protocol = PROTOCOL.replace("Plan C / ours_transition", f"{label} / {method}")
    if args.recover:
        protocol += " / preserve LaTeX escapes + one direct retry on empty length cutoffs"
    score(out, rows, protocol.replace("no thinking", "thinking") if args.thinking else protocol,
          allow_truncation=True)
    print({key: round(sum(r["usage"][key] for r in results), 6)
           for key in ("prompt_tokens", "completion_tokens", "total_tokens")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("splits", nargs="+", choices=list(SPLITS))
    cli.add_argument("--workers", type=int, default=8)
    retrieval = cli.add_mutually_exclusive_group()
    cli.set_defaults(method="ours_transition")
    for flag in ("hybrid", "focused", "semantic", "manual", "paths", "steps", "routed"):
        retrieval.add_argument("--" + flag, action="store_const", dest="method", const="ours_" + flag)
    cli.add_argument("--recover", action="store_true", help="Use a fresh directory for explicit cutoff recovery")
    cli.add_argument("--reuse", type=Path, help="Reuse only byte-identical reader requests from a prior run")
    cli.add_argument("--reuse-only", action="store_true", help="Verify and stage cached responses without network access or scoring")
    cli.add_argument("--thinking", action="store_true", help="Enable reasoning in a separate run directory")
    cli.add_argument("--offline", action="store_true", help="Verify saved responses without API calls")
    cli.add_argument("--prepare-only", action="store_true")
    args = cli.parse_args()
    if not args.offline:
        pending = {args.root / name: cohort(name) for name in args.splits
                   if not (args.root / name / "manifest.json").exists()}
        if pending:
            prepare_groups(pending, method=args.method)
    for split in args.splits:
        run(args, split)
