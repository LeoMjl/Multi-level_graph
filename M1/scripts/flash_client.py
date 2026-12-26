"""Pinned V4 Flash calls for the Dynamic diagnostic. No model fallback."""
import hashlib
import json
import os
import time
from pathlib import Path

import httpx

MODEL = "deepseek/deepseek-v4-flash"
URL = "https://openrouter.ai/api/v1/chat/completions"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False)


def call(path, system, user, limit):
    body = dict(model=MODEL, messages=[dict(role="system", content=system),
                                      dict(role="user", content=user)],
                provider=dict(only=["DeepInfra"], require_parameters=True, data_collection="deny"),
                response_format=dict(type="json_object"), reasoning=dict(enabled=False),
                temperature=0, max_tokens=limit)
    signature = digest(json.dumps(body, sort_keys=True, ensure_ascii=False).encode())
    if path.exists():
        record = json.loads(path.read_text(encoding="utf8"))
        if record["request_sha256"] != signature or record["model"] != MODEL:
            raise ValueError(f"Stale cache: {path}")
        return record
    auth = {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]}
    for attempt in range(4):
        try:
            response = httpx.post(URL, json=body, headers=auth, timeout=200)
            if response.status_code in (400, 401, 402, 403, 404, 413):
                raise RuntimeError(f"API {response.status_code} for {path.name}")
            response.raise_for_status()
            raw = response.json()
            choice = raw["choices"][0]
            if raw["model"] != MODEL or raw["provider"].lower() != "deepinfra":
                raise RuntimeError("Unexpected model or provider")
            record = dict(request_sha256=signature, id=raw["id"], provider=raw["provider"],
                          model=raw["model"], usage=raw["usage"], finish=choice["finish_reason"],
                          text=choice["message"]["content"] or "")
            save(path, record)
            return record
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc:
            if attempt == 3:
                raise RuntimeError(f"{type(exc).__name__} for {path.name}") from None
            time.sleep(2 ** (attempt + 1))
