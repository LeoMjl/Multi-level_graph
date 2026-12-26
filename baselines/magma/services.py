"""Provider compatibility and restartable call caching for official MAGMA."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from mlg.methods.base import api_call_record


class ProviderFailure(BaseException):
    """Stop a run instead of allowing upstream's heuristic API-error fallbacks."""


def cache_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Bridge:
    def __init__(self, method, directory):
        self.method = method
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.phase = "memory_build"
        self.llm = self
        self.encoder = Encoder(self)

    def save(self, path, data):
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)

    def cached(self, path):
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def get_completion(self, prompt, response_format=None, temperature=0.7):
        config = self.method.runtime
        fmt = response_format or {"type": "text"}
        # DeepSeek supports JSON objects rather than OpenAI strict json_schema.
        schema = fmt.get("json_schema", {}).get("schema")
        if schema:
            prompt += "\nReturn JSON satisfying this schema:\n" + json.dumps(schema)
        key = cache_id(["chat", self.method.model, prompt, fmt, config.temperature, 1000])
        path = self.directory / f"{key}.json"
        if record := self.cached(path):
            return record["text"]
        kwargs = dict(model=self.method.model, messages=[{"role": "user", "content": prompt}],
                      temperature=config.temperature, max_tokens=1000)
        if fmt.get("type") in {"json_schema", "json_object"}:
            kwargs["messages"].insert(0, {"role": "system", "content": "Respond with a valid JSON object."})
            kwargs["response_format"] = {"type": "json_object"}
        if config.thinking_mode:
            kwargs["extra_body"] = {"thinking": {"type": config.thinking_mode}}
        started = time.perf_counter()
        try:
            response = None
            for ceiling in (1000, 2048, 4096, 8192, 16384, 32768):
                # Resume beyond limits already known to truncate this exact prompt.
                if (self.directory / f"{key}-truncated-{ceiling}.json").exists():
                    continue
                kwargs["max_tokens"] = ceiling
                response, call = self.request_validated(kwargs, schema, key)
                if response.choices[0].finish_reason != "length":
                    break
                self.save(self.directory / f"{key}-truncated-{ceiling}.json", {
                    "text": response.choices[0].message.content, "api_call": call})
            if response is None:
                raise ValueError("All configured output limits previously truncated this prompt")
            text = response.choices[0].message.content or ""
            if not text or response.choices[0].finish_reason == "length":
                raise ValueError("MAGMA provider returned empty or truncated content")
            if schema:
                import jsonschema
                jsonschema.validate(json.loads(text), schema)
            self.save(path, {"text": text, "api_call": call})
            return text
        except Exception as exc:
            status = getattr(exc, "status_code", None)
            detail = str(exc) if isinstance(exc, ValueError) else ""
            raise ProviderFailure(f"MAGMA chat failed ({type(exc).__name__}, HTTP {status}) "
                                  f"{detail}; no heuristic fallback") from exc

    def request_validated(self, kwargs, schema, key):
        import jsonschema
        request = dict(kwargs)
        for attempt in range(3):
            started = time.perf_counter()
            response = self.method.client().chat.completions.create(**request)
            call = api_call_record(phase=self.phase, kind="chat.completions", model=self.method.model,
                                  elapsed_ms=(time.perf_counter()-started)*1000, usage=response.usage)
            call.update(max_output_tokens=request["max_tokens"],
                        finish_reason=response.choices[0].finish_reason, format_attempt=attempt + 1)
            self.method._api_calls.append(call)
            if not schema or response.choices[0].finish_reason == "length":
                return response, call
            try:
                jsonschema.validate(json.loads(response.choices[0].message.content or ""), schema)
                return response, call
            except (json.JSONDecodeError, jsonschema.ValidationError):
                self.save(self.directory / f"{key}-invalid-{time.time_ns()}.json", {
                    "text": response.choices[0].message.content, "api_call": call})
                if attempt == 2:
                    raise
                request["messages"] = list(kwargs["messages"]) + [{"role": "user", "content":
                    "Return exactly one valid JSON object satisfying the supplied schema. "
                    "Do not append another object, markdown, or explanation."}]


class Encoder:
    def __init__(self, bridge):
        self.bridge = bridge
        self._dimension = None

    @property
    def dimension(self):
        if self._dimension is None:
            self._dimension = int(self.encode("MAGMA embedding dimension probe").shape[1])
        return self._dimension

    def encode(self, texts):
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        bridge = self.bridge
        paths = [bridge.directory / (cache_id(["embedding", bridge.method.runtime.embedding_model, t])+".json")
                 for t in texts]
        records = [bridge.cached(p) for p in paths]
        missing = [i for i, record in enumerate(records) if record is None]
        if missing:
            try:
                vectors = bridge.method.embed_texts([texts[i] for i in missing], phase=bridge.phase)
                if len(vectors) != len(missing) or not all(vectors):
                    raise ValueError("Embedding response does not match input")
                for i, vector in zip(missing, vectors):
                    records[i] = {"vector": vector}
                    bridge.save(paths[i], records[i])
            except Exception as exc:
                raise ProviderFailure(f"MAGMA embedding failed ({type(exc).__name__}); no local fallback") from exc
        result = np.asarray([record["vector"] for record in records], dtype=np.float32)
        if result.ndim != 2 or not np.isfinite(result).all():
            raise ProviderFailure("Invalid embedding array")
        self._dimension = result.shape[1]
        return result

    def encode_batch(self, texts, batch_size=32):
        return self.encode(texts)
