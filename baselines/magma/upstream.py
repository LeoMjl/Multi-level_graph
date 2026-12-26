"""Load only pinned MAGMA core modules, without its benchmark evaluators."""
from contextlib import ExitStack, contextmanager
import importlib
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

COMMIT = "467cb70b67ac337b22fdb42194d37c04ad701b62"
REPOSITORY = "https://github.com/FredJiang0324/MAGMA.git"
ROOT = Path(__file__).resolve().parents[2]
CHECKOUT = ROOT / "third_party" / "MAGMA"


def load_core():
    if not (CHECKOUT / "memory" / "memory_builder.py").is_file():
        raise RuntimeError("Install pinned MAGMA with python -m baselines.magma.setup")
    revision = subprocess.check_output(
        ["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != COMMIT:
        raise RuntimeError(f"MAGMA checkout must be pinned to {COMMIT}")
    if subprocess.check_output(
        ["git", "-C", str(CHECKOUT), "diff", "HEAD", "--", "memory", "utils"], text=True
    ).strip():
        raise RuntimeError("MAGMA core has local changes; restore or explicitly version them")
    name = "_taskgraph_magma_upstream"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(CHECKOUT / "memory")]
        sys.modules[name] = package
    return tuple(importlib.import_module(f"{name}.{part}") for part in
                 ("memory_builder", "query_engine", "trg_memory", "vector_db"))


@contextmanager
def runtime(bridge):
    # Only the provider ABI is replaced. Upstream graph and query code is untouched.
    provider = types.ModuleType("utils.memory_layer")
    provider.LLMController = lambda *args, **kwargs: bridge
    package = types.ModuleType("utils")
    package.__path__ = [str(CHECKOUT / "utils")]
    missing = object()
    overrides = {"utils": package, "utils.memory_layer": provider}
    # An API encoder does not need torch or a local model download at import time.
    if "sentence_transformers" not in sys.modules:
        overrides["sentence_transformers"] = None
    previous = {key: sys.modules.get(key, missing) for key in overrides}
    sys.modules.update(overrides)
    try:
        with ExitStack() as stack:
            builder, query, graph, vector = load_core()
            stack.enter_context(patch.object(graph, "LLMController", provider.LLMController))
            stack.enter_context(patch.object(graph, "LLM_AVAILABLE", True))
            for module in (graph, vector):
                stack.enter_context(patch.object(module, "VectorEncoder", lambda *a, **k: bridge.encoder))
            yield builder.MemoryBuilder, query.QueryEngine
    finally:
        for key, value in previous.items():
            if value is missing:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
