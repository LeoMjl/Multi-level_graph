"""Shared task adapter around MAGMA's unmodified MemoryBuilder and QueryEngine."""
from dataclasses import asdict
import json
import os
from pathlib import Path

from mlg.methods.base import Method, pack_text_items, parse_prediction_json
from mlg.methods.baselines import response_contract
from mlg.methods.locomo_official import locomo_event_summary_contract, parse_locomo_event_summary
from .input import build_sample
from .services import Bridge, ProviderFailure, cache_id
from .upstream import COMMIT, ROOT, runtime


class MagmaMethod(Method):
    name = "magma"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._memories = {}
        self.top_k = int(os.environ.get("MAGMA_TOP_K", "15"))
        self.budget = int(os.environ.get("MAGMA_CONTEXT_TOKENS", "12000"))

    def _predict_from_payload(self, payload):
        if not self.can_call_llm() or not self.can_call_embedding():
            raise RuntimeError("MAGMA requires configured chat and embedding APIs; fake scores are unsupported")
        config = {k:v for k,v in asdict(self.runtime).items() if "api_key" not in k}
        config.update(upstream=COMMIT, adapter="shared-history-v1", seed=self.seed,
                      graph_backend="faiss", use_episodes=False, session_summary="excluded")
        history_key = self.shared_haystack_key(payload)
        key = cache_id([history_key, config])
        directory = Path(os.environ.get("MAGMA_CACHE_DIR", str(ROOT / "tmp" / "magma-cache"))) / key
        bridge = Bridge(self, directory / "calls")
        try:
            with runtime(bridge) as (Builder, Query):
                with self.measure_phase("memory_build_time_ms"):
                    hit = key in self._memories or (directory / "complete.json").exists()
                    if key in self._memories:
                        builder = self._memories[key]
                    else:
                        builder = Builder(str(directory / "graph"), llm_model=self.model,
                                          use_episodes=False, embedding_model="openai")
                        if type(builder.trg.vector_db).__name__ != "FAISSVectorDB":
                            raise RuntimeError("MAGMA baseline requires FAISS to preserve upstream scoring")
                        builder.llm_controller = builder.trg.llm_controller = bridge
                        if hit:
                            builder.load()
                            builder.trg.vector_db.load(str(directory / "graph" / "vectors"))
                            maps = json.loads((directory / "maps.json").read_text(encoding="utf-8"))
                            builder.session_nodes = {int(k):v for k,v in maps["nodes"].items()}
                            builder.session_event_map = {int(k):v for k,v in maps["events"].items()}
                        else:
                            sample = build_sample(payload)
                            builder.build_memory(sample)
                            expected = sum(len(s.turns) for s in sample.conversation.sessions.values())
                            events = [n for n in builder.trg.graph_db.nodes.values()
                                      if n.node_type.value == "EVENT"]
                            if len(events) != expected:
                                raise RuntimeError(f"MAGMA stored {len(events)} of {expected} input events")
                            builder.save()
                            bridge.save(directory / "maps.json", {
                                "nodes": builder.session_nodes, "events": builder.session_event_map})
                            bridge.save(directory / "complete.json", {"config": config,
                                        "input_turns": expected, "history_key": history_key,
                                        "api_calls": list(self._api_calls)})
                        self._memories[key] = builder
                builder.llm_controller = builder.trg.llm_controller = bridge
                builder.trg.encoder = bridge.encoder
                bridge.phase = "memory_query"
                with self.measure_phase("memory_query_time_ms"):
                    query = Query(builder.trg, builder.node_index, llm_controller=bridge)
                    selected, context = query.query(payload["query"], top_k=self.top_k)
                    context, packing = pack_text_items([context], max_tokens=self.budget)
                metadata = {"upstream_commit": COMMIT, "adapter": "shared-history-v1",
                            "graph_cache_hit": hit, "haystack_key": history_key,
                            "graph_cache_path": str(directory), "context_packing": packing,
                            "top_k": self.top_k, "context_budget": self.budget,
                            "retrieved_node_ids": [n.node_id for n in selected.anchor_nodes],
                            "memory_build_manifest": str(directory / "complete.json")}
                return self.answer(payload, context, metadata)
        except ProviderFailure as exc:
            raise RuntimeError(str(exc)) from None

    def answer(self, payload, context, metadata):
        locomo = "locomo" in payload["dataset"].lower()
        system = ("You are evaluating the official LoCoMo event summarization task. "
                  "Use only the supplied dialogue and image captions. Select significant life events, "
                  "retain temporal and causal connections, and follow the requested speaker and timeframe.") if locomo else (
                  "Answer the question using only the supplied historical evidence.")
        contract = locomo_event_summary_contract() if locomo else response_contract(payload)
        user = f"Task:\n{payload['query']}\n\nRetrieved historical evidence:\n{context}\n\n{contract}"
        with self.measure_phase("reader_generation_time_ms"):
            raw = self.chat_json(system, user)
        parse = parse_locomo_event_summary if locomo else parse_prediction_json
        answer, evidence, stage, deps, parsed = parse(raw)
        if not answer:
            raise RuntimeError("MAGMA answer generation returned no answer")
        return answer, evidence, stage, deps, {**parsed, **metadata}
