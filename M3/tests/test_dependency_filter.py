import json
import unittest

from mlg.graph import EdgeType, NodeLevel, NodeStatus, TaskGraph
from mlg.stabletoolbench.dependency_builder import DependencyConfig, build_dependency_candidates
from mlg.stabletoolbench.dependency_filter import (
    dependency_context, request_dependency_filter, validate_selection,
)
from mlg.stabletoolbench.chain_runtime import StateDrivenCognitionMixin
from mlg.stabletoolbench.ablation import TaskGraphAblation


class FakeLLM:
    def __init__(self, payloads):
        self.payloads = iter(payloads)
        self.messages = []

    def change_messages(self, messages):
        self.messages = list(messages)

    def parse(self, **kwargs):
        assert kwargs["tools"] == []
        return {"content": json.dumps(next(self.payloads))}, 0, 7


class DependencyFilterTests(unittest.TestCase):
    def setUp(self):
        self.graph = TaskGraph()
        self.structural = self.graph.add_node(
            NodeLevel.L4, "opaque structural fact", 9, "T.S.old",
            status=NodeStatus.DONE, value="confirmed location",
        )
        self.active = self.graph.add_node(
            NodeLevel.L4, "opaque active constraint", 0, "Other.old",
            status=NodeStatus.ACTIVE,
        )
        self.semantic = self.graph.add_node(
            NodeLevel.L4, "semantic evidence", 0, "Other.semantic",
            status=NodeStatus.DONE,
        )
        self.target = self.graph.add_node(NodeLevel.L3, "target", 10, "T.S.next")
        self.context = dependency_context(
            self.graph, self.target, [self.structural, self.active, self.semantic],
        )

    def selection(self, node_id=None):
        return {"retain": [{"node_id": node_id or self.structural,
                            "relation_type": "state", "rationale": "Location required",
                            "evidence": "confirmed location"}]}

    def test_each_channel_can_recall_independently(self):
        stage = self.graph.add_node(NodeLevel.L2, "stage", 0, "T.S", status=NodeStatus.DONE)
        for child in (self.structural, self.target):
            self.graph.add_edge(stage, child, EdgeType.INCLUSION)
        candidates = build_dependency_candidates(
            self.graph, self.target, semantic_scores={self.semantic: 0.9},
            config=DependencyConfig(activity_limit=1, lexical_top_k=0),
        )
        self.assertEqual(candidates.structural_candidates, (self.structural,))
        self.assertEqual(candidates.semantic_candidates, (self.semantic,))
        self.assertEqual(candidates.reference_candidates, (self.active,))
        self.assertEqual(set(candidates.fused_candidates),
                         {self.structural, self.active, self.semantic})
        self.assertFalse(candidates.diagnostic(self.structural).referenced_or_active)
        self.assertFalse(candidates.diagnostic(self.active).structural)

    def test_repair_and_token_accounting(self):
        llm = FakeLLM([self.selection("invented"), self.selection()])
        selected, trace = request_dependency_filter(llm, self.context, 0, 123)
        self.assertEqual([r["node_id"] for r in selected], [self.structural])
        self.assertEqual((trace["calls"], trace["tokens"]), (2, 14))

    def test_invalid_output_never_means_keep_everything(self):
        selected, trace = request_dependency_filter(
            FakeLLM([{}, self.selection("invented")]), self.context, 0, 123,
        )
        self.assertIsNone(selected)
        self.assertEqual(trace["status"], "invalid")

    def test_unknown_evidence_rejected(self):
        payload = self.selection()
        payload["retain"][0]["evidence"] = "fabricated source fact"
        with self.assertRaises(ValueError):
            validate_selection(payload, self.context)

    def test_reject_all_is_valid(self):
        selected, trace = request_dependency_filter(
            FakeLLM([{"retain": []}]), self.context, 0, 123,
        )
        self.assertEqual(selected, [])
        self.assertEqual(trace["status"], "ok")

    def test_existing_agent_accounts_for_filter_calls(self):
        agent = StateDrivenCognitionMixin()
        agent.llm = FakeLLM([{}, self.selection()])
        agent.process_id = 0
        agent.ablation = TaskGraphAblation()
        agent.total_tokens = agent.query_count = 0
        agent.dependency_filter_tokens = agent.dependency_filter_calls = 0
        retained, _ = agent._filter_dependencies(self.context)
        self.assertEqual(retained[0]["node_id"], self.structural)
        self.assertEqual((agent.total_tokens, agent.query_count), (14, 2))
        self.assertEqual((agent.dependency_filter_tokens, agent.dependency_filter_calls), (14, 2))


if __name__ == "__main__":
    unittest.main()
