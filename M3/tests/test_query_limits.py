from unittest import TestCase
from unittest.mock import Mock

from mlg.graph import EdgeType, NodeLevel, NodeStatus, TaskGraph
from mlg.stabletoolbench.ablation import CHANNEL_MODES
from mlg.stabletoolbench.budget import BudgetedModel, BudgetExceeded, QueryBudget
from mlg.stabletoolbench.dependency_builder import (
    DependencyConfig, build_dependency_candidates, record_dependency_use,
)


class Tokenizer:
    def encode(self, text, **kwargs):
        return range(len(text))

    def apply_chat_template(self, messages, tools, **kwargs):
        return range(sum(len(m["content"]) for m in messages) + len(str(tools)) + 10)


class QueryLimits(TestCase):
    def test_failed_calls_and_finish(self):
        budget = QueryBudget()
        for _ in range(50):
            budget.record_tool("retry")
        budget.record_tool("Finish")
        with self.assertRaises(BudgetExceeded):
            budget.record_tool("retry")
        self.assertEqual((budget.business_calls, budget.finish_calls), (50, 1))

    def test_budget_shared_across_requests(self):
        backend = Mock()
        backend.parse.return_value = ({}, 0, 80)
        model = BudgetedModel(backend, Tokenizer(), QueryBudget(100))
        model.change_messages([{"content": "a"}])
        model.parse(tools=[])
        self.assertEqual(backend.parse.call_args.kwargs["max_tokens"], 85)
        model.change_messages([{"content": "b"}])
        backend.parse.return_value = ({}, 1, 0)
        self.assertEqual(model.parse(tools=[])[2], 20)
        self.assertEqual(backend.parse.call_args.kwargs["max_tokens"], 5)
        with self.assertRaises(BudgetExceeded):
            model.parse(tools=[])
        self.assertEqual(backend.parse.call_count, 2)

    def test_repack_and_uncapped_request_limit(self):
        backend = Mock()
        model = BudgetedModel(backend, Tokenizer(), QueryBudget())
        tools = ["t" * 4000]
        memory, count = model.pack_action([], "action", tools, lambda n: "x" * n, 25000)
        self.assertLessEqual(count, 12000)
        self.assertEqual(len(memory), count)
        self.assertLessEqual(model.input_tokens(model.messages, tools) + 1024, 16384)
        with self.assertRaises(BudgetExceeded):
            model.pack_action([], "a" * 17000, tools, lambda n: "x" * n, 500)
        backend.parse.assert_not_called()

    def test_channel_selection_and_reference_counts(self):
        graph = TaskGraph()
        stage = graph.add_node(NodeLevel.L2, "stage", 0, "scope", status=NodeStatus.DONE)
        def add(name, turn, path, **metadata):
            return graph.add_node(NodeLevel.L4, name, turn, path, status=NodeStatus.DONE,
                                  metadata=metadata)
        ids = {"structural": add("a", 20, "scope/a"), "semantic": add("b", 2, "b"),
               "activity": add("c", 3, "c", ref_count="bad")}
        hard = add("d", 1, "d")
        for dest in (hard, ids["structural"]):
            graph.add_edge(ids["activity"], dest, EdgeType.DEPENDENCY)
            record_dependency_use(graph, dest, 20)
        target = graph.add_node(NodeLevel.L3, "b", 21, "scope/t", status=NodeStatus.ACTIVE)
        for node_id in (ids["structural"], target):
            graph.add_edge(stage, node_id, EdgeType.INCLUSION)
        policy = DependencyConfig(dense_top_k=1, lexical_top_k=1, activity_limit=1)
        for mode, channels in CHANNEL_MODES.items():
            with self.subTest(mode=mode):
                result = build_dependency_candidates(
                    graph, target, hard_dependency_ids=(hard,), channels=channels,
                    semantic_scores={ids["semantic"]: 1.0}, config=policy,
                )
                self.assertEqual(set(result.fused_candidates), {hard, *(ids[c] for c in channels)})
                self.assertEqual(result.fused_candidates[0], hard)
                refs = {d.node_id: d.ref_count for d in result.diagnostics}
                self.assertEqual(refs[ids["activity"]], 2)
