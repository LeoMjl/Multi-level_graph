import unittest
from unittest.mock import Mock

from mlg.graph import EdgeType, NodeStatus
from mlg.stabletoolbench.ablation import TaskGraphAblation
from mlg.stabletoolbench.progressive_graph import ProgressiveToolGraph


def keep_state(context):
    retained = [
        {"node_id": node["node_id"], "relation_type": "state",
         "rationale": "The next step needs the observed city",
         "evidence": str(node["value"])}
        for node in context["candidates"]
        if node["provenance"].get("state_key") == "city"
        and node["status"] == NodeStatus.ACTIVE.value
    ]
    return retained, {"status": "ok", "calls": 1, "tokens": 5}


def make_graph(callback=keep_state, mode="full"):
    tools = [{"type": "function", "function": {
        "name": "lookup", "parameters": {"type": "object", "properties": {}},
    }}]
    plan = {"stages": [{"id": "S1", "name": "Lookup", "goal": "Find city"}],
            "global_state": []}
    graph = ProgressiveToolGraph("Find city", tools, plan,
                                 dependency_filter=callback,
                                 dense_index=Mock(source="test", scores=Mock(return_value={})),
                                 ablation=TaskGraphAblation(mode=mode))
    stage = graph.stage_to_expand()
    steps = [
        {"id": "A", "name": "Read city", "candidate_tools": ["lookup"]},
        {"id": "B", "name": "Use city", "candidate_tools": ["lookup"],
         "depends_on": ["A"]},
    ]
    return graph, stage, steps


class ProgressiveDependencyTests(unittest.TestCase):
    def test_edges_require_retention_and_new_state_is_reconsidered(self):
        graph, stage, steps = make_graph()
        first, second = graph.expand_stage(stage, steps)
        # The callback rejects the proposed hard edge too; retrieval cannot create it.
        self.assertFalse(graph._has_dependency_edge(first, second))
        self.assertTrue(graph.dependency_trace[-1]["candidates"])
        self.assertEqual(graph.dependency_trace[-1]["selected"], [])
        graph.schedule()
        call = graph.add_call("lookup", "{}", first)
        graph.add_observation(
            call, "city is Paris", 0, validation_outcome="done",
            state_updates=[{"key": "city", "value": "Paris", "evidence": "Paris",
                            "scope": "step"}],
        )
        state_id = graph.l4_writeback_trace[-1]["node_id"]
        edge = next(edge for edge in graph.graph.edges
                    if edge.source_id == state_id and edge.target_id == second)
        self.assertEqual(edge.edge_type, EdgeType.DEPENDENCY)
        self.assertEqual(edge.metadata["selection"], "agent_dependency_filter")
        self.assertEqual(edge.metadata["evidence"], "Paris")
        self.assertEqual(edge.metadata["source"]["provenance"]["source_observation"],
                         graph.latest_observation)
        self.assertEqual(graph.dependency_trace[-1]["trigger"], "state_writeback")
        graph._apply_state_updates(
            first, graph.latest_observation, "city is London",
            [{"key": "city", "value": "London", "evidence": "London", "scope": "step"}],
        )
        new_state_id = graph.l4_writeback_trace[-1]["node_id"]
        self.assertFalse(graph._has_dependency_edge(state_id, second))
        self.assertTrue(graph._has_dependency_edge(new_state_id, second))

    def test_invalid_filter_drops_step_without_bypassing_filter(self):
        graph, stage, steps = make_graph(lambda context: (
            None, {"status": "invalid", "calls": 2, "tokens": 10},
        ))
        ids = graph.expand_stage(stage, steps)
        self.assertTrue(all(graph.graph.nodes[n].status == NodeStatus.DROPPED for n in ids))
        self.assertFalse(graph._has_dependency_edge(ids[0], ids[1]))

    def test_hard_only_ablation_bypasses_filter_and_propagates_drop(self):
        def should_not_call(context):
            raise AssertionError("Hard-only ablation must not use agent filtering")
        graph, stage, steps = make_graph(should_not_call, "hard_dependency_only")
        first, second = graph.expand_stage(stage, steps)
        self.assertTrue(graph._has_dependency_edge(first, second))
        self.assertEqual(graph._dependency_readiness(second), "waiting")
        graph.drop_step(first, "Cancelled")
        graph.schedule()
        self.assertEqual(graph.graph.nodes[second].status, NodeStatus.DROPPED)
        self.assertEqual(graph.graph.nodes[stage].status, NodeStatus.DROPPED)

    def test_no_callback_cannot_silently_revert_to_old_algorithm(self):
        graph, stage, steps = make_graph(None)
        with self.assertRaisesRegex(RuntimeError, "dependency-filter callback"):
            graph.expand_stage(stage, steps)


if __name__ == "__main__":
    unittest.main()
