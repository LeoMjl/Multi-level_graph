"""Run this module in its own process to load the TaskGraph package."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods/TaskGraph/src"))
from mlg.graph import EdgeType, NodeLevel, NodeStatus, TaskGraph
from mlg.m5.memory import count_tokens
from mlg.m5.rag_memory import _pack_vectors, _unpack_vectors
from mlg.m5.taskgraph_dependency import PaperDependencyBuilder
from mlg.m5.taskgraph_prompt_projection import (
    ProjectedMemoryBlock, deduplicate_blocks, pack_projected_memory,
)


class OnlineMemoryTests(unittest.TestCase):
    def test_history_boundary_ties_and_duplicate_decisions(self):
        graph = TaskGraph()
        def add(chapter, status=NodeStatus.DONE, **fields):
            return graph.add_node(NodeLevel.L4, "history", chapter, "Book/Volume",
                                  status=status, metadata=dict(chapter_id=chapter, **fields))
        ids = [add(1) for _ in range(205)]
        excluded = [add(1, NodeStatus.PENDING), add(2, NodeStatus.DROPPED),
                    add(1, state_status="superseded"), add(3), add(4)]
        target = graph.add_node(NodeLevel.L3, "target", 3, "Book/Volume",
                                status=NodeStatus.ACTIVE, metadata={
                                    "chapter_id": 3, "lifecycle_phase": "planned_before_write"})
        excluded.append(add(1))
        vectors = {k: [1.0, 0.0] for k in ids + excluded}
        builder = PaperDependencyBuilder()
        audit = builder.candidates(graph, target, "target", [1.0, 0.0], vectors)
        self.assertEqual(audit["Cdep"], ids[:128])
        self.assertEqual(audit["Cfinal"], ids[:192])
        self.assertEqual(len(audit["Vr"]), 100)
        for key in ("Vr", "Vc", "Cdep", "Cfinal"):
            self.assertFalse(set(audit[key]).intersection(excluded))
        decisions = [{"source_id": key} for key in (ids[0], ids[0], ids[-1], excluded[0])]
        for _ in range(2):
            builder.connect_selected(graph, target, audit, decisions)
        edges = [e for e in graph.edges if e.edge_type == EdgeType.DEPENDENCY]
        self.assertEqual([e.source_id for e in edges], [ids[0]])
        with self.assertRaises(ValueError):
            builder.candidates(graph, target, "target", [1.0], vectors)

    def test_projected_prefix_matches_linear_reference(self):
        blocks = [ProjectedMemoryBlock(f"记录：第{i}处线索 {i ** 2}。", (str(i),), i, "fact", i)
                  for i in range(24)]
        texts = ["\n\n".join(b.text for b in blocks[:n]) for n in range(len(blocks) + 1)]
        sizes = list(map(count_tokens, texts))
        for budget in {*sizes, *(s - 1 for s in sizes if s)}:
            expected = max(i for i, size in enumerate(sizes) if size <= budget)
            memory = pack_projected_memory(blocks, budget)
            self.assertEqual(memory.text, texts[expected])
            self.assertEqual(memory.memory_tokens, sizes[expected])
            self.assertEqual(memory.dropped_count, len(blocks) - expected)
        self.assertEqual(deduplicate_blocks([blocks[0], blocks[0]]), [blocks[0]])

    def test_vector_round_trip_and_truncation(self):
        rows = [[0.5, 0.25], [1.0, 0.0]]
        state = _pack_vectors(rows)
        self.assertEqual(_unpack_vectors(state), rows)
        self.assertEqual(_unpack_vectors(_pack_vectors([])), [])
        with self.assertRaises(ValueError):
            _unpack_vectors(dict(state, rows=3))
        with self.assertRaises(ValueError):
            _pack_vectors([rows[0], [1.0]])


if __name__ == "__main__":
    unittest.main()
