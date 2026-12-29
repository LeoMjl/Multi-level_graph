"""Small deterministic tests of the M1 retrieval boundary, without model calls."""
import unittest
from unittest.mock import Mock, patch

from mlg.methods import METHODS
from mlg.methods.focused import FocusedIndex, _lines, intent
from mlg.methods.hybrid import HybridIndex, route
from mlg.methods.trajectory_records import from_model_records
from mlg.methods.paths import PathIndex, path_route, _parts, _path
from mlg.methods.semantic import SemanticIndex, _articles
from mlg.methods.transitions import TransitionIndex, token_encoder
from mlg.schemas import Episode


class TransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = [
            "[trajectory_id=a]",
            "[trajectory_id=a state_index=0]\nAction: NONE\nAccessibility tree:\n"
            "[a71] button 'Filters', visible\n[90] textbox 'Search'",
            "[trajectory_id=a state_index=1]\nAction: click('a71')\nAccessibility tree:\n"
            "[a71] button 'Apply', visible\n[90] textbox 'Search'\n[1] menuitem 'Recent'",
            "[trajectory_id=b]",
            "[trajectory_id=b state_index=0]\nAction: click('a71')\nAccessibility tree:\n"
            "[90] textbox 'Search'",
        ]
        cls.history = [dict(role="tool", content=s, turn_index=i) for i, s in enumerate(records, 1)]
        cls.records = [
            ({"trajectory_id": "a", "states": [
                {"state_index": 0, "summary": "Filters shown", "evidence": "button 'Filters'"},
                {"state_index": 1, "summary": "Recent shown", "evidence": "menuitem 'Recent'"},
            ]}, "a" * 64),
            ({"trajectory_id": "b", "states": [
                {"state_index": 0, "summary": "Search shown", "evidence": "textbox 'Search'"},
            ]}, "b" * 64),
        ]
        graph, _ = from_model_records(cls.history, cls.records)
        cls.idx = TransitionIndex(cls.history, graph=graph)
        cls.hybrid = HybridIndex(cls.history, graph=graph)
        cls.focused = FocusedIndex(cls.history, graph=graph)
        cls.semantic = SemanticIndex(cls.history, graph=graph)
        cls.paths = PathIndex(cls.history, graph=graph)

    def test_path_intent_and_compaction(self):
        self.assertEqual(path_route("Which link do I click?"), "workflow")
        self.assertEqual(path_route("What appears?\nA. Which link do I click?\nB. None"), "transition")
        self.assertIn("print", _parts("Compare save and print"))
        plain = _path("0 | NONE | Start\n1 | \"noop()\"  | Start\n"
                      "2 | \"click('71')\" button 'Apply' | Results\n3 | \"press('72', 'Enter')\"  | Done")
        self.assertIn("button 'Apply' -> Results", plain)
        self.assertIn("press('Enter')", plain)
        self.assertNotIn("noop", plain)

    def test_full_path_budget(self):
        import numpy as np
        with patch("mlg.methods.semantic.embed", side_effect=lambda t: np.ones((len(t), 4))):
            q = "Which button do I click to open Filters?"
            for cap in (200, 1600, 3200):
                text = "\n\n".join(self.paths.retrieve(q, cap).values())
                self.assertLessEqual(len(token_encoder().encode_ordinary(text)), cap)
            self.assertIn("button 'Filters'", text)
            self.assertEqual(METHODS["ours_paths"].index_type, PathIndex)
            self.assertEqual(self.paths.retrieve("What appears after Filters?"),
                             self.focused.retrieve("What appears after Filters?"))

    def test_same_page_control_coverage(self):
        fields = [f"textbox 'Field{i}'" for i in range(20)]
        index = PathIndex.__new__(PathIndex)
        index.states, index.headers = [("node", "t", "", fields, set(fields))], ["Form"]
        (_, block), = index._labels("Field1 and Field19", {"t"})
        self.assertRegex(block, r"Field1 .* \.\.\. .*Field19")

    def test_semantic_only_for_workflows(self):
        import numpy as np
        q = "What appears after clicking Filters?"
        with patch("mlg.methods.semantic.embed", side_effect=lambda texts: np.ones((len(texts), 4))) as model:
            self.assertEqual(self.semantic.retrieve(q), self.focused.retrieve(q))
            model.assert_not_called()
            result = self.semantic.retrieve("How do I use Filters?", 1100)
            self.assertIn("Filters", "\n".join(result.values()))
            self.assertEqual(model.call_count, 2)
            self.assertEqual(METHODS["ours_semantic"].index_type, SemanticIndex)

    def test_answer_recovery(self):
        import tempfile
        from pathlib import Path
        from run_transition_flash import read_one, load

        cutoff = dict(finish="length", provider="DashScope", text="", usage=dict(
            prompt_tokens=23, completion_tokens=100, total_tokens=123))
        valid = dict(cutoff, finish="stop", text=r'{"answer":"\boxed{True}"}')
        with tempfile.TemporaryDirectory() as tmp, patch("run_transition_flash.request") as api:
            api.side_effect = [cutoff, valid, valid]
            root = Path(tmp)
            result = read_one(root, (1, "example"), None, True, recover=True)
            self.assertEqual(result["usage"]["total_tokens"], 246)
            self.assertEqual(load(root/"answers/01.json")["answer"], r"\boxed{True}")
            read_one(root, (2, "example"), None, True, recover=True)
            self.assertEqual(api.call_count, 3)

    def test_article_extraction(self):
        rows = ["heading 'Guide'", "StaticText 'Article metadata.'", "heading 'Steps'",
                "StaticText 'Open menu'", "link 'Settings'", "button 'Copy Permalink'",
                "StaticText 'Other article'"]
        article, = _articles([("A", "a", "", rows, set()), ("B", "b", "", rows, set())])
        self.assertEqual(article[0], "A")
        self.assertIn("Open menu\nlink 'Settings'", article[1])
        self.assertNotIn("Other article", article[1])
        self.assertFalse(_articles(self.idx.states))

    def test_frozen_graph_reuse_and_history_integrity(self):
        import json
        import tempfile
        from pathlib import Path
        from freeze_graphs import freeze

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "m1/histories/0123456789abcdefabcd.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text("\n".join(map(json.dumps, self.history)), encoding="utf8")
            with patch("mlg.methods.longmem_graph.PROCESSED_DIR", root):
                with patch("freeze_graphs.model_records", return_value=self.records):
                    freeze(source, root / "graphs")
                with patch("freeze_graphs.model_records", side_effect=AssertionError):
                    freeze(source, root / "graphs")
                source.write_text(source.read_text().replace("Filters", "Search"), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    freeze(source, root / "graphs")

    def test_compact_budget_and_order(self):
        self.assertEqual(intent("What is the logical order of modules?"), "workflow")
        self.assertEqual(intent("What appears?\nA. The protocol\nB. Home"), "transition")
        for q in ("What appears after clicking Filters?", "How do I use Filters?", "Filters"):
            for cap in (240, 900):
                blocks = self.focused.retrieve(q, cap)
                text = "\n\n".join(blocks.values())
                self.assertIn("Filters", text)
                self.assertLessEqual(len(token_encoder().encode_ordinary(text)), cap)
            self.assertFalse(self.focused.retrieve(q, 1))
        self.assertFalse(self.focused.retrieve("unmatchedword"))
        text = "\n".join(self.focused.retrieve("How do I use Filters?", 900).values())
        self.assertLess(text.index("0 | NONE"), text.index("1 | click"))

    def test_compact_labels_and_boundary(self):
        rows = ["button 'Apply'", "StaticText 'Apply'", "checkbox 'VIP', checked"]
        self.assertEqual(_lines(rows, set(rows[2:])), [(rows[0], False), (rows[2], True)])
        self.assertIn("button 'Filters'", self.focused.headers[1])
        self.assertNotIn("button 'Apply'", self.focused.headers[-1])
        method = METHODS["ours_focused"](fake_llm=True)
        method._index = Mock(return_value=self.focused)
        method.chat_json = Mock(return_value={"answer": "Recent"})
        ep = Episode.from_dict(dict(history=self.history, query="What appears after Filters?",
                                    answers=["SECRET"], metadata={"memory_category": "SECRET"}))
        self.assertEqual(method.predict(ep).metadata["retrieval_route"], "transition")
        self.assertNotIn("SECRET", str(method.chat_json.call_args))

    def test_route_uses_stem(self):
        self.assertEqual(route('Where is "Previous"?\nA. After save\nB. Steps'), "fact")
        self.assertEqual(route("What appears after clicking Filters?"), "transition")
        self.assertEqual(route("How many clicks are needed after opening Filters?"), "workflow")

    def test_hybrid_context(self):
        q = "After clicking Filters, what appears?"
        self.assertEqual(self.idx.retrieve(q), self.hybrid.retrieve(q))
        for question in ["Filters Recent", "How do I use Filters?"]:
            blocks = self.hybrid.retrieve(question, 900)
            text = "\n\n".join(blocks.values())
            self.assertIn("Filters", text)
            self.assertLessEqual(len(token_encoder().encode_ordinary(text)), 900)
            self.assertFalse(self.hybrid.retrieve(question, 1))
        self.assertLess(text.index("0 | NONE"), text.index("1 | click"))

    def test_hybrid_ignores_labels(self):
        method = METHODS["ours_hybrid"](fake_llm=True)
        method._index = Mock(return_value=self.hybrid)
        method.chat_json = Mock(return_value={"answer": "True"})
        episode = Episode.from_dict(dict(history=self.history, query="Filters Recent"))
        for label in ("procedure", "dynamic-environment"):
            episode.metadata = {"memory_category": label, "eval_function": "SECRET"}
            self.assertEqual(method.predict(episode).metadata["retrieval_route"], "fact")
        method._index.assert_called_once()
        self.assertEqual(*method.chat_json.call_args_list)
        self.assertNotIn("SECRET", str(method.chat_json.call_args))

    def test_previous_control_and_boundary(self):
        _, updated, first = self.idx.states
        self.assertIn("Action target: button 'Filters'", updated[2])
        self.assertNotIn("textbox 'Search'", updated[4])
        self.assertIn("menuitem 'Recent'", updated[4])
        self.assertNotIn("Action target:", first[2])
        self.assertIn("textbox 'Search'", first[4])

    def test_budget_and_order(self):
        evidence = self.idx.retrieve("Filters Recent", cap=300)
        self.assertEqual(evidence, self.idx.retrieve("Filters Recent", cap=300))
        text = "\n\n".join(evidence.values())
        self.assertLessEqual(len(token_encoder().encode_ordinary(text)), 300)
        self.assertLess(text.index("button 'Apply'"), text.index("menuitem 'Recent'"))
        self.assertFalse(self.idx.retrieve("unmatchedword"))
        self.assertFalse(self.idx.retrieve("Filters", cap=1))

    def test_no_oracle_and_reuse(self):
        ep = Episode.from_dict(dict(history=self.history, query="Recent", answers=["SECRET"],
                                    metadata={"eval_function": "SECRET"}))
        method = METHODS["ours_transition"](fake_llm=True)
        method.chat_json = Mock(return_value={"answer": "True"})
        self.assertEqual(method.predict(ep).answer, "True")
        self.assertNotIn("SECRET", str(method.chat_json.call_args))
        method.chat_json.return_value = {"_error": "unavailable"}
        second = method.predict(ep)
        self.assertEqual(second.memory_build_time_ms, 0)
        self.assertEqual(second.status, "failed")


if __name__ == "__main__":
    unittest.main()
