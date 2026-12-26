"""Network-free LoCoMo regression tests. No synthetic scores enter evaluation."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mlg.config import RuntimeConfig
from mlg.methods.base import token_count
from mlg.methods.locomo_taskgraph import (
    build_locomo_event_graph, locomo_graph_build_context, normalize_locomo_graph_events,
    render_locomo_target_context, selected_locomo_events,
)
from mlg.methods.ours import OursFullMethod
from mlg.schemas import Episode, Message


def episode(person="Eve"):
    messages = [
        Message("user", "I plan to attend the fair.\n[Image caption: a flyer]", 1,
                {"session_id": "session_1", "session_date": "1 May", "speaker": "Eve"}),
        Message("assistant", "I bought a bike.", 2,
                {"session_id": "session_1", "session_date": "1 May", "speaker": "Jo"}),
        Message("user", "I went to the fair on May 6.", 3,
                {"session_id": "session_2", "session_date": "7 May", "speaker": "Eve"}),
    ]
    return Episode("unit", "LoCoMo", "test", messages, "Summarize " + person,
                   answers=["NOT_VISIBLE"], metadata={"task_type": "locomo_event_summarization",
                   "target_speaker": person, "gold_events": [{"fact": "NOT_VISIBLE"}]})


def extraction():
    return {"events": [
        {"speaker": "eve", "id": "x", "event": "Eve plans to attend the fair.", "evidence_turns": [1]},
        {"speaker": "Jo", "id": "y", "event": "Jo bought a bike.", "evidence_turns": [2]},
        {"speaker": "Eve", "id": "z", "event": "Eve attended the fair.", "date": "May 6",
         "evidence_turns": ["T3"], "depends_on": ["x"]},
    ]}


class LoCoMoTest(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("external connection"))
        guard.start()
        self.addCleanup(guard.stop)
        self.payload = episode().method_input()
        self.events = normalize_locomo_graph_events(extraction(), self.payload)
        self.graph = build_locomo_event_graph(self.payload, self.events)

    def test_compact_session_and_lossless_limit(self):
        context, info = locomo_graph_build_context(self.payload, max_tokens=200)
        self.assertEqual(context.count("1 May"), 1)
        self.assertIn("[Image caption: a flyer]", context)
        self.assertNotIn("NOT_VISIBLE", context)
        self.assertEqual(info["packed_items"], 3)
        self.assertEqual(context, locomo_graph_build_context(episode("Jo").method_input(), max_tokens=200)[0])
        cut, stats = locomo_graph_build_context(self.payload, max_tokens=token_count(context)-1)
        self.assertEqual(cut, "")
        self.assertTrue(stats["truncated"])

    def test_attribution_and_turn_ids(self):
        raw = extraction()
        for bad in ([], [2], [99], ["T0"], [1.5], [True], "1"):
            raw["events"][0]["evidence_turns"] = bad
            self.assertEqual(len(normalize_locomo_graph_events(raw, self.payload)), 2)
        raw["events"][0]["evidence_turns"] = [2, 1, 1]
        self.assertEqual(normalize_locomo_graph_events(raw, self.payload)[0]["evidence_turns"], [1, 2])

    def test_duplicate_alias_and_forward_dependencies(self):
        a, b, c = extraction()["events"]
        a["depends_on"] = ["x", "z", "phantom"]
        alias = dict(a, id="duplicate", event=a["event"].upper().rstrip("."))
        c["depends_on"] = ["x", "duplicate", "z"]
        records = normalize_locomo_graph_events({"events": [a, alias, b, c]}, self.payload)
        self.assertEqual(records, self.events)
        self.assertEqual(records[0]["depends_on"], [])
        self.assertEqual(records[-1]["depends_on"], ["x"])

    def test_grounded_selection(self):
        context, info = render_locomo_target_context(self.graph, "EVE")
        self.assertIn("reported 1 May", context)
        self.assertIn("<-1", context)
        self.assertNotIn("bike", context)
        first, last = self.events[0]["event"], self.events[-1]["event"]
        selection = {"events":[[1,first], ["2",last], [1,first], [99,first], "bad"]}
        answer, evidence, log = selected_locomo_events(self.graph, info, selection)
        self.assertEqual(answer, "- Eve plans to attend the fair.\n- Eve attended the fair.")
        self.assertEqual(len(evidence), 2)
        self.assertEqual(log["selected_evidence_turns"], [1, 3])
        self.assertEqual(log["selected_event_count"], 2)
        for bad in (dict(selection, _finish_reason="length"), {"answer": "injected"},
                    {"events": [[42,first]]}, {"events":[[1,"Jo went to the fair."]]}):
            self.assertFalse(selected_locomo_events(self.graph, info, bad)[0])

    @staticmethod
    def method(cache):
        return OursFullMethod(runtime=RuntimeConfig(api_key="offline-test", embedding_api_key="",
                                                    graph_cache_dir=cache, graph_cache_enabled=True))

    def test_same_graph_different_targets_and_disk_hit(self):
        with TemporaryDirectory() as d:
            method = self.method(d)
            with patch.object(method, "chat_json", side_effect=[
                extraction(), {"events": [[1,self.events[0]["event"]], [2,self.events[2]["event"]]]},
                {"events": [[1,self.events[1]["event"]]]},
            ]) as call:
                a, b = method.predict(episode()), method.predict(episode("Jo"))
                self.assertEqual(call.call_count, 3)
                system, request = call.call_args_list[0].args
                self.assertNotIn("Summarize", system + request)
                self.assertNotIn("NOT_VISIBLE", str(call.call_args_list))
                self.assertEqual(call.call_args_list[0].kwargs["max_tokens"], 16_384)
                self.assertEqual(a.status, "ok")
                self.assertNotIn("Jo", a.answer)
                self.assertEqual(b.answer, "- Jo bought a bike.")
                self.assertEqual(b.metadata["graph_cache_status"], "memory_hit")
                self.assertEqual(method._graph_build_count, 1)
            another = self.method(d)
            with patch.object(another, "chat_json", return_value={"events":[[1,self.events[0]["event"]]]}) as call:
                self.assertEqual(another.predict(episode()).metadata["graph_cache_status"], "hit")
                self.assertEqual(call.call_count, 1)

    def test_profile_changes_and_failed_build_retries(self):
        with TemporaryDirectory() as d:
            method = self.method(d)
            truncated = dict(extraction(), _finish_reason="length")
            final = {"events":[[2,self.events[-1]["event"]]]}
            with patch.object(method, "chat_json", side_effect=[truncated, extraction(), final]):
                failed = method.predict(episode())
                self.assertEqual(failed.failure_stage, "memory_build")
                self.assertFalse(list(Path(d).iterdir()))
                self.assertEqual(method.predict(episode()).status, "ok")
                self.assertEqual(method._graph_build_count, 2)
            method.model = "other-model"
            with patch.object(method, "chat_json", side_effect=[extraction(), final]):
                self.assertEqual(method.predict(episode()).metadata["graph_cache_status"], "built")
            self.assertEqual(len(list(Path(d).glob("*.json"))), 2)
            smoke = OursFullMethod(fake_llm=True, runtime=method.runtime)
            self.assertEqual(smoke.predict(episode()).metadata["graph_cache_status"], "smoke")
            self.assertEqual(len(list(Path(d).glob("*.json"))), 2)

    def test_full_horizon_and_hard_cap(self):
        # More than 160 distinct events: cover the end without slicing through a sentence.
        raw = {"events": [dict(extraction()["events"][0], id=str(i), event=f"Eve ran race {i}.")
                          for i in range(200)]}
        events = normalize_locomo_graph_events(raw, self.payload)
        self.assertEqual(len(events), 200)
        graph = build_locomo_event_graph(self.payload, events)
        for budget in (0, 6, 120, 16384):
            context, info = render_locomo_target_context(graph, "Eve", max_tokens=budget)
            self.assertLessEqual(token_count(context), budget)
            self.assertEqual(info["packed_tokens_estimate"], token_count(context))
            if budget == 120:
                self.assertIn("Eve ran race 0.", context)
                self.assertIn("Eve ran race 199.", context)
                self.assertTrue(info["truncated"])
                self.assertEqual(info["packed_events"], context.count("Eve ran race"))
            if budget == 16384:
                self.assertEqual(info["packed_events"], 200)

    def test_missing_target_and_untrusted_reader_response(self):
        self.assertFalse(render_locomo_target_context(self.graph, "Absent")[0])
        with TemporaryDirectory() as d:
            method = self.method(d)
            with patch.object(method, "chat_json", side_effect=[extraction(), {"events": [[44,"Eve attended."]]}]):
                rejected = method.predict(episode())
                self.assertFalse(rejected.answer)
                self.assertEqual(rejected.failure_stage, "reader_generation")
                self.assertEqual(rejected.metadata["selected_event_count"], 0)
