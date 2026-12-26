"""Tests for LoCoMo precision. No language models or reference answers are used."""
import unittest
from unittest.mock import patch

from test_locomo import episode, extraction
from mlg.methods.locomo_taskgraph import (
    build_locomo_event_graph, normalize_locomo_graph_events, render_locomo_target_context,
    selected_locomo_events,
)


class PrecisionTest(unittest.TestCase):
    def setUp(self):
        guard = patch("socket.socket.connect", side_effect=AssertionError("network disabled"))
        guard.start()
        self.addCleanup(guard.stop)

    def test_date_requires_a_literal_span_in_speech(self):
        payload = episode().method_input()
        msg = payload["history"][2]
        msg["metadata"]["session_date"] = "9:00 am on 1 March, 2024"
        msg["content"] = "I visited yesterday, and on May 26.\n[Image caption: 2 March 2024]"
        raw = extraction()
        for date in ("2 March 2024", "2024", "29 February 2024", "yesterday", "May 2", "1 March"):
            raw["events"][2]["date"] = date
            self.assertEqual(normalize_locomo_graph_events(raw, payload)[-1]["date"], "")
        raw["events"][2]["date"] = "May 26"
        self.assertEqual(normalize_locomo_graph_events(raw, payload)[-1]["date"], "May 26")

    def test_implicit_positions_and_actor(self):
        a, b, c = extraction()["events"]
        raw = {"events": [dict(event=e["event"], evidence_turns=e["evidence_turns"]) for e in (a,b,c)]}
        raw["events"][2]["depends_on"] = [1, 3]
        raw["events"].append({"event":"Jo reminded Eve about the fair.", "evidence_turns":[1]})
        events = normalize_locomo_graph_events(raw, episode().method_input())
        self.assertEqual([e["speaker"] for e in events], ["Eve","Jo","Eve"])
        self.assertEqual(events[-1]["depends_on"], ["1"])

    def test_other_actor_cannot_inherit_a_valid_self_citation(self):
        raw = extraction()
        raw["events"][0]["event"] = "Jo bought a bike."
        valid = normalize_locomo_graph_events(raw, episode().method_input())
        self.assertEqual([e["source_id"] for e in valid], ["y", "z"])
        self.assertEqual(valid[-1]["depends_on"], [])

    def test_full_actor_name_and_caption_only_turn(self):
        payload = episode().method_input()
        payload["history"][1]["metadata"]["speaker"] = "Eve Brown"
        payload["history"][2]["content"] = "[Image caption: A fair]"
        raw = {"events": [
            {"event": "Eve Brown bought a bike.", "evidence_turns": [1]},
            {"event": "Eve attended the fair.", "evidence_turns": [3]},
            {"event": "Eve Brown bought a bike.", "evidence_turns": [1, 2]},
        ]}
        events = normalize_locomo_graph_events(raw, payload)
        self.assertEqual([e["speaker"] for e in events], ["Eve Brown"])
        self.assertEqual(events[0]["evidence_turns"][0], 2)

    def test_clipped_context_has_no_dangling_dependencies(self):
        payload = episode().method_input()
        events = [{"event": f"Eve entered race {i}.", "evidence_turns": [1],
                   "depends_on": list(range(1, i))} for i in range(1, 32)]
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events({"events":events}, payload))
        for budget in (0, 50, 120, 512):
            context, info = render_locomo_target_context(graph, "Eve", max_tokens=budget)
            self.assertLessEqual(info["packed_tokens_estimate"], budget)
            for line in context.splitlines():
                if " <-" in line:
                    self.assertTrue(set(line.split(" <-")[1].split(",")) <= info["event_nodes"].keys())

    def test_wrong_date_does_not_remove_true_claim(self):
        raw = extraction()
        raw["events"][2]["date"] = "7 May"
        payload = episode().method_input()
        events = normalize_locomo_graph_events(raw, payload)
        self.assertEqual(events[-1]["date"], "")
        graph = build_locomo_event_graph(payload, events)
        text, info = render_locomo_target_context(graph, "Eve")
        self.assertIn("reported 7 May", text)
        raw = {"events":[[2, "Eve attended the fair."]]}
        self.assertEqual(selected_locomo_events(graph, info, raw)[0], "- Eve attended the fair.")

    def test_reader_must_identify_an_event_and_its_actor(self):
        payload = episode().method_input()
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events(extraction(), payload))
        _, info = render_locomo_target_context(graph, "Eve")
        selection = {"events":[[1,"Jo bought a bike."], [2,"Eve attended the fair."],
                               [2,"Eve left."], [4,"Eve invited Jo."]], "answer":"unrelated invented claim"}
        answer, _, meta = selected_locomo_events(graph, info, selection)
        self.assertEqual(answer, "- Eve attended the fair.")
        self.assertEqual(meta["selected_event_ids"], [2])

    def test_no_orphan_claims_on_overflow(self):
        payload = episode().method_input()
        raw = extraction()
        raw["events"][0]["event"] += " Repeated detail." * 100
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events(raw, payload))
        text, info = render_locomo_target_context(graph, "Eve", max_tokens=80)
        self.assertNotIn("plans to attend", text)
        self.assertNotIn("<-1", text)
        self.assertIn("Eve attended the fair.", text)
        self.assertEqual(info["event_turns"], {"2": [3]})
        self.assertTrue(info["truncated"])
        self.assertFalse(selected_locomo_events(graph, info, {"events":[[1,"Eve acted."]]})[0])

    def test_shared_evidence_loaded_only_after_selection(self):
        payload = episode().method_input()
        raw = extraction()
        raw["events"][0]["evidence_turns"] = [1,2]
        raw["events"].append(dict(raw["events"][0], id="w", event="Eve has a flyer."))
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events(raw,payload))
        text, info = render_locomo_target_context(graph,"Eve")
        self.assertNotIn("I plan to attend", text)
        self.assertEqual(info["event_turns"]["1"], [1])
        self.assertEqual(info["event_turns"]["3"], [1])
        self.assertNotIn("bike",text)
        _, quotes, _ = selected_locomo_events(graph,info,{"events":[[1,"Eve plans to go."],[3,"Eve has a flyer."]]})
        self.assertEqual(quotes,[payload["history"][0]["content"]])

    def test_late_details_remain_context_without_becoming_headlines(self):
        payload = episode().method_input()
        msg = payload["history"][0]
        payload["history"] = [dict(msg, turn_index=i) for i in range(1, 9)]
        items = [{"event":f"Eve reported event {i}.","evidence_turns":[i]} for i in [3,4,8]]
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events({"events": items}, payload))
        context, info = render_locomo_target_context(graph, "Eve")
        self.assertIn("event 8.", context)
        self.assertEqual(info["anchor_ids"], ["1"])
        raw = {"events":[[1,items[0]["event"]],[2,items[1]["event"]],[3,items[2]["event"]]]}
        answer, _, trace = selected_locomo_events(graph, info, raw)
        self.assertEqual(answer, "- Eve reported event 3.")
        self.assertEqual(trace["selected_evidence_turns"], [3])

    def test_speaker_only_active_late_still_has_a_timeline(self):
        payload = episode().method_input()
        msg = payload["history"][0]
        payload["history"] = [dict(msg, turn_index=i) for i in range(1, 9)]
        items = [{"event":"Eve visited the fair.","evidence_turns":[8]}]
        graph = build_locomo_event_graph(payload, normalize_locomo_graph_events({"events":items}, payload))
        _, info = render_locomo_target_context(graph, "Eve")
        self.assertEqual(info["anchor_ids"], ["1"])
