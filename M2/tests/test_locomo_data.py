"""Exercise the real LoCoMo data path locally with scripted model responses."""
import json
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mlg.config import RuntimeConfig
from mlg.methods.base import token_count
from mlg.methods.locomo_taskgraph import locomo_graph_build_context
from mlg.methods.ours import OursFullMethod
from mlg.schemas import Episode

DATA = ROOT / "data/processed/m2/episodes.jsonl"


@unittest.skipUnless(DATA.is_file(), "Prepare the public LoCoMo data first")
class TranscriptTest(unittest.TestCase):
    @patch("socket.socket.connect", side_effect=AssertionError("network access"))
    def test_all_conversations(self, _offline):
        pairs = defaultdict(list)
        with DATA.open(encoding="utf-8") as handle:
            for line in handle:
                episode = Episode.from_dict(json.loads(line))
                pairs[episode.metadata["parent_episode_id"]].append(episode)
        self.assertEqual(len(pairs), 10)
        method = OursFullMethod(runtime=RuntimeConfig(api_key="offline-test", embedding_api_key="",
                                                       graph_cache_enabled=False))
        total = 0
        for pair in pairs.values():
            self.assertEqual(len(pair), 2)
            one, two = [item.method_input() for item in pair]
            self.assertEqual(one["history"], two["history"])
            text, packing = locomo_graph_build_context({"history": one["history"]}, max_tokens=80000)
            self.assertFalse(packing["truncated"])
            self.assertEqual(token_count(text), packing["packed_tokens_estimate"])
            candidates = {}
            for msg in one["history"]:
                total += 1
                speaker = msg["metadata"]["speaker"]
                index = msg["metadata"]["session_id"], speaker
                body = msg["content"].split("\n", 1)[-1]
                self.assertIn(body.strip(), text)
                # One genuine turn per session and speaker is a controlled fixture,
                # never a prediction or an estimate of summarization quality.
                candidates.setdefault(index, {"event": f"{speaker} said {body}",
                                               "evidence_turns": [msg["turn_index"]]})
            events = list(candidates.values())
            calls = []

            def scripted(system, prompt, *, phase="reader_generation", **kwargs):
                self.assertNotIn("HIDDEN_REFERENCE", prompt + system)
                calls.append(phase)
                if phase == "memory_build":
                    self.assertEqual(kwargs["max_tokens"], 16384)
                    self.assertNotIn("QUERY_ONLY", prompt)
                    self.assertIn(text, prompt)
                    return {"events": events}
                self.assertIn("QUERY_ONLY", prompt)
                person = row.metadata["target_speaker"]
                source = next(event for event in events if event["event"].startswith(person + " "))
                return {"events": [[1, source["event"]]]}

            with patch.object(method, "chat_json", side_effect=scripted):
                for row in pair:
                    row.answers = ["HIDDEN_REFERENCE"]
                    row.metadata["gold_events"] = [{"fact":"HIDDEN_REFERENCE"}]
                    row.query = "QUERY_ONLY " + row.query
                    prediction = method.predict(row)
                    self.assertEqual(prediction.status, "ok")
                    self.assertEqual(prediction.metadata["selected_event_count"], 1)
                    self.assertFalse(prediction.metadata["context_packing"]["truncated"])
                    turn, = prediction.metadata["selected_evidence_turns"]
                    source = next(m for m in row.history if m.turn_index == turn)
                    self.assertEqual(source.metadata["speaker"], row.metadata["target_speaker"])
                    self.assertEqual(prediction.evidence, [source.content])
            self.assertEqual(calls, ["memory_build", "reader_generation", "reader_generation"])
        self.assertEqual(total, 5882)
        self.assertEqual(method._graph_build_count, 10)
