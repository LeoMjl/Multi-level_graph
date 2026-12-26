"""Exercise each baseline in a fresh process, with no model calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


M5_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = Path(os.environ.get(
    "M5_TEST_ARTIFACT_ROOT",
    tempfile.gettempdir(),
))
CONDITIONS = {
    "B0": "current_only", "B1": "recency_window", "B2": "running_summary",
    "B3": "flat_vector_rag", "B4": "hierarchical_summary",
}


def expect_protocol_error(operation, error_type):
    try:
        operation()
    except error_type:
        return
    raise AssertionError("Expected CollaborationProtocolError")


class BaselineProtocolTests(unittest.TestCase):
    def test_all_method_snapshots(self):
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        for baseline in CONDITIONS:
            with self.subTest(baseline=baseline):
                environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
                result = subprocess.run(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", baseline],
                    env=environment, text=True, capture_output=True, timeout=90,
                    encoding="utf-8", errors="replace",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                print(result.stdout.strip())


def worker(baseline):
    sys.path.insert(0, str(M5_ROOT / "methods" / baseline / "src"))
    from mlg.m5.collab_baseline import CollaborationBaselineRun
    from mlg.m5.collab_state import CollaborationProtocolError
    from mlg.m5.io import atomic_write_json, atomic_write_text, read_json

    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f"protocol-{baseline}-", dir=ARTIFACT_ROOT))
    dataset = work / "dataset"
    atomic_write_json(dataset / "global_task.json", {"total_chapters": 320})
    atomic_write_text(dataset / "story_bible.md", "公开测试设定")
    prompts = [{
        "chapter_id": number, "volume_id": (number - 1) // 40 + 1,
        "title": f"CURRENT_{number:03d}", "chapter_goal": "完成本章公开事件",
        "must_include": [], "must_avoid": [], "target_chars": 2500,
    } for number in range(1, 321)]
    atomic_write_text(dataset / "prompts" / "chapters_001_320.jsonl", "\n".join(
        json.dumps(prompt, ensure_ascii=False) for prompt in prompts
    ))
    config = dict(
        m5_root=dataset, run_dir=work / "runtime", text_dir=work / "texts",
        condition=CONDITIONS[baseline], model="gpt-5.6-luna",
        reasoning_effort="medium", token_budget=12000, max_retries=5,
    )
    if baseline in {"B3", "B4"}:
        config["fake_embeddings"] = baseline == "B3"
    run = CollaborationBaselineRun(**config)
    end = 41 if baseline == "B4" else 2
    for chapter_id in range(1, end + 1):
        expect_protocol_error(lambda: run.prepare(chapter_id + 1), CollaborationProtocolError)
        packet_path = run.prepare(chapter_id)
        packet = read_json(packet_path)
        import re
        markers = re.findall(r"CURRENT_(\d{3})", packet["system"] + packet["user"])
        assert markers and set(markers) == {f"{chapter_id:03d}"}, markers
        selected = packet["memory_audit"]["selected_chapters"]
        assert all(1 <= item < chapter_id for item in selected), selected
        if baseline == "B0":
            assert not selected and "PAST_" not in packet["user"]
        elif chapter_id > 1:
            assert selected and "PAST_" in packet["user"]
        if baseline == "B4" and chapter_id == 41:
            audit = packet["memory_audit"]
            assert selected == list(range(1, 41))
            assert audit["recent_summary_ids"] == list(range(33, 41))
            assert set(audit["volume_coverage"]) == {"1"}
            assert "PAST_VOLUME_1_THROUGH_40" in packet["user"]
        # Resume in the prepared transaction; no completed text is regenerated.
        run = CollaborationBaselineRun(**config)
        source = work / "submitted.md"
        atomic_write_text(source, "短")
        expect_protocol_error(
            lambda: run.submit_chapter(chapter_id, source, []), CollaborationProtocolError,
        )
        atomic_write_text(source, f"PAST_{chapter_id:03d}\n" + "水" * 2200)
        request_path = run.submit_chapter(chapter_id, source, [])
        if request_path is not None:
            request = read_json(request_path)
            assert "CURRENT_" not in request["user"]
            # Resume while awaiting memory; malformed payloads must not commit.
            run = CollaborationBaselineRun(**config)
            invalid = [{}, {"summary": None}, {"summary": 7}]
            if baseline == "B4":
                invalid += [
                    {"chapter_summary": None, "volume_summary": "ok"},
                    {"chapter_summary": "ok", "volume_summary": None},
                    {"chapter_summary": "ok"},
                ]
            summary_path = work / "submitted_summary.json"
            for payload in invalid:
                atomic_write_json(summary_path, payload)
                expect_protocol_error(
                    lambda: run.submit_summary(chapter_id, summary_path, []),
                    CollaborationProtocolError,
                )
                assert run.state["last_completed"] == chapter_id - 1
            volume_id = (chapter_id - 1) // 40 + 1
            payload = ({
                "chapter_summary": f"PAST_CHAPTER_{chapter_id}",
                "volume_summary": f"PAST_VOLUME_{volume_id}_THROUGH_{chapter_id}",
            } if baseline == "B4" else {"summary": f"PAST_SUMMARY_{chapter_id}"})
            atomic_write_json(summary_path, payload)
            run.submit_summary(chapter_id, summary_path, [])
        assert run.state["last_completed"] == chapter_id and run.state["stage"] == "idle"
        record = read_json(run.run_dir / "records" / f"chapter_{chapter_id:03d}.json")
        chapter_path = Path(record["chapter_text"])
        assert chapter_path.is_absolute() and chapter_path.is_relative_to(run.text_dir)
        assert chapter_path.is_file() and not (run.run_dir / "chapters").exists()
        assert record["writer_input"] == f"inputs/chapter_{chapter_id:03d}.json"
    run = CollaborationBaselineRun(**config)
    assert run.state["last_completed"] == end
    for key, value in (
        ("model", "different-model"), ("reasoning_effort", "high"),
        ("token_budget", 11000), ("max_retries", 2), ("text_dir", work / "other-texts"),
    ):
        expect_protocol_error(
            lambda: CollaborationBaselineRun(**{**config, key: value}), CollaborationProtocolError,
        )
    print(json.dumps({"baseline": baseline, "chapters": end, "passed": True,
                      "artifacts": str(work)}, ensure_ascii=True))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        unittest.main()
