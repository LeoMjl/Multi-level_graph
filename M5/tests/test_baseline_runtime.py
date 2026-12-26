import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'methods/B0/src'))
from mlg.m5.baseline_runtime import validated_generation, valid_memory_payload, exclusive_run
from mlg.m5.codex_cli_writer import CodexCliInvocationError
from mlg.m5.collab_state import CollaborationProtocolError
from mlg.m5.io import atomic_write_text


class Writer:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        text = next(self.outputs)
        if isinstance(text, Exception):
            raise text
        atomic_write_text(kwargs['output_path'], text)
        return text, {'attempt': kwargs['attempt'], 'purpose': kwargs['purpose'],
                      'output_sha256': hashlib.sha256(text.encode()).hexdigest()}


def invoke(tmp_path, writer, request=None, kind='writer', retries=5):
    return validated_generation(
        SimpleNamespace(run_dir=tmp_path), writer, SimpleNamespace(retries=retries), 1,
        request or {'system': '设定', 'user': '第一章'}, kind,
    )


def test_length_retries_are_durable_and_accepted_output_reused(tmp_path):
    writer = Writer(['短', '正文' * 1200])
    output, calls = invoke(tmp_path, writer)
    assert len(calls) == 2 and output.read_text(encoding='utf-8') == '正文' * 1200
    assert '上次正文为1个汉字' in writer.calls[1]['user']
    resumed = Writer([])
    assert invoke(tmp_path, resumed)[0] == output
    assert not resumed.calls
    atomic_write_text(output, '篡改')
    with pytest.raises(CollaborationProtocolError, match='changed'):
        invoke(tmp_path, resumed)


def test_retry_budget_cannot_restart_on_resume(tmp_path):
    writer = Writer(['短'] * 6)
    with pytest.raises(CollaborationProtocolError, match='after 6 attempts'):
        invoke(tmp_path, writer)
    assert len(writer.calls) == 6
    resumed = Writer([])
    with pytest.raises(CollaborationProtocolError):
        invoke(tmp_path, resumed)
    assert not resumed.calls


def test_transport_failure_uses_same_bounded_budget(tmp_path, monkeypatch):
    monkeypatch.setattr('mlg.m5.baseline_runtime.time.sleep', lambda _: None)
    error = CodexCliInvocationError('temporary failure', {'attempt': 1, 'status': 'failed'})
    writer = Writer([error, '正文' * 1200])
    _, calls = invoke(tmp_path, writer)
    assert len(calls) == 2 and calls[0]['status'] == 'failed'


def test_summary_null_and_missing_fields_retry(tmp_path):
    request = {'schema': 'm5-hierarchical-summary-request-v1', 'system': '', 'user': '正文'}
    writer = Writer(['{"chapter_summary":null,"volume_summary":null}',
                     '{"chapter_summary":"已发生","volume_summary":"本卷已发生"}'])
    _, calls = invoke(tmp_path, writer, request, 'summary')
    assert len(calls) == 2
    assert not valid_memory_payload(request, {'chapter_summary': 'a'})
    assert not valid_memory_payload({}, {'summary': None})
    assert not valid_memory_payload({}, {'summary': []})
    assert valid_memory_payload({}, {'summary': '已发生'})


def test_double_controller_is_rejected(tmp_path):
    with exclusive_run(tmp_path):
        with pytest.raises(CollaborationProtocolError, match='already owns'):
            with exclusive_run(tmp_path):
                pass
    with exclusive_run(tmp_path):
        pass
