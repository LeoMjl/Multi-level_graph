import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'methods/B1/src'
sys.path.insert(0, str(SOURCE))
from mlg.m5 import memory


@pytest.mark.parametrize('text', [
    '', '普通中文正文与 English 123。',
    '前文<|endoftext|>后文', '<|endofprompt|>',
])
def test_counts_strings_as_ordinary_text(text):
    encoder = memory._encoder()
    assert memory.count_tokens(text) == len(encoder.encode_ordinary(text))
    if not any(marker in text for marker in encoder.special_tokens_set):
        assert memory.count_tokens(text) == len(encoder.encode(text))


@pytest.mark.parametrize('keep_end', [False, True])
def test_truncation_retains_original_policy(keep_end):
    text = '开头<|endoftext|>中间正文<|endofprompt|>结尾'
    encoder = memory._encoder()
    tokens = encoder.encode_ordinary(text)
    expected = tokens[-8:] if keep_end else tokens[:8]
    assert memory.truncate_tokens(text, 8, keep_end=keep_end) == encoder.decode(expected)
    assert memory.truncate_tokens(text, len(tokens), keep_end=keep_end) == text
    assert memory.truncate_tokens(text, 0, keep_end=keep_end) == ''
