import asyncio
import contextlib
import copy
import gc
import importlib
import json
import logging
import os
import re
import threading
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.responses import StreamingResponse

DATA_DIR = Path('/tmp/open-webui-context-compaction-tests')
STATIC_DIR = Path('/tmp/open-webui-context-compaction-static')
DATA_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)
os.environ['DATA_DIR'] = str(DATA_DIR)
os.environ['STATIC_DIR'] = str(STATIC_DIR)

compaction = importlib.import_module('open_webui.utils.context_compaction')
response_utils = importlib.import_module('open_webui.utils.response')


def test_strict_usage_uses_only_complete_input_measurements():
    accepted = [
        ({'prompt_tokens': 100}, 100),
        ({'prompt_eval_count': 100}, 100),
        ({'prompt_n': 25, 'cache_n': 75}, 100),
        (
            {
                'input_tokens': 60,
                'cache_creation_input_tokens': 15,
                'cache_read_input_tokens': 25,
            },
            100,
        ),
    ]
    for usage, expected in accepted:
        assert compaction._strict_usage_input_tokens(usage) == expected

    rejected = [
        {'prompt_n': 100},
        {'prompt_tokens': 0, 'input_tokens': 100},
        {'total_tokens': 100},
        {'input_tokens': True},
        {'input_tokens': 100, 'cache_read_input_tokens': '10'},
    ]
    for usage in rejected:
        assert compaction._strict_usage_input_tokens(usage) is None


_CACHED_USAGE_SHAPES = [
    (
        {
            'prompt_tokens': 49_121,
            'completion_tokens': 520,
            'total_tokens': 49_641,
            'cache_creation_input_tokens': 48_861,
            'cache_read_input_tokens': 0,
        },
        49_641,
    ),
    (
        {
            'prompt_tokens': 50_858,
            'completion_tokens': 6_463,
            'total_tokens': 57_321,
            'cache_creation_input_tokens': 7_540,
            'cache_read_input_tokens': 43_058,
        },
        57_321,
    ),
    (
        {
            'prompt_eval_count': 49_121,
            'eval_count': 520,
            'cache_creation_input_tokens': 48_861,
            'cache_read_input_tokens': 0,
        },
        49_641,
    ),
    (
        {
            'input_tokens': 260,
            'output_tokens': 520,
            'cache_creation_input_tokens': 48_861,
            'cache_read_input_tokens': 0,
        },
        49_641,
    ),
]


def test_usage_total_tokens_shares_prefetch_trigger_accounting():
    assert compaction._usage_total_tokens(None) is None
    assert compaction._usage_total_tokens('x') is None
    assert compaction._usage_total_tokens({'total_tokens': True}) is None
    assert compaction._usage_total_tokens({'total_tokens': 'big'}) is None
    assert compaction._usage_total_tokens({'prompt_tokens': 100, 'completion_tokens': 50, 'total_tokens': 150}) == 150
    assert (
        compaction._usage_total_tokens(
            {
                'input_tokens': 60,
                'cache_creation_input_tokens': 10,
                'cache_read_input_tokens': 5,
                'output_tokens': 10,
                'total_tokens': 70,
            }
        )
        == 85
    )
    assert (
        compaction._usage_total_tokens(
            {
                'input_tokens': 60,
                'cache_creation_input_tokens': 'bad',
                'cache_read_input_tokens': 5,
                'output_tokens': 10,
                'total_tokens': 70,
            }
        )
        == 70
    )
    for raw, expected in _CACHED_USAGE_SHAPES:
        assert compaction._usage_total_tokens(response_utils.normalize_usage(raw)) == expected


def test_compact_functions_record_pending_candidate_only(monkeypatch):
    def estimate(body, **_kwargs):
        return 60

    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    provider_state = {'config': _compaction_config(soft_trigger_ratio=0.5)}
    transient_state = {'config': _compaction_config(soft_trigger_ratio=0.5)}

    result = asyncio.run(
        _compact_request_start(
            None,
            None,
            {'messages': [{'role': 'user', 'content': 'hello'}]},
            {'chat_id': 'local:unit'},
            'model',
            {},
            provider_state,
        )
    )
    transient_result = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': [{'role': 'user', 'content': 'hello'}]},
            {'chat_id': 'local:unit'},
            'model',
            {},
            transient_state,
        )
    )

    assert result['messages'] == [{'role': 'user', 'content': 'hello'}]
    assert transient_result['messages'] == [{'role': 'user', 'content': 'hello'}]
    pending = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    assert provider_state['pending_context_usage'] == pending
    assert transient_state['pending_context_usage'] == pending
    assert 'context_usage' not in provider_state
    assert 'context_usage' not in transient_state


def test_compact_provider_updates_pending_to_selected_candidate_after(monkeypatch):
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'role': 'assistant', 'content': 'answer'},
        {'id': 'u2', 'role': 'user', 'content': 'new', compaction._BOUNDARY_KEY: True},
    ]

    async def generate_checkpoint(*_args, **_kwargs):
        return 'summary', {'historical_user_messages': []}, (history, 2), 'u2'

    async def save_checkpoint(*_args, **_kwargs):
        return True

    monkeypatch.setattr(compaction, '_generate_checkpoint', generate_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save_checkpoint)
    confirmed = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    state = {
        'active_offset': 0,
        'checkpoint_messages': history,
        'checkpoint_history': (history, 2),
        'config': _compaction_config(soft_trigger_ratio=0.5),
        'context_usage': dict(confirmed),
    }

    compacted = asyncio.run(
        _compact_request_start(
            None,
            None,
            {'messages': history},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert compacted['messages'][0]['content'].startswith('<auto_compaction_context>')
    assert state['pending_context_usage'] == {
        'tokens': 20,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    assert state['context_usage'] == confirmed


def test_transient_compact_updates_pending_to_selected_candidate_after(monkeypatch):
    async def generate_summary(*_args, **_kwargs):
        return 'BOUNDARY'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)
    confirmed = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    state = {
        'config': _compaction_config(soft_trigger_ratio=0.5),
        'context_usage': dict(confirmed),
    }
    messages = [
        {'role': 'user', 'content': 'old question'},
        {'role': 'assistant', 'content': 'old answer'},
        {'role': 'user', 'content': 'new question'},
    ]

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert _summary_content_of(compacted['messages']) is state['summary_message_content']
    assert state['pending_context_usage'] == {
        'tokens': 20,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    assert state['context_usage'] == confirmed


def test_compact_functions_emit_no_numeric_notifications(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    events = []

    async def emitter(event):
        events.append(event['data'])

    async def get_event_emitter(_metadata):
        return emitter

    def estimate(body, **_kwargs):
        return 40

    monkeypatch.setattr(socket_main, 'get_event_emitter', get_event_emitter)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    state = {'config': _compaction_config()}
    messages = [{'role': 'user', 'content': 'hello'}]

    asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            'model',
            {},
            state,
        )
    )

    assert events == []
    assert state['pending_context_usage']['tokens'] == 40


def test_transient_blocking_compaction_events_carry_no_snapshot(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    events = []

    async def emitter(event):
        events.append(event['data'])

    async def get_event_emitter(_metadata):
        return emitter

    async def generate_summary(*_args, **_kwargs):
        return 'BOUNDARY'

    monkeypatch.setattr(socket_main, 'get_event_emitter', get_event_emitter)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)
    confirmed = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }
    state = {'config': _compaction_config(), 'context_usage': dict(confirmed)}
    messages = [
        {'role': 'user', 'content': 'old question'},
        {'role': 'assistant', 'content': 'old answer'},
        {'role': 'user', 'content': 'new question'},
    ]

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            'model',
            {},
            state,
        )
    )

    assert _summary_content_of(compacted['messages']) is state['summary_message_content']
    assert [event['description'] for event in events] == ['Compacting context', 'Context compacted']
    assert all('context_usage' not in event for event in events)
    assert state['pending_context_usage'] == {
        'tokens': 20,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
    }
    assert state['context_usage'] == confirmed


def test_provider_replay_never_carries_context_usage():
    middleware = importlib.import_module('open_webui.utils.middleware')
    assert 'context_usage' not in middleware.MESSAGE_REPLAY_KEYS
    assert 'pending_context_usage' not in middleware.MESSAGE_REPLAY_KEYS


def test_response_usage_replaces_tokens_and_keeps_thresholds():
    state = {
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': 50,
            'source': 'estimated',
        }
    }
    updated = compaction.apply_response_usage_to_context_usage(
        state, {'prompt_tokens': 70, 'completion_tokens': 10, 'total_tokens': 80}
    )
    assert updated == {
        'tokens': 80,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    assert state['context_usage'] == updated
    assert state['context_usage'] is updated

    assert compaction.apply_response_usage_to_context_usage(state, None) is None
    assert compaction.apply_response_usage_to_context_usage(state, {}) is None
    assert compaction.apply_response_usage_to_context_usage(state, {'total_tokens': 'n/a'}) is None
    assert state['context_usage']['tokens'] == 80

    empty_state: dict = {}
    created = compaction.apply_response_usage_to_context_usage(
        empty_state,
        {
            'input_tokens': 60,
            'cache_creation_input_tokens': 10,
            'cache_read_input_tokens': 5,
            'output_tokens': 10,
            'total_tokens': 70,
        },
    )
    assert created == {
        'tokens': 85,
        'threshold': None,
        'soft_threshold': None,
        'source': 'usage',
    }
    assert empty_state['context_usage'] == created


def test_provider_estimate_uses_exact_input_anchor_plus_new_suffix():
    marker = compaction.CONTEXT_COMPACTION_USAGE_ANCHOR_KEY
    body = {
        'messages': [
            {'role': 'user', 'content': 'already measured ' * 10_000},
            {'role': 'assistant', 'content': 'previous', marker: 1_000},
            {'role': 'user', 'content': 'new input'},
        ],
        'tools': [{'type': 'function', 'function': {'name': 'lookup'}}],
    }
    suffix = compaction.estimate_body_tokens(
        {
            'messages': body['messages'][1:],
        }
    )

    assert compaction.estimate_provider_tokens(body) == 1_000 + suffix - 3


@pytest.mark.parametrize('tool_round', [False, True])
def test_reply_usage_anchors_the_estimate_only_when_it_measured_one_model_call(monkeypatch, tool_round):
    middleware = importlib.import_module('open_webui.utils.middleware')
    tool_items = [
        {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}', 'status': 'completed'},
        {
            'type': 'function_call_output',
            'call_id': 'call-1',
            'output': [{'type': 'input_text', 'text': 'tool output ' * 2_000}],
            'status': 'completed',
        },
    ]
    answer = {
        'type': 'message',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': 'answer'}],
    }
    messages = [
        {'id': 'u1', 'role': 'user', 'content': 'already measured ' * 2_000},
        {
            'id': 'a1',
            'role': 'assistant',
            'content': 'answer',
            'output': [*(tool_items if tool_round else []), answer],
            'usage': {'prompt_tokens': 1_000, 'completion_tokens': 5},
        },
        {'id': 'u2', 'role': 'user', 'content': 'new input'},
    ]

    async def load_config():
        return _compaction_config(token_threshold=1_000_000, token_cap=1_000_000)

    monkeypatch.setattr(compaction, '_load_config', load_config)
    prepared, _state = asyncio.run(compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'}))
    body = {'messages': middleware.process_messages_with_output(prepared)}

    expected = (
        compaction.estimate_body_tokens(body)
        if tool_round
        else 1_000 + compaction.estimate_body_tokens({'messages': body['messages'][1:]}) - 3
    )
    assert compaction.estimate_provider_tokens(body) == expected


def test_body_estimate_includes_extras_and_bounds_large_payload_encoding(monkeypatch):
    base = {'messages': [{'role': 'user', 'content': 'hello'}]}
    base_tokens = compaction.estimate_body_tokens(base)
    assert base_tokens is not None

    extras = {
        'tools': [{'type': 'function', 'function': {'name': 'lookup', 'description': 'Look something up'}}],
        'tool_choice': 'required',
        'functions': [{'name': 'lookup', 'description': 'Look something up'}],
        'function_call': {'name': 'lookup'},
        'response_format': {'type': 'json_object'},
        'parallel_tool_calls': False,
    }
    for key, value in extras.items():
        assert compaction.estimate_body_tokens({**base, key: value}) > base_tokens

    def media_tokens(size: int) -> int | None:
        return compaction.estimate_body_tokens(
            {
                'messages': [
                    {
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'inspect'},
                            {
                                'type': 'image_url',
                                'image_url': {'url': 'data:image/png;base64,' + 'A' * size},
                            },
                        ],
                        'files': [{'type': 'file', 'data': b'B' * size}],
                    }
                ]
            }
        )

    assert media_tokens(100) == media_tokens(1_000_000)

    encoded_lengths = []

    class RecordingEncoder:
        def encode(self, text, **_kwargs):
            encoded_lengths.append(len(text))
            return range(max(1, len(text) // 4))

    compaction._token_encoder.cache_clear()
    try:
        monkeypatch.setattr(compaction.tiktoken, 'get_encoding', lambda _name=None: RecordingEncoder())
        large_text_tokens = compaction.estimate_body_tokens(
            {'messages': [{'role': 'user', 'content': 'x' * 1_000_000}]}
        )
        assert large_text_tokens > 100_000
        assert max(encoded_lengths) <= 16 * 1024
    finally:
        compaction._token_encoder.cache_clear()


def test_tiktoken_failure_logs_once_and_uses_core_approximation(monkeypatch, caplog):
    attempts = 0

    def unavailable(_name):
        nonlocal attempts
        attempts += 1
        raise OSError('offline')

    compaction._token_encoder.cache_clear()
    try:
        monkeypatch.setattr(compaction.tiktoken, 'get_encoding', unavailable)
        body = {'messages': [{'role': 'user', 'content': 'hello'}]}

        with caplog.at_level(logging.ERROR, logger=compaction.__name__):
            body_tokens = compaction.estimate_body_tokens(body)
            assert compaction.estimate_body_tokens(body) == body_tokens
            assert compaction.estimate_text_tokens('hello') == compaction._estimate_tokens('hello')

            result = asyncio.run(
                _compact_request_start(
                    None,
                    None,
                    body,
                    {},
                    'model',
                    {},
                    {
                        'config': {
                            'enable': True,
                            'token_threshold': 100_000,
                            'token_cap': 100_000,
                            'soft_trigger_ratio': 0,
                        }
                    },
                )
            )

        assert result == body
        assert body_tokens > 0
        assert attempts == 1
        assert caplog.messages.count('tiktoken is unavailable; falling back to approximate token estimation') == 1
    finally:
        compaction._token_encoder.cache_clear()


def test_tiktoken_encode_failure_uses_core_approximation(monkeypatch):
    class BrokenEncoder:
        def encode(self, _text, **_kwargs):
            raise RuntimeError('broken encoder')

    compaction._token_encoder.cache_clear()
    try:
        monkeypatch.setattr(compaction.tiktoken, 'get_encoding', lambda _name: BrokenEncoder())
        body = {'messages': [{'role': 'user', 'content': 'hello'}]}
        assert compaction.estimate_body_tokens(body) > 0
        assert compaction.estimate_text_tokens('hello') == compaction._estimate_tokens('hello')
    finally:
        compaction._token_encoder.cache_clear()


def test_safe_boundary_preserves_system_messages_and_complete_tool_rounds():
    class NoSlices(list):
        def __getitem__(self, key):
            if isinstance(key, slice):
                raise AssertionError('boundary search must not rescan message slices')
            return super().__getitem__(key)

    systems = [
        {'role': 'system', 'content': 'policy'},
        {'role': 'system', 'content': 'summary'},
    ]
    working = [
        {'role': 'user', 'content': 'old one'},
        {'role': 'assistant', 'tool_calls': [{'id': 'a'}]},
        {'role': 'tool', 'tool_call_id': 'a', 'content': 'a result'},
        {'role': 'assistant', 'content': 'a answer'},
        {'role': 'user', 'content': 'old two'},
        {'role': 'assistant', 'tool_calls': [{'id': 'b'}]},
        {'role': 'tool', 'tool_call_id': 'b', 'content': 'b result'},
        {'role': 'assistant', 'content': 'b answer'},
        {'role': 'user', 'content': 'current'},
        {'role': 'assistant', 'content': 'current answer'},
    ]

    preserved, without_system = compaction._split_leading_system_messages([*systems, *working])
    boundary = compaction.find_safe_compaction_boundary(without_system)
    assert preserved == systems
    assert boundary == 8
    assert without_system[boundary]['content'] == 'current'

    crossing_round = [
        {'role': 'user', 'content': 'first'},
        {'role': 'assistant', 'tool_calls': [{'id': 'crossing'}]},
        {'role': 'user', 'content': 'second'},
        {'role': 'tool', 'tool_call_id': 'crossing', 'content': 'late result'},
        {'role': 'assistant', 'content': 'answer'},
        {'role': 'user', 'content': 'current'},
        {'role': 'assistant', 'content': 'current answer'},
    ]
    assert compaction.find_safe_compaction_boundary(NoSlices(crossing_round[:5])) == 0
    assert compaction.find_safe_compaction_boundary(NoSlices(crossing_round)) == 5
    assert compaction.find_safe_compaction_boundary(working[:2] + working[4:]) == 0


def test_tool_round_boundary_skips_system_between_rounds():
    messages = [
        {'role': 'user', 'content': 'q0'},
        {'role': 'assistant', 'content': 'a0'},
        {'role': 'user', 'content': 'q'},
        {'role': 'assistant', 'tool_calls': [{'id': 'a'}]},
        {'role': 'tool', 'tool_call_id': 'a', 'content': 'a result'},
        {'role': 'system', 'content': 'note'},
        {'role': 'assistant', 'tool_calls': [{'id': 'b'}]},
        {'role': 'tool', 'tool_call_id': 'b', 'content': 'b result'},
    ]

    assert compaction.find_safe_compaction_boundary(messages, allow_tool_rounds=True) == 6


def test_current_branch_uses_its_nearest_checkpoint(monkeypatch):
    history_hashes = 0
    canonical_history_entry = compaction._canonical_history_entry

    def count_history_hashes(*args, **kwargs):
        nonlocal history_hashes
        history_hashes += 1
        return canonical_history_entry(*args, **kwargs)

    root = {'id': 'u0', 'parentId': None, 'role': 'user', 'content': 'root'}
    earlier = {
        'id': 'u1',
        'parentId': 'u0',
        'role': 'user',
        'content': 'earlier branch point',
        'contextSummary': 'earlier summary',
    }
    messages = [
        root,
        earlier,
        {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'main answer'},
        {
            'id': 'u2',
            'parentId': 'a1',
            'role': 'user',
            'content': 'latest branch point',
            'contextSummary': 'latest summary',
        },
        {'id': 'a2', 'parentId': 'u2', 'role': 'assistant', 'content': 'current'},
        {'id': 'b1', 'parentId': 'u1', 'role': 'assistant', 'content': 'fork answer'},
    ]
    messages_map = {message['id']: message for message in messages}
    main_branch = compaction.get_message_list(messages_map, 'a2')
    fork = compaction.get_message_list(messages_map, 'b1')

    async def load_config():
        return {'enable': True, 'transient_patterns': ()}

    async def prepare(messages):
        prepared, state = await compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'})
        return prepared, state

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_canonical_history_entry', count_history_hashes)
    main_prepared, main_state = asyncio.run(prepare(main_branch))
    fork_prepared, fork_state = asyncio.run(prepare(fork))
    assert history_hashes == 0

    main_history = asyncio.run(compaction.resolve_request_history(main_state['selected_history']))
    fork_history = asyncio.run(compaction.resolve_request_history(fork_state['selected_history']))

    assert history_hashes == 2
    assert main_history is not None and fork_history is not None
    assert main_state['selected_checkpoint_message_id'] == 'u2'
    assert fork_state['selected_checkpoint_message_id'] == 'u1'
    assert 'latest summary' in main_prepared[0]['content']
    assert 'earlier summary' in fork_prepared[0]['content']
    assert 'main answer' in main_history.text
    assert fork_history.text == canonical_history_entry([root]).text


def test_top_level_checkpoint_drops_stale_carrier_usage():
    carrier = {
        'role': 'assistant',
        'content': 'answer',
        'usage': {'prompt_tokens': 51_300},
        'info': {'usage': {'prompt_tokens': 51_300}, 'provider': 'test'},
    }

    active = compaction._messages_from_checkpoint([carrier], 0, None)

    assert 'usage' not in active[0]
    assert active[0]['info'] == {'provider': 'test'}
    assert carrier['usage'] == {'prompt_tokens': 51_300}
    assert carrier['info']['usage'] == {'prompt_tokens': 51_300}


def test_checkpoint_source_is_isolated_from_image_payload_mutation(monkeypatch):
    messages = [
        {
            'id': 'u1',
            'parentId': None,
            'role': 'user',
            'content': 'inspect',
            'files': [{'type': 'image', 'url': 'https://example.test/image.png'}],
        },
        {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'answer'},
        {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'continue'},
    ]
    expected = compaction._canonical_history_entry(messages[:2]).text

    async def load_config():
        return {
            'enable': True,
            'transient_patterns': (),
        }

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, 'find_safe_compaction_boundary', lambda *_args: 2)
    prepared, state = asyncio.run(compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'}))
    prepared[0]['content'] = [
        {'type': 'text', 'text': 'inspect'},
        {'type': 'image_url', 'image_url': {'url': 'https://example.test/image.png'}},
    ]

    history = asyncio.run(compaction.resolve_request_history(state['checkpoint_history']))
    assert history.text == expected


def _summary_content_of(messages):
    return next(
        message['content']
        for message in messages
        if isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
    )


def test_background_replays_request_cached_checkpoint_without_resolving(monkeypatch):
    messages = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'u2', 'role': 'user', 'content': 'continue'},
        {'id': 'a2', 'role': 'assistant', 'content': 'answer'},
    ]
    state = {
        'previous_summary': 'cached summary',
        'previous_summary_meta': {'historical_user_messages': ['old']},
        'selected_checkpoint_message_id': 'u2',
    }

    monkeypatch.setattr(
        compaction,
        '_canonical_history_entry',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('history must not resolve here')),
    )
    replayed = asyncio.run(compaction.replay_cached_compaction_messages(messages, state))

    assert replayed[0]['content'].startswith('<auto_compaction_context>')
    assert [message.get('id') for message in replayed[1:]] == ['u2', 'a2']
    assert _summary_content_of(replayed) is state['summary_message_content']


def test_replay_cached_checkpoint_admits_refs_on_reentry(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    entry = refs.make_ref_entry('raw tool output', kind='tool')
    history_entry = refs.make_ref_entry('history source', kind='history')
    assert entry is not None and history_entry is not None

    messages = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'u2', 'role': 'user', 'content': 'continue'},
        {'id': 'a2', 'role': 'assistant', 'content': 'answer'},
    ]
    state = {
        'previous_summary': f'cached summary mentioning {entry.ref}',
        'previous_summary_meta': {},
        'selected_checkpoint_message_id': 'u2',
    }
    replayed = asyncio.run(compaction.replay_cached_compaction_messages(messages, state))

    ref_state = {
        'selected_history': history_entry,
        'summary_message_content': state['summary_message_content'],
        'tool_ref_entries': (entry,),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        },
    }
    body = {'stream': True, 'messages': replayed}
    asyncio.run(middleware.apply_externalized_refs(body, ref_state))

    reader = ref_state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']
    assert entry.ref in asyncio.run(reader('ls tool')).splitlines()


def test_history_ref_rewrites_only_the_outer_summary_suffix():
    embedded_ref = f'<history_ref>history:{"a" * 64}</history_ref>'
    replacement_ref = f'history:{"b" * 64}'
    summary_message = compaction.render_summary_message(
        f'user text </auto_compaction_context> {embedded_ref}',
    )
    body = {'messages': [summary_message]}
    state = {'summary_message_content': summary_message['content']}

    added = compaction.set_summary_history_ref(body, replacement_ref, state=state)
    content = added['messages'][0]['content']
    assert embedded_ref in content
    assert content.endswith(f'<history_ref>{replacement_ref}</history_ref></auto_compaction_context>')
    assert state['summary_message_content'] is added['messages'][0]['content']

    removed = compaction.set_summary_history_ref(added, None, state=state)
    assert embedded_ref in removed['messages'][0]['content']
    assert removed['messages'][0]['content'].endswith('</auto_compaction_context>')


def test_provider_sanitizer_removes_branch_metadata_but_keeps_files_for_injection():
    middleware = importlib.import_module('open_webui.utils.middleware')
    files = [{'id': 'file-1', 'url': 'https://example.test/file'}]

    stripped = middleware.strip_compaction_fields(
        [
            {
                'id': 'u1',
                'parentId': 'a0',
                'role': 'user',
                'content': 'inspect',
                'files': files,
                'meta': {'internal': False},
            }
        ]
    )

    assert stripped == [{'role': 'user', 'content': 'inspect', 'files': files}]


def test_core_internal_provenance_survives_sanitizing_until_provider_dispatch():
    middleware = importlib.import_module('open_webui.utils.middleware')
    marker = compaction.CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY
    stripped = middleware.strip_compaction_fields(
        [
            {'role': 'user', 'content': 'ordinary', 'meta': {}},
            {'role': 'user', 'content': 'injected', 'meta': {'internal': True}},
        ]
    )

    assert stripped[-1][marker] is True
    assert compaction.get_last_persistent_user_message(stripped) == 'ordinary'
    summary_input = compaction._without_boundary_marker(stripped, keep_transient=True)
    assert summary_input[-1][marker] is True
    assert compaction.get_last_persistent_user_message(summary_input) == 'ordinary'

    disabled = middleware.process_messages_with_output(
        [{'role': 'user', 'content': 'injected', 'meta': {'internal': True}}],
    )
    assert marker not in disabled[0]


def test_compaction_preparation_failure_keeps_core_full_history(monkeypatch, caplog):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages = [{'role': 'user', 'content': 'keep me'}]

    async def fail(*_args):
        raise OSError('configuration unavailable')

    monkeypatch.setattr(middleware, 'prepare_compaction_messages', fail)
    with caplog.at_level(logging.ERROR):
        prepared, state = asyncio.run(middleware._prepare_compaction_or_default(messages, {}))

    assert prepared is messages
    assert state == {'config': {'enable': False}}
    assert 'continuing with the latest stored checkpoint' in caplog.text


def test_model_params_are_not_consumed_across_sibling_requests():
    middleware = importlib.import_module('open_webui.utils.middleware')
    shared = {
        'system': 'target policy',
        'temperature': 0.5,
        'custom_params': {'top_p': '0.8'},
    }
    original = copy.deepcopy(shared)

    first = middleware.apply_params_to_form_data({'params': shared}, {'owned_by': 'openai'})
    second = middleware.apply_params_to_form_data({'params': shared}, {'owned_by': 'openai'})

    assert shared == original
    assert first == second == {'temperature': 0.5, 'top_p': 0.8}


def test_internal_ref_reader_executes_before_other_tools_pause(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    reader_call = {
        'id': 'reader-call',
        'function': {'name': refs.REF_EXEC_TOOL_NAME, 'arguments': '{"command":"ls"}'},
    }
    write_call = {'id': 'write-call', 'function': {'name': 'write', 'arguments': '{}'}}
    output = [
        {
            'type': 'function_call',
            'call_id': call['id'],
            'name': call['function']['name'],
            'arguments': call['function']['arguments'],
            'status': 'in_progress',
        }
        for call in (reader_call, write_call)
    ]

    executed = []

    async def execute(*args, **_kwargs):
        executed.append(args[-1]['call_id'])
        return {}, 'catalog', None, None

    monkeypatch.setattr(middleware, 'execute_tool_call', execute)

    async def run():
        registry = {}
        await refs.externalize_refs(
            {
                'stream': True,
                'messages': [
                    {
                        'role': 'tool',
                        'tool_call_id': 'call',
                        'content': 'large result ' * 100,
                    }
                ],
            },
            registry,
            native=True,
            threshold_tokens=500,
            count_tokens=lambda value: len(value),
        )
        remaining = await middleware._execute_ref_calls_before_approval(
            None,
            {'messages': []},
            None,
            {'tools': registry},
            None,
            [reader_call, write_call],
            output,
        )
        custom = {
            refs.REF_EXEC_TOOL_NAME: {
                'spec': refs.REF_EXEC_FUNCTION_SPEC,
                'callable': lambda: None,
            }
        }
        custom_remaining = await middleware._execute_ref_calls_before_approval(
            None,
            {'messages': []},
            None,
            {'tools': custom},
            None,
            [reader_call],
            [],
        )
        return remaining, custom_remaining

    remaining, custom_remaining = asyncio.run(run())

    assert remaining == [write_call]
    assert custom_remaining == [reader_call]
    assert executed == ['reader-call']
    assert output[0]['status'] == 'completed'
    assert output[1]['status'] == 'in_progress'
    assert output[-1]['call_id'] == 'reader-call'
    assert output[-1]['output'][0]['text'] == 'catalog'


def test_approval_pause_of_a_streamed_reply_saves_its_context_usage(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    saves = []
    cleared = []

    async def save(_chat_id, _message_id, update, **_kwargs):
        saves.append(copy.deepcopy(update))
        return update

    async def clear(_redis, run_id):
        cleared.append(run_id)

    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(middleware, 'clear_response_stream', clear)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'ask'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['event_emitter'] = current['emitter']
    snapshot = {'tokens': 60, 'threshold': 100, 'soft_threshold': None, 'source': 'estimated'}
    ctx['compaction_state']['context_usage'] = dict(snapshot)

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-1', 'view_file'), ctx))

    [pause] = [update for update in saves if update.get('done') is False]
    assert pause['context_usage'] == snapshot
    assert [item['status'] for item in pause['output'] if item['type'] == 'function_call'] == ['pending']
    assert cleared == ['assistant']


def test_ref_reader_runs_before_the_approval_pause_of_a_streamed_reply(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    asyncio.run(
        refs.externalize_refs(
            {'stream': True, 'messages': [{'role': 'tool', 'tool_call_id': 'old', 'content': 'large result ' * 100}]},
            tools,
            native=True,
            threshold_tokens=500,
            count_tokens=lambda value: len(value),
        )
    )
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'ask'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['event_emitter'] = current['emitter']
    paused = []

    async def pause(_chat_id, _message_id, output, _form_data, _metadata, _context_usage=None):
        paused.append(copy.deepcopy(output))

    monkeypatch.setattr(middleware, 'pause_for_tool_approval', pause)

    async def chunks():
        calls = [
            (refs.REF_EXEC_TOOL_NAME, 'reader-call', '{"command": "ls"}'),
            ('view_file', 'write-call', '{}'),
        ]
        payload = {
            'choices': [
                {
                    'delta': {
                        'tool_calls': [
                            {
                                'index': index,
                                'id': call_id,
                                'type': 'function',
                                'function': {'name': name, 'arguments': arguments},
                            }
                            for index, (name, call_id, arguments) in enumerate(calls)
                        ]
                    },
                    'finish_reason': 'tool_calls',
                }
            ]
        }
        yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
        yield b'data: [DONE]\n\n'

    asyncio.run(
        middleware.streaming_chat_response_handler(StreamingResponse(chunks(), media_type='text/event-stream'), ctx)
    )

    output = paused[0]
    reader = {item['type']: item for item in output if item.get('call_id') == 'reader-call'}
    assert reader['function_call_output']['status'] == 'completed', reader['function_call_output']
    assert reader['function_call']['status'] == 'completed'
    assert 'duration' in reader['function_call']
    assert not any(
        item.get('type') == 'function_call_output' and item.get('call_id') == 'write-call' for item in output
    )


def test_reader_installation_requires_the_core_native_dispatch_context():
    middleware = importlib.import_module('open_webui.utils.middleware')
    native = {'chat_id': 'chat', 'message_id': 'message', 'params': {}}

    assert middleware._can_install_externalized_ref_reader(native, None) is True
    assert middleware._can_install_externalized_ref_reader({**native, 'chat_id': ''}, None) is False
    assert middleware._can_install_externalized_ref_reader({**native, 'message_id': ''}, None) is False
    assert middleware._can_install_externalized_ref_reader(native, []) is False
    assert (
        middleware._can_install_externalized_ref_reader(
            {**native, 'params': {'function_calling': 'legacy'}},
            None,
        )
        is False
    )


def test_middleware_compaction_passes_through_without_applying_refs(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    state = {}

    async def externalize(candidate, actual_state):
        raise AssertionError('compaction must not apply externalized refs itself')

    async def compact(*args, **_kwargs):
        assert args[-1] is state
        state['checkpoint_history'] = object()
        return args[2]

    monkeypatch.setattr(middleware, 'apply_externalized_refs', externalize)
    monkeypatch.setattr(middleware, 'compact_transient_provider_payload', compact)
    body = {'messages': []}
    result = asyncio.run(
        middleware._compact_final_provider_payload(
            None,
            None,
            body,
            {},
            'model',
            {},
            state,
        )
    )

    assert result is body
    assert state['checkpoint_history'] is not None


class _EntryParams:
    def __init__(self, values):
        self.values = dict(values)

    def model_dump(self):
        return dict(self.values)


class _EntryModelInfo:
    def __init__(self, values, base_model_id=None):
        self.params = _EntryParams(values)
        self.base_model_id = base_model_id

    def model_copy(self, update=None):
        return self


async def _route_to_target_model(_request, _router_id, _form_data, _user):
    return 'target-model', 'test'


def test_chat_completion_binds_resolved_params_per_call(monkeypatch):
    main = importlib.import_module('open_webui.main')
    middleware = importlib.import_module('open_webui.utils.middleware')
    captured = {}

    async def payload(_request, form_data, _user, metadata, _model, *, model_params=None):
        # Correlate per column: fan-out columns may share one routing id.
        captured[metadata['message_id']] = (form_data['model'], model_params)
        return form_data, metadata, None, {}

    async def handler(*_args, **_kwargs):
        return SimpleNamespace(status_code=200)

    async def build_ctx(*_args, **_kwargs):
        return {}

    async def respond(*_args, **_kwargs):
        return {'status': True}

    async def fake_create_task(_redis, process, id=None, run_id=None):
        await process
        return run_id, None

    async def fake_event_emitter(*_args, **_kwargs):
        return None

    async def fake_config_get(key, default=None):
        return {
            'models.default_params': {},
            'chat.tool_permissions.enable': False,
            'ui.default_models': 'fallback-model',
        }.get(key, default)

    async def fake_access(*_args, **_kwargs):
        return None

    model_infos: dict = {}

    async def get_model(model_id):
        return model_infos.get(model_id)

    monkeypatch.setattr(main, 'process_chat_payload', payload)
    monkeypatch.setattr(main, 'chat_completion_handler', handler)
    monkeypatch.setattr(main, 'build_chat_response_context', build_ctx)
    monkeypatch.setattr(main, 'process_chat_response', respond)
    monkeypatch.setattr(main, 'create_run', fake_create_task)
    monkeypatch.setattr(main, 'get_event_emitter', fake_event_emitter)
    monkeypatch.setattr(main, 'cleanup_run', fake_create_task)
    monkeypatch.setattr(main, 'has_active_runs', fake_event_emitter)
    monkeypatch.setattr(main.Config, 'get', staticmethod(fake_config_get))
    monkeypatch.setattr(main.Models, 'get_model_by_id', staticmethod(get_model))
    monkeypatch.setattr(main, 'check_model_access', fake_access)
    monkeypatch.setattr(main, 'BYPASS_MODEL_ACCESS_CONTROL', False)
    monkeypatch.setattr(main, 'BYPASS_ADMIN_ACCESS_CONTROL', True)
    monkeypatch.setattr(main, 'ENABLE_CUSTOM_MODEL_FALLBACK', True)
    monkeypatch.setattr(main, 'get_user_id_from_session_pool', lambda session_id: asyncio.sleep(0, result='user-1'))
    monkeypatch.setattr(middleware, 'resolve_router_model', _route_to_target_model)

    request = SimpleNamespace(
        headers={},
        client=None,
        state=SimpleNamespace(internal=False),
        app=SimpleNamespace(state=SimpleNamespace(MODELS={}, redis=None)),
    )
    user = SimpleNamespace(id='user-1', role='admin')

    def run(model, message_ids):
        captured.clear()
        request.app.state.MODELS = models_map

        form_data = {
            'model': model,
            'messages': [{'role': 'user', 'content': 'hi'}],
            'session_id': 'sess-1',
            'chat_id': 'local:sess-1',
            'message_ids': message_ids,
        }
        result = asyncio.run(main.chat_completion(request, form_data, user))
        assert result['status'] is True
        return dict(captured)

    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos.update(
        {
            'primary-model': _EntryModelInfo({'system': 'primary policy'}),
            'sibling-model': _EntryModelInfo({'system': 'sibling policy'}),
        }
    )
    bound = run(
        'primary-model',
        [
            {'model_id': 'primary-model', 'message_id': 'm1'},
            {'model_id': 'sibling-model', 'message_id': 'm2'},
        ],
    )
    assert bound['m1'] == ('primary-model', {'system': 'primary policy'})
    assert bound['m2'] == ('sibling-model', {'system': 'sibling policy'})

    reordered = run(
        'primary-model',
        [
            {'model_id': 'sibling-model', 'message_id': 'm1'},
            {'model_id': 'primary-model', 'message_id': 'm2'},
        ],
    )
    assert reordered['m2'] == ('primary-model', {'system': 'primary policy'})
    assert reordered['m1'] == ('sibling-model', {'system': 'sibling policy'})

    models_map = {
        'custom-model': {'id': 'custom-model', 'owned_by': 'openai', 'info': {}, 'preset': True},
        'fallback-model': {'id': 'fallback-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos.clear()
    model_infos.update(
        {
            'custom-model': _EntryModelInfo({'system': 'custom policy'}, base_model_id='missing-base'),
            'fallback-model': _EntryModelInfo({'system': 'fallback policy'}),
        }
    )
    fallback = run(
        'custom-model',
        [
            {'model_id': 'custom-model', 'message_id': 'm1'},
            {'model_id': 'fallback-model', 'message_id': 'm2'},
        ],
    )
    assert fallback['m1'] == ('fallback-model', {'system': 'custom policy'})
    assert fallback['m2'] == ('fallback-model', {'system': 'fallback policy'})

    models_map = {
        'router-model': {'id': 'router-model', 'owned_by': 'router', 'info': {}},
        'target-model': {'id': 'target-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos.clear()
    model_infos.update(
        {
            'router-model': _EntryModelInfo({'system': 'router policy'}),
            'target-model': _EntryModelInfo({'system': 'target policy'}),
        }
    )
    router = run(
        'router-model',
        [{'model_id': 'router-model', 'message_id': 'm1'}],
    )
    assert router['m1'] == ('target-model', {'system': 'target policy'})


def test_chat_completion_sync_leg_binds_fallback_params(monkeypatch):
    main = importlib.import_module('open_webui.main')
    captured = {}

    async def payload(_request, form_data, _user, metadata, _model, *, model_params=None):
        captured[form_data['model']] = model_params
        return form_data, metadata, None, {}

    async def handler(*_args, **_kwargs):
        return SimpleNamespace(status_code=200)

    async def build_ctx(*_args, **_kwargs):
        return {}

    async def respond(*_args, **_kwargs):
        return {'status': True}

    async def fake_config_get(key, default=None):
        return {
            'models.default_params': {},
            'chat.tool_permissions.enable': False,
            'ui.default_models': 'fallback-model',
        }.get(key, default)

    async def fake_access(*_args, **_kwargs):
        return None

    model_infos = {
        'custom-model': _EntryModelInfo({'system': 'custom policy'}, base_model_id='missing-base'),
        'fallback-model': _EntryModelInfo({'system': 'fallback policy'}),
    }

    async def get_model(model_id):
        return model_infos.get(model_id)

    monkeypatch.setattr(main, 'process_chat_payload', payload)
    monkeypatch.setattr(main, 'chat_completion_handler', handler)
    monkeypatch.setattr(main, 'build_chat_response_context', build_ctx)
    monkeypatch.setattr(main, 'process_chat_response', respond)
    monkeypatch.setattr(main.Config, 'get', staticmethod(fake_config_get))
    monkeypatch.setattr(main.Models, 'get_model_by_id', staticmethod(get_model))
    monkeypatch.setattr(main, 'check_model_access', fake_access)
    monkeypatch.setattr(main, 'BYPASS_MODEL_ACCESS_CONTROL', False)
    monkeypatch.setattr(main, 'BYPASS_ADMIN_ACCESS_CONTROL', True)
    monkeypatch.setattr(main, 'ENABLE_CUSTOM_MODEL_FALLBACK', True)

    request = SimpleNamespace(
        headers={},
        client=None,
        state=SimpleNamespace(internal=False),
        app=SimpleNamespace(
            state=SimpleNamespace(
                MODELS={
                    'custom-model': {'id': 'custom-model', 'owned_by': 'openai', 'info': {}, 'preset': True},
                    'fallback-model': {'id': 'fallback-model', 'owned_by': 'openai', 'info': {}},
                },
                redis=None,
            )
        ),
    )
    user = SimpleNamespace(id='user-1', role='admin')
    form_data = {
        'model': 'custom-model',
        'messages': [{'role': 'user', 'content': 'hi'}],
        'message_ids': [{'model_id': 'custom-model', 'message_id': 'm1'}],
    }

    result = asyncio.run(main.chat_completion(request, form_data, user))

    assert result == {'status': True}
    assert captured == {'fallback-model': {'system': 'custom policy'}}


def test_canonical_history_projects_core_fields_and_ignores_metadata():
    empty_string = [{'role': 'user', 'content': ''}]
    empty_parts = [{'role': 'user', 'content': []}]
    assert compaction._canonical_history_entry(empty_string).ref != compaction._canonical_history_entry(empty_parts).ref

    plain = compaction._canonical_history_entry([{'role': 'user', 'content': 'hello'}])
    with_metadata = compaction._canonical_history_entry(
        [
            {
                'id': 'message',
                'parentId': 'parent',
                'role': 'user',
                'content': 'hello',
                'files': [{'id': 'file'}],
                'usage': {'input_tokens': 10},
                'model': 'model',
                'meta': {'internal': False},
            }
        ]
    )
    assert with_metadata.ref == plain.ref

    provider_extension = compaction._canonical_history_entry(
        [{'role': 'user', 'content': 'hello', 'provider_extension': {'value': 42}}]
    )
    assert provider_extension.ref != plain.ref
    assert 'provider_extension' in provider_extension.text

    plain_part = compaction._canonical_history_entry([{'role': 'user', 'content': [{'type': 'text', 'text': 'hello'}]}])
    part_with_metadata = compaction._canonical_history_entry(
        [{'role': 'user', 'content': [{'type': 'text', 'text': 'hello', 'cache_control': {}}]}]
    )
    assert part_with_metadata.ref != plain_part.ref
    assert 'cache_control' in part_with_metadata.text

    image_history = compaction._canonical_history_entry(
        [
            {
                'role': 'user',
                'content': [
                    {
                        'type': 'image_url',
                        'image_url': {'url': 'data:image/png;base64,AA==', 'detail': 'high'},
                    }
                ],
            }
        ]
    )
    assert '<media omitted>' in image_history.text

    extension_part = compaction._canonical_history_entry(
        [{'role': 'user', 'content': [{'type': 'provider_extension', 'value': {'answer': 42}}]}]
    )
    assert 'provider_extension' in extension_part.text
    assert '42' in extension_part.text

    tool_only = compaction._canonical_history_entry(
        [
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{'id': 'call', 'function': {'name': 'lookup', 'arguments': '{}'}}],
            }
        ]
    )
    assert 'lookup' in tool_only.text


def test_responses_history_uses_core_projection_for_unknown_shapes():
    output = [
        {'type': 'web_search_call', 'id': 'search-1', 'status': 'completed'},
        {'type': 'file_search_call', 'id': 'search-2', 'status': 'completed'},
        {'type': 'computer_call', 'id': 'computer-1', 'status': 'completed'},
        {'type': 'mcp_call', 'id': 'mcp-1', 'status': 'completed'},
        {'type': 'image_generation_call', 'id': 'image-1', 'status': 'completed'},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'text', 'text': ''}]},
        {
            'type': 'message',
            'role': 'assistant',
            'content': [
                {
                    'type': 'output_text',
                    'text': 'answer',
                    'annotations': [{'type': 'url_citation', 'url': 'https://example.test'}],
                    'logprobs': [],
                    'parsed': {'answer': True},
                },
                {'type': 'output_text', 'text': ' continued', 'annotations': [], 'logprobs': None},
                {'type': 'refusal', 'refusal': 'cannot comply'},
            ],
        },
    ]

    assert compaction._canonical_output_messages(output) == [{'role': 'assistant', 'content': 'answer continued'}]


def test_history_ancestor_resolution_lists_metadata_and_serves_bodies_on_demand():
    messages = [
        {'role': 'user', 'content': 'root'},
        {'role': 'user', 'content': 'checkpoint 壱', 'contextSummary': 'one'},
        {'role': 'assistant', 'content': 'middle'},
        {'role': 'user', 'content': 'checkpoint two', 'contextSummary': 'two'},
        {'role': 'assistant', 'content': 'recent'},
        {'role': 'user', 'content': 'checkpoint three', 'contextSummary': 'three'},
    ]
    selected = compaction._history_entry_at(messages, 5)
    near = compaction._canonical_history_entry(messages[:3])
    far = compaction._canonical_history_entry(messages[:1])
    assert selected is not None and selected.load_history is not None

    assert asyncio.run(selected.load_history(f'history:{"f" * 64}')) == ()

    assert asyncio.run(selected.load_history(near.ref)) == (
        compaction.replace(near, load_history=selected.load_history),
    )

    loaded_far = asyncio.run(selected.load_history(far.ref))
    assert loaded_far == (compaction.replace(far, load_history=selected.load_history),)

    listed = asyncio.run(selected.load_history(None))
    assert [entry.ref for entry in listed] == [near.ref, far.ref]
    # Listing reports measurements only; bodies are cut from the selected text.
    assert [entry.text for entry in listed] == ['', '']
    assert [entry.utf8_bytes for entry in listed] == [near.utf8_bytes, far.utf8_bytes]
    assert [entry.line_count for entry in listed] == [near.line_count, far.line_count]


def _nested_checkpoint_chat():
    body = 'x' * 600
    messages = []
    for index in range(10):
        if index % 2 == 0:
            messages.append({'role': 'user', 'content': f'u{index} {body}'})
            continue
        message = {
            'role': 'assistant',
            'content': f'a{index} {body}',
            'contextSummary': f's{index}',
        }
        if index in (3, 7):
            message['output'] = [
                {'type': 'message', 'content': [{'type': 'output_text', 'text': f'o{index} {body}'}]},
                {
                    'type': 'function_call',
                    'call_id': f'k{index}',
                    'name': 'lookup',
                    'arguments': '{}',
                    'status': 'completed',
                    'contextSummary': f'n{index}-1',
                },
                {
                    'type': 'function_call_output',
                    'call_id': f'k{index}',
                    'output': [{'type': 'input_text', 'text': f'r{index} {body}'}],
                    'contextSummary': f'n{index}-2',
                },
                {
                    'type': 'message',
                    'content': [{'type': 'output_text', 'text': f'p{index} {body}'}],
                    'contextSummary': f'n{index}-3',
                },
            ]
        messages.append(message)
    return messages


def _canonical_ancestors(messages, selected_index, selected_output_index):
    """Ancestor walk rebuilt from full canonical prefix texts."""
    selected = compaction._canonical_history_entry(
        compaction._history_prefix_messages(messages, selected_index, selected_output_index)
    )
    limit = compaction._history_position_key((selected_index, selected_output_index))
    positions = [
        (message_index, output_index)
        for message_index, output_index, _ in compaction._checkpoint_positions(messages)
        if compaction._history_position_key((message_index, output_index)) < limit
    ]
    expected = []
    for position in reversed(positions):
        ancestor = compaction._canonical_history_entry(compaction._history_prefix_messages(messages, *position))
        if not (ancestor.text and selected.text.startswith(ancestor.text)):
            break
        expected.append(ancestor)
    return len(positions), tuple(expected)


def test_history_listing_matches_canonical_prefixes_with_nested_checkpoints():
    messages = _nested_checkpoint_chat()
    selected_index, selected_output_index, _ = compaction._checkpoint_positions(messages)[-1]
    entry = compaction._history_entry_at_position(messages, selected_index, selected_output_index)
    assert entry is not None and entry.load_history is not None
    candidates, expected = _canonical_ancestors(messages, selected_index, selected_output_index)
    # A nested position that is not a prefix truncates the walk before the older ones.
    assert 0 < len(expected) < candidates

    listed = asyncio.run(entry.load_history(None))
    assert [item.ref for item in listed] == [item.ref for item in expected]
    for item, want in zip(listed, expected):
        assert (item.utf8_bytes, item.line_count) == (want.utf8_bytes, want.line_count)
        assert asyncio.run(entry.load_history(item.ref)) == (compaction.replace(want, load_history=entry.load_history),)


def test_history_listing_peak_memory_stays_below_one_prefix():
    body = 'x' * 4096
    messages = []
    for index in range(96):
        if index % 2 == 0:
            messages.append({'role': 'user', 'content': f'u{index} {body}'})
        else:
            messages.append({'role': 'assistant', 'content': f'a{index} {body}', 'contextSummary': f's{index}'})
    entry = compaction._history_entry_at(messages, len(messages) - 1)
    assert entry is not None and entry.load_history is not None

    gc.collect()
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        listed = asyncio.run(entry.load_history(None))
        peak = tracemalloc.get_traced_memory()[1] - base
    finally:
        tracemalloc.stop()

    assert len(listed) == 47
    # Rebuilding every prefix would cost roughly len(listed) / 2 whole prefixes.
    assert peak < entry.utf8_bytes


def test_concurrent_history_listings_never_read_a_partial_prefix_cache(monkeypatch):
    messages = _nested_checkpoint_chat()
    fresh = compaction._history_entry_at(messages, len(messages) - 1)
    assert fresh is not None and fresh.load_history is not None
    expected = [item.ref for item in asyncio.run(fresh.load_history(None))]
    assert expected

    entry = compaction._history_entry_at(messages, len(messages) - 1)
    assert entry is not None and entry.load_history is not None
    records = compaction._canonical_history_records
    parked = threading.Event()
    release = threading.Event()

    def stalled(items):
        # The first resolver parks inside its prefix walk while the second runs to
        # completion; the second must build its own list, not read a partial one.
        if not parked.is_set():
            parked.set()
            assert release.wait(5)
        return records(items)

    monkeypatch.setattr(compaction, '_canonical_history_records', stalled)

    async def race():
        first = asyncio.ensure_future(entry.load_history(None))
        assert await asyncio.to_thread(parked.wait, 5)
        second = await entry.load_history(None)
        release.set()
        return await first, second

    first, second = asyncio.run(race())
    assert [item.ref for item in first] == [item.ref for item in second] == expected


def test_non_string_code_interpreter_result_round_trips_checkpoint():
    prefix = [
        {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'calculate'},
        {
            'id': 'a1',
            'parentId': 'u1',
            'role': 'assistant',
            'content': '',
            'output': [
                {
                    'type': 'open_webui:code_interpreter',
                    'code': '2 + 2',
                    'output': {'result': {'result': 4}},
                }
            ],
        },
    ]
    carrier = {
        'id': 'u2',
        'parentId': 'a1',
        'role': 'user',
        'content': 'continue',
        'contextSummary': 'summary',
    }
    source = compaction._history_entry_at([*prefix, carrier], 2)

    assert source is not None
    assert "{'result': 4}" in source.text
    assert compaction._canonical_output_messages(
        [
            {'type': 'open_webui:code_interpreter', 'code': '', 'output': None},
            {'type': 'open_webui:code_interpreter', 'code': '', 'output': [4]},
        ]
    ) == [{'role': 'assistant', 'content': '<code_interpreter_output>\n[4]\n</code_interpreter_output>'}]


def test_disabled_compaction_does_not_compile_transient_patterns(monkeypatch):
    values = {
        'chat.context_compaction.enable': False,
        'chat.context_compaction.transient_message_patterns': '[',
    }

    async def get_many(*_keys):
        return values

    monkeypatch.setattr(compaction.Config, 'get_many', get_many)
    assert asyncio.run(compaction._load_config())['transient_patterns'] == ()

    values['chat.context_compaction.enable'] = True
    with pytest.raises(re.error):
        asyncio.run(compaction._load_config())


def test_manual_compaction_persists_only_core_checkpoint(monkeypatch):
    messages = {
        'u1': {
            'id': 'u1',
            'parentId': None,
            'role': 'user',
            'content': 'find evidence',
            'sources': [{'source': {'id': 'search-result'}}],
        },
        'a1': {
            'id': 'a1',
            'parentId': 'u1',
            'role': 'assistant',
            'content': 'answer',
            'sources': [{'source': {'id': 'citation'}}],
        },
        'u2': {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'continue'},
    }

    async def load_config():
        return {'enable': True, 'prompt_template': '', 'transient_patterns': ()}

    async def get_messages(_chat_id):
        return messages

    async def generate_summary(*_args, **kwargs):
        return 'summary'

    saved_update = None

    async def save(chat_id, message_id, summary, **_kwargs):
        nonlocal saved_update
        saved_update = (chat_id, message_id, summary)
        messages[message_id]['contextSummary'] = summary
        return True

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    chat = SimpleNamespace(
        id='chat',
        current_message_id='u2',
        chat={'history': {'currentId': 'u2', 'messages': messages}},
    )
    result = asyncio.run(compaction.compact_chat_branch(None, None, chat, 'model', {}))

    assert result['compacted'] is True
    assert saved_update == ('chat', 'u2', 'summary')


def _tool_round_tip_messages():
    return {
        'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'find evidence'},
        'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'answer'},
        'u2': {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'continue'},
        'a2': {
            'id': 'a2',
            'parentId': 'u2',
            'role': 'assistant',
            'content': 'final',
            'output': [
                {
                    'type': 'function_call',
                    'call_id': 'call-1',
                    'name': 'lookup',
                    'arguments': '{}',
                    'status': 'completed',
                },
                {
                    'type': 'function_call_output',
                    'call_id': 'call-1',
                    'output': [{'type': 'input_text', 'text': 'tool result'}],
                    'status': 'completed',
                },
            ],
        },
    }


def test_manual_compact_excludes_tip_tool_round_from_summary_input(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages = _tool_round_tip_messages()
    captured = {}

    async def load_config():
        return {'enable': True, 'prompt_template': '', 'transient_patterns': ()}

    async def get_messages(_chat_id):
        return messages

    async def generate_summary(*args, **_kwargs):
        captured['compacted'] = args[4]
        captured['recent'] = args[5]
        return 'summary'

    async def save(chat_id, message_id, summary, **_kwargs):
        messages[message_id]['contextSummary'] = summary
        return True

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    chat = SimpleNamespace(
        id='chat',
        current_message_id='a2',
        chat={'history': {'currentId': 'a2', 'messages': messages}},
    )

    result = asyncio.run(compaction.compact_chat_branch(None, None, chat, 'model', {}))

    assert result['compacted'] is True
    assert result['dropped_messages'] == 3
    assert result['kept_messages'] == 1
    compacted_text = json.dumps(captured['compacted'])
    assert 'lookup' not in compacted_text
    assert 'tool result' not in compacted_text
    recent_text = json.dumps(captured['recent'])
    assert 'lookup' in recent_text
    assert 'tool result' in recent_text

    replayed, replay_state = compaction.replay_stored_compaction_checkpoint(compaction.get_message_list(messages, 'a2'))
    assert _summary_content_of(replayed) is replay_state['summary_message_content']
    expanded = middleware.process_messages_with_output(replayed)
    tool_calls = [call for message in expanded for call in (message.get('tool_calls') or [])]
    assert [call.get('id') for call in tool_calls] == ['call-1']
    assert [message.get('tool_call_id') for message in expanded if message.get('role') == 'tool'] == ['call-1']


def _stub_compact_endpoint_chat(monkeypatch, messages, current_id, prompt_template=''):
    chats_router = importlib.import_module('open_webui.routers.chats')

    async def get_chat(*_args, **_kwargs):
        return SimpleNamespace(id='chat', current_message_id=current_id, chat={})

    async def get_messages(_chat_id):
        return copy.deepcopy(messages)

    async def load_config():
        return {
            'enable': True,
            'prompt_template': prompt_template,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        }

    async def none(*_args, **_kwargs):
        return None

    async def saved(*_args, **_kwargs):
        return True

    monkeypatch.setattr(chats_router.Chats, 'get_chat_by_id_and_user_id', get_chat)
    monkeypatch.setattr(chats_router.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(chats_router, 'publish_event', none)
    monkeypatch.setattr(chats_router, 'check_model_access', none)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', saved)
    return chats_router


def _compact_through_the_endpoint(monkeypatch, messages, current_id, models, summary_model=None):
    chats_router = _stub_compact_endpoint_chat(monkeypatch, messages, current_id)
    chat_module = importlib.import_module('open_webui.utils.chat')
    sent = []

    async def get_many(*_keys):
        return {'chat.context_compaction.model': summary_model} if summary_model else {}

    async def prompt(text, _user):
        return text

    async def generate(_request, form_data=None, **_kwargs):
        sent.append(form_data['messages'])
        return {'choices': [{'message': {'content': 'summary'}, 'finish_reason': 'stop'}]}

    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(compaction, 'prompt_template', prompt)
    monkeypatch.setattr(chat_module, 'generate_chat_completion', generate)
    request = SimpleNamespace(
        state=SimpleNamespace(),
        scope={'type': 'http', 'state': {}},
        receive=None,
        app=SimpleNamespace(state=SimpleNamespace(MODELS=models, redis=None)),
    )
    form = chats_router.CompactChatForm(model='m')
    user = SimpleNamespace(id='user-1', role='user')
    return asyncio.run(chats_router.compact_chat_by_id(request, 'chat', form, user, None)), sent


@pytest.mark.parametrize(
    ('chat_vision', 'summary_model', 'summary_vision', 'image_sent'),
    [(False, None, None, False), (True, 'summary', False, False), (True, 'summary', True, True)],
)
def test_manual_compact_sends_tool_images_only_to_a_summary_model_with_vision(
    monkeypatch, chat_vision, summary_model, summary_vision, image_sent
):
    image = 'data:image/png;base64,iVBORw0KGgo='
    messages = _tool_round_tip_messages()
    messages['a1']['output'] = [
        {'type': 'function_call', 'call_id': 'shot', 'name': 'screenshot', 'arguments': '{}', 'status': 'completed'},
        {
            'type': 'function_call_output',
            'call_id': 'shot',
            'output': [{'type': 'input_text', 'text': 'ok'}, {'type': 'input_image', 'image_url': image}],
            'status': 'completed',
        },
    ]
    models = {
        name: {'id': name, 'info': {'meta': {'capabilities': {'vision': vision}}, 'params': {}}}
        for name, vision in (('m', chat_vision), ('summary', summary_vision))
    }

    result, sent = _compact_through_the_endpoint(monkeypatch, messages, 'a2', models, summary_model)

    assert result['compacted'] is True
    assert (image in json.dumps(sent[0])) is image_sent
    assert ('[image]' in json.dumps(sent[0])) is not image_sent


@pytest.fixture
def stored_files(tmp_path):
    files_model = importlib.import_module('open_webui.models.files')
    stored = []

    def store(name, data, user_id):
        path = tmp_path / name
        path.write_bytes(data)
        stored.append(f'{os.urandom(8).hex()}-{name}')
        form = files_model.FileForm(id=stored[-1], filename=name, path=str(path), meta={'name': name})
        asyncio.run(files_model.Files.insert_new_file(user_id, form))
        return stored[-1]

    yield store
    for file_id in stored:
        asyncio.run(files_model.Files.delete_file_by_id(file_id))


@pytest.mark.parametrize(
    ('author', 'chat_capabilities', 'summary_capabilities', 'media', 'read'),
    [
        (
            'user-1',
            {'audio_input': True},
            None,
            [{'type': 'input_audio', 'input_audio': {'data': 'SUQzLWF1ZGlv', 'format': 'mp3'}}],
            ['clip.mp3', 'photo.png'],
        ),
        (
            'user-1',
            {'audio_input': True, 'video_input': True},
            {},
            [{'type': 'text', 'text': '[audio]'}, {'type': 'text', 'text': '[video]'}],
            ['photo.png'],
        ),
        (
            'other',
            {'audio_input': True, 'video_input': True},
            {'video_input': True},
            [
                {'type': 'text', 'text': '[audio]'},
                {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,bXA0LXZpZGVv'}},
            ],
            ['clip.mp4', 'photo.png'],
        ),
    ],
)
def test_manual_compact_sends_uploaded_audio_and_video_as_the_chat_does(
    monkeypatch, stored_files, author, chat_capabilities, summary_capabilities, media, read
):
    files_utils = importlib.import_module('open_webui.utils.files')
    middleware = importlib.import_module('open_webui.utils.middleware')
    uploads = {
        name: (stored_files(name, data, author), content_type)
        for name, data, content_type in (
            ('clip.mp3', b'ID3-audio', 'audio/mpeg'),
            ('clip.mp4', b'mp4-video', 'video/mp4'),
            ('photo.png', b'png-image', 'image/png'),
        )
    }
    attached = [
        {'type': 'file', 'id': file_id, 'url': file_id, 'content_type': kind} for file_id, kind in uploads.values()
    ]
    messages = {
        'u1': {'id': 'u1', 'parentId': None, 'user_id': author, 'role': 'user', 'content': 'listen', 'files': attached},
        'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'heard it'},
    }
    read_ids = []
    read_file = files_utils.get_image_base64_from_file_id

    async def reading(file_id, user=None):
        read_ids.append(file_id)
        return await read_file(file_id, user=user)

    monkeypatch.setattr(files_utils, 'get_image_base64_from_file_id', reading)
    monkeypatch.setattr(middleware, 'get_image_base64_from_file_id', reading)
    monkeypatch.setattr(middleware.Users, 'get_users_by_user_ids', _get_users_among('other'))
    models = {
        name: {'id': name, 'info': {'meta': {'capabilities': capabilities}, 'params': {}}}
        for name, capabilities in (('m', chat_capabilities), ('summary', summary_capabilities))
        if capabilities is not None
    }
    summary_model = 'summary' if summary_capabilities is not None else None

    result, sent = _compact_through_the_endpoint(monkeypatch, messages, 'a1', models, summary_model)

    assert result['compacted'] is True
    assert sent[0][0]['content'] == [
        {'type': 'text', 'text': 'listen'},
        {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,cG5nLWltYWdl'}},
        *media,
    ]
    assert sorted(read_ids) == sorted(uploads[name][0] for name in read)


def test_manual_compact_sends_an_audio_only_message_as_its_audio(monkeypatch, stored_files):
    file_id = stored_files('clip.wav', b'RIFF-wav-audio', 'user-1')
    attached = [{'type': 'file', 'id': file_id, 'url': file_id, 'content_type': 'audio/wav'}]
    messages = {
        'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': '', 'files': attached},
        'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'heard it'},
    }
    models = {'m': {'id': 'm', 'info': {'meta': {'capabilities': {'audio_input': True}}, 'params': {}}}}

    result, sent = _compact_through_the_endpoint(monkeypatch, messages, 'a1', models)

    assert result['compacted'] is True
    assert sent[0][0]['content'] == [
        {'type': 'input_audio', 'input_audio': {'data': 'UklGRi13YXYtYXVkaW8=', 'format': 'wav'}}
    ]


async def _read_images_as_the_reader(form_data, user=None):
    for message in form_data['messages']:
        for part in message['content'] if isinstance(message.get('content'), list) else []:
            if part.get('type') == 'image_url' and part['image_url']['url'].startswith('/api/'):
                part['image_url']['url'] = f'data:image/png;base64,{user.id if user else "nobody"}'
    return form_data


def _get_users_among(*known_ids):
    users = importlib.import_module('open_webui.models.users')

    async def get_users(user_ids, *_args, **_kwargs):
        return [
            users.UserModel(
                id=user_id,
                role='user',
                email=f'{user_id}@test',
                name=user_id,
                last_active_at=0,
                updated_at=0,
                created_at=0,
            )
            for user_id in user_ids
            if user_id in known_ids
        ]

    return get_users


def test_manual_compact_reads_another_users_images_with_their_access(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    picture = [{'type': 'image', 'url': '/api/v1/files/picture/content'}]
    messages = {
        'u1': {'id': 'u1', 'parentId': None, 'user_id': 'other', 'role': 'user', 'content': 'theirs', 'files': picture},
        'a1': {'id': 'a1', 'parentId': 'u1', 'user_id': 'other', 'role': 'assistant', 'content': 'nice'},
        'u2': {'id': 'u2', 'parentId': 'a1', 'user_id': 'gone', 'role': 'user', 'content': 'lost', 'files': picture},
        'a2': {'id': 'a2', 'parentId': 'u2', 'user_id': 'gone', 'role': 'assistant', 'content': 'ok'},
        'u3': {'id': 'u3', 'parentId': 'a2', 'user_id': 'user-1', 'role': 'user', 'content': 'mine', 'files': picture},
        'a3': {'id': 'a3', 'parentId': 'u3', 'user_id': 'user-1', 'role': 'assistant', 'content': 'done'},
    }
    monkeypatch.setattr(middleware, 'convert_url_images_to_base64', _read_images_as_the_reader)
    monkeypatch.setattr(middleware.Users, 'get_users_by_user_ids', _get_users_among('other'))

    result, sent = _compact_through_the_endpoint(monkeypatch, messages, 'a3', {'m': {'id': 'm', 'info': {}}})

    assert result['compacted'] is True
    assert [message['content'] for message in sent[0][:-1]] == [
        [
            {'type': 'text', 'text': 'theirs'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,other'}},
        ],
        'nice',
        [{'type': 'text', 'text': 'lost'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,nobody'}}],
        'ok',
        [{'type': 'text', 'text': 'mine'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,user-1'}}],
    ]
    assert not any('user_id' in message or 'files' in message for message in sent[0])


@pytest.mark.parametrize(
    ('template', 'head'),
    [
        (
            'Write for {{USER_NAME}}.\nPrevious: {{PREVIOUS_SUMMARY}}\nLast: {{prompt}}\n{{MESSAGES}}',
            'Write for Alice.\nPrevious: earlier {{USER_NAME}}\nLast: latest {{USER_NAME}}\n',
        ),
        (
            'Write for {{USER_NAME}}.\n{{MESSAGES}}',
            '<auto_compaction_context><instruction>This is background from earlier turns. Use it for continuity; '
            'do not answer it as a new request.</instruction><checkpoint_summary><![CDATA[earlier {{USER_NAME}}]]>'
            '</checkpoint_summary></auto_compaction_context>\n\nWrite for Alice.\n',
        ),
    ],
    ids=['previous-summary-variable', 'previous-summary-prepended'],
)
def test_manual_compact_fills_user_variables_only_in_the_summary_template(monkeypatch, template, head):
    from test_chat_routing import _install_task_wire_harness, _task_wire_request

    users = importlib.import_module('open_webui.models.users')
    messages = _tool_round_tip_messages()
    messages['u1'].update(content='quoted {{USER_NAME}} on {{CURRENT_DATE}}', contextSummary='earlier {{USER_NAME}}')
    messages['a1']['output'] = messages['a2'].pop('output')
    messages['a1']['output'][0]['arguments'] = '{"q": "{{USER_EMAIL}}"}'
    messages['u2']['content'] = 'latest {{USER_NAME}}'
    chats_router = _stub_compact_endpoint_chat(monkeypatch, messages, 'a2', template)
    wire = _install_task_wire_harness(monkeypatch)
    request = _task_wire_request('m', {})
    request.app.state.redis = None
    user = users.UserModel(
        id='user-1', role='admin', email='alice@test', name='Alice', last_active_at=0, updated_at=0, created_at=0
    )

    result = asyncio.run(
        chats_router.compact_chat_by_id(request, 'chat', chats_router.CompactChatForm(model='m'), user, None)
    )

    assert result['compacted'] is True
    [prompt] = [message['content'] for message in wire[0]['messages']]
    assert prompt.startswith(head + 'USER: quoted {{USER_NAME}} on {{CURRENT_DATE}}\nASSISTANT: ')
    assert '{\\"q\\": \\"{{USER_EMAIL}}\\"}' in prompt
    assert prompt.endswith('\nTOOL: tool result\nUSER: latest {{USER_NAME}}\nASSISTANT: final')
    assert prompt.count('Alice') == 1


def test_manual_compact_nested_tip_only_is_too_short(monkeypatch):
    messages = {'a1': _tool_round_tip_messages()['a2']}
    saves = []

    async def load_config():
        return {'enable': True, 'prompt_template': '', 'transient_patterns': ()}

    async def get_messages(_chat_id):
        return messages

    async def generate_summary(*_args, **_kwargs):
        raise AssertionError('too-short branches must not summarize')

    async def save(_chat_id, _message_id, _summary, **_kwargs):
        saves.append(True)
        return True

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    chat = SimpleNamespace(
        id='chat',
        current_message_id='a1',
        chat={'history': {'currentId': 'a1', 'messages': messages}},
    )

    result = asyncio.run(compaction.compact_chat_branch(None, None, chat, 'model', {}))

    assert result == {'ok': True, 'compacted': False, 'reason': 'too_short'}
    assert saves == []


def _run_manual_compact(monkeypatch, messages, current_id):
    captured = {}

    async def load_config():
        return {'enable': True, 'prompt_template': '', 'transient_patterns': ()}

    async def get_messages(_chat_id):
        return messages

    async def generate_summary(*args, **kwargs):
        captured['compacted'] = args[4]
        captured['recent'] = args[5]
        return 'summary'

    async def save(chat_id, message_id, summary, **_kwargs):
        messages[message_id]['contextSummary'] = summary
        return True

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    chat = SimpleNamespace(
        id='chat',
        current_message_id=current_id,
        chat={'history': {'currentId': current_id, 'messages': messages}},
    )
    return asyncio.run(compaction.compact_chat_branch(None, None, chat, 'model', {})), captured


def test_manual_compact_summary_input_excludes_system_messages(monkeypatch):
    messages = {
        's1': {'id': 's1', 'parentId': None, 'role': 'system', 'content': 'system policy'},
        'u1': {'id': 'u1', 'parentId': 's1', 'role': 'user', 'content': 'find evidence'},
        'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'answer'},
        'u2': {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'continue'},
    }

    result, captured = _run_manual_compact(monkeypatch, messages, 'u2')

    assert result['compacted'] is True
    assert result['dropped_messages'] == 2
    assert result['kept_messages'] == 1
    assert all(message.get('role') != 'system' for message in captured['compacted'])
    assert all(message.get('role') != 'system' for message in captured['recent'])
    assert [message.get('content') for message in captured['compacted']] == ['find evidence', 'answer']
    assert [message.get('content') for message in captured['recent']] == ['continue']


def test_manual_compact_system_with_nested_checkpoint_tip_is_too_short(monkeypatch):
    tip = _tool_round_tip_messages()['a2']
    tip['parentId'] = 's1'
    tip['output'][0]['contextSummary'] = 'earlier nested checkpoint'
    messages = {
        's1': {'id': 's1', 'parentId': None, 'role': 'system', 'content': 'system policy'},
        'a2': tip,
    }
    saves = []

    async def load_config():
        return {'enable': True, 'prompt_template': '', 'transient_patterns': ()}

    async def get_messages(_chat_id):
        return messages

    async def generate_summary(*_args, **_kwargs):
        raise AssertionError('too-short branches must not summarize')

    async def save(_chat_id, _message_id, _summary, **_kwargs):
        saves.append(True)
        return True

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    chat = SimpleNamespace(
        id='chat',
        current_message_id='a2',
        chat={'history': {'currentId': 'a2', 'messages': messages}},
    )

    result = asyncio.run(compaction.compact_chat_branch(None, None, chat, 'model', {}))

    assert result == {'ok': True, 'compacted': False, 'reason': 'too_short'}
    assert saves == []


@pytest.mark.parametrize(
    ('older_output', 'kept'),
    [
        ([{'type': 'function_call', 'id': 'fc_1'}, {'type': 'function_call', 'id': 'fc_2'}], [None, 'summary']),
        (
            [
                {'type': 'function_call', 'id': 'fc_1'},
                {'type': 'function_call', 'id': 'fc_2'},
                {'type': 'message', 'id': 'msg_1'},
            ],
            [None, 'summary', None],
        ),
        (
            [{'type': 'function_call', 'id': 'fc_1', 'arguments': 'edited'}, {'type': 'function_call', 'id': 'fc_2'}],
            [None, None],
        ),
    ],
    ids=['unchanged', 'continued', 'summarized-part-edited'],
)
def test_summary_saved_after_the_turn_survives_an_older_copy_that_keeps_what_it_summarizes(
    tmp_path, monkeypatch, older_output, kept
):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    makers = {}
    monkeypatch.setattr(chats_model, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chat_messages, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)
    output = [{'type': 'function_call', 'id': 'fc_1'}, {'type': 'function_call', 'id': 'fc_2'}]
    history = {
        'currentId': 'a1',
        'messages': {
            'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'start'},
            'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': '', 'done': True, 'output': output},
        },
    }

    async def summary():
        return 'summary'

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "chat.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)
            await chats_model.Chats.insert_new_chat(
                'chat', 'user-1', chats_model.ChatForm(chat={'history': copy.deepcopy(history)})
            )
            await compaction._summarize_in_background(
                None, summary(), {'chat_id': 'chat', 'message_id': 'a1'}, dict(output[1])
            )
            older = copy.deepcopy(history)
            older['messages']['a1']['output'] = older_output
            await chats_model.Chats.update_chat_by_id('chat', {'history': older})
            return (await chats_model.Chats.get_messages_map_by_chat_id('chat'))['a1']['output']
        finally:
            await engine.dispose()

    assert [item.get('contextSummary') for item in asyncio.run(run())] == kept


@pytest.mark.parametrize('stored_nulls', [{}, {'files': None, 'statusHistory': None}], ids=['clean', 'nulls-on-disk'])
def test_reply_takes_an_image_and_a_status_after_its_summary_was_saved_in_the_background(
    tmp_path, monkeypatch, stored_nulls
):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    builtin = importlib.import_module('open_webui.tools.builtin')
    socket_main = importlib.import_module('open_webui.socket.main')
    makers = {}
    monkeypatch.setattr(chats_model, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chat_messages, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)

    async def image_generations(**_kwargs):
        return [{'url': '/api/v1/files/image-1/content'}]

    async def emit(*_args, **_kwargs):
        return None

    monkeypatch.setattr(builtin, 'image_generations', image_generations)
    monkeypatch.setattr(socket_main.sio, 'emit', emit)
    output = [{'type': 'function_call', 'id': 'fc_1'}]
    reply = {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': '', 'done': False, 'output': output}
    history = {
        'currentId': 'a1',
        'messages': {
            'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'start'},
            'a1': {**reply, **stored_nulls},
        },
    }

    async def summary():
        return 'summary'

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "chat.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)
            await chats_model.Chats.insert_new_chat('chat', 'user-1', chats_model.ChatForm(chat={'history': history}))
            await compaction._summarize_in_background(
                None, summary(), {'chat_id': 'chat', 'message_id': 'a1'}, dict(output[0])
            )
            emitter = await socket_main.get_event_emitter({'user_id': 'user-1', 'chat_id': 'chat', 'message_id': 'a1'})
            await emitter({'type': 'status', 'data': {'description': 'searching', 'done': True}})
            result = await builtin.generate_image(
                'a cat', __request__=object(), __chat_id__='chat', __message_id__='a1'
            )
            stored = (await chats_model.Chats.get_chat_by_id('chat')).chat['history']['messages']['a1']
            return json.loads(result), stored
        finally:
            await engine.dispose()

    result, stored = asyncio.run(run())

    assert result == {'status': 'success', 'images': [{'url': '/api/v1/files/image-1/content'}]}
    assert stored['files'] == [{'type': 'image', 'url': '/api/v1/files/image-1/content'}]
    assert stored['statusHistory'] == [{'description': 'searching', 'done': True}]
    assert [key for key, value in stored.items() if value is None] == []


def test_checkpoint_survives_a_later_save_of_a_reply_stored_with_a_null_marker(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    makers = {}
    monkeypatch.setattr(chats_model, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chat_messages, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)
    history = {
        'currentId': 'a1',
        'messages': {
            'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'start'},
            'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'reply', 'contextSummary': None},
        },
    }

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "chat.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)
            await chats_model.Chats.insert_new_chat('chat', 'user-1', chats_model.ChatForm(chat={'history': history}))
            await chat_messages.ChatMessages.update_context_summary('chat', 'a1', 'checkpoint')
            await chats_model.Chats.upsert_message_to_chat_by_id_and_message_id('chat', 'a1', {'content': 'more'})
            return (await chats_model.Chats.get_messages_map_by_chat_id('chat'))['a1'].get('contextSummary')
        finally:
            await engine.dispose()

    assert asyncio.run(run()) == 'checkpoint'


def test_normalized_checkpoint_survives_interleaved_chat_reconciliation(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')

    @asynccontextmanager
    async def use_session(db=None):
        assert isinstance(db, AsyncSession)
        yield db

    monkeypatch.setattr(chat_messages, 'get_async_db_context', use_session)

    async def run():
        paused = asyncio.Event()
        resume = asyncio.Event()

        class PausingSession(AsyncSession):
            async def flush(self, objects=None):
                paused.set()
                await resume.wait()
                await super().flush(objects)

        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "chat.db"}')
        normal_session = async_sessionmaker(engine, expire_on_commit=False)
        pausing_session = async_sessionmaker(engine, class_=PausingSession, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)

            async with normal_session() as db:
                db.add(chats_model.Chat(id='chat', user_id='user', title='chat', chat={}))
                await chat_messages.ChatMessages.upsert_message(
                    'message',
                    'chat',
                    'user',
                    {'role': 'assistant', 'content': 'before'},
                    db=db,
                )
                await db.commit()

            async with pausing_session() as db:

                async def update_chat():
                    await chat_messages.ChatMessages.upsert_message(
                        'message',
                        'chat',
                        'user',
                        {'role': 'assistant', 'content': 'after'},
                        db=db,
                    )
                    await db.commit()

                chat_update = asyncio.create_task(update_chat())
                await paused.wait()
                async with normal_session() as checkpoint_db:
                    assert await chat_messages.ChatMessages.update_context_summary(
                        'chat',
                        'message',
                        'checkpoint',
                        db=checkpoint_db,
                    )
                resume.set()
                await chat_update

            async with normal_session() as db:
                for stale in ({}, {'contextSummary': None}):
                    await chat_messages.ChatMessages.upsert_message(
                        'message',
                        'chat',
                        'user',
                        {'role': 'assistant', 'content': 'reconciled', **stale},
                        db=db,
                    )
                    await db.commit()
                message = (
                    await db.execute(
                        select(chat_messages.ChatMessage.__table__).where(
                            chat_messages.ChatMessage.id == 'chat-message'
                        )
                    )
                ).first()
                assert message.content == 'reconciled'
                assert message.context_summary == 'checkpoint'
                assert chat_messages.ChatMessages.to_message(message)['contextSummary'] == 'checkpoint'
        finally:
            resume.set()
            await engine.dispose()

    asyncio.run(run())


def test_compaction_cpu_work_is_dispatched_off_the_event_loop(monkeypatch):
    calls = []
    prefix = [
        {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'answer'},
    ]
    messages = [
        *prefix,
        {
            'id': 'u2',
            'parentId': 'a1',
            'role': 'user',
            'content': 'continue',
            'contextSummary': 'summary',
        },
    ]

    async def to_thread(function, *args, **kwargs):
        calls.append(function)
        return function(*args, **kwargs)

    async def load_config():
        return {
            'enable': True,
            'transient_patterns': (),
        }

    async def run():
        _, state = await compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'})
        await compaction.resolve_request_history(state['selected_history'])
        await _compact_request_start(
            None,
            None,
            {'messages': [{'role': 'user', 'content': 'small'}]},
            {},
            'model',
            {},
            {
                'config': {
                    'enable': True,
                    'token_threshold': 1000,
                    'token_cap': 1000,
                    'soft_trigger_ratio': 0,
                }
            },
        )

    monkeypatch.setattr(compaction.asyncio, 'to_thread', to_thread)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    asyncio.run(run())

    assert copy.deepcopy in calls
    assert compaction.find_safe_compaction_boundary in calls
    assert compaction._history_entry_at in calls
    assert compaction.estimate_provider_tokens in calls


def test_checkpoint_preparation_copies_only_the_active_suffix(monkeypatch):
    messages = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'role': 'assistant', 'content': 'old answer'},
        {'id': 'u2', 'role': 'user', 'content': 'checkpoint', 'contextSummary': 'summary'},
        {'id': 'a2', 'role': 'assistant', 'content': 'recent answer'},
        {'id': 'u3', 'role': 'user', 'content': 'current'},
    ]
    copied = []
    real_deepcopy = copy.deepcopy

    async def load_config():
        return {'enable': True, 'transient_patterns': ()}

    def deepcopy(value, memo=None):
        copied.append(value)
        return real_deepcopy(value, memo)

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction.copy, 'deepcopy', deepcopy)
    prepared, state = asyncio.run(compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'}))

    assert copied == [messages[2:]]
    assert _summary_content_of(prepared) is state['summary_message_content']


def test_prepare_disabled_replay_pins_summary_identity(monkeypatch):
    messages = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'u2', 'role': 'user', 'content': 'current', 'contextSummary': 'stored summary'},
    ]

    async def load_config():
        return {'enable': False, 'transient_patterns': ()}

    monkeypatch.setattr(compaction, '_load_config', load_config)
    prepared, state = asyncio.run(compaction.prepare_compaction_messages(messages, {'chat_id': 'chat'}))

    assert _summary_content_of(prepared) is state['summary_message_content']
    assert state['previous_summary'] == 'stored summary'


def test_historical_excerpts_stop_after_the_requested_recent_messages():
    class Poison(dict):
        def get(self, *_args, **_kwargs):
            raise AssertionError('older messages must not be scanned')

    messages = [Poison(), *({'role': 'user', 'content': str(index)} for index in range(32))]
    assert compaction._historical_user_excerpts(messages, 512, 32) == [str(index) for index in range(32)]


def test_excerpt_truncation_does_not_encode_the_full_source():
    class HugeText(str):
        def encode(self, *_args, **_kwargs):
            raise AssertionError('the full source must not be encoded')

    excerpt = compaction._middle_truncate_utf8(HugeText('界' * 1_000_000), 512)
    assert len(excerpt.encode('utf-8')) <= 512


def test_history_is_not_hashed_when_core_cannot_install_the_reader(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    state = {
        'selected_history': (
            [
                {'role': 'user', 'content': 'old'},
                {'role': 'user', 'content': 'current', 'contextSummary': 'summary'},
            ],
            1,
        ),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        },
    }
    monkeypatch.setattr(
        compaction,
        '_canonical_history_entry',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError('history must remain lazy')),
    )

    body = asyncio.run(
        middleware.apply_externalized_refs(
            {'stream': False, 'messages': [{'role': 'user', 'content': 'current'}]},
            state,
        )
    )

    assert body == {'stream': False, 'messages': [{'role': 'user', 'content': 'current'}]}
    assert state['externalized_refs']['registry'] == {}


def test_disabled_refs_never_rewrite_user_content():
    middleware = importlib.import_module('open_webui.utils.middleware')
    content = '<auto_compaction_context><history_ref>history:' + 'a' * 64 + '</history_ref></auto_compaction_context>'
    body = {'messages': [{'role': 'user', 'content': content}]}
    state = {'externalized_refs': {'enable': False}}

    result = asyncio.run(middleware.apply_externalized_refs(body, state))

    assert result is body
    assert result['messages'][0]['content'] == content
    assert 'projection_source_messages' not in state


def test_tool_only_refs_do_not_rewrite_user_content():
    middleware = importlib.import_module('open_webui.utils.middleware')
    content = '<auto_compaction_context><history_ref>history:' + 'a' * 64 + '</history_ref></auto_compaction_context>'
    body = {
        'stream': True,
        'messages': [
            {'role': 'user', 'content': content},
            {'role': 'tool', 'tool_call_id': 'call', 'content': 'large result ' * 1000},
        ],
    }
    state = {
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        }
    }

    result = asyncio.run(middleware.apply_externalized_refs(body, state))

    assert result['messages'][0]['content'] == content
    projected = result['messages'][1]['content']
    assert projected != 'large result ' * 1000
    assert '<auto_compact_ref_truncated>' in projected
    assert re.search(r'tool:[0-9a-f]{64}', projected)


def test_post_filter_payload_controls_ref_catalog():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    hidden = refs.make_ref_entry('filtered secret', kind='tool')
    visible = refs.make_ref_entry('allowed result', kind='tool')
    history = refs.make_ref_entry('filtered history', kind='history')
    assert hidden is not None and visible is not None and history is not None

    filtered_state = {
        'selected_history': history,
        'tool_ref_entries': (hidden,),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        },
    }
    filtered_body = {
        'stream': True,
        'messages': [
            {'role': 'user', 'content': 'filtered'},
            {'role': 'assistant', 'output': []},
        ],
    }

    assert asyncio.run(middleware.apply_externalized_refs(filtered_body, filtered_state)) is filtered_body
    filtered_reader = filtered_state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']
    assert filtered_reader.__externalized_ref_catalog__ == {}

    summary_text = f'preserve {visible.ref}'
    summary = compaction.render_summary_message(summary_text)
    allowed_state = {
        'selected_history': history,
        'previous_summary': summary_text,
        'previous_summary_meta': {},
        'summary_message_content': summary['content'],
        'tool_ref_entries': (hidden, visible),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        },
    }
    allowed = asyncio.run(
        middleware.apply_externalized_refs(
            {'stream': True, 'messages': [summary]},
            allowed_state,
        )
    )
    reader = allowed_state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']

    assert visible.ref in asyncio.run(reader('ls tool')).splitlines()
    assert hidden.ref not in asyncio.run(reader('ls tool')).splitlines()
    assert asyncio.run(reader(f'cat {hidden.ref}')).startswith('Error:')
    assert history.ref in asyncio.run(reader('ls history')).splitlines()
    assert f'<history_ref>{history.ref}</history_ref>' in allowed['messages'][0]['content']

    masked_state = {
        **allowed_state,
        'externalized_refs': {
            **allowed_state['externalized_refs'],
            'registry': {},
            'metadata': {},
        },
    }
    masked = {
        'stream': True,
        'messages': [compaction.render_summary_message(f'filtered {visible.ref}')],
    }

    masked = asyncio.run(middleware.apply_externalized_refs(masked, masked_state))
    masked_reader = masked_state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']
    assert masked_reader.__externalized_ref_catalog__ == {}
    assert '<history_ref>' not in masked['messages'][0]['content']


def _ref_admission_state(refs, seed_entries):
    return {
        'tool_ref_entries': tuple(seed_entries),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 2,
            'registry': {},
            'metadata': {},
        },
    }


def test_post_filter_user_text_tokens_do_not_admit_refs():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool_text = 'raw tool output'
    entry = refs.make_ref_entry(tool_text, kind='tool')
    assert entry is not None

    state = _ref_admission_state(refs, (entry,))
    admitted, has_summary = middleware._post_filter_ref_state(
        [
            {'role': 'user', 'content': f'please read {entry.ref} again'},
            {'role': 'assistant', 'content': f'earlier mention {entry.ref}'},
        ],
        state['tool_ref_entries'],
        None,
    )

    assert admitted == ()
    assert has_summary is False


def test_post_filter_surviving_tool_content_identity_admits_ref():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool_text = 'raw tool output'
    entry = refs.make_ref_entry(tool_text, kind='tool')
    assert entry is not None

    admitted, has_summary = middleware._post_filter_ref_state(
        [
            {'role': 'user', 'content': 'inspect'},
            {'role': 'tool', 'tool_call_id': 'call-1', 'content': tool_text},
        ],
        (entry,),
        None,
    )

    assert admitted == (entry,)
    assert has_summary is False


def test_post_filter_byte_equal_summary_copy_does_not_admit_ref():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool_text = 'raw tool output'
    entry = refs.make_ref_entry(tool_text, kind='tool')
    assert entry is not None
    trusted = compaction.render_summary_message(f'summary mentioning {entry.ref}')['content']
    copied = trusted.encode().decode()
    assert copied == trusted
    assert copied is not trusted

    admitted, has_summary = middleware._post_filter_ref_state(
        [{'role': 'user', 'content': copied}],
        (entry,),
        trusted,
    )

    assert admitted == ()
    assert has_summary is False


def test_post_filter_held_summary_object_admits_ref():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool_text = 'raw tool output'
    entry = refs.make_ref_entry(tool_text, kind='tool')
    assert entry is not None
    trusted = compaction.render_summary_message(f'summary mentioning {entry.ref}')['content']

    admitted, has_summary = middleware._post_filter_ref_state(
        [{'role': 'user', 'content': trusted}],
        (entry,),
        trusted,
    )

    assert [seed.ref for seed in admitted] == [entry.ref]
    assert has_summary is True


def test_post_filter_projected_tool_marker_is_admitted():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    entry = refs.make_ref_entry('raw tool output', kind='tool')
    assert entry is not None

    admitted, has_summary = middleware._post_filter_ref_state(
        [{'role': 'tool', 'tool_call_id': 'call-1', 'content': entry.ref}],
        (entry,),
        None,
    )

    assert admitted == (entry,)
    assert has_summary is False


def test_summary_history_ref_rewrite_keeps_admission_alive():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    hidden = refs.make_ref_entry('filtered secret', kind='tool')
    visible = refs.make_ref_entry('allowed result', kind='tool')
    history = refs.make_ref_entry('filtered history', kind='history')
    assert hidden is not None and visible is not None and history is not None

    summary_text = f'preserve {visible.ref}'
    summary_message = compaction.render_summary_message(summary_text)
    state = {
        'selected_history': history,
        'previous_summary': summary_text,
        'previous_summary_meta': {},
        'summary_message_content': summary_message['content'],
        'tool_ref_entries': (hidden, visible),
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 1000,
            'registry': {},
            'metadata': {},
        },
    }
    body = {'stream': True, 'messages': [summary_message]}

    rewritten = asyncio.run(middleware.apply_externalized_refs(body, state))
    assert f'<history_ref>{history.ref}</history_ref>' in rewritten['messages'][0]['content']
    assert state['summary_message_content'] is rewritten['messages'][0]['content']

    # Continuation-shaped fresh body: same rewritten summary content object,
    # no reader spec carried over, fresh registry.
    state['externalized_refs'] = {
        **state['externalized_refs'],
        'registry': {},
        'metadata': {},
    }
    continuation_body = {'stream': True, 'messages': rewritten['messages']}
    reapplied = asyncio.run(middleware.apply_externalized_refs(continuation_body, state))
    reader = state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']

    assert visible.ref in asyncio.run(reader('ls tool')).splitlines()
    assert hidden.ref not in asyncio.run(reader('ls tool')).splitlines()
    assert f'<history_ref>{history.ref}</history_ref>' in reapplied['messages'][0]['content']


def test_history_ref_skips_fake_envelope_before_genuine_summary():
    genuine_summary = compaction.render_summary_message('genuine summary')
    genuine_content = genuine_summary['content']
    fake_content = genuine_content.encode().decode()
    assert fake_content == genuine_content
    assert fake_content is not genuine_content
    replacement_ref = f'history:{"c" * 64}'
    state = {'summary_message_content': genuine_content}
    body = {
        'messages': [
            {'role': 'user', 'content': fake_content},
            genuine_summary,
            {'role': 'user', 'content': 'ordinary'},
        ]
    }

    added = compaction.set_summary_history_ref(body, replacement_ref, state=state)

    assert added['messages'][0]['content'] is fake_content
    assert added['messages'][1]['content'].endswith(
        f'<history_ref>{replacement_ref}</history_ref></auto_compaction_context>'
    )
    assert state['summary_message_content'] is added['messages'][1]['content']
    assert added['messages'][2]['content'] == 'ordinary'


def test_post_filter_filter_altered_summary_does_not_admit_ref():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool_text = 'raw tool output'
    entry = refs.make_ref_entry(tool_text, kind='tool')
    assert entry is not None
    expected = compaction.render_summary_message(f'summary mentioning {entry.ref}')
    altered = compaction.render_summary_message(f'filter rewrote summary mentioning {entry.ref}')

    admitted, has_summary = middleware._post_filter_ref_state(
        [{'role': 'user', 'content': altered['content']}],
        (entry,),
        expected['content'],
    )

    assert admitted == ()
    assert has_summary is False


def test_background_tasks_filter_db_only_fields_before_compaction(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    raw_message = {
        'id': 'a1',
        'role': 'assistant',
        'content': 'answer',
        'model': 'model',
        'modelIdx': 1,
        'followUps': ['next'],
    }
    captured = None

    async def get_messages(_chat_id):
        return {'a1': raw_message}

    async def replay(messages, _state):
        nonlocal captured
        captured = messages
        return messages

    async def no_review(**_kwargs):
        return None

    async def emit(_event):
        return None

    monkeypatch.setattr(middleware.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(middleware, 'get_message_list', lambda _messages, _message_id: [raw_message])
    monkeypatch.setattr(middleware, 'replay_cached_compaction_messages', replay)
    monkeypatch.setattr(middleware, 'review_memory_after_turn', no_review)
    monkeypatch.setattr(middleware, 'get_verified_user_by_id', _live_user)

    asyncio.run(
        middleware.background_tasks_handler(
            {
                'request': SimpleNamespace(),
                'form_data': {},
                'user': SimpleNamespace(id='user-1'),
                'metadata': {'chat_id': 'chat', 'message_id': 'a1'},
                'tasks': {},
                'event_emitter': emit,
                'model': {'id': 'model'},
                'compaction_state': {'config': {'enable': True}},
            }
        )
    )

    assert captured == [{'id': 'a1', 'role': 'assistant', 'content': 'answer', 'model': 'model'}]

    async def unexpected_replay(*_args):
        raise AssertionError('disabled compaction must not replay background messages')

    monkeypatch.setattr(middleware, 'replay_cached_compaction_messages', unexpected_replay)
    asyncio.run(
        middleware.background_tasks_handler(
            {
                'request': SimpleNamespace(),
                'form_data': {},
                'user': SimpleNamespace(id='user-1'),
                'metadata': {'chat_id': 'chat', 'message_id': 'a1'},
                'tasks': {},
                'event_emitter': emit,
                'model': {'id': 'model'},
                'compaction_state': {'config': {'enable': False}},
            }
        )
    )


def test_soft_prefetch_is_reused_at_the_hard_threshold(monkeypatch):
    calls = 0
    before = 60
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'role': 'assistant', 'content': 'answer'},
        {'id': 'u2', 'role': 'user', 'content': 'new', compaction._BOUNDARY_KEY: True},
    ]

    async def generate_checkpoint(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return (
            'summary',
            {'historical_user_messages': []},
            (history, 2),
            'u2',
        )

    async def save_checkpoint(*_args, **_kwargs):
        return True

    def estimate(body, **_kwargs):
        if any(
            isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
            for message in body['messages']
        ):
            return 20
        return before

    monkeypatch.setattr(compaction, '_generate_checkpoint', generate_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', save_checkpoint)
    body = {'messages': history}
    state = {
        'active_offset': 0,
        'checkpoint_messages': history,
        'checkpoint_history': (history, 2),
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0.5,
            'transient_patterns': (),
        },
    }

    async def run():
        nonlocal before
        metadata = {'chat_id': 'chat'}
        first = await _compact_request_start(None, None, body, metadata, 'model', {}, state)
        assert compaction._BOUNDARY_KEY not in first['messages'][2]
        await state['prefetch_task']
        before = 120
        second = await compaction.compact_transient_provider_payload(None, None, first, metadata, 'model', {}, state)
        assert second['messages'][0]['content'].startswith('<auto_compaction_context>')
        assert second['messages'][0]['content'] is state['summary_message_content']

    asyncio.run(run())
    assert calls == 1


def test_background_summary_folds_every_completed_turn(monkeypatch):
    history = [
        {'id': f'{role[0]}{turn}', 'role': role, 'content': f'{role} {turn}'}
        for turn in range(1, 6)
        for role in ('user', 'assistant')
    ]
    history.append({'id': 'u6', 'role': 'user', 'content': 'user 6'})
    captured = {}

    async def load_config():
        return _compaction_config(soft_trigger_ratio=0.5)

    async def generate_summary(_request, _user, _model_id, _models, _compacted, recent, *_args, **_kwargs):
        captured['recent'] = [message['content'] for message in recent]
        return 'summary'

    async def save_checkpoint(_chat_id, message_id, _summary):
        captured['saved_at'] = message_id

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 60)
    scans_on_event_loop = []
    find_boundary = compaction.find_safe_compaction_boundary

    def scan(*args, **kwargs):
        scans_on_event_loop.append(threading.current_thread() is threading.main_thread())
        return find_boundary(*args, **kwargs)

    monkeypatch.setattr(compaction, 'find_safe_compaction_boundary', scan)

    async def run():
        metadata = {'chat_id': 'chat'}
        prepared, state = await compaction.prepare_compaction_messages(history, metadata)
        await _compact_request_start(None, None, {'messages': prepared}, metadata, 'model', {}, state)
        await state['prefetch_task']

    asyncio.run(run())

    assert captured == {'recent': ['user 6'], 'saved_at': 'u6'}
    assert scans_on_event_loop and not any(scans_on_event_loop)


@pytest.mark.parametrize('pipeline_rebuilds_messages', [False, True])
def test_request_start_summary_is_tracked_through_the_payload_path(monkeypatch, pipeline_rebuilds_messages):
    middleware = importlib.import_module('open_webui.utils.middleware')
    history = [
        {'id': 'u0', 'role': 'user', 'content': 'old user details ' * 300},
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 300},
        {'id': 'u1', 'role': 'user', 'content': 'question'},
    ]
    tokens = compaction.estimate_provider_tokens(
        {'messages': middleware.process_messages_with_output(copy.deepcopy(history))}
    )
    summarized = []

    async def load_config():
        return _compaction_config(token_threshold=tokens * 3 // 2, token_cap=tokens * 3 // 2, soft_trigger_ratio=0.5)

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append([message['content'][:8] for message in compacted])
        await asyncio.Event().wait()

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    async def pipeline_inlet(_request, form_data, _user, _models):
        return json.loads(json.dumps(form_data)) if pipeline_rebuilds_messages else form_data

    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', pipeline_inlet)

    async def run():
        _send, _metadata, _events, state = await _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
        )
        await asyncio.sleep(0)
        record = state['background_summary']
        record['task'].cancel()
        return state['canonical_body']['messages'][record['cut']]['content']

    assert asyncio.run(run()) == 'question'
    assert summarized == [['old user', 'old answ']]


@pytest.mark.parametrize(
    ('reply_output', 'measured_with_summary', 'reply_model'),
    [
        (['text'], False, None),
        (['summary', 'text'], True, None),
        (['text', 'summary', 'text'], False, None),
        (['summary', 'text'], False, 'agent:terminal:claude-code:default'),
    ],
    ids=['measured-before-summary', 'measured-with-summary', 'summary-adopted-by-a-later-leg', 'coding-agent-reply'],
)
def test_reply_usage_starts_the_estimate_only_when_its_request_carried_the_current_summary(
    monkeypatch, reply_output, measured_with_summary, reply_model
):
    middleware = importlib.import_module('open_webui.utils.middleware')
    answer = {
        'type': 'message',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': 'answer'}],
    }
    history = [
        {'id': 'u0', 'role': 'user', 'content': 'old user details ' * 300},
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 300},
        {'id': 'u1', 'role': 'user', 'content': 'question', 'contextSummary': 'summary'},
        {
            'id': 'a1',
            'role': 'assistant',
            'content': 'answer',
            'output': [_adoption_item('summary') if item == 'summary' else answer for item in reply_output],
            'usage': {'prompt_tokens': 2_000, 'completion_tokens': 5},
            **({'model': reply_model} if reply_model else {}),
        },
        {'id': 'u2', 'role': 'user', 'content': 'next question'},
    ]
    summarized = []

    async def load_config():
        return _compaction_config(token_threshold=3_000, token_cap=3_000, soft_trigger_ratio=0.5)

    async def generate_summary(*_args, **_kwargs):
        summarized.append(True)
        return 'next summary'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    async def run():
        _send, _metadata, _events, state = await _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u2'},
            assistant_message_id=None,
        )
        if state.get('prefetch_task') is not None:
            await state['prefetch_task']

    asyncio.run(run())

    assert summarized == ([True] if measured_with_summary else [])


def test_compaction_before_a_request_folds_every_completed_turn(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    history = [
        {'id': 'u0', 'role': 'user', 'content': 'old user details ' * 300},
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 300},
        {'id': 'u1', 'role': 'user', 'content': 'q1'},
        {'id': 'a1', 'role': 'assistant', 'content': 'a1'},
        {'id': 'u2', 'role': 'user', 'content': 'q2'},
        {'id': 'a2', 'role': 'assistant', 'content': 'a2'},
        {'id': 'u3', 'role': 'user', 'content': 'q3'},
    ]
    summarized = []

    async def load_config():
        return _compaction_config(token_threshold=1_000, token_cap=1_000, soft_trigger_ratio=0)

    async def generate_summary(_request, _user, _model_id, _models, compacted_messages, *_args, **_kwargs):
        summarized.append([message['content'][:8] for message in compacted_messages])
        return 'summary'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    send, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3'},
            assistant_message_id=None,
        )
    )

    assert summarized == [['old user', 'old answ', 'q1', 'a1', 'q2', 'a2']]
    assert [message['content'] for message in send['messages'][1:]] == ['q3']


@pytest.mark.parametrize('compaction_enabled', [False, True], ids=['compaction-off', 'compaction-on'])
def test_another_users_images_are_read_with_their_access_and_their_files_dropped(monkeypatch, compaction_enabled):
    middleware = importlib.import_module('open_webui.utils.middleware')
    users = importlib.import_module('open_webui.models.users')
    picture = [{'type': 'image', 'url': '/api/v1/files/picture/content'}]
    history = [
        {'id': 'u0', 'user_id': 'other', 'role': 'user', 'content': 'their photo', 'files': picture},
        {'id': 'a0', 'parentId': 'u0', 'user_id': 'other', 'role': 'assistant', 'content': 'nice', 'model': 'model'},
        {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'my photo', 'files': picture},
    ]

    async def load_config():
        return _compaction_config(token_threshold=100000, token_cap=100000, soft_trigger_ratio=0)

    async def url_images(form_data, user=None):
        for message in form_data['messages']:
            if isinstance(message.get('content'), list):
                for part in message['content']:
                    if part.get('type') == 'image_url' and part['image_url']['url'].startswith('/api/'):
                        part['image_url']['url'] = f'data:image/png;base64,{user.id if user else "nobody"}'
        return form_data

    async def get_users(user_ids, *_args, **_kwargs):
        return [
            users.UserModel(
                id=user_id,
                role='user',
                email=f'{user_id}@test',
                name=user_id,
                last_active_at=0,
                updated_at=0,
                created_at=0,
            )
            for user_id in user_ids
            if user_id == 'other'
        ]

    async def noop(*_args, **_kwargs):
        return None

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    if compaction_enabled:
        monkeypatch.setattr(compaction, '_load_config', load_config)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(middleware, 'convert_url_images_to_base64', url_images)
    monkeypatch.setattr(middleware.Users, 'get_users_by_user_ids', get_users)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)

    send, *_ = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
        )
    )

    user_messages = [message for message in send['messages'] if message['role'] == 'user']
    assert [message['content'] for message in user_messages] == [
        [
            {'type': 'text', 'text': 'their photo'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,other'}},
        ],
        [
            {'type': 'text', 'text': 'my photo'},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,user-1'}},
        ],
    ]
    assert not any('user_id' in message or 'files' in message for message in send['messages'])


def test_summary_excerpts_keep_every_text_part_and_mark_images(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    history = [
        {
            'id': 'u0',
            'role': 'user',
            'content': [{'type': 'text', 'text': 'build the report'}, {'type': 'text', 'text': 'MUST include a chart'}],
            'files': [{'type': 'image', 'url': '/api/v1/files/picture/content'}],
        },
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 300},
        {'id': 'u1', 'role': 'user', 'content': 'q1'},
    ]

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100, soft_trigger_ratio=0)

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    send, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
        )
    )

    summary_message = send['messages'][0]['content']
    assert 'build the report\nMUST include a chart' in summary_message
    assert '<has_multimodal>true</has_multimodal>' in summary_message


def test_turn_end_summary_gets_the_excerpts_of_the_summary_it_extends(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    socket_main = importlib.import_module('open_webui.socket.main')

    def message(message_id, parent_id, role, content, **extra):
        return {'id': message_id, 'parentId': parent_id, 'role': role, 'content': content, **extra}

    messages_map = {
        'u0': message(
            'u0',
            None,
            'user',
            [{'type': 'text', 'text': 'start'}, {'type': 'text', 'text': 'MUST include a chart'}],
            files=[{'type': 'image', 'url': '/api/v1/files/picture/content'}],
        ),
        'a0': message('a0', 'u0', 'assistant', 'a0'),
        'u1': message('u1', 'a0', 'user', 'q1', contextSummary='OLD'),
        'a1': message('a1', 'u1', 'assistant', 'a1'),
        'u2': message('u2', 'a1', 'user', 'q2'),
        'a2': message('a2', 'u2', 'assistant', 'a2'),
    }
    previous_metas = []
    refs_flags = []

    async def generate_summary(*_args, **kwargs):
        previous_metas.append(kwargs.get('previous_summary_meta'))
        refs_flags.append(kwargs.get('externalized_refs_enable'))
        return 'NEW'

    async def noop(*_args, **_kwargs):
        return None

    async def emitter(*_args, **_kwargs):
        return noop

    async def get_messages(_chat_id):
        return messages_map

    async def replay(messages, _state):
        return messages

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(socket_main, 'get_event_emitter', emitter)
    monkeypatch.setattr(middleware.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(middleware, 'replay_cached_compaction_messages', replay)
    monkeypatch.setattr(middleware, 'get_verified_user_by_id', _live_user)
    monkeypatch.setattr(middleware, 'review_memory_after_turn', noop)
    state = {
        'config': _compaction_config(
            token_threshold=1_000, token_cap=1_000, soft_trigger_ratio=0.5, externalized_refs_enable=True
        ),
        'tool_refs_active': False,
    }

    async def run():
        await middleware.background_tasks_handler(
            {
                'request': SimpleNamespace(),
                'form_data': {'model': 'model'},
                'user': SimpleNamespace(id='user-1'),
                'metadata': {'chat_id': 'chat', 'message_id': 'a2'},
                'tasks': {},
                'event_emitter': noop,
                'model': {'id': 'model'},
                'compaction_state': state,
                'completed_compaction': {'usage': {'prompt_tokens': 550, 'completion_tokens': 50, 'total_tokens': 600}},
            }
        )
        await state['completed_prefetch_task']

    asyncio.run(run())

    assert previous_metas[0]['historical_user_messages'] == ['start\nMUST include a chart']
    assert previous_metas[0]['has_multimodal'] is True
    assert refs_flags == [False]


def _history_with_a_large_tool_result():
    big = 'alpha beta gamma ' * 2000 + 'MIDDLE-FACT-42' + ' delta epsilon' * 2000
    return [
        {'id': 'u0', 'role': 'user', 'content': 'look it up'},
        {
            'id': 'a0',
            'role': 'assistant',
            'content': 'answer',
            'output': [
                {
                    'type': 'function_call',
                    'id': 'fc-1',
                    'call_id': 'call-1',
                    'name': 'lookup',
                    'arguments': '{}',
                    'status': 'completed',
                },
                {
                    'type': 'function_call_output',
                    'id': 'fco-1',
                    'call_id': 'call-1',
                    'output': [{'type': 'input_text', 'text': big}],
                    'status': 'completed',
                },
                {
                    'type': 'message',
                    'role': 'assistant',
                    'status': 'completed',
                    'content': [{'type': 'output_text', 'text': 'answer'}],
                },
            ],
        },
        {'id': 'u1', 'role': 'user', 'content': 'question'},
    ]


@pytest.mark.parametrize(
    'stored, stream, summary_sees_middle',
    [(True, True, False), (True, False, False), (False, True, False), (False, False, True)],
)
def test_summary_sees_tool_results_as_the_request_sends_them(monkeypatch, stored, stream, summary_sees_middle):
    middleware = importlib.import_module('open_webui.utils.middleware')
    chat_module = importlib.import_module('open_webui.utils.chat')
    summary_requests = []

    async def load_config():
        return _compaction_config(
            token_threshold=100,
            token_cap=100,
            soft_trigger_ratio=0,
            externalized_refs_enable=True,
            externalized_refs_token_threshold=1000,
        )

    async def summarize(_request, form_data=None, user=None, **_kwargs):
        summary_requests.append(json.dumps(form_data['messages']))
        return {'choices': [{'message': {'content': 'summary'}, 'finish_reason': 'stop'}]}

    async def get_many(*_keys):
        return {}

    async def passthrough(prompt, _user):
        return prompt

    async def noop(*_args, **_kwargs):
        return None

    history = _history_with_a_large_tool_result()
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(compaction, 'prompt_template', passthrough)
    monkeypatch.setattr(chat_module, 'generate_chat_completion', summarize)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history if stored else [])
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}] if stored else history,
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
            stream=stream,
        )
    )

    assert len(summary_requests) == 1
    assert ('MIDDLE-FACT-42' in summary_requests[0]) is summary_sees_middle


@pytest.mark.parametrize(
    'stored, stream, params, middle_sent, reader_offered',
    [
        (True, True, None, False, True),
        (True, False, None, False, False),
        (True, True, {'function_calling': 'legacy'}, False, False),
        (False, False, None, True, False),
    ],
)
def test_stored_tool_results_stay_previews_whatever_the_request_can_offer(
    monkeypatch, stored, stream, params, middle_sent, reader_offered
):
    middleware = importlib.import_module('open_webui.utils.middleware')
    reader_name = importlib.import_module('open_webui.utils.externalized_refs').REF_EXEC_TOOL_NAME
    history = _history_with_a_large_tool_result()
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history if stored else [])

    body, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}] if stored else history,
            params=params,
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
            stream=stream,
        )
    )

    assert ('MIDDLE-FACT-42' in json.dumps(body['messages'])) is middle_sent
    assert (reader_name in [tool['function']['name'] for tool in body.get('tools') or []]) is reader_offered


def test_a_chat_that_sent_refs_links_a_summary_made_without_the_reader(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    tool = {
        'spec': {'name': 'lookup', 'description': 'word ' * 3000, 'parameters': {'type': 'object', 'properties': {}}},
        'callable': lambda: None,
    }
    summaries_saw_previews = []

    async def get_tools(*_args, **_kwargs):
        return {'lookup': tool}

    async def get_filters(*_args, **_kwargs):
        return []

    async def load_config():
        return _compaction_config(
            token_threshold=2500,
            token_cap=2500,
            soft_trigger_ratio=0,
            externalized_refs_enable=True,
            externalized_refs_token_threshold=1000,
        )

    async def generate_summary(*_args, **kwargs):
        summaries_saw_previews.append(kwargs['externalized_refs_enable'])
        return 'summary'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)
    monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=_history_with_a_large_tool_result())
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)

    send, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
            stream=False,
            form_tool_ids=['lookup'],
        )
    )

    assert summaries_saw_previews == [True]
    assert '<history_ref>history:' in send['messages'][0]['content']
    assert [tool['function']['name'] for tool in send['tools']] == ['lookup']
    assert refs.REF_EXEC_TOOL_NAME not in json.dumps(send['tools'])


_PREFIX_HISTORY = [
    {'id': 'u0', 'parentId': None, 'role': 'user', 'content': 'opening question'},
    {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'opening answer'},
    {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'first question ' * 150, 'contextSummary': 'OLD'},
    {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'first answer ' * 150},
    {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'second question ' * 150},
    {'id': 'a2', 'parentId': 'u2', 'role': 'assistant', 'content': 'second answer ' * 150},
    {'id': 'u3', 'parentId': 'a2', 'role': 'user', 'content': 'latest question'},
]


def _quiet_config(**overrides):
    return _compaction_config(
        **{
            'token_threshold': 1_000_000,
            'token_cap': 1_000_000,
            'externalized_refs_enable': True,
            'externalized_refs_token_threshold': 1000,
            **overrides,
        }
    )


def _shared_prefix_harness(monkeypatch, *, summary_replies=(), compaction_model=None, request_filter=None):
    middleware = importlib.import_module('open_webui.utils.middleware')
    chat_module = importlib.import_module('open_webui.utils.chat')
    socket_main = importlib.import_module('open_webui.socket.main')
    current = {
        'config': None,
        'summaries': [],
        'replies': list(summary_replies),
        'hold': False,
        'history': _PREFIX_HISTORY,
    }
    tool = {
        'spec': {'name': 'lookup', 'description': 'find facts', 'parameters': {'type': 'object', 'properties': {}}},
        'callable': lambda: None,
    }

    async def load_config():
        return current['config']

    async def summarize(_request, form_data=None, user=None, **_kwargs):
        current['summaries'].append(
            copy.deepcopy({key: value for key, value in form_data.items() if key != 'metadata'})
        )
        if current['hold']:
            await current['released'].wait()
        if current['replies']:
            return current['replies'].pop(0)
        return {'choices': [{'message': {'content': 'summary'}, 'finish_reason': 'stop'}]}

    async def get_many(*_keys):
        return {'chat.context_compaction.model': compaction_model} if compaction_model else {}

    async def passthrough(prompt, _user):
        return prompt

    async def noop(*_args, **_kwargs):
        return None

    async def emitter(*_args, **_kwargs):
        return noop

    async def get_tools(*_args, **_kwargs):
        return {'lookup': tool}

    async def load_history(_chat_id, _message_id, _citation_source_ids=None):
        return copy.deepcopy(current['history'])

    async def mark_answers(body, __metadata__=None):
        for message in body['messages']:
            if message['role'] == 'assistant' and isinstance(message['content'], str):
                message['content'] += '|F|'
                message['cache_control'] = {'type': 'ephemeral'}
        return body

    async def system_prompt(*_args, **_kwargs):
        return 'MODEL SYSTEM'

    _payload_leg_patches(
        monkeypatch, middleware, request_filter=request_filter or mark_answers, refs_runtime=(True, 1000)
    )
    _payload_leg_drain(monkeypatch, middleware, {'output': []})
    monkeypatch.setattr(middleware, 'load_messages_from_db', load_history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    monkeypatch.setattr(middleware, 'resolve_system_prompt', system_prompt)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(compaction, 'prompt_template', passthrough)
    monkeypatch.setattr(chat_module, 'generate_chat_completion', summarize)
    monkeypatch.setattr(socket_main, 'get_event_emitter', emitter)

    async def send(config, **kwargs):
        current['config'] = config
        current['released'] = asyncio.Event()
        sent, _metadata, _events, state = await _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            **kwargs,
        )
        current['released'].set()
        if isinstance(state.get('prefetch_task'), asyncio.Task):
            await state['prefetch_task']
        return sent, state

    current['send'] = send
    return middleware, current


def _provider_messages(messages):
    return compaction.strip_compaction_marker_keys(messages)


@pytest.mark.parametrize('background', [False, True])
def test_summary_request_repeats_the_prefix_the_chat_sent(monkeypatch, background):
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    _middleware, current = _shared_prefix_harness(monkeypatch)
    threshold = 100_000 if background else 600
    compacting = _quiet_config(
        soft_trigger_ratio=0.001 if background else 0, token_threshold=threshold, token_cap=threshold
    )

    async def run():
        before, _state = await current['send'](_quiet_config())
        current['hold'] = background
        during, _state = await current['send'](compacting)
        return before, during

    before, during = asyncio.run(run())

    assert len(current['summaries']) == 1
    summary = current['summaries'][0]
    sent = _provider_messages(before['messages'])
    read = _provider_messages(summary['messages'])
    assert summary['model'] == 'model'
    assert summary['tools'] == before['tools']
    assert [tool['function']['name'] for tool in summary['tools']] == ['lookup', refs.REF_EXEC_TOOL_NAME]
    assert read[0] == {'role': 'system', 'content': 'MODEL SYSTEM'}
    assert '<history_ref>history:' in read[1]['content']
    assert read[3]['content'].endswith('|F|')
    assert 3 < len(read) - 1 < len(sent)
    assert read[:-1] == sent[: len(read) - 1]
    assert read[-1]['content'].startswith('You are performing an AUTO-COMPACTION CHECKPOINT SUMMARY')
    if background:
        # The summary is still running, and shaping its copy must leave the chat's own send as it was.
        assert (during['messages'], during['tools']) == (before['messages'], before['tools'])


@pytest.mark.parametrize(
    'id_key, summary_key',
    [('message_id', 'summary'), ('checkpoint_message_id', 'context_summary')],
    ids=['chat', 'side-chat'],
)
def test_temporary_chat_hands_its_summary_to_the_client_and_reuses_it(monkeypatch, id_key, summary_key):
    save_checkpoint = compaction._save_checkpoint
    middleware, current = _shared_prefix_harness(monkeypatch)
    socket_main = importlib.import_module('open_webui.socket.main')
    events = []

    async def record(event):
        events.append(event)

    async def emitter(*_args, **_kwargs):
        return record

    async def no_rows(*_args, **_kwargs):
        raise AssertionError('a temporary chat has no stored rows')

    monkeypatch.setattr(socket_main, 'get_event_emitter', emitter)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(compaction.ChatMessages, 'update_context_summary', no_rows)
    current['config'] = _quiet_config(token_threshold=600, token_cap=600)
    client_history = [
        {key: value for key, value in message.items() if key not in {'parentId', 'contextSummary'}}
        for message in _PREFIX_HISTORY
    ]

    def send(messages):
        sent, _metadata, _events, _state = asyncio.run(
            _run_payload_leg(
                middleware,
                copy.deepcopy(messages),
                seeded_metadata={'chat_id': 'temporary:t1', 'user_message_id': 'u3'},
                assistant_message_id=None,
                form_tool_ids=['lookup'],
            )
        )
        return [message['content'] for message in _provider_messages(sent['messages'])]

    first = send(client_history)
    handed = [event['data'] for event in events if summary_key in event.get('data', {})]

    assert len(current['summaries']) == 1
    assert [(data[id_key], data[summary_key]) for data in handed] == [('u3', 'summary')]
    assert '<![CDATA[summary]]>' in first[1]
    assert first[2:] == ['latest question']

    for message in client_history:
        if message['id'] == handed[0][id_key]:
            message['contextSummary'] = handed[0][summary_key]
    assert send(client_history) == first
    assert len(current['summaries']) == 1


@pytest.mark.parametrize('chat_id', ['chat', 'temporary:t1'])
def test_guided_regeneration_keeps_the_question_its_reply_answered(monkeypatch, chat_id):
    middleware, current = _shared_prefix_harness(monkeypatch)
    revised = {
        'id': 'a3',
        'parentId': 'u3',
        'role': 'assistant',
        'content': 'answer to revise',
        'output': [
            {'type': compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, 'id': 'cc_1', 'compaction_summary': 'OLD'},
            {
                'type': 'message',
                'id': 'msg_1',
                'contextSummary': 'LOOP',
                'content': [{'type': 'output_text', 'text': 'answer to revise'}],
            },
        ],
        'contextSummary': 'TURN',
    }

    async def stored_message(_chat_id, message_id):
        return copy.deepcopy(revised) if message_id == 'a3' else None

    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', stored_message)
    current['config'] = _quiet_config()
    client_history = [
        *[{key: value for key, value in message.items() if key != 'parentId'} for message in _PREFIX_HISTORY],
        {'role': 'assistant', 'model': 'model', 'output': copy.deepcopy(revised['output'])},
    ]
    sent, metadata, _events, state = asyncio.run(
        _run_payload_leg(
            middleware,
            client_history if chat_id.startswith('temporary:') else [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'chat_id': chat_id, 'user_message_id': 'u3', 'regeneration_message_id': 'a3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            extra_form={'regeneration_prompt': 'make it shorter'},
        )
    )
    contents = [message['content'] for message in _provider_messages(sent['messages'])]

    assert contents[-3:] == ['latest question', 'answer to revise|F|', 'make it shorter']
    assert not any('TURN' in content or 'LOOP' in content for content in contents if isinstance(content, str))
    # Below the threshold the request reads its latest user message as Core does, instruction included.
    assert metadata['base_user_prompt'] == 'make it shorter'
    record = compaction.context_compaction_adoption_record(state, [], state['checkpoint_messages'])
    assert record is not None and record['compaction_summary'] == 'OLD'


@pytest.mark.parametrize(('crossed_by', 'revised', 'threshold'), [('messages', 200, 900), ('tools', 100, 1200)])
def test_compacting_a_guided_regeneration_keeps_the_question_and_the_revised_reply(
    monkeypatch, crossed_by, revised, threshold
):
    middleware, current = _shared_prefix_harness(monkeypatch)

    async def stored_message(_chat_id, message_id):
        return (
            {'id': 'a3', 'role': 'assistant', 'content': 'answer to revise ' * revised} if message_id == 'a3' else None
        )

    async def get_tools(*_args, **_kwargs):
        spec = {'name': 'lookup', 'description': 'tool specification ' * 1000, 'parameters': {'type': 'object'}}
        return {'lookup': {'spec': spec, 'callable': lambda: None}}

    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', stored_message)
    if crossed_by == 'tools':
        monkeypatch.setattr(middleware, 'get_tools', get_tools)
        current['history'] = [
            {'id': 'u0', 'parentId': None, 'role': 'user', 'content': 'previous question'},
            {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'previous answer'},
            {'id': 'u3', 'parentId': 'a0', 'role': 'user', 'content': 'latest question'},
        ]
    current['config'] = _quiet_config(token_threshold=threshold, token_cap=threshold)
    sent, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3', 'regeneration_message_id': 'a3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            extra_form={'regeneration_prompt': 'make it shorter'},
        )
    )
    contents = [message['content'] for message in _provider_messages(sent['messages'])]

    assert len(current['summaries']) == 1
    assert contents[-3:] == ['latest question', 'answer to revise ' * revised + '|F|', 'make it shorter']


def test_compacting_a_guided_regeneration_keeps_the_tool_round_of_the_revised_reply(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    revised_output = [
        {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}', 'status': 'completed'},
        {
            'type': 'function_call_output',
            'call_id': 'call-1',
            'output': [{'type': 'input_text', 'text': 'tool output ' * 50}],
            'status': 'completed',
        },
        {'type': 'message', 'id': 'msg_1', 'content': [{'type': 'output_text', 'text': 'answer to revise'}]},
    ]

    async def stored_message(_chat_id, message_id):
        if message_id == 'a3':
            return {'id': 'a3', 'role': 'assistant', 'content': 'answer to revise', 'output': revised_output}
        return None

    async def get_tools(*_args, **_kwargs):
        spec = {'name': 'lookup', 'description': 'tool specification ' * 1000, 'parameters': {'type': 'object'}}
        return {'lookup': {'spec': spec, 'callable': lambda: None}}

    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', stored_message)
    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    current['history'] = [
        {'id': 'u0', 'parentId': None, 'role': 'user', 'content': 'previous question'},
        {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'previous answer'},
        {'id': 'u3', 'parentId': 'a0', 'role': 'user', 'content': 'latest question'},
    ]
    current['config'] = _quiet_config(token_threshold=1200, token_cap=1200)
    sent, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3', 'regeneration_message_id': 'a3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            extra_form={'regeneration_prompt': 'make it shorter'},
        )
    )
    tail = [(message['role'], message.get('content')) for message in _provider_messages(sent['messages'])[2:]]

    assert len(current['summaries']) == 1
    assert tail[0] == ('user', 'latest question')
    assert [role for role, _content in tail[1:]] == ['assistant', 'tool', 'assistant', 'user']
    assert tail[-2:] == [('assistant', 'answer to revise|F|'), ('user', 'make it shorter')]


@pytest.mark.parametrize('with_tool_round', [False, True])
def test_guided_regeneration_of_the_first_answer_is_sent_over_the_threshold(monkeypatch, with_tool_round):
    middleware, current = _shared_prefix_harness(monkeypatch)
    revised = {'id': 'a3', 'role': 'assistant', 'content': 'answer to revise'}
    if with_tool_round:
        revised['output'] = [
            {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}', 'status': 'completed'},
            {
                'type': 'function_call_output',
                'call_id': 'call-1',
                'output': [{'type': 'input_text', 'text': 'tool output ' * 50}],
                'status': 'completed',
            },
            {'type': 'message', 'id': 'msg_1', 'content': [{'type': 'output_text', 'text': 'answer to revise'}]},
        ]

    async def stored_message(_chat_id, message_id):
        return revised if message_id == 'a3' else None

    async def get_tools(*_args, **_kwargs):
        spec = {'name': 'lookup', 'description': 'tool specification ' * 1000, 'parameters': {'type': 'object'}}
        return {'lookup': {'spec': spec, 'callable': lambda: None}}

    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', stored_message)
    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    current['history'] = [{'id': 'u3', 'parentId': None, 'role': 'user', 'content': 'latest question'}]
    current['config'] = _quiet_config(token_threshold=1200, token_cap=1200)
    sent, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3', 'regeneration_message_id': 'a3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            extra_form={'regeneration_prompt': 'make it shorter'},
        )
    )
    tail = [(message['role'], message.get('content')) for message in _provider_messages(sent['messages'])[1:]]

    assert current['summaries'] == []
    assert tail[0] == ('user', 'latest question')
    assert [role for role, _content in tail[1:]] == [
        *(['assistant', 'tool'] if with_tool_round else []),
        'assistant',
        'user',
    ]
    assert tail[-2:] == [('assistant', 'answer to revise|F|'), ('user', 'make it shorter')]


def test_summary_after_a_guided_regeneration_reads_only_the_branch(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    _turn_end_harness(monkeypatch, middleware)

    async def noop(*_args, **_kwargs):
        return None

    async def stored_message(_chat_id, message_id):
        return {'id': 'a3', 'role': 'assistant', 'content': 'answer to revise'} if message_id == 'a3' else None

    monkeypatch.setattr(middleware, 'review_memory_after_turn', noop)
    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', stored_message)
    current['config'] = _quiet_config(soft_trigger_ratio=0.5, token_threshold=10_000, token_cap=10_000)

    async def run():
        _sent, _metadata, _events, state = await _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u3', 'regeneration_message_id': 'a3'},
            assistant_message_id=None,
            form_tool_ids=['lookup'],
            extra_form={'regeneration_prompt': 'make it shorter'},
        )
        ctx = _turn_end_ctx(state, noop)
        ctx['metadata'].update({'user_message_id': 'u3', 'regeneration_message_id': 'a3'})
        await middleware.background_tasks_handler(ctx)
        await state['completed_prefetch_task']

    asyncio.run(run())

    assert len(current['summaries']) == 1
    read = [message.get('content') for message in current['summaries'][0]['messages']]
    assert read[-2] == 'latest question' and 'second answer ' * 150 + '|F|' in read
    assert not any('answer to revise' in content or 'make it shorter' in content for content in read[:-1])


@pytest.mark.parametrize('background', [False, True])
def test_summary_repeats_the_previous_turn_when_the_filter_marks_the_last_question(monkeypatch, background):
    async def mark_last_question(body, __metadata__=None):
        last = max(index for index, message in enumerate(body['messages']) if message['role'] == 'user')
        body['messages'][last]['content'] += ' [A]'
        return body

    _middleware, current = _shared_prefix_harness(monkeypatch, request_filter=mark_last_question)
    threshold = 100_000 if background else 600
    compacting = _quiet_config(
        soft_trigger_ratio=0.001 if background else 0, token_threshold=threshold, token_cap=threshold
    )

    async def run():
        current['history'] = _PREFIX_HISTORY[:5]
        previous_turn, _state = await current['send'](_quiet_config())
        current['history'] = _PREFIX_HISTORY
        current['hold'] = background
        await current['send'](compacting)
        return previous_turn

    previous_turn = asyncio.run(run())

    assert len(current['summaries']) == 1
    sent = _provider_messages(previous_turn['messages'])
    read = _provider_messages(current['summaries'][0]['messages'])
    assert sent[-1]['content'] == 'second question ' * 150 + ' [A]'
    assert read[: len(sent)] == sent
    assert read[len(sent)]['content'] == 'second answer ' * 150
    assert read[len(sent) + 1 :] == [read[-1]]
    assert read[-1]['content'].startswith('You are performing an AUTO-COMPACTION CHECKPOINT SUMMARY')


def test_status_breakdown_counts_every_part_of_the_request_it_measured(monkeypatch):
    async def add_turn_note(body, __metadata__=None):
        last = max(index for index, message in enumerate(body['messages']) if message['role'] == 'user')
        body['messages'].insert(last, {'role': 'system', 'content': 'turn note ' * 40})
        for message in body['messages']:
            if compaction.is_summary_message(message):
                message['content'] = [{'type': 'text', 'text': message['content']}]
        return body

    middleware, current = _shared_prefix_harness(monkeypatch, request_filter=add_turn_note)
    recorded = []
    events = []

    async def record_usage(_chat_id, _message_id, snapshot):
        recorded.append(copy.deepcopy(snapshot.get('breakdown')))

    async def capture_emitter(*_args, **_kwargs):
        async def emit(event):
            events.append(copy.deepcopy(event))

        return emit

    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', record_usage)
    monkeypatch.setattr(middleware, 'get_event_emitter', capture_emitter)

    sent, _state = asyncio.run(current['send'](_quiet_config()))

    breakdown = compaction.estimate_send_breakdown(sent)
    emitted = _usage_breakdowns(events)
    assert emitted == [breakdown]
    assert recorded == [breakdown]
    system = [message for message in sent['messages'] if message['role'] == 'system']
    assert [message['content'] for message in system] == ['MODEL SYSTEM', 'turn note ' * 40]
    assert breakdown['system'] == compaction.estimate_body_tokens({'messages': system}) - 3
    [summary] = [message for message in sent['messages'] if isinstance(message['content'], list)]
    assert breakdown['summary'] == compaction.estimate_body_tokens({'messages': [summary]}) - 3
    assert breakdown['tools'] > 0 and breakdown['conversation'] > 0


def test_prefetch_is_skipped_when_a_pipeline_leaves_nothing_before_its_cut(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)

    async def keep_latest_question(_request, form_data, _user, _models):
        return {**form_data, 'messages': form_data['messages'][-1:]}

    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', keep_latest_question)
    prefetching = _quiet_config(soft_trigger_ratio=0.001, token_threshold=100_000, token_cap=100_000)

    sent, state = asyncio.run(current['send'](prefetching))

    assert current['summaries'] == []
    assert 'prefetch_task' not in state
    assert _provider_messages(sent['messages']) == [
        {'role': 'system', 'content': 'MODEL SYSTEM'},
        {'role': 'user', 'content': 'latest question'},
    ]


def _turn_end_harness(monkeypatch, middleware, history=_PREFIX_HISTORY):
    messages_map = {
        **{message['id']: dict(message) for message in history},
        'message': {
            'id': 'message',
            'parentId': history[-1]['id'],
            'role': 'assistant',
            'content': 'latest answer',
            'model': 'model',
        },
    }

    async def get_messages(_chat_id):
        return copy.deepcopy(messages_map)

    async def replay(messages, _state):
        return messages

    monkeypatch.setattr(middleware.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(middleware, 'replay_cached_compaction_messages', replay)
    monkeypatch.setattr(middleware, 'get_verified_user_by_id', _live_user)


async def _live_user(user_id):
    return SimpleNamespace(id=user_id)


def _turn_end_ctx(state, emitter):
    return {
        'request': SimpleNamespace(
            state=SimpleNamespace(),
            app=SimpleNamespace(state=SimpleNamespace(MODELS={'model': {'id': 'model'}})),
            scope={'type': 'http'},
            receive=None,
        ),
        'form_data': {'model': 'model'},
        'user': SimpleNamespace(id='user-1'),
        'metadata': {'chat_id': 'chat', 'message_id': 'message'},
        'tasks': {},
        'event_emitter': emitter,
        'model': {'id': 'model'},
        'compaction_state': state,
        'completed_compaction': {'usage': {'prompt_tokens': 6000, 'completion_tokens': 50, 'total_tokens': 6050}},
    }


def test_turn_end_summary_repeats_the_first_send_of_the_turn(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    _turn_end_harness(monkeypatch, middleware)

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(middleware, 'review_memory_after_turn', noop)

    async def run():
        sent, state = await current['send'](
            _quiet_config(soft_trigger_ratio=0.5, token_threshold=10_000, token_cap=10_000)
        )
        assert current['summaries'] == []
        await middleware.background_tasks_handler(_turn_end_ctx(state, noop))
        await state['completed_prefetch_task']
        return sent

    sent = asyncio.run(run())

    assert len(current['summaries']) == 1
    summary = current['summaries'][0]
    assert summary['tools'] == sent['tools']
    assert _provider_messages(summary['messages'])[:-1] == _provider_messages(sent['messages'])


def test_prefix_that_fails_to_shape_skips_the_request_start_prefetch(monkeypatch):
    async def refuse_answered_tail(body, __metadata__=None):
        if body['messages'][-1]['role'] == 'assistant':
            raise RuntimeError('filter refused')
        return body

    _middleware, current = _shared_prefix_harness(monkeypatch, request_filter=refuse_answered_tail)
    prefetching = _quiet_config(soft_trigger_ratio=0.001, token_threshold=100_000, token_cap=100_000)

    sent, state = asyncio.run(current['send'](prefetching))

    assert current['summaries'] == []
    assert 'prefetch_task' not in state
    assert _provider_messages(sent['messages'])[-1] == {'role': 'user', 'content': 'latest question'}


def test_prefix_that_fails_to_shape_skips_the_turn_end_summary(monkeypatch):
    refusing = {'on': False}

    async def refuse_after_the_send(body, __metadata__=None):
        if refusing['on']:
            raise RuntimeError('filter refused')
        return body

    middleware, current = _shared_prefix_harness(monkeypatch, request_filter=refuse_after_the_send)
    _turn_end_harness(monkeypatch, middleware)
    reviewed = []

    async def noop(*_args, **_kwargs):
        return None

    async def review(**kwargs):
        reviewed.append(kwargs['metadata']['message_id'])

    monkeypatch.setattr(middleware, 'review_memory_after_turn', review)

    async def run():
        _sent, state = await current['send'](
            _quiet_config(soft_trigger_ratio=0.5, token_threshold=10_000, token_cap=10_000)
        )
        refusing['on'] = True
        await middleware.background_tasks_handler(_turn_end_ctx(state, noop))
        return state

    state = asyncio.run(run())

    assert current['summaries'] == []
    assert 'completed_prefetch_task' not in state
    assert reviewed == ['message']


def test_transcript_prompt_reads_tool_results_as_excerpts_at_turn_end(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    history = _history_with_a_large_tool_result()
    history = [
        {**message, 'parentId': history[index - 1]['id'] if index else None} for index, message in enumerate(history)
    ]
    current['history'] = history
    _turn_end_harness(monkeypatch, middleware, history)

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(middleware, 'review_memory_after_turn', noop)

    async def run():
        _sent, state = await current['send'](
            _quiet_config(
                soft_trigger_ratio=0.5,
                token_threshold=10_000,
                token_cap=10_000,
                prompt_template='Summarize:\n{{MESSAGES}}',
            )
        )
        await middleware.background_tasks_handler(_turn_end_ctx(state, noop))
        await state['completed_prefetch_task']

    asyncio.run(run())

    assert len(current['summaries']) == 1
    read = json.dumps(current['summaries'][0]['messages'])
    assert 'alpha beta gamma' in read
    assert 'MIDDLE-FACT-42' not in read


def test_summary_made_at_send_time_repeats_the_prefix_too(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    rules = 'rule ' * 2000

    async def system_prompt(*_args, **_kwargs):
        return rules

    monkeypatch.setattr(middleware, 'resolve_system_prompt', system_prompt)

    async def run():
        before, _state = await current['send'](_quiet_config())
        # The model's system prompt only joins after assembly, so the request-start check stays under the threshold.
        during, _state = await current['send'](_quiet_config(token_threshold=2500, token_cap=2500))
        return before, during

    before, during = asyncio.run(run())

    read = _provider_messages(current['summaries'][0]['messages'])
    assert current['summaries'][0]['tools'] == before['tools']
    assert read[0] == {'role': 'system', 'content': rules}
    assert read[:-1] == _provider_messages(before['messages'])[: len(read) - 1]
    assert '<![CDATA[summary]]>' in during['messages'][1]['content']


def test_summary_request_keeps_the_chat_parameters_but_not_its_output_limits(monkeypatch):
    async def cache_key(body, __metadata__=None):
        return {**body, 'prompt_cache_key': 'chat-1'}

    _middleware, current = _shared_prefix_harness(monkeypatch, request_filter=cache_key)

    async def get_many(*_keys):
        return {'system_model.params': {'temperature': 0.1, 'max_tokens': 32}}

    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    chat_parameters = {
        'reasoning_effort': 'high',
        'thinking': {'type': 'enabled', 'budget_tokens': 2048},
        'max_tokens': 4096,
        'stop': ['END'],
        'response_format': {'type': 'json_object'},
        'n': 2,
        'text': {
            'format': {'type': 'json_schema', 'name': 'verdict', 'schema': {'type': 'boolean'}},
            'verbosity': 'low',
        },
        'stream_options': {'include_usage': True},
        'options': {'temperature': 0.7, 'num_predict': 64, 'custom_params': {'format': 'json', 'top_k': 5}},
    }
    compacting = _quiet_config(soft_trigger_ratio=0, token_threshold=600, token_cap=600)

    async def run():
        before, _state = await current['send'](_quiet_config(), extra_form=chat_parameters)
        await current['send'](compacting, extra_form=chat_parameters)
        return before

    before = asyncio.run(run())

    summary = current['summaries'][0]
    assert {key: before[key] for key in ('reasoning_effort', 'thinking', 'prompt_cache_key')} == {
        'reasoning_effort': 'high',
        'thinking': {'type': 'enabled', 'budget_tokens': 2048},
        'prompt_cache_key': 'chat-1',
    }
    assert {key: summary.get(key) for key in ('reasoning_effort', 'thinking', 'prompt_cache_key')} == {
        key: before[key] for key in ('reasoning_effort', 'thinking', 'prompt_cache_key')
    }
    assert summary['options'] == {'temperature': 0.7, 'custom_params': {'top_k': 5}}
    assert summary['text'] == {'verbosity': 'low'}
    assert summary['stream'] is False
    for key in ('max_tokens', 'stop', 'response_format', 'n', 'stream_options', 'temperature'):
        assert key not in summary


def test_summary_that_calls_a_tool_is_asked_again_without_tools(monkeypatch):
    tool_call = {
        'choices': [
            {
                'message': {'tool_calls': [{'id': 'c', 'type': 'function', 'function': {'name': 'lookup'}}]},
                'finish_reason': 'tool_calls',
            }
        ]
    }
    _middleware, current = _shared_prefix_harness(monkeypatch, summary_replies=[tool_call])
    compacting = _quiet_config(token_threshold=600, token_cap=600)

    sent, _state = asyncio.run(current['send'](compacting))

    first, second = current['summaries']
    assert 'tools' in first
    assert not any(key in second for key in ('tools', 'tool_choice', 'functions', 'function_call'))
    assert second['messages'] == first['messages']
    assert '<![CDATA[summary]]>' in sent['messages'][1]['content']


@pytest.mark.parametrize(
    'chat, key, summarized',
    [
        ({'tool_choice': {'type': 'function', 'function': {'name': 'lookup'}}}, 'tool_choice', 'none'),
        (
            {'functions': [{'name': 'lookup', 'parameters': {}}], 'function_call': {'name': 'lookup'}},
            'function_call',
            'none',
        ),
        ({'function_call': {'name': 'lookup'}}, 'function_call', None),
    ],
)
def test_forced_tool_choice_is_lifted_only_for_the_summary(monkeypatch, chat, key, summarized):
    _middleware, current = _shared_prefix_harness(monkeypatch)
    compacting = _quiet_config(token_threshold=600, token_cap=600)

    sent, _state = asyncio.run(current['send'](compacting, extra_form=chat))

    assert sent[key] == chat[key]
    assert current['summaries'][0].get(key) == summarized
    assert current['summaries'][0]['tools'] == sent['tools']
    assert current['summaries'][0].get('functions') == sent.get('functions')


def _stored_lookup(index, **call):
    return [
        {
            'type': 'function_call',
            'id': f'fc{index}',
            'call_id': f'call{index}',
            'name': 'lookup',
            'status': 'completed',
            **call,
        },
        {
            'type': 'function_call_output',
            'call_id': f'call{index}',
            'status': 'completed',
            'output': [{'type': 'input_text', 'text': f'RESULT {index}'}],
        },
    ]


def _stored_lookup_reply(text, *calls):
    return [
        *(item for call in calls for item in call),
        {
            'type': 'message',
            'id': 'msg',
            'role': 'assistant',
            'status': 'completed',
            'content': [{'type': 'output_text', 'text': text}],
        },
    ]


def test_a_history_ref_reads_back_tool_calls_as_they_were_sent(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    dispatched = {'name': 'call_tool', 'arguments': '{"tool_name":"lookup","params":"{\\"round\\":2}"}'}
    current['history'] = [
        {'id': 'u0', 'parentId': None, 'role': 'user', 'content': 'Look things up'},
        {
            'id': 'a0',
            'parentId': 'u0',
            'role': 'assistant',
            'content': 'Looked them up',
            'output': _stored_lookup_reply(
                'Looked them up',
                _stored_lookup(0, arguments='{"round":0}'),
                _stored_lookup(1, arguments='{"query": "\\u3042"}'),
                _stored_lookup(2, arguments='{"round":2}', provider_function=dispatched),
            ),
        },
        {
            'id': 'u1',
            'parentId': 'a0',
            'role': 'user',
            'content': 'Again',
            'contextSummary': 'Three rounds were looked up',
        },
        {
            'id': 'a1',
            'parentId': 'u1',
            'role': 'assistant',
            'content': 'Looked again',
            'output': _stored_lookup_reply('Looked again', _stored_lookup(3, arguments='{"round":3}')),
        },
        {'id': 'u3', 'parentId': 'a1', 'role': 'user', 'content': 'Continue'},
    ]

    def call_record(index, arguments, name='lookup'):
        function = {'arguments': arguments, 'name': name}
        calls = [{'function': function, 'id': f'call{index}', 'type': 'function'}]
        return [
            {'content': None, 'role': 'assistant', 'tool_calls': calls},
            {'content': f'RESULT {index}', 'role': 'tool', 'tool_call_id': f'call{index}'},
        ]

    expected = '\n'.join(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        for record in [
            {'content': 'Look things up', 'role': 'user'},
            *call_record(0, '{"round":0}'),
            *call_record(1, '{"query": "\\u3042"}'),
            *call_record(2, dispatched['arguments'], 'call_tool'),
            {'content': 'Looked them up', 'role': 'assistant'},
        ]
    )

    sent, state = asyncio.run(current['send'](_quiet_config(soft_trigger_ratio=0)))

    summary = next(message['content'] for message in sent['messages'] if compaction.is_summary_message(message))
    reader = state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']
    ref = re.search(r'<history_ref>(history:[0-9a-f]{64})</history_ref></auto_compaction_context>$', summary).group(1)
    assert asyncio.run(reader(f'cat {ref}')) == expected


def test_a_shared_chat_history_ref_is_the_same_whoever_sends(monkeypatch):
    middleware, current = _shared_prefix_harness(monkeypatch)
    users = importlib.import_module('open_webui.models.users')

    async def url_images(form_data, user=None):
        for message in form_data['messages']:
            for part in message['content'] if isinstance(message.get('content'), list) else []:
                if part.get('type') == 'image_url' and part['image_url']['url'].startswith('/api/'):
                    part['image_url']['url'] = 'data:image/png;base64,AA'
        return form_data

    async def get_users(user_ids, *_args, **_kwargs):
        return [
            users.UserModel(
                id=user_id,
                role='user',
                email=f'{user_id}@test',
                name=user_id,
                last_active_at=0,
                updated_at=0,
                created_at=0,
            )
            for user_id in user_ids
        ]

    monkeypatch.setattr(middleware, 'convert_url_images_to_base64', url_images)
    monkeypatch.setattr(middleware.Users, 'get_users_by_user_ids', get_users)
    picture = [{'type': 'image', 'url': '/api/v1/files/picture/content'}]

    current['history'] = [
        {'id': 'u0', 'parentId': None, 'user_id': 'author-a', 'role': 'user', 'content': 'photo', 'files': picture},
        {'id': 'a0', 'parentId': 'u0', 'user_id': 'author-a', 'role': 'assistant', 'content': 'nice'},
        {'id': 'u1', 'parentId': 'a0', 'user_id': 'author-b', 'role': 'user', 'content': 'q', 'contextSummary': 's'},
        {'id': 'a1', 'parentId': 'u1', 'user_id': 'author-b', 'role': 'assistant', 'content': 'a'},
        {'id': 'u3', 'parentId': 'a1', 'user_id': 'author-b', 'role': 'user', 'content': 'next'},
    ]

    def send_as(sender):
        monkeypatch.setitem(
            globals(),
            '_payload_user',
            lambda: users.UserModel(
                id=sender,
                role='user',
                email=f'{sender}@test',
                name=sender,
                last_active_at=0,
                updated_at=0,
                created_at=0,
            ),
        )
        sent, state = asyncio.run(current['send'](_quiet_config(soft_trigger_ratio=0)))
        summary = next(message['content'] for message in sent['messages'] if compaction.is_summary_message(message))
        ref = re.search(r'<history_ref>(history:[0-9a-f]{64})</history_ref>', summary).group(1)
        return ref, state['externalized_refs']['registry'][middleware.REF_EXEC_TOOL_NAME]['callable']

    author_ref, author_reader = send_as('author-a')
    other_ref, other_reader = send_as('author-b')

    assert other_ref == author_ref
    read = asyncio.run(author_reader(f'cat {author_ref}'))
    assert 'photo' in read and 'nice' in read
    assert asyncio.run(other_reader(f'cat {author_ref}')) == read


def test_a_separate_summary_model_reads_the_messages_without_tools_or_system(monkeypatch):
    _middleware, current = _shared_prefix_harness(monkeypatch, compaction_model='small')
    compacting = _quiet_config(token_threshold=600, token_cap=600)
    models = {'model': {'id': 'model'}, 'small': {'id': 'small'}}

    async def run():
        before, _state = await current['send'](_quiet_config(), models=models)
        await current['send'](compacting, models=models)
        return before

    before = asyncio.run(run())

    summary = current['summaries'][0]
    read = summary['messages']
    assert summary['model'] == 'small'
    assert 'tools' not in summary
    assert read[0]['role'] == 'user'
    assert read[:-1] == compaction._summary_provider_messages(_provider_messages(before['messages'])[1 : len(read)])


@pytest.mark.parametrize(('summary_capabilities', 'noted'), [({}, True), ({'audio_input': True}, False)])
def test_a_separate_summary_model_gets_a_note_for_audio_it_cannot_take(monkeypatch, summary_capabilities, noted):
    _middleware, current = _shared_prefix_harness(monkeypatch, compaction_model='small')
    audio = {'id': 'clip', 'type': 'file', 'content_type': 'audio/wav', 'url': '/api/v1/files/clip/content'}
    current['history'] = [
        {**message, 'files': [audio]} if message['id'] == 'u2' else message for message in _PREFIX_HISTORY
    ]
    models = {
        'model': {'id': 'model'},
        'small': {'id': 'small', 'info': {'meta': {'capabilities': summary_capabilities}}},
    }

    asyncio.run(
        current['send'](
            _quiet_config(token_threshold=600, token_cap=600), models=models, capabilities={'audio_input': True}
        )
    )

    sent_audio = {'type': 'input_audio', 'input_audio': {'url': '/api/v1/files/clip/content'}}
    read = [
        part
        for message in current['summaries'][0]['messages']
        for part in message['content']
        if isinstance(message['content'], list)
    ]
    assert (sent_audio in read) is not noted
    assert ({'type': 'text', 'text': '[audio]'} in read) is noted


def test_a_video_the_model_takes_counts_as_media_in_the_context_estimate(monkeypatch):
    _middleware, current = _shared_prefix_harness(monkeypatch)
    video = {'id': 'clip', 'type': 'file', 'content_type': 'video/mp4', 'url': '/api/v1/files/clip/content'}

    def estimate(files):
        current['history'] = [
            {**message, 'files': files} if message['id'] == 'u2' else message for message in _PREFIX_HISTORY
        ]
        sent, state = asyncio.run(current['send'](_quiet_config(), capabilities={'video_input': True}))
        return sent, state['context_usage']['tokens']

    sent, with_video = estimate([video])
    _, without = estimate([])

    assert any(
        isinstance(message['content'], list)
        and {'type': 'video_url', 'video_url': {'url': '/api/v1/files/clip/content'}} in message['content']
        for message in sent['messages']
    )
    assert with_video - without >= 1000


@pytest.mark.parametrize('background', [False, True])
def test_tool_round_summary_reads_the_round_it_folds_as_sent(monkeypatch, background):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    prefixes = []

    async def generate_summary(*_args, **kwargs):
        prefixes.append(kwargs['prefix_body'])
        return 'S1'

    async def mark_last(body):
        body['messages'][-1]['content'] += '|F|'
        return body

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    spec = [{'type': 'function', 'function': tools['view_file']['spec']}]
    ctx['form_data']['tools'] = spec
    state = ctx['compaction_state']
    state['summary_prefix'] = middleware._summary_prefix_shaper(mark_last)
    ctx['event_emitter'] = current['emitter']
    if background:
        state['config']['soft_trigger_ratio'] = 0.5
        monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body, **_kwargs: 60)
        monkeypatch.setattr(compaction.Chats, 'edit_message_output', _stored_reply({'output': []}))

    async def run():
        await middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx)
        for task in list(compaction._BACKGROUND_SUMMARIES):
            await task

    asyncio.run(run())

    assert len(prefixes) == 1
    assert prefixes[0]['messages'] == [{'role': 'user', 'content': 'start|F|'}]
    assert prefixes[0]['tools'] == spec
    assert ctx['form_data']['messages'] == [{'role': 'user', 'content': 'start'}]


def test_prefix_that_fails_to_shape_skips_the_tool_round_prefetch(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    started = []

    async def generate_summary(*_args, **kwargs):
        started.append(kwargs['prefix_body'])
        return 'S1'

    async def refuse(_body):
        raise RuntimeError('filter refused')

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body, **_kwargs: 60)
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    state = ctx['compaction_state']
    state['summary_prefix'] = middleware._summary_prefix_shaper(refuse)
    state['config']['soft_trigger_ratio'] = 0.5
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    assert started == []
    assert 'background_summary' not in state
    assert len(current['sent']) == 1


def test_tool_round_compaction_reports_a_prefix_that_fails_to_shape(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    socket_main = importlib.import_module('open_webui.socket.main')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])

    async def refuse(_body):
        raise RuntimeError('filter refused')

    async def status_emitter(_metadata):
        return current['emitter']

    monkeypatch.setattr(socket_main, 'get_event_emitter', status_emitter)
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['compaction_state']['summary_prefix'] = middleware._summary_prefix_shaper(refuse)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    statuses = [
        event['data']['description'] for event in current['emitted'] if event.get('type') == 'context_compaction'
    ]
    assert statuses == ['Compacting context', 'Context compaction failed']
    assert current['sent'] == []


def test_compaction_reads_no_attachment_and_leaves_it_on_the_request(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    chat_module = importlib.import_module('open_webui.utils.chat')
    attachment = {'type': 'file', 'id': 'f1', 'name': 'big.txt'}
    history = [
        {'id': 'u0', 'role': 'user', 'content': 'old user details ' * 300, 'files': [attachment]},
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 300},
        {'id': 'u1', 'role': 'user', 'content': 'question'},
    ]
    retrieved = []
    summary_requests = []

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100, soft_trigger_ratio=0)

    async def retrieve(_request, body, _extra_params, _user):
        retrieved.append([(item['id'], item.get('context')) for item in body['metadata'].get('files') or []])
        found = {
            'source': {'id': 'f1', 'name': 'big.txt', 'type': 'file'},
            'document': ['FILE BODY'],
            'metadata': [{'source': 'big.txt'}],
        }
        return body, {'sources': [found]}

    async def summarize(_request, form_data=None, user=None, **_kwargs):
        summary_requests.append(json.dumps(form_data['messages']))
        return {'choices': [{'message': {'content': 'summary'}, 'finish_reason': 'stop'}]}

    async def get_many(*_keys):
        return {}

    async def passthrough(prompt, _user):
        return prompt

    async def rag(_template, context, query):
        return f'{context}\n{query}'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(compaction, 'prompt_template', passthrough)
    monkeypatch.setattr(chat_module, 'generate_chat_completion', summarize)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []}, history=history)
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(middleware, 'chat_completion_files_handler', retrieve)
    monkeypatch.setattr(middleware, 'rag_template', rag)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', False)

    send, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
            file_context=True,
            files=[dict(attachment)],
        )
    )

    assert len(summary_requests) == 1
    assert 'FILE BODY' not in summary_requests[0]
    assert 'Do not discard earlier checkpoint information merely because it is summarized.' in summary_requests[0]
    assert retrieved == [[('f1', None)]]
    assert 'FILE BODY' in send['messages'][-1]['content']
    assert '...[middle omitted]...' in send['messages'][0]['content']
    assert 'max_bytes_per_message="512"' in send['messages'][0]['content']


def _tool_loop_rounds(count):
    items = [
        {'type': 'function_call', 'id': f'fc_{index}', 'call_id': f'call-{index}', 'name': 'lookup', 'arguments': '{}'}
        for index in range(1, count + 1)
    ]
    rounds = [
        [
            {'role': 'assistant', 'content': f'round {index}'},
            {'role': 'tool', 'tool_call_id': f'call-{index}', 'content': f'result {index}'},
        ]
        for index in range(1, count + 1)
    ]
    return items, rounds


def _stored_reply(stored):
    @contextlib.asynccontextmanager
    async def edit_message_output(_chat_id, _message_id):
        yield stored

    return edit_message_output


def _contents(messages):
    return [
        'SUMMARY' if str(message['content']).startswith('<auto_compaction_context>') else message['content']
        for message in messages
    ]


@pytest.mark.parametrize('outcome', ['ready', 'awaited', 'failed', 'rebuilt'])
def test_tool_loop_prepares_a_summary_in_the_background_and_adopts_it(monkeypatch, outcome):
    socket_main = importlib.import_module('open_webui.socket.main')
    items, rounds = _tool_loop_rounds(3)
    question = {'role': 'user', 'content': 'question'}
    before = 60
    summarized = []
    saved = []
    gate = {}

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        if len(summarized) == 1:
            await gate['release'].wait()
            if outcome == 'failed':
                raise RuntimeError('summary provider failed')
        return 'summary'

    async def save(_chat_id, _message_id, update, **_kwargs):
        saved.append([item.get('contextSummary') for item in update['output']])
        return update

    async def noop(*_args, **_kwargs):
        return None

    def estimate(body, **_kwargs):
        return 20 if 'SUMMARY' in _contents(body['messages']) else before

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(compaction.Chats, 'edit_message_output', _stored_reply({'output': []}))
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    async def send(state, round_count):
        output = [dict(item) for item in items] if outcome == 'rebuilt' and round_count == 3 else items
        messages = [question, *(message for group in rounds[:round_count] for message in group)]
        return await compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            'model',
            {},
            state,
            checkpoint_output=output[:round_count],
            checkpoint_carrier=output[round_count - 1],
            checkpoint_message_start=len(messages) - 2,
        )

    async def run():
        nonlocal before
        gate['release'] = asyncio.Event()
        state = {'config': _compaction_config(soft_trigger_ratio=0.5)}
        second = await send(state, 2)
        assert _contents(second['messages']) == ['question', 'round 1', 'result 1', 'round 2', 'result 2']
        assert not summarized and not saved
        await asyncio.sleep(0)
        assert summarized == [['question', 'round 1', 'result 1']]
        if outcome in ('ready', 'rebuilt'):
            gate['release'].set()
            await state['background_summary']['task']
        else:
            before = 120
            asyncio.get_running_loop().call_soon(gate['release'].set)
        return await send(state, 3), state

    third, state = asyncio.run(run())

    if outcome == 'failed':
        assert _contents(third['messages']) == ['SUMMARY', 'round 3', 'result 3']
        assert saved == [[None, None, 'summary']]
        assert len(summarized) == 2
    else:
        assert _contents(third['messages']) == ['SUMMARY', 'round 2', 'result 2', 'round 3', 'result 3']
        assert saved == [[None, 'summary', None]]
        assert len(summarized) == 1
    assert 'background_summary' not in state
    assert _summary_content_of(third['messages']) is state['summary_message_content']


@pytest.mark.parametrize('continued', [[], ['assistant 2']])
def test_tool_loop_adopts_the_request_start_summary_once_it_is_ready(monkeypatch, continued):
    socket_main = importlib.import_module('open_webui.socket.main')
    items, rounds = _tool_loop_rounds(1)
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'user 1'},
        {'id': 'a1', 'role': 'assistant', 'content': 'assistant 1'},
        {'id': 'u2', 'role': 'user', 'content': 'user 2'},
        *({'id': 'a2', 'role': 'assistant', 'content': content} for content in continued),
    ]
    summarized = []
    saved = []
    gate = {}

    async def load_config():
        return _compaction_config(soft_trigger_ratio=0.5)

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        await gate['release'].wait()
        return 'summary'

    async def save_checkpoint(_chat_id, message_id, summary):
        saved.append((message_id, summary))

    async def noop(*_args, **_kwargs):
        return None

    def estimate(body, **_kwargs):
        return 20 if 'SUMMARY' in _contents(body['messages']) else 60

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    async def run():
        gate['release'] = asyncio.Event()
        metadata = {'chat_id': 'chat', 'message_id': 'a2'}
        prepared, state = await compaction.prepare_compaction_messages(history, metadata)
        body = {'messages': prepared}
        body = await _compact_request_start(None, None, body, metadata, 'model', {}, state)
        body = await compaction.compact_transient_provider_payload(None, None, body, metadata, 'model', {}, state)
        assert _contents(body['messages']) == ['user 1', 'assistant 1', 'user 2', *continued]
        gate['release'].set()
        await state['prefetch_task']
        sent = await compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': [*body['messages'], *rounds[0]]},
            metadata,
            'model',
            {},
            state,
            checkpoint_output=items,
            checkpoint_carrier=items[0],
            checkpoint_message_start=len(body['messages']),
        )
        return sent, state

    sent, state = asyncio.run(run())

    assert _contents(sent['messages']) == ['SUMMARY', 'user 2', *continued, 'round 1', 'result 1']
    assert summarized == [['user 1', 'assistant 1']]
    assert saved == [('u2', 'summary')]
    assert _summary_content_of(sent['messages']) is state['summary_message_content']


def test_tool_round_summary_finishing_after_the_turn_is_saved_for_the_next_request(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    items, rounds = _tool_loop_rounds(2)
    stored = {'output': [dict(item) for item in items]}
    gate = {}

    async def generate_summary(*_args, **_kwargs):
        await gate['release'].wait()
        return 'summary'

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 60)
    monkeypatch.setattr(compaction.Chats, 'edit_message_output', _stored_reply(stored))
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    async def run():
        gate['release'] = asyncio.Event()
        state = {'config': _compaction_config(soft_trigger_ratio=0.5)}
        metadata = {'chat_id': 'chat', 'message_id': 'assistant'}
        messages = [{'role': 'user', 'content': 'question'}, *rounds[0], *rounds[1]]
        await compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            metadata,
            'model',
            {},
            state,
            checkpoint_output=items,
            checkpoint_carrier=items[1],
            checkpoint_message_start=3,
        )
        task = state['background_summary']['task']
        repeated = await compaction.start_completed_turn_compaction_prefetch(
            None, None, [], metadata, 'model', {}, state, {'total_tokens': 60}
        )
        gate['release'].set()
        await task
        return repeated

    assert asyncio.run(run()) is None
    assert [item.get('contextSummary') for item in stored['output']] == [None, 'summary']


@pytest.mark.parametrize(
    ('adopted', 'round_pending', 'repeats'),
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_turn_end_does_not_repeat_a_summary_started_with_the_request(monkeypatch, adopted, round_pending, repeats):
    async def completed_turn_checkpoint(*_args, **_kwargs):
        return 'summary'

    monkeypatch.setattr(compaction, '_completed_turn_checkpoint', completed_turn_checkpoint)

    async def run():
        started = asyncio.create_task(asyncio.sleep(0, 'summary'))
        state = {
            'config': _compaction_config(soft_trigger_ratio=0.5),
            'prefetch_task': started,
            'durable_compacted': adopted,
        }
        if round_pending:
            state['background_summary'] = {'task': started, 'cut': 3, 'carrier': {}}
        task = await compaction.start_completed_turn_compaction_prefetch(
            None, None, [], {'chat_id': 'chat', 'message_id': 'a1'}, 'model', {}, state, {'total_tokens': 60}
        )
        await started
        if task is not None:
            await task
        return task

    assert (asyncio.run(run()) is not None) == repeats


async def _compact_request_start(request, user, body, metadata, model_id, models, state, **kwargs):
    body = await compaction.compact_provider_payload(request, user, body, metadata, model_id, models, state, **kwargs)
    body, _ = await compaction.compact_planned_provider_payload(request, user, body, metadata, model_id, models, state)
    return body


def _compaction_config(**overrides):
    config = {
        'enable': True,
        'token_threshold': 100,
        'token_cap': 100,
        'prompt_template': '',
        'soft_trigger_ratio': 0,
        'transient_patterns': (),
    }
    config.update(overrides)
    return config


def _estimate_compacted_when_summarized(body):
    return (
        20
        if any(
            isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
            for message in body['messages']
        )
        else 120
    )


def test_nested_compact_pins_summary_identity(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')

    async def generate_summary(*_args, **_kwargs):
        return 'FOLDED'

    async def save(_chat_id, _message_id, update, **_kwargs):
        return update

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)
    monkeypatch.setattr(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    carrier = {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}'}
    output = [carrier]
    messages = [
        {'id': 'user', 'role': 'user', 'content': 'start'},
        {'id': 'assistant', 'role': 'assistant', 'content': '', 'output': output},
        {'id': 'user2', 'role': 'user', 'content': 'follow-up'},
    ]
    state = {'config': _compaction_config()}

    candidate = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            'model',
            {},
            state,
            checkpoint_output=output,
            checkpoint_carrier=carrier,
            checkpoint_message_start=1,
        )
    )

    assert _summary_content_of(candidate['messages']) is state['summary_message_content']


def test_boundary_compact_pins_summary_identity(monkeypatch):
    async def generate_summary(*_args, **kwargs):
        return 'BOUNDARY'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)

    messages = [
        {'role': 'user', 'content': 'old question'},
        {'role': 'assistant', 'content': 'old answer'},
        {'role': 'user', 'content': 'new question'},
    ]
    state = {'config': _compaction_config()}

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert _summary_content_of(compacted['messages']) is state['summary_message_content']


def test_transient_sends_largest_compaction_when_estimate_stays_over_threshold(monkeypatch):
    compacted_ranges = []

    async def generate_summary(_request, _user, _model_id, _models, compacted_messages, *_args, **_kwargs):
        compacted_ranges.append([message['content'] for message in compacted_messages])
        return f'SUMMARY-{len(compacted_ranges)}'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    messages = [
        {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'user', 'content': 'q2'},
        {'role': 'assistant', 'content': 'a2'},
        {'role': 'user', 'content': 'q3'},
    ]
    state = {'config': _compaction_config()}

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert compacted_ranges == [['q1', 'a1', 'q2', 'a2']]
    assert _summary_content_of(compacted['messages']) is state['summary_message_content']
    assert 'SUMMARY-1' in state['summary_message_content']
    assert compacted['messages'][1:] == [{'role': 'user', 'content': 'q3'}]
    assert state['pending_context_usage']['tokens'] == 120


def test_transient_keeps_existing_summary_when_nothing_new_to_compact(monkeypatch):
    async def generate_summary(*_args, **_kwargs):
        raise AssertionError('the existing summary alone must not be summarized again')

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    summary_message = compaction.render_summary_message('EXISTING', {})
    tails = [
        [{'role': 'user', 'content': 'large question'}],
        [
            {'role': 'user', 'content': 'large question'},
            {
                'role': 'assistant',
                'content': '',
                'tool_calls': [{'id': 't1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}],
            },
            {'role': 'tool', 'tool_call_id': 't1', 'content': 'result'},
        ],
    ]
    for tail in tails:
        body = {'messages': [{'role': 'system', 'content': 'policy'}, summary_message, *tail]}
        state = {
            'config': _compaction_config(),
            'previous_summary': 'EXISTING',
            'previous_summary_meta': {},
        }

        result = asyncio.run(
            compaction.compact_transient_provider_payload(
                None,
                None,
                body,
                {'chat_id': 'local:unit'},
                'model',
                {},
                state,
            )
        )

        assert result is body


def test_transient_mid_chain_system_goes_only_to_summary_input(monkeypatch):
    compacted_ranges = []

    async def generate_summary(_request, _user, _model_id, _models, compacted_messages, *_args, **_kwargs):
        compacted_ranges.append([(message['role'], message['content']) for message in compacted_messages])
        return 'SUMMARY'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    messages = [
        {'role': 'system', 'content': 'policy'},
        {'role': 'user', 'content': 'q1'},
        {'role': 'assistant', 'content': 'a1'},
        {'role': 'system', 'content': 'turn note'},
        {'role': 'user', 'content': 'q2'},
    ]
    state = {'config': _compaction_config()}

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert compacted_ranges == [[('user', 'q1'), ('assistant', 'a1'), ('system', 'turn note')]]
    assert compacted['messages'][0] == {'role': 'system', 'content': 'policy'}
    assert _summary_content_of(compacted['messages']) is state['summary_message_content']
    assert compacted['messages'][2:] == [{'role': 'user', 'content': 'q2'}]


def test_transient_system_note_alone_is_not_new_compaction_content(monkeypatch):
    summary_calls = []

    async def generate_summary(*_args, **_kwargs):
        summary_calls.append(True)
        return 'NEW'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    messages = [
        {'role': 'system', 'content': 'policy'},
        compaction.render_summary_message('PREV'),
        {'role': 'system', 'content': 'turn note'},
        {'role': 'user', 'content': 'q_latest'},
    ]
    state = {'config': _compaction_config(), 'previous_summary': 'PREV', 'previous_summary_meta': {}}

    compacted = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': copy.deepcopy(messages)},
            {'chat_id': 'local:unit'},
            'model',
            {},
            state,
        )
    )

    assert summary_calls == []
    assert compacted['messages'] == messages


def test_transient_stops_when_uncompacted_history_has_no_safe_cut(monkeypatch):
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    messages = [
        {'role': 'user', 'content': 'q1'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': 'open', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}],
        },
        {'role': 'user', 'content': 'q2'},
    ]

    with pytest.raises(RuntimeError, match='no complete earlier user turn'):
        asyncio.run(
            compaction.compact_transient_provider_payload(
                None,
                None,
                {'messages': messages},
                {'chat_id': 'local:unit'},
                'model',
                {},
                {'config': _compaction_config()},
            )
        )


def test_nested_compact_sends_candidate_when_estimate_stays_over_threshold(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    saved = []

    async def generate_summary(*_args, **_kwargs):
        return 'FOLDED'

    async def save(_chat_id, message_id, update, **_kwargs):
        saved.append((message_id, update['output'][0]['contextSummary']))
        return update

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    monkeypatch.setattr(compaction.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    carrier = {'type': 'function_call', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}'}
    output = [carrier]
    messages = [
        {'id': 'user', 'role': 'user', 'content': 'start'},
        {'id': 'assistant', 'role': 'assistant', 'content': '', 'output': output},
        {'id': 'user2', 'role': 'user', 'content': 'follow-up'},
    ]
    state = {'config': _compaction_config()}

    candidate = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            'model',
            {},
            state,
            checkpoint_output=output,
            checkpoint_carrier=carrier,
            checkpoint_message_start=1,
        )
    )

    assert _summary_content_of(candidate['messages']) is state['summary_message_content']
    assert candidate['messages'][1:] == messages[1:]
    assert saved == [('assistant', 'FOLDED')]


def test_compact_provider_saves_largest_checkpoint_when_estimate_stays_over_threshold(monkeypatch):
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'q1'},
        {'id': 'a1', 'role': 'assistant', 'content': 'a1'},
        {'id': 'u2', 'role': 'user', 'content': 'q2', compaction._BOUNDARY_KEY: True},
        {'id': 'a2', 'role': 'assistant', 'content': 'a2'},
        {'id': 'u3', 'role': 'user', 'content': 'q3'},
    ]
    saved = []

    async def generate_checkpoint(*args, checkpoint_history=None, **_kwargs):
        compacted_messages = args[7]
        return f'SUM-{len(compacted_messages)}', {}, checkpoint_history, history[checkpoint_history[1]]['id']

    async def save_checkpoint(chat_id, message_id, summary):
        saved.append((chat_id, message_id, summary))

    monkeypatch.setattr(compaction, '_generate_checkpoint', generate_checkpoint)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    state = {
        'active_offset': 0,
        'checkpoint_messages': history,
        'checkpoint_history': (history, 2),
        'config': _compaction_config(),
    }

    compacted = asyncio.run(
        _compact_request_start(
            None, None, {'messages': copy.deepcopy(history)}, {'chat_id': 'chat'}, 'model', {}, state
        )
    )

    assert compacted['messages'][0]['content'] is state['summary_message_content']
    assert 'SUM-4' in state['summary_message_content']
    assert compacted['messages'][1:] == [{'id': 'u3', 'role': 'user', 'content': 'q3'}]
    assert saved == [('chat', 'u3', 'SUM-4')]
    assert state['checkpoint_history'] == (history, 4)
    assert state['pending_context_usage']['tokens'] == 120


def test_compact_provider_keeps_existing_summary_when_nothing_new_to_compact(monkeypatch):
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'q1'},
        {'id': 'a1', 'role': 'assistant', 'content': 'a1'},
        {'id': 'u2', 'role': 'user', 'content': 'large question'},
    ]

    async def generate_checkpoint(*_args, **_kwargs):
        raise AssertionError('the existing summary alone must not be summarized again')

    monkeypatch.setattr(compaction, '_generate_checkpoint', generate_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)
    body = {'messages': [compaction.render_summary_message('EXISTING', {}), copy.deepcopy(history[2])]}
    state = {
        'active_offset': 2,
        'checkpoint_messages': history,
        'previous_summary': 'EXISTING',
        'previous_summary_meta': {},
        'config': _compaction_config(),
    }

    result = asyncio.run(_compact_request_start(None, None, body, {'chat_id': 'chat'}, 'model', {}, state))

    assert result['messages'] == body['messages']


def test_stateful_continuation_sends_only_current_output():
    middleware = importlib.import_module('open_webui.utils.middleware')
    body = {
        'model': 'model',
        'messages': [
            {'role': 'system', 'content': 'policy'},
            {'role': 'user', 'content': 'start'},
            {
                'role': 'assistant',
                'tool_calls': [{'id': 'call-a', 'function': {'name': 'a', 'arguments': '{}'}}],
            },
            {'role': 'tool', 'tool_call_id': 'call-a', 'content': 'result a'},
            {
                'role': 'assistant',
                'tool_calls': [{'id': 'call-b', 'function': {'name': 'b', 'arguments': '{}'}}],
            },
            {'role': 'tool', 'tool_call_id': 'call-b', 'content': 'result b'},
        ],
    }
    stateful = middleware._stateful_continuation_body(body, 'response-b', {'call-b'})
    assert stateful['previous_response_id'] == 'response-b'
    assert stateful['messages'] == [body['messages'][-1]]


def test_tool_stream_preserves_nested_checkpoint_and_append_only_legs(monkeypatch):  # noqa: C901
    middleware = importlib.import_module('open_webui.utils.middleware')
    current = {}

    def response(delta):
        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(delta)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    def tool_response(call_id, name):
        return response(
            {
                'choices': [
                    {
                        'delta': {
                            'tool_calls': [
                                {
                                    'index': 0,
                                    'id': call_id,
                                    'type': 'function',
                                    'function': {'name': name, 'arguments': '{}'},
                                }
                            ]
                        },
                        'finish_reason': 'tool_calls',
                    }
                ]
            }
        )

    async def generate(_request, candidate, _user, **_kwargs):
        current['sent'].append(copy.deepcopy(candidate))
        return current['replies'].pop(0)

    image = 'data:image/png;base64,AAAA'

    async def process_result(_request, name, result, *_args):
        # fetch_url returns an image, so the loop adds its own user message carrying it.
        return result, [{'type': 'image', 'url': image}] if name == 'fetch_url' else [], []

    async def keep_image(_request, url, *_args):
        return url

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(_key, default=None):
        return default

    async def title(_chat_id):
        return ''

    async def generate_summary(*_args, **kwargs):
        return 'FOLDED'

    async def save(_chat_id, _message_id, update, **_kwargs):
        current['saved'].append(copy.deepcopy(update))
        return update

    async def view_file():
        return 'result-a'

    async def fetch_url():
        return 'result-b'

    def estimate(body):
        return (
            20
            if any(
                isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
                for message in body['messages']
            )
            else 120
        )

    def make_ctx(enabled):
        tools = {
            name: {
                'spec': {'name': name, 'parameters': {'type': 'object', 'properties': {}}},
                'callable': function,
            }
            for name, function in (('view_file', view_file), ('fetch_url', fetch_url))
        }
        metadata = {
            'chat_id': 'chat',
            'message_id': 'assistant',
            'user_prompt': 'start',
            'params': {'tool_approval_mode': 'full'},
            'tools': tools,
        }
        metadata.setdefault('enabled_filter_ids', [])
        ctx = {
            'request': SimpleNamespace(
                state=SimpleNamespace(max_tool_call_iterations=5),
                app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={})),
            ),
            'form_data': {
                'model': 'model',
                'stream': True,
                'messages': [{'role': 'user', 'content': 'start'}],
                'metadata': metadata,
            },
            'user': SimpleNamespace(id='user-1'),
            'model': {'id': 'model', 'info': {'meta': {'capabilities': {}}}},
            'metadata': metadata,
            'events': [],
            'tasks': {},
            'event_emitter': noop,
            'event_caller': None,
            'compaction_state': {
                'config': {
                    'enable': enabled,
                    'token_threshold': 100,
                    'token_cap': 100,
                    'prompt_template': '',
                    'soft_trigger_ratio': 0,
                    'transient_patterns': (),
                    'externalized_refs_enable': False,
                    'externalized_refs_token_threshold': 10_000,
                },
                'checkpoint_messages': [
                    {'id': 'user', 'role': 'user', 'content': 'start'},
                    {'id': 'assistant', 'role': 'assistant', 'content': ''},
                ],
                'externalized_refs': {'enable': False},
            },
        }
        ctx['compaction_state']['canonical_body'] = ctx['form_data']
        ctx['compaction_state']['last_send_body'] = ctx['form_data']
        return ctx

    real_compact = middleware._compact_final_provider_payload

    async def compact(*args, **kwargs):
        output = kwargs['checkpoint_output']
        carrier = kwargs['checkpoint_carrier']
        carrier_index = next(index for index, item in enumerate(output) if item is carrier)
        assert carrier['type'] == 'function_call'
        current['carrier_indices'].append(carrier_index)
        return await real_compact(*args, **kwargs)

    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', False)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', False)
    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(middleware, 'process_tool_result', process_result)
    monkeypatch.setattr(middleware, 'store_tool_result_image', keep_image)
    monkeypatch.setattr(middleware, 'get_citation_source_from_tool_result', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(middleware, 'machine_event_handler', noop)
    monkeypatch.setattr(middleware, 'get_system_oauth_token', noop)
    monkeypatch.setattr(middleware, 'outlet_filter_handler', noop)
    monkeypatch.setattr(middleware, 'background_tasks_handler', noop)
    monkeypatch.setattr(middleware, 'clear_response_stream', noop)
    monkeypatch.setattr(middleware, 'save_response_stream', noop)
    monkeypatch.setattr(middleware, 'publish_chat_finished_event', noop)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(middleware.Chats, 'get_chat_title_by_id', title)
    monkeypatch.setattr(middleware, '_compact_final_provider_payload', compact)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    socket_main = importlib.import_module('open_webui.socket.main')
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    async def run_case(enabled, replies, first=('call-a', 'view_file')):
        current.update(sent=[], saved=[], carrier_indices=[], replies=replies)
        ctx = make_ctx(enabled)
        await middleware.streaming_chat_response_handler(tool_response(*first), ctx)
        return copy.deepcopy(current)

    def replies():
        return [
            tool_response('call-b', 'fetch_url'),
            tool_response('call-c', 'view_file'),
            response({'choices': [{'delta': {'content': 'done'}, 'finish_reason': 'stop'}]}),
        ]

    def assert_append_only(sent):
        # Every leg must extend the previous one byte for byte, so the provider cache survives the loop.
        assert len(sent) == 3
        for previous, following in zip(sent, sent[1:]):
            assert following['messages'][: len(previous['messages'])] == previous['messages']

    def assert_tool_results(final):
        tools = [message for message in final if message['role'] == 'tool']
        assert [message['content'] for message in tools] == ['result-a', 'result-b', 'result-a']
        images = [message for message in final if message['role'] == 'user' and isinstance(message['content'], list)]
        assert [message['content'][1]['image_url']['url'] for message in images] == [image]

    folded = asyncio.run(run_case(True, replies()))
    assert folded['saved']
    assert any(
        item.get('contextSummary') == 'FOLDED'
        for update in folded['saved']
        for item in update.get('output', [])
        if isinstance(item, dict)
    )
    assert folded['carrier_indices'][0] == 0
    assert folded['carrier_indices'][1] > 0
    summaries = [
        [
            message
            for message in body['messages']
            if isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
        ]
        for body in folded['sent']
    ]
    assert len(summaries[0]) == 1
    assert summaries[2] == summaries[1] == summaries[0]
    assert_append_only(folded['sent'])
    assert_tool_results(folded['sent'][2]['messages'])

    plain = asyncio.run(run_case(False, replies()))
    assert plain['sent'][0]['messages'][0] == {'role': 'user', 'content': 'start'}
    assert_append_only(plain['sent'])
    final = plain['sent'][2]['messages']
    assert [message['role'] for message in final] == [
        'user',
        'assistant',
        'tool',
        'assistant',
        'tool',
        'user',
        'assistant',
        'tool',
    ]
    assert_tool_results(final)
    rebuilt = middleware.process_messages_with_output([{'role': 'assistant', 'output': plain['saved'][-1]['output']}])
    assert [message for message in rebuilt if message['role'] == 'tool'] == [
        message for message in final if message['role'] == 'tool'
    ]


def test_transient_messages_use_core_provenance_before_regex_fallback():
    patterns = (re.compile(r'^injected:'),)
    assert compaction._is_transient_message(
        {'role': 'user', 'content': 'ordinary', 'meta': {'internal': True, 'type': 'subagent'}},
        patterns,
    )
    assert compaction._is_transient_message({'role': 'user', 'content': '  injected:value'}, patterns)
    assert not compaction._is_transient_message({'role': 'user', 'content': 'ordinary'}, patterns)


# ---- v0.11.3 merge: canonical/send split, send copies, and ref apply contracts ----


def _payload_leg_patches(monkeypatch, middleware, *, request_filter=None, refs_runtime=None):
    async def noop(*_args, **_kwargs):
        return None

    async def config_get(_key, default=None):
        return default

    async def pipeline_inlet(_request, form_data, _user, _models):
        return form_data

    async def url_images(form_data, user=None):
        return form_data

    async def system_prompt(*_args, **_kwargs):
        return None

    def apply_params(form_data, _model):
        return form_data

    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(middleware.Chats, 'get_chat_by_id', noop)
    monkeypatch.setattr(middleware.Chats, 'get_chat_metadata_by_id', noop)
    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', pipeline_inlet)
    monkeypatch.setattr(middleware, 'convert_url_images_to_base64', url_images)
    monkeypatch.setattr(middleware, 'resolve_system_prompt', system_prompt)
    monkeypatch.setattr(middleware, 'apply_params_to_form_data', apply_params)
    monkeypatch.setattr(middleware, 'get_event_emitter', noop)
    monkeypatch.setattr(middleware, 'get_event_call', noop)
    monkeypatch.setattr(middleware, 'get_system_oauth_token', noop)
    monkeypatch.setattr(middleware, 'get_system_model_id', lambda model_id, *args, **kwargs: model_id)
    if refs_runtime is not None:

        async def runtime():
            return refs_runtime

        monkeypatch.setattr(middleware, '_runtime_externalized_refs_config', runtime)
    if request_filter is not None:

        async def process(**kwargs):
            if kwargs.get('filter_type') == 'request' and kwargs.get('filter_functions'):
                return await kwargs['filter_functions'][0](
                    body=kwargs['form_data'],
                    __metadata__=kwargs.get('extra_params', {}).get('__metadata__'),
                ), {}
            return kwargs['form_data'], {}

        async def get_filters(*_args, **_kwargs):
            return [request_filter]

        monkeypatch.setattr(middleware, 'process_filter_functions', process)
        monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
        monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)


def _payload_leg_drain(monkeypatch, middleware, stored, history=None, seed=None, stub_execute=True):
    async def get_message(_chat_id, _message_id):
        return stored

    async def get_events(_metadata):
        return None, None

    async def upsert(*_args, **_kwargs):
        return stored

    @contextlib.asynccontextmanager
    async def edit_output(_chat_id, _message_id):
        yield stored

    async def execute(*_args, **_kwargs):
        return {}, 'result', None, None

    async def load_history(_chat_id, _message_id, _citation_source_ids=None):
        return [{'user_id': 'user-1', **message} for message in history]

    async def prepare(messages, _metadata):
        return messages, {'config': {'enable': False}, **(seed or {})}

    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', get_message)
    monkeypatch.setattr(middleware, 'get_event_emitter_and_caller', get_events)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', upsert)
    monkeypatch.setattr(middleware.Chats, 'edit_message_output', edit_output)
    if stub_execute:
        monkeypatch.setattr(middleware, 'execute_tool_call', execute)
    if history is not None:
        monkeypatch.setattr(middleware, 'load_messages_from_db', load_history)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', prepare)


def _seed_state_on_capture(monkeypatch, middleware, seed):
    real = middleware._capture_pre_filter_tool_refs

    async def wrapper(body, metadata, state, payload_tools, native=None):
        # Seed once: pass 2 must observe the held that pass 1 left behind
        # (rolled back or not), not a fresh reseed.
        if 'summary_message_content' not in state:
            for key, value in seed.items():
                state[key] = value
        return await real(body, metadata, state, payload_tools, native=native)

    monkeypatch.setattr(middleware, '_capture_pre_filter_tool_refs', wrapper)


def _run_payload_leg(
    middleware,
    messages,
    *,
    params=None,
    seeded_metadata=None,
    message_id='message',
    assistant_message_id='assistant',
    form_tool_ids=None,
    file_context=False,
    files=None,
    stream=True,
    models=None,
    extra_form=None,
    knowledge=None,
    capabilities=None,
):
    request = SimpleNamespace(
        state=SimpleNamespace(direct=False),
        app=SimpleNamespace(state=SimpleNamespace(MODELS=models or {'model': {'id': 'model'}}, redis=None)),
        scope={'type': 'http', 'state': {}},
        receive=None,
    )
    metadata = {
        'chat_id': 'chat',
        'params': params or {},
        'features': {},
    }
    if message_id is not None:
        metadata['message_id'] = message_id
    if assistant_message_id is not None:
        metadata['assistant_message_id'] = assistant_message_id
    if seeded_metadata:
        metadata.update(seeded_metadata)
    form_data = {
        'model': 'model',
        'stream': stream,
        'messages': messages,
        'metadata': metadata,
    }
    if form_tool_ids is not None:
        form_data['tool_ids'] = form_tool_ids
    if files is not None:
        form_data['files'] = files
    form_data.update(extra_form or {})
    model = {'id': 'model', 'info': {'meta': {'capabilities': {'file_context': file_context, **(capabilities or {})}}}}
    if knowledge is not None:
        model['info']['meta']['knowledge'] = knowledge
    return middleware.process_chat_payload(request, form_data, _payload_user(), metadata, model)


def _payload_user():
    users = importlib.import_module('open_webui.models.users')
    return users.UserModel(
        id='user-1', role='user', email='u@test', name='u', last_active_at=0, updated_at=0, created_at=0
    )


def _approved_stored():
    return {
        'id': 'assistant',
        'role': 'assistant',
        'output': [
            {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'queued',
                'approved': True,
            }
        ],
    }


def test_db_rebuild_keeps_request_system_that_is_not_leading(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')

    async def load_messages(_chat_id, _message_id, _citation_source_ids=None):
        return [{'role': 'user', 'content': 'old'}, {'role': 'assistant', 'content': 'answer'}]

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []})
    monkeypatch.setattr(middleware, 'load_messages_from_db', load_messages)
    messages = [{'role': 'user', 'content': 'client copy'}, {'role': 'system', 'content': 'api policy'}]

    send, _metadata, _events, _state = asyncio.run(
        _run_payload_leg(
            middleware,
            messages,
            seeded_metadata={'user_message_id': 'u1'},
            assistant_message_id=None,
        )
    )

    assert [(m['role'], m['content']) for m in send['messages']] == [
        ('system', 'api policy'),
        ('user', 'old'),
        ('assistant', 'answer'),
    ]


def test_payload_send_carries_filter_marker_and_canonical_stays_clean(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    calls = []

    async def marker_filter(body, __metadata__=None):
        calls.append(copy.deepcopy(body['messages']))
        messages = body['messages']
        messages[-1]['content'] = messages[-1].get('content', '') + '|MARK|'
        return body

    _payload_leg_patches(monkeypatch, middleware, request_filter=marker_filter, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []})
    messages = [{'role': 'user', 'content': 'start'}]

    send, _metadata, _events, state = asyncio.run(_run_payload_leg(middleware, copy.deepcopy(messages)))

    assert send['messages'][-1]['content'] == 'start|MARK|'
    assert state['canonical_body']['messages'] == messages
    assert state['last_send_body'] is send
    assert state['canonical_body'] is not send
    assert len(calls) == 1


def test_user_message_ids_do_not_reach_the_provider(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []})

    send, _metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, [{'id': 'u1', 'role': 'user', 'content': 'start'}])
    )

    assert send['messages'] == [{'role': 'user', 'content': 'start'}]
    assert state['canonical_body']['messages'] == send['messages']


def test_paused_rollback_restores_ref_apply_state(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    history = refs.make_ref_entry('history summary', kind='history')
    assert history is not None
    held = compaction.render_summary_message('summary text')['content']
    sentinel_tools = {'pre': {'spec': {'name': 'pre'}}}
    stored = {
        'id': 'assistant',
        'role': 'assistant',
        'output': [
            {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'queued',
            }
        ],
    }

    async def marker_filter(body, __metadata__=None):
        # Touch only the opening user message: the held summary message must
        # keep its content identity so apply can mint and rollback can undo.
        first = body['messages'][0]
        first['content'] = first.get('content', '') + '|MARK|'
        return body

    messages = [
        {'role': 'user', 'content': 'start'},
        {'role': 'user', 'content': held},
    ]
    _payload_leg_patches(monkeypatch, middleware, request_filter=marker_filter, refs_runtime=(True, 2))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        stored,
        history=messages,
        seed={'selected_history': history, 'summary_message_content': held},
    )

    returned, metadata, _events, state = asyncio.run(
        _run_payload_leg(
            middleware,
            messages,
            params={'tool_approval_mode': 'ask'},
            seeded_metadata={'tools': sentinel_tools, 'user_message_id': 'u1'},
        )
    )

    assert state['paused'] is True
    assert all('<history_ref>' not in message.get('content', '') for message in returned['messages'])
    assert all('|MARK|' not in message.get('content', '') for message in returned['messages'])
    assert state['summary_message_content'] is held
    assert state['externalized_refs']['registry'] == {}
    assert metadata['tools'] is sentinel_tools
    assert 'canonical_body' not in state
    assert 'last_send_body' not in state


def test_resume_transforms_each_send_copy_once(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    seen = []

    async def needle_filter(body, __metadata__=None):
        first = body['messages'][0]
        seen.append(first['content'])
        first['content'] = first['content'].replace('NEEDLE', 'DONE', 1)
        return body

    messages = [{'role': 'user', 'content': 'NEEDLE NEEDLE'}]
    _payload_leg_patches(monkeypatch, middleware, request_filter=needle_filter, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, _approved_stored(), history=messages)

    send, _metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'})
    )

    assert seen == ['NEEDLE NEEDLE', 'NEEDLE NEEDLE']
    assert send['messages'][0]['content'] == 'DONE NEEDLE'
    assert state['canonical_body']['messages'][0]['content'] == 'NEEDLE NEEDLE'
    assert [(m['role'], m.get('content')) for m in state['canonical_body']['messages'][-2:]] == [
        ('assistant', None),
        ('tool', 'result'),
    ]


def test_resume_after_an_unavailable_tether_tool_keeps_the_question_as_the_latest_turn(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')

    async def unavailable(**_kwargs):
        return {'error': 'Tether is not connected', 'code': 'tether_unavailable'}, None

    tool = {
        'type': 'external',
        'spec': {'name': 'lookup', 'parameters': {'type': 'object', 'properties': {}}},
        'callable': unavailable,
    }

    async def get_tools(*_args, **_kwargs):
        return {'lookup': tool}

    async def get_filters(*_args, **_kwargs):
        return []

    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
    monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)
    messages = [{'role': 'user', 'content': 'question'}]
    stored = _approved_stored()
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, stored, history=messages, stub_execute=False)

    send, _metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'}, form_tool_ids=['my-tool'])
    )

    assert stored['output'][0]['execution_error'] == 'Error: Tether is not connected'
    assert send['tool_choice'] == 'none'
    assert send['messages'][-1]['content'] == middleware.FINAL_ANSWER_PROMPT
    assert compaction.get_last_persistent_user_message(state['canonical_body']['messages']) == 'question'


@pytest.mark.parametrize('checkpoint', [False, True])
def test_resume_request_is_a_prefix_of_the_next_turn(monkeypatch, checkpoint):
    middleware = importlib.import_module('open_webui.utils.middleware')
    long_output = 'row of tool output. ' * 600

    def call(call_id, **extra):
        return {'type': 'function_call', 'call_id': call_id, 'name': 'lookup', 'arguments': '{}', **extra}

    def result(call_id):
        return {
            'type': 'function_call_output',
            'call_id': call_id,
            'output': [{'type': 'input_text', 'text': long_output + call_id}],
            'status': 'completed',
        }

    user = {'id': 'u1', 'role': 'user', 'content': 'question'}
    stored = {
        'id': 'assistant',
        'role': 'assistant',
        'model': 'model',
        'output': [
            call('call-0', status='completed'),
            result('call-0'),
            call('call-1', status='completed', **({'contextSummary': 'summary'} if checkpoint else {})),
            result('call-1'),
            call('call-2', status='queued', approved=True),
        ],
    }

    async def prepare(messages, _metadata):
        replayed, state = compaction.replay_stored_compaction_checkpoint(messages)
        return replayed, {**state, 'config': {'enable': False}}

    async def execute(*_args, **_kwargs):
        return {}, long_output + 'call-2', None, None

    def leg(history, **metadata):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 200))
        _payload_leg_drain(monkeypatch, middleware, stored, history=history, stub_execute=False)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', prepare)
        monkeypatch.setattr(middleware, 'execute_tool_call', execute)
        send, *_ = asyncio.run(_run_payload_leg(middleware, [{'role': 'user', 'content': 'client copy'}], **metadata))
        return send

    resumed = leg([user], seeded_metadata={'user_message_id': 'u1'})

    assert stored['output'][-1]['status'] == 'in_progress'
    stored['output'][-1] = {
        'type': 'message',
        'status': 'completed',
        'role': 'assistant',
        'content': [{'type': 'output_text', 'text': 'final answer'}],
    }
    rebuilt = leg(
        [user, stored, {'id': 'u2', 'role': 'user', 'content': 'next'}],
        seeded_metadata={'user_message_id': 'u2'},
        assistant_message_id=None,
    )

    sent = resumed['messages']
    assert checkpoint == ('summary' in sent[0]['content'])
    tool_outputs = [m['content'] for m in sent if m['role'] == 'tool']
    assert tool_outputs and all(len(content) < len(long_output) for content in tool_outputs)
    assert rebuilt['messages'][: len(sent)] == sent
    assert rebuilt['tools'] == resumed['tools']


def test_summary_made_while_resuming_is_reused_by_the_next_turn(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    history = [
        {'id': 'u0', 'role': 'user', 'content': 'old user details ' * 1000},
        {'id': 'a0', 'role': 'assistant', 'content': 'old answer details ' * 1000},
        {'id': 'u1', 'role': 'user', 'content': 'question'},
    ]
    stored = {
        'id': 'assistant',
        'role': 'assistant',
        'model': 'model',
        'output': [
            {'type': 'function_call', 'call_id': 'call-0', 'name': 'lookup', 'arguments': '{}', 'status': 'completed'},
            {
                'type': 'function_call_output',
                'call_id': 'call-0',
                'output': [{'type': 'input_text', 'text': 'tool output details ' * 800}],
                'status': 'completed',
            },
            {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'queued',
                'approved': True,
            },
        ],
    }

    def tokens(messages):
        prepared = middleware.sanitize_tool_pairs(middleware.process_messages_with_output(copy.deepcopy(messages)))
        return compaction.estimate_provider_tokens({'model': 'model', 'messages': prepared})

    history_tokens, full_tokens = tokens(history), tokens([*history, stored])
    threshold = (history_tokens + full_tokens) // 2
    assert history_tokens < threshold < full_tokens
    summaries, saves = [], []

    async def load_config():
        return _compaction_config(token_threshold=threshold, token_cap=threshold)

    async def generate_summary(*_args, **_kwargs):
        summaries.append(f'summary {len(summaries) + 1}')
        return summaries[-1]

    async def save_checkpoint(_chat_id, message_id, summary):
        saves.append((message_id, summary))
        next(message for message in history if message['id'] == message_id)['contextSummary'] = summary

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)

    def leg(branch, **metadata):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
        _payload_leg_drain(monkeypatch, middleware, stored, history=branch)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
        send, *_ = asyncio.run(_run_payload_leg(middleware, [{'role': 'user', 'content': 'client copy'}], **metadata))
        return send['messages']

    resumed = leg(history, seeded_metadata={'user_message_id': 'u1'})

    assert stored['output'][-1]['status'] == 'in_progress'
    stored['output'][-1] = {
        'type': 'message',
        'status': 'completed',
        'role': 'assistant',
        'content': [{'type': 'output_text', 'text': 'final answer'}],
    }
    rebuilt = leg(
        [*history, stored, {'id': 'u2', 'role': 'user', 'content': 'next'}],
        seeded_metadata={'user_message_id': 'u2'},
        assistant_message_id=None,
    )

    assert saves == [('u1', 'summary 1')]
    assert 'summary 1' in resumed[0]['content']
    assert rebuilt[: len(resumed)] == resumed


def test_approved_pass2_mint_reflects_into_canonical(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    history = refs.make_ref_entry('history summary', kind='history')
    assert history is not None
    held = compaction.render_summary_message('summary text')['content']

    messages = [
        {'role': 'user', 'content': 'question'},
        {'role': 'user', 'content': held},
    ]
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        _approved_stored(),
        history=messages,
        seed={'selected_history': history, 'summary_message_content': held},
    )

    send, _metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'})
    )

    canonical_held = next(
        message for message in state['canonical_body']['messages'] if '<auto_compaction_context>' in message['content']
    )
    assert '<history_ref>' in canonical_held['content']
    assert canonical_held['content'] is state['summary_message_content']
    assert '<history_ref>' in send['messages'][1]['content']
    registry = state['externalized_refs']['registry']
    assert refs.REF_EXEC_TOOL_NAME in registry


def test_pass2_filtered_ref_absent_from_final_catalog(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'filtered tool output ' * 600
    calls = []

    async def deleting_filter(body, __metadata__=None):
        calls.append(len(body['messages']))
        if len(calls) == 1:
            return body
        kept = [message for message in body['messages'] if message.get('role') != 'tool']
        return {**body, 'messages': kept}

    _payload_leg_patches(monkeypatch, middleware, request_filter=deleting_filter, refs_runtime=(True, 1000))
    messages = [
        {'role': 'user', 'content': 'question'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [
                {
                    'id': 'old-call',
                    'type': 'function',
                    'function': {'name': 'lookup', 'arguments': '{}'},
                }
            ],
        },
        {'role': 'tool', 'tool_call_id': 'old-call', 'content': big},
    ]
    _payload_leg_drain(monkeypatch, middleware, _approved_stored(), history=messages)

    send, metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'})
    )

    entry = refs.make_ref_entry(big, kind='tool')
    assert entry is not None
    registry = state['externalized_refs']['registry']
    assert entry.ref not in registry[refs.REF_EXEC_TOOL_NAME]['callable'].__externalized_ref_catalog__
    assert metadata['tools'] is registry
    assert all(message.get('role') != 'tool' for message in send['messages'])
    assert state['canonical_body']['messages'][2]['content'] is big


def test_approved_rollback_keeps_filter_metadata_changes(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    history = refs.make_ref_entry('history summary', kind='history')
    assert history is not None
    held = compaction.render_summary_message('summary text')['content']
    sentinel = {'sentinel': {'spec': {'name': 'sentinel'}}}
    calls = []

    async def sentinel_filter(body, __metadata__=None):
        calls.append(__metadata__.get('tools'))
        if len(calls) == 1:
            __metadata__['tools'] = sentinel
            return body
        kept = [
            message
            for message in body['messages']
            if message.get('role') != 'tool' and message.get('content') is not held
        ]
        return {**body, 'messages': kept}

    messages = [
        {'role': 'user', 'content': 'question'},
        {'role': 'user', 'content': held},
    ]
    _payload_leg_patches(monkeypatch, middleware, request_filter=sentinel_filter, refs_runtime=(True, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        _approved_stored(),
        history=messages,
        seed={'selected_history': history, 'summary_message_content': held},
    )

    _send, metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'})
    )

    assert calls[1] is sentinel
    registry = state['externalized_refs']['registry']
    assert metadata['tools'] is registry
    assert registry[refs.REF_EXEC_TOOL_NAME]['callable'].__externalized_ref_catalog__ == {}
    assert state['summary_message_content'] is held


def test_projected_view_prevents_false_context_limit(monkeypatch):
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'tool output ' + 'x' * 500
    messages = [
        {'role': 'user', 'content': 'question'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': 't1', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}],
        },
        {'role': 'tool', 'tool_call_id': 't1', 'content': big},
    ]
    entry = refs.make_ref_entry(big, kind='tool')
    assert entry is not None
    projected_messages = [message for message in messages]
    projected_messages[2] = {**projected_messages[2], 'content': entry.ref}

    def estimate(body):
        return sum(
            len(message.get('content')) if isinstance(message.get('content'), str) else 0
            for message in body['messages']
        )

    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 10_000,
            'prompt_template': '',
            'transient_patterns': (),
            'soft_trigger_ratio': 0,
        }
    }
    body = {'messages': messages}

    result = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            body,
            {},
            'model',
            {},
            state,
            projected_messages=projected_messages,
        )
    )

    assert result is body
    assert state['pending_context_usage']['tokens'] <= 100

    # Without the projection the raw tool text crosses the threshold, but the
    # first turn has nothing to compact, so the request is still sent.
    raw_body = {'messages': copy.deepcopy(messages)}
    raw_state = {'config': dict(state['config'])}
    raw_result = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            raw_body,
            {},
            'model',
            {},
            raw_state,
            projected_messages=None,
        )
    )

    assert raw_result is raw_body
    assert raw_state['pending_context_usage']['tokens'] > 100


def test_round0_non_native_disables_continuation_capture():
    middleware = importlib.import_module('open_webui.utils.middleware')
    big = 'capture payload line\n' * 400
    state = {
        'config': {'externalized_refs_enable': True, 'externalized_refs_token_threshold': 1000},
        'externalized_refs': {'native': False},
    }
    body = {
        'stream': True,
        'messages': [
            {'role': 'user', 'content': 'question'},
            {'role': 'tool', 'tool_call_id': 't1', 'content': big},
        ],
    }
    metadata = {'chat_id': 'chat', 'message_id': 'message', 'params': {}}

    gated = asyncio.run(
        middleware._capture_pre_filter_tool_refs(body, metadata, state, payload_tools=None, native=False)
    )

    assert gated is None
    assert 'tool_ref_entries' not in state

    unrestricted = asyncio.run(middleware._capture_pre_filter_tool_refs(body, metadata, state, payload_tools=None))

    assert unrestricted is not None and unrestricted is not body['messages']


def test_gate_skipped_apply_with_lingering_history_is_safe():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    history = refs.make_ref_entry('history summary', kind='history')
    assert history is not None
    held = compaction.render_summary_message('summary text')['content']
    registry = {}
    state = {
        'selected_history': history,
        'summary_message_content': held,
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 2,
            'registry': registry,
            'metadata': {},
        },
    }
    body = {'stream': False, 'messages': [{'role': 'user', 'content': held}]}

    result = asyncio.run(middleware.apply_externalized_refs(body, state))

    assert result is body
    assert '<history_ref>' not in result['messages'][0]['content']
    assert registry == {}


def test_round1_install_failure_preserves_marker_and_held():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    history = refs.make_ref_entry('history summary', kind='history')
    assert history is not None
    held = compaction.render_summary_message('summary text')['content']
    registry = {}
    state = {
        'selected_history': history,
        'summary_message_content': held,
        'externalized_refs': {
            'enable': True,
            'native': True,
            'threshold': 2,
            'registry': registry,
            'metadata': {},
        },
    }
    body = {'stream': True, 'messages': [{'role': 'user', 'content': held}]}

    minted = asyncio.run(middleware.apply_externalized_refs(body, state))

    assert minted is not body or minted['messages'][0]['content'] is not held
    assert '<history_ref>' in minted['messages'][0]['content']
    assert state['summary_message_content'] is minted['messages'][0]['content']
    held_after_round0 = state['summary_message_content']

    # Round 1: a same-name foreign tool occupies the registry, killing install.
    registry[refs.REF_EXEC_TOOL_NAME] = {
        'spec': {'name': refs.REF_EXEC_TOOL_NAME, 'parameters': {'type': 'object', 'properties': {}}},
        'callable': lambda: None,
    }
    body_round1 = {'stream': True, 'messages': [{'role': 'user', 'content': held_after_round0}]}

    result = asyncio.run(middleware.apply_externalized_refs(body_round1, state))

    assert result is body_round1
    assert result['messages'][0]['content'] is held_after_round0
    assert '<history_ref>' in result['messages'][0]['content']
    assert state['summary_message_content'] is held_after_round0


def test_send_copy_isolates_top_level_containers():
    middleware = importlib.import_module('open_webui.utils.middleware')
    body = {
        'model': 'model',
        'metadata': {'shared': True},
        'tools': [{'function': {'spec': {'kept': [1]}}}],
        'files': [{'data': {'blob': [2]}}],
        'stream_options': {'include_usage': True, 'nested': {'items': [3]}},
        'custom_params': {'params': {'deep': [4]}},
        'messages': [{'role': 'user', 'content': 'original'}],
    }

    send = middleware._send_copy(body)

    send['tools'][0]['function']['spec']['kept'].append(9)
    send['files'][0]['data']['blob'].append(9)
    send['stream_options']['nested']['items'].append(9)
    send['custom_params']['params']['deep'].append(9)
    send['messages'][0]['content'] = 'changed'

    assert body['tools'][0]['function']['spec']['kept'] == [1]
    assert body['files'][0]['data']['blob'] == [2]
    assert body['stream_options']['nested']['items'] == [3]
    assert body['custom_params']['params']['deep'] == [4]
    assert body['messages'][0]['content'] == 'original'
    assert send['metadata'] is body['metadata']


def test_send_copy_keeps_metadata_shared():
    middleware = importlib.import_module('open_webui.utils.middleware')
    client = object()
    metadata = {'mcp_clients': [client], 'tools': {}}

    send = middleware._send_copy({'metadata': metadata, 'messages': []})

    assert send['metadata'] is metadata
    assert send['metadata']['mcp_clients'][0] is client


def test_commit_walk_reflects_mint_by_content_identity():
    middleware = importlib.import_module('open_webui.utils.middleware')
    prev_held = 'held-before'
    state = {'summary_message_content': 'held-after'}
    canonical = {
        'messages': [
            {'role': 'assistant', 'content': 'unrelated'},
            {'role': 'user', 'content': prev_held},
        ]
    }

    middleware._commit_walk_held(canonical, prev_held, state)

    assert canonical['messages'][1]['content'] is state['summary_message_content']
    assert canonical['messages'][0]['content'] == 'unrelated'


def test_commit_walk_restores_held_when_identity_not_unique(caplog):
    middleware = importlib.import_module('open_webui.utils.middleware')
    prev_held = 'held-before'
    state = {'summary_message_content': 'held-after'}
    canonical = {
        'messages': [
            {'role': 'user', 'content': prev_held},
            {'role': 'user', 'content': prev_held},
        ]
    }

    with caplog.at_level(logging.ERROR):
        middleware._commit_walk_held(canonical, prev_held, state)

    assert canonical['messages'][0]['content'] is prev_held
    assert canonical['messages'][1]['content'] is prev_held
    assert state['summary_message_content'] is prev_held
    assert 'restored previous held reference' in caplog.text


def test_commit_walk_restores_held_without_match(caplog):
    middleware = importlib.import_module('open_webui.utils.middleware')
    state = {'summary_message_content': 'held-after'}
    canonical = {'messages': [{'role': 'user', 'content': 'unrelated'}]}

    with caplog.at_level(logging.ERROR):
        middleware._commit_walk_held(canonical, 'held-before', state)

    assert canonical['messages'][0]['content'] == 'unrelated'
    assert state['summary_message_content'] == 'held-before'
    assert 'restored previous held reference' in caplog.text


def test_rollback_spares_same_name_user_tool():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    user_tool = {
        'spec': {'name': refs.REF_EXEC_TOOL_NAME, 'parameters': {'type': 'object', 'properties': {}}},
        'callable': lambda: None,
    }
    registry = {refs.REF_EXEC_TOOL_NAME: user_tool}
    metadata = {'tools': {'reader': True}}
    state = {
        'summary_message_content': 'held-after',
        'externalized_refs': {'enable': True, 'registry': registry, 'metadata': metadata},
    }
    snapshot = {'held': 'held-before', 'reader': middleware._ABSENT, 'tools': metadata['tools']}

    middleware._rollback_ref_apply_state(state, snapshot)

    assert registry[refs.REF_EXEC_TOOL_NAME] is user_tool
    assert metadata['tools'] == {'reader': True}
    assert state['summary_message_content'] == 'held-before'


def test_rollback_restores_previous_owned_reader():
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    previous = {'spec': refs.REF_EXEC_FUNCTION_SPEC, 'callable': object()}
    registry = {refs.REF_EXEC_TOOL_NAME: {'spec': refs.REF_EXEC_FUNCTION_SPEC, 'callable': object()}}
    state = {
        'summary_message_content': 'held-after',
        'externalized_refs': {'enable': True, 'registry': registry, 'metadata': {}},
    }
    snapshot = {'held': 'held-before', 'reader': previous, 'tools': {'kept': True}}

    middleware._rollback_ref_apply_state(state, snapshot)

    assert registry[refs.REF_EXEC_TOOL_NAME] is previous
    assert state['externalized_refs']['metadata']['tools'] == {'kept': True}
    assert state['summary_message_content'] == 'held-before'


def _stream_leg_patches(monkeypatch, middleware, *, replies, tools, request_filter=None):
    current = {'replies': list(replies), 'sent': [], 'filter_inputs': []}

    def response(delta):
        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(delta)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    def tool_response(call_id, name):
        return response(
            {
                'choices': [
                    {
                        'delta': {
                            'tool_calls': [
                                {
                                    'index': 0,
                                    'id': call_id,
                                    'type': 'function',
                                    'function': {'name': name, 'arguments': '{}'},
                                }
                            ]
                        },
                        'finish_reason': 'tool_calls',
                    }
                ]
            }
        )

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(_key, default=None):
        return default

    async def rag(_template, context, prompt):
        return f'RAG[{context}]PROMPT[{prompt}]'

    async def generate_summary(*_args, **_kwargs):
        return 'FOLDED'

    async def generate(_request, candidate, _user, **_kwargs):
        current['sent'].append(copy.deepcopy(candidate))
        return current['replies'].pop(0)

    async def process_result(_request, _name, result, *_args):
        return result, [], []

    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(middleware, 'process_tool_result', process_result)
    monkeypatch.setattr(middleware, 'get_citation_source_from_tool_result', lambda tool_name, **_kwargs: [])
    monkeypatch.setattr(middleware, 'rag_template', rag)
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(middleware, 'machine_event_handler', noop)
    monkeypatch.setattr(middleware, 'get_system_oauth_token', noop)
    monkeypatch.setattr(middleware, 'outlet_filter_handler', noop)
    monkeypatch.setattr(middleware, 'background_tasks_handler', noop)
    monkeypatch.setattr(middleware, 'clear_response_stream', noop)
    monkeypatch.setattr(middleware, 'save_response_stream', noop)
    monkeypatch.setattr(middleware, 'publish_chat_finished_event', noop)

    async def upsert(*_args, **_kwargs):
        return {}

    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', upsert)

    async def title(_chat_id):
        return ''

    monkeypatch.setattr(middleware.Chats, 'get_chat_title_by_id', title)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', False)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', False)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    socket_main = importlib.import_module('open_webui.socket.main')
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)
    if request_filter is not None:

        async def process(**kwargs):
            if kwargs.get('filter_type') == 'request' and kwargs.get('filter_functions'):
                current['filter_inputs'].append(copy.deepcopy(kwargs['form_data']['messages']))
                return await kwargs['filter_functions'][0](body=kwargs['form_data']), {}
            return kwargs['form_data'], {}

        async def get_filters(*_args, **_kwargs):
            return [request_filter]

        monkeypatch.setattr(middleware, 'process_filter_functions', process)
        monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
        monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)

    current['tool_response'] = tool_response
    current['text_response'] = lambda text: response(
        {'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}]}
    )
    return current


def _stream_leg_ctx(metadata, *, compaction_enabled, refs=None, estimate=None):
    compaction_state = {
        'config': {
            'enable': compaction_enabled,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': refs is not None,
            'externalized_refs_token_threshold': 1000,
        },
        'checkpoint_messages': [
            {'id': 'user', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': refs or {'enable': False},
    }
    form_data = {
        'model': 'model',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'start'}],
        'metadata': metadata,
    }
    metadata.setdefault('enabled_filter_ids', [])
    ctx = {
        'request': SimpleNamespace(
            state=SimpleNamespace(max_tool_call_iterations=5),
            app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={})),
        ),
        'form_data': form_data,
        'user': SimpleNamespace(id='user-1'),
        'model': {
            'id': 'model',
            'info': {'meta': {'capabilities': {'citations': False, 'file_context': False}}},
        },
        'metadata': metadata,
        'events': [],
        'tasks': {},
        'event_emitter': lambda *a, **k: _noop_async(),
        'event_caller': None,
        'compaction_state': compaction_state,
    }
    ctx['compaction_state']['canonical_body'] = form_data
    ctx['compaction_state']['last_send_body'] = form_data
    return ctx


async def _noop_async():
    return None


def _plain_tools(view_result='result-a', fetch_result='result-b'):
    tools_module = importlib.import_module('open_webui.utils.tools')

    def spec(name):
        return {'name': name, 'parameters': {'type': 'object', 'properties': {}}}

    async def view_file():
        return view_result

    async def fetch_url():
        return fetch_result

    return {
        name: {'spec': spec(name), 'callable': callable_}
        for name, callable_ in (
            (
                'view_file',
                asyncio.run(tools_module.get_async_tool_function_and_apply_extra_params(view_file, {})),
            ),
            (
                'fetch_url',
                asyncio.run(tools_module.get_async_tool_function_and_apply_extra_params(fetch_url, {})),
            ),
        )
    }


def _marker_count(messages):
    return sum(
        message.get('content', '').count('|MARK|') for message in messages if isinstance(message.get('content'), str)
    )


def test_continuation_rounds_keep_canonical_clean_and_marker_once(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')

    async def marker_filter(body):
        messages = body['messages']
        messages[-1]['content'] = messages[-1].get('content', '') + '|MARK|'
        return body

    tools = _plain_tools()
    current = _stream_leg_patches(
        monkeypatch,
        middleware,
        replies=[],
        tools=tools,
        request_filter=marker_filter,
    )
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    assert len(current['sent']) == 2
    for sent in current['sent']:
        assert _marker_count(sent['messages']) == 1
    assert len(current['filter_inputs']) == 2
    for messages in current['filter_inputs']:
        assert _marker_count(messages) == 0
    assert _marker_count(ctx['compaction_state']['canonical_body']['messages']) == 0


@pytest.mark.parametrize('second_usage', [True, False])
def test_status_breakdown_stays_with_the_send_its_total_measured(monkeypatch, second_usage):
    middleware, current = _shared_prefix_harness(monkeypatch)
    first_send, state = asyncio.run(current['send'](_quiet_config(enable=False)))
    first = compaction.estimate_send_breakdown(first_send)

    tools = _plain_tools(fetch_result='fetched words ' * 400)
    stream = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)

    def reply(delta, finish_reason, usage=None):
        chunk = {'choices': [{'delta': delta, 'finish_reason': finish_reason}], **({'usage': usage} if usage else {})}

        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(chunk)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    tool_call = {'index': 0, 'id': 'call-a', 'type': 'function', 'function': {'name': 'fetch_url', 'arguments': '{}'}}
    stream['replies'] = [
        reply({'content': 'done'}, 'stop', {'prompt_tokens': 900, 'completion_tokens': 5} if second_usage else None)
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'client copy',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)
    ctx['compaction_state'] = state
    events = []
    saved = []

    async def emit(event):
        events.append(copy.deepcopy(event))

    async def upsert(_chat_id, _message_id, message):
        saved.append(copy.deepcopy(message))
        return {}

    ctx['event_emitter'] = emit
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', upsert)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            reply({'tool_calls': [tool_call]}, 'tool_calls', {'prompt_tokens': 50, 'completion_tokens': 5}), ctx
        )
    )

    second = compaction.estimate_send_breakdown(stream['sent'][0])
    assert second['conversation'] > first['conversation']
    expected = second if second_usage else first
    breakdowns = _usage_breakdowns(events)
    assert breakdowns == ([first, second] if second_usage else [first])
    assert state['context_usage']['tokens'] == (905 if second_usage else 55)
    assert state['context_usage']['breakdown'] == expected
    assert [message['context_usage']['breakdown'] for message in saved if 'context_usage' in message][-1] == expected


@pytest.mark.parametrize('advanced', [True, False])
def test_filtered_tool_removal_controls_catalog_and_filter_sees_raw(monkeypatch, advanced):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'raw output with several words per line\n' * 300
    entry = refs.make_ref_entry(big, kind='tool')
    assert entry is not None
    seen = []

    async def deleting_filter(body):
        contents = [message.get('content') for message in body['messages'] if isinstance(message.get('content'), str)]
        seen.append(list(contents))
        kept = [message for message in body['messages'] if message.get('role') != 'tool']
        return {**body, 'messages': kept}

    tools = _plain_tools(view_result=big, fetch_result='result-b')
    current = _stream_leg_patches(
        monkeypatch,
        middleware,
        replies=[],
        tools=tools,
        request_filter=deleting_filter,
    )
    current['replies'] = [current['text_response']('done')]

    def estimate(body):
        return (
            20
            if any(
                isinstance(message.get('content'), str) and message['content'].startswith('<auto_compaction_context>')
                for message in body['messages']
            )
            else 120
        )

    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    registry = {}
    state_refs = {
        'enable': True,
        'native': True,
        'threshold': 1000,
        'registry': registry,
        'metadata': metadata,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=advanced, refs=state_refs)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    assert seen and any(big in contents for contents in seen)
    assert not any(entry.ref in contents for contents in seen)
    if advanced:
        assert ctx['compaction_state'].get('compacted') is True
    assert entry.ref not in registry[refs.REF_EXEC_TOOL_NAME]['callable'].__externalized_ref_catalog__
    for sent in current['sent']:
        assert all(message.get('role') != 'tool' for message in sent['messages'])


def test_reader_is_offered_on_the_first_request(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    _payload_leg_drain(monkeypatch, middleware, None)

    send, metadata, _events, _state = asyncio.run(_run_payload_leg(middleware, [{'role': 'user', 'content': 'hello'}]))

    assert send['tools'] == [refs.REF_EXEC_TOOL_SPEC]
    assert refs.is_owned_ref_reader(metadata['tools'])


def test_tool_definitions_stay_identical_when_a_result_is_externalized(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'raw output with several words per line\n' * 300
    tools = _plain_tools(view_result='small', fetch_result=big)
    specs = [{'type': 'function', 'function': tool['spec']} for tool in tools.values()]
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(
        metadata,
        compaction_enabled=False,
        refs={'enable': True, 'native': True, 'threshold': 1000, 'registry': tools, 'metadata': metadata},
    )
    ctx['form_data']['tools'] = copy.deepcopy(specs)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    small_round, big_round = current['sent']
    assert small_round['messages'][-1]['content'] == 'small'
    assert '<auto_compact_ref_truncated>' in big_round['messages'][-1]['content']
    assert small_round['tools'] == big_round['tools'] == [*specs, refs.REF_EXEC_TOOL_SPEC]


def test_zero_filter_continuation_bodies_match_fixed_shape(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    tools = _plain_tools()
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    first_round = [
        {'role': 'user', 'content': 'start'},
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [
                {
                    'id': 'call-a',
                    'type': 'function',
                    'function': {'name': 'view_file', 'arguments': '{}'},
                }
            ],
        },
        {'role': 'tool', 'tool_call_id': 'call-a', 'content': 'result-a'},
    ]
    second_round = [
        *first_round,
        {
            'role': 'assistant',
            'content': None,
            'tool_calls': [
                {
                    'id': 'call-b',
                    'type': 'function',
                    'function': {'name': 'fetch_url', 'arguments': '{}'},
                }
            ],
        },
        {'role': 'tool', 'tool_call_id': 'call-b', 'content': 'result-b'},
    ]
    assert len(current['sent']) == 2
    assert current['sent'][0]['messages'] == first_round
    assert current['sent'][1]['messages'] == second_round
    for sent in current['sent']:
        assert sent['model'] == 'model'
        assert sent['stream'] is True
        assert 'previous_response_id' not in sent
        assert sent['metadata'] == metadata


def test_tool_messages_param_sees_sent_view(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    seen_views = []

    async def marker_filter(body):
        messages = body['messages']
        messages[-1]['content'] = messages[-1].get('content', '') + '|MARK|'
        return body

    tools_module = importlib.import_module('open_webui.utils.tools')

    def spec(name):
        return {'name': name, 'parameters': {'type': 'object', 'properties': {}}}

    async def view_file():
        return 'result-a'

    async def fetch_url(__messages__=None):
        if __messages__ is not None:
            seen_views.append(__messages__)
        return 'result-b'

    tools = {
        'view_file': {
            'spec': spec('view_file'),
            'callable': asyncio.run(tools_module.get_async_tool_function_and_apply_extra_params(view_file, {})),
        },
        'fetch_url': {
            'spec': spec('fetch_url'),
            'callable': asyncio.run(tools_module.get_async_tool_function_and_apply_extra_params(fetch_url, {})),
        },
    }
    current = _stream_leg_patches(
        monkeypatch,
        middleware,
        replies=[],
        tools=tools,
        request_filter=marker_filter,
    )
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    assert seen_views
    last_tool_contents = [
        message.get('content')
        for message in seen_views[-1]
        if message.get('role') == 'tool' and isinstance(message.get('content'), str)
    ]
    assert 'result-a|MARK|' in last_tool_contents


def _owned_reader_registry(refs, text):
    registry = {}
    body = {
        'stream': True,
        'messages': [{'role': 'tool', 'tool_call_id': 't0', 'content': text}],
    }
    installed = asyncio.run(
        refs.externalize_refs(
            body,
            registry,
            native=True,
            threshold_tokens=100,
            count_tokens=lambda value: max(1, len(value) // 20),
        )
    )
    assert installed
    return registry


def test_stateful_continuation_reattaches_reader_schema():
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    registry = _owned_reader_registry(refs, 'r' * 2400)
    reader = registry[refs.REF_EXEC_TOOL_NAME]['callable']
    catalog = reader.__externalized_ref_catalog__
    entries_before = dict(catalog)
    body = {
        'stream': True,
        'previous_response_id': 'resp_1',
        'messages': [{'role': 'tool', 'tool_call_id': 't1', 'content': 'tiny'}],
    }

    result = asyncio.run(
        refs.externalize_refs(
            body,
            registry,
            native=True,
            threshold_tokens=5,
            count_tokens=lambda value: max(1, len(value) // 10),
        )
    )

    assert result is True
    assert registry[refs.REF_EXEC_TOOL_NAME]['callable'] is reader
    assert reader.__externalized_ref_catalog__ is catalog
    assert catalog == entries_before
    assert body['messages'][0]['content'] == 'tiny'
    assert any(
        isinstance(tool, dict) and (tool.get('function') or {}).get('name') == refs.REF_EXEC_TOOL_NAME
        for tool in body['tools']
    )


def test_stateful_reattach_requires_native():
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    registry = _owned_reader_registry(refs, 'r' * 2400)
    body = {
        'stream': True,
        'previous_response_id': 'resp_1',
        'messages': [{'role': 'tool', 'tool_call_id': 't1', 'content': 'tiny'}],
    }

    result = asyncio.run(
        refs.externalize_refs(
            body,
            registry,
            native=False,
            threshold_tokens=5,
            count_tokens=lambda value: max(1, len(value) // 10),
        )
    )

    assert result is False
    assert 'tools' not in body


def test_stateful_reattach_requires_selectable_reader():
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    registry = _owned_reader_registry(refs, 'r' * 2400)
    body = {
        'stream': True,
        'tool_choice': 'none',
        'previous_response_id': 'resp_1',
        'messages': [{'role': 'tool', 'tool_call_id': 't1', 'content': 'tiny'}],
    }

    result = asyncio.run(
        refs.externalize_refs(
            body,
            registry,
            native=True,
            threshold_tokens=5,
            count_tokens=lambda value: max(1, len(value) // 10),
        )
    )

    assert result is False
    assert 'tools' not in body


def test_stateful_reattach_rejects_foreign_reader_slot():
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    registry = {
        refs.REF_EXEC_TOOL_NAME: {
            'spec': {'name': refs.REF_EXEC_TOOL_NAME, 'parameters': {'type': 'object', 'properties': {}}},
            'callable': lambda: None,
        }
    }
    body = {
        'stream': True,
        'previous_response_id': 'resp_1',
        'messages': [{'role': 'tool', 'tool_call_id': 't1', 'content': 'tiny'}],
    }

    result = asyncio.run(
        refs.externalize_refs(
            body,
            registry,
            native=True,
            threshold_tokens=5,
            count_tokens=lambda value: max(1, len(value) // 10),
        )
    )

    assert result is False
    assert 'tools' not in body


def test_stateful_two_round_continuation_keeps_reader(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'stateful big output ' + 's' * 600
    entry = refs.make_ref_entry(big, kind='tool')
    assert entry is not None
    tools = _plain_tools(view_result=big, fetch_result='small result')

    def responses_round(call_id, name, response_id):
        payload = {
            'type': 'response.completed',
            'response': {
                'id': response_id,
                'output': [
                    {
                        'type': 'function_call',
                        'id': f'fc-{call_id}',
                        'call_id': call_id,
                        'name': name,
                        'arguments': '{}',
                        'status': 'completed',
                    }
                ],
            },
        }

        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    def final_completed():
        payload = {'type': 'response.completed', 'response': {'id': 'resp-final', 'output': []}}

        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', True)
    current['replies'] = [
        responses_round('call-b', 'fetch_url', 'resp-2'),
        final_completed(),
    ]
    registry = dict(tools)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': registry,
    }
    state_refs = {
        'enable': True,
        'native': True,
        'threshold': 100,
        'registry': registry,
        'metadata': metadata,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False, refs=state_refs)
    # Only the large round-1 result may be classified; tiny results must stay raw.
    ctx['compaction_state']['config']['externalized_refs_token_threshold'] = 10_000

    asyncio.run(
        middleware.streaming_chat_response_handler(
            responses_round('call-a', 'view_file', 'resp-1'),
            ctx,
        )
    )

    assert len(current['sent']) == 2
    round1, round2 = current['sent']
    assert round1.get('previous_response_id') == 'resp-1'
    assert any(
        message.get('role') == 'tool'
        and isinstance(message.get('content'), str)
        and '<auto_compact_ref_truncated>' in message['content']
        and entry.ref in message['content']
        for message in round1['messages']
    )
    assert (
        len(
            [
                tool
                for tool in round1.get('tools') or []
                if (tool.get('function') or {}).get('name') == refs.REF_EXEC_TOOL_NAME
            ]
        )
        == 1
    )
    reader = registry[refs.REF_EXEC_TOOL_NAME]['callable']
    assert entry.ref in asyncio.run(reader('ls tool')).splitlines()
    catalog = reader.__externalized_ref_catalog__
    entries_after_round1 = dict(catalog)

    assert round2.get('previous_response_id') == 'resp-2'
    assert any(
        message.get('role') == 'tool' and message.get('content') == 'small result' for message in round2['messages']
    )
    assert (
        len(
            [
                tool
                for tool in round2.get('tools') or []
                if (tool.get('function') or {}).get('name') == refs.REF_EXEC_TOOL_NAME
            ]
        )
        == 1
    )
    assert registry[refs.REF_EXEC_TOOL_NAME]['callable'] is reader
    assert reader.__externalized_ref_catalog__ is catalog
    assert catalog == entries_after_round1


def test_stateful_continuation_breakdown_counts_the_tools_it_sends(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    runs = importlib.import_module('open_webui.runs')
    tools = _plain_tools(view_result='stateful big output ' * 300)
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', True)
    monkeypatch.setattr(runs, 'response_streams', {})
    monkeypatch.setattr(runs, 'item_runs', {})

    def stream_of(*payloads):
        async def chunks():
            for payload in payloads:
                yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    call = {
        'type': 'function_call',
        'id': 'fc-call-a',
        'call_id': 'call-a',
        'name': 'view_file',
        'arguments': '{}',
        'status': 'completed',
    }
    current['replies'] = [stream_of(_completed_chunk(1000))]
    registry = dict(tools)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': registry,
    }
    state_refs = {'enable': True, 'native': True, 'threshold': 100, 'registry': registry, 'metadata': metadata}
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False, refs=state_refs)
    ctx['form_data']['messages'].insert(0, {'role': 'system', 'content': 'policy ' * 50})
    first = compaction.estimate_send_breakdown(ctx['form_data'])
    ctx['compaction_state']['send_breakdown'] = first
    saved = []

    async def upsert(_chat_id, _message_id, update, **_kwargs):
        saved.append(copy.deepcopy(update))
        return {}

    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', upsert)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            stream_of({'type': 'response.completed', 'response': {'id': 'resp-1', 'output': [call]}}), ctx
        )
    )

    [sent] = current['sent']
    assert sent['previous_response_id'] == 'resp-1'
    assert any((tool.get('function') or {}).get('name') == refs.REF_EXEC_TOOL_NAME for tool in sent['tools'])
    final = next(update for update in reversed(saved) if 'context_usage' in update)
    message = {'id': 'assistant', 'role': 'assistant', 'content': '', 'done': True, **final}
    shown = asyncio.run(
        _chat_route_reader(
            monkeypatch,
            lambda: {
                'chat': {'history': {'currentId': 'assistant', 'messages': {'assistant': copy.deepcopy(message)}}}
            },
        )()
    )['context_usage']

    carried = compaction.estimate_send_breakdown(sent)
    assert shown['tokens'] == 1000
    assert shown['breakdown'] == {
        **first,
        'conversation': first['conversation'] + carried['conversation'],
        'tools': carried['tools'],
    }
    assert carried['tools'] > 0 and carried['conversation'] > 0 and first['system'] > 0


def test_stateful_continuation_returns_the_error_of_a_rejected_call(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')

    def responses_round(response_id, calls):
        payload = {
            'type': 'response.completed',
            'response': {
                'id': response_id,
                'output': [
                    {
                        'type': 'function_call',
                        'id': f'fc-{call_id}',
                        'call_id': call_id,
                        'name': name,
                        'arguments': arguments,
                        'status': 'completed',
                    }
                    for call_id, name, arguments in calls
                ],
            },
        }

        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    async def call_tool(**_kwargs):
        raise AssertionError('a rejected call must not run')

    tools = _plain_tools(fetch_result='fetched')
    tools['call_tool'] = {
        'tool_id': 'builtin:call_tool',
        'spec': {'name': 'call_tool', 'parameters': {'type': 'object', 'properties': {}}},
        'callable': call_tool,
    }
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', True)
    current['replies'] = [responses_round('resp-final', [])]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }

    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)
    ctx['form_data']['messages'].insert(0, {'role': 'system', 'content': 'policy'})
    asyncio.run(
        middleware.streaming_chat_response_handler(
            responses_round(
                'resp-1',
                [
                    ('call-ok', 'fetch_url', '{}'),
                    ('call-bad', 'call_tool', '{"tool_name": "missing", "params": "{}"}'),
                ],
            ),
            ctx,
        )
    )

    continuation = current['sent'][0]
    assert continuation['previous_response_id'] == 'resp-1'
    assert [message['role'] for message in continuation['messages']] == ['tool', 'tool']
    results = {
        message['tool_call_id']: message['content']
        for message in continuation['messages']
        if message.get('role') == 'tool'
    }
    assert results['call-ok'] == 'fetched'
    assert 'missing' in results['call-bad']


def test_payload_apply_before_drain_executes_reader(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'approved reader source ' * 600
    entry = refs.make_ref_entry(big, kind='tool')
    assert entry is not None
    stored = {
        'id': 'assistant',
        'role': 'assistant',
        'output': [
            {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': refs.REF_EXEC_TOOL_NAME,
                'arguments': middleware.JSONCodec.dumps({'command': f'wc -c {entry.ref}'}),
                'status': 'queued',
                'approved': True,
            }
        ],
    }

    async def process_result(_request, _name, result, *_args):
        return result, [], []

    async def noop(*_args, **_kwargs):
        return None

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
    monkeypatch.setattr(middleware, 'process_tool_result', process_result)
    monkeypatch.setattr(middleware, 'machine_event_handler', noop)
    messages = [
        {'role': 'user', 'content': 'question'},
        {
            'role': 'assistant',
            'content': '',
            'tool_calls': [{'id': 'old-call', 'type': 'function', 'function': {'name': 'lookup', 'arguments': '{}'}}],
        },
        {'role': 'tool', 'tool_call_id': 'old-call', 'content': big},
    ]
    _payload_leg_drain(monkeypatch, middleware, stored, history=messages, stub_execute=False)

    send, metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'})
    )

    expected = str(len(big.encode('utf-8')))
    assert state['canonical_body']['messages'][-1]['content'] == expected
    assert send['messages'][-1]['content'] == expected
    reader = metadata['tools'][refs.REF_EXEC_TOOL_NAME]['callable']
    assert reader.__externalized_ref_catalog__[entry.ref].text == big


def test_round0_non_native_continuation_sends_no_refs(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'non native payload line\n' * 400
    tools = _plain_tools(view_result=big)
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    current['replies'] = [current['text_response']('done')]
    registry = dict(tools)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': registry,
    }
    state_refs = {
        'enable': True,
        'native': False,
        'threshold': 1000,
        'registry': registry,
        'metadata': metadata,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False, refs=state_refs)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    sent = current['sent'][0]
    assert any(message.get('role') == 'tool' and message.get('content') is big for message in sent['messages'])
    assert not any(
        isinstance(message.get('content'), str) and message.get('content').startswith('tool:')
        for message in sent['messages']
    )
    assert not any(
        isinstance(tool, dict) and (tool.get('function') or {}).get('name') == refs.REF_EXEC_TOOL_NAME
        for tool in sent.get('tools') or []
    )
    seeded = ctx['compaction_state'].get('tool_ref_entries') or ()
    assert all(getattr(item, 'text', None) is not big for item in seeded)


def test_projected_snapshot_prevents_continuation_compaction(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    big = 'projected payload line\n' * 350
    tools = _plain_tools(view_result=big)
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    current['replies'] = [current['text_response']('done')]

    def content_chars(messages):
        return sum(
            len(message.get('content')) if isinstance(message.get('content'), str) else 0 for message in messages
        )

    projected, _entries = asyncio.run(
        refs.capture_tool_ref_projections(
            [{'role': 'tool', 'tool_call_id': 'call-a', 'content': big}],
            threshold_tokens=1000,
            count_tokens=compaction.estimate_text_tokens,
        )
    )
    overhead = len('start')  # the leading user message carried by every round
    # The compaction threshold must sit strictly between the preview the model
    # actually receives and the raw result, so dropping the projected snapshot
    # (or an oversized preview) trips compaction again.
    compaction_limit = (overhead + content_chars(projected) + overhead + content_chars([{'content': big}])) // 2
    assert overhead + content_chars(projected) < compaction_limit < overhead + len(big)

    def estimate(body):
        return content_chars(body['messages'])

    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    registry = dict(tools)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': registry,
    }
    state_refs = {
        'enable': True,
        'native': True,
        'threshold': 1000,
        'registry': registry,
        'metadata': metadata,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=True, refs=state_refs)
    ctx['compaction_state']['config']['token_threshold'] = compaction_limit
    ctx['compaction_state']['config']['token_cap'] = compaction_limit

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    sent = current['sent'][0]
    assert len(sent['messages']) == 3
    assert not any('<auto_compaction_context>' in (message.get('content') or '') for message in sent['messages'])
    tool_messages = [message for message in sent['messages'] if message.get('role') == 'tool']
    assert len(tool_messages) == 1
    assert tool_messages[0]['content'] == projected[0]['content']
    assert refs.REF_EXEC_TOOL_NAME in registry


def test_same_name_user_tool_survives_approved_round_trip(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    user_tool = {
        'spec': {'name': refs.REF_EXEC_TOOL_NAME, 'parameters': {'type': 'object', 'properties': {}}},
        'callable': lambda: None,
    }

    async def get_tools(*_args, **_kwargs):
        return {refs.REF_EXEC_TOOL_NAME: user_tool}

    monkeypatch.setattr(middleware, 'get_tools', get_tools)
    monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)

    async def get_filters(*_args, **_kwargs):
        return []

    monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
    messages = [{'role': 'user', 'content': 'q'}]
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 2))
    _payload_leg_drain(monkeypatch, middleware, _approved_stored(), history=messages)

    _send, metadata, _events, state = asyncio.run(
        _run_payload_leg(middleware, messages, seeded_metadata={'user_message_id': 'u1'}, form_tool_ids=['my-tool'])
    )

    registry = state['externalized_refs']['registry']
    assert registry[refs.REF_EXEC_TOOL_NAME] is user_tool
    assert metadata['tools'] is registry


def _run_summary_dispatch(monkeypatch, *, target_model_id, state_metadata):
    chat_module = importlib.import_module('open_webui.utils.chat')
    captured = {}

    async def fake_generate(request, form_data=None, user=None, **kwargs):
        captured['metadata'] = copy.deepcopy(form_data['metadata'])
        captured['metadata_ref'] = form_data['metadata']
        captured['kwargs'] = dict(kwargs)
        return {'choices': [{'message': {'content': 'summary'}}]}

    async def get_many(*_keys):
        return {'chat.context_compaction.model': target_model_id}

    async def pt(prompt, _user):
        return prompt

    monkeypatch.setattr(chat_module, 'generate_chat_completion', fake_generate)
    monkeypatch.setattr(compaction.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(compaction, 'prompt_template', pt)

    models = {
        'chat-model': {'id': 'chat-model', 'info': {'params': {'max_tokens': 500}}},
        'server-model': {'id': 'server-model', 'info': {}},
    }
    request = SimpleNamespace(
        state=SimpleNamespace(metadata=dict(state_metadata)),
        app=SimpleNamespace(state=SimpleNamespace(MODELS=models)),
        scope={'type': 'http', 'state': {}},
        receive=None,
    )
    summary = asyncio.run(
        compaction._generate_summary(
            request,
            None,
            'chat-model',
            models,
            [],
            [],
            None,
            '',
            (),
        )
    )
    assert summary == 'summary'
    return captured, request


def test_summary_dispatch_to_server_model_stays_emitter_inert(monkeypatch):
    captured, request = _run_summary_dispatch(
        monkeypatch,
        target_model_id='server-model',
        state_metadata={
            'chat_id': 'chat',
            'session_id': 'sess-1',
            'user_id': 'user-1',
            'tools': {'legacy': {'spec': {'name': 'legacy'}}},
            'files': [{'id': 'file-1'}],
        },
    )

    assert 'message_id' not in captured['metadata']
    assert set(captured['metadata']) - {'chat_id', 'session_id', 'user_id', 'tools', 'files'} == {'task'}
    assert captured['metadata']['task'] == 'context_compaction'
    assert 'tools' not in captured['metadata']
    assert 'files' not in captured['metadata']
    assert 'message_id' not in request.state.metadata
    assert captured['metadata_ref'] is not request.state.metadata


def test_manual_compact_summary_strips_inherited_message_id(monkeypatch):
    captured, request = _run_summary_dispatch(
        monkeypatch,
        target_model_id='server-model',
        state_metadata={
            'chat_id': 'chat',
            'session_id': 'sess-1',
            'user_id': 'user-1',
            'message_id': 'inherited-message',
        },
    )

    assert 'message_id' not in captured['metadata']
    assert set(captured['metadata']) - {
        'chat_id',
        'session_id',
        'user_id',
        'message_id',
    } == {'task'}
    assert request.state.metadata['message_id'] == 'inherited-message'
    assert captured['metadata_ref'] is not request.state.metadata


def test_durable_checkpoint_generation_returns_its_checkpoint(monkeypatch):
    history = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'role': 'assistant', 'content': 'answer'},
    ]

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)

    summary, _meta, checkpoint_history, checkpoint_message_id = asyncio.run(
        compaction._generate_checkpoint(
            None,
            None,
            'model',
            {'model': {'id': 'model', 'info': {}}},
            {'chat_id': 'chat', 'message_id': 'assistant'},
            {'previous_summary': None},
            {'prompt_template': '', 'transient_patterns': ()},
            [],
            [],
            checkpoint_history=(history, 1),
        )
    )

    assert summary == 'summary'
    assert checkpoint_message_id == 'a1'
    assert checkpoint_history == (history, 1)


def test_completed_turn_checkpoint_skips_nested_tip_guard():
    messages = _tool_round_tip_messages()
    tip = messages['a2']
    tip['output'][1]['contextSummary'] = 'SUM'
    branch = [messages['u1'], messages['a1'], messages['u2'], tip]
    config = {'prompt_template': '', 'transient_patterns': ()}
    writes = []
    socket_main = importlib.import_module('open_webui.socket.main')

    async def fail_summary(*_args, **_kwargs):
        raise AssertionError('nested-tip guard must skip summary generation')

    async def record_update(chat_id, message_id, summary, **_kwargs):
        writes.append((chat_id, message_id, summary))
        return True

    async def noop(*_args, **_kwargs):
        return None

    original_summary = compaction._generate_summary
    original_update = compaction.ChatMessages.update_context_summary
    original_emitter = socket_main.get_event_emitter
    try:
        compaction._generate_summary = fail_summary
        compaction.ChatMessages.update_context_summary = record_update
        socket_main.get_event_emitter = noop

        result = asyncio.run(
            compaction._completed_turn_checkpoint(
                None,
                None,
                branch,
                {'chat_id': 'chat', 'message_id': 'a2'},
                'model',
                {},
                config,
            )
        )
    finally:
        compaction._generate_summary = original_summary
        compaction.ChatMessages.update_context_summary = original_update
        socket_main.get_event_emitter = original_emitter

    assert result is None
    assert writes == []


def test_completed_turn_checkpoint_generates_without_nested_tip():
    messages = _tool_round_tip_messages()
    branch = [messages['u1'], messages['a1'], messages['u2'], messages['a2']]
    config = {'prompt_template': '', 'transient_patterns': ()}
    writes = []
    socket_main = importlib.import_module('open_webui.socket.main')

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    async def record_update(chat_id, message_id, summary, **_kwargs):
        writes.append((chat_id, message_id, summary))
        return True

    async def noop(*_args, **_kwargs):
        return None

    original_summary = compaction._generate_summary
    original_update = compaction.ChatMessages.update_context_summary
    original_emitter = socket_main.get_event_emitter
    try:
        compaction._generate_summary = generate_summary
        compaction.ChatMessages.update_context_summary = record_update
        socket_main.get_event_emitter = noop

        result = asyncio.run(
            compaction._completed_turn_checkpoint(
                None,
                None,
                branch,
                {'chat_id': 'chat', 'message_id': 'a2'},
                'model',
                {},
                config,
            )
        )
    finally:
        compaction._generate_summary = original_summary
        compaction.ChatMessages.update_context_summary = original_update
        socket_main.get_event_emitter = original_emitter

    assert result == 'summary'
    assert writes == [('chat', 'a2', 'summary')]


def _run_outlet(monkeypatch, middleware, messages_map, outlet_filter):
    emitted = []
    saved = []

    async def get_filters(*_args, **_kwargs):
        return [outlet_filter]

    async def process(**kwargs):
        if kwargs.get('filter_type') == 'outlet' and kwargs.get('filter_functions'):
            return await kwargs['filter_functions'][0](body=kwargs['form_data']), {}
        return kwargs['form_data'], {}

    async def pipeline(_request, outlet_data, _user, _models):
        return outlet_data

    async def get_messages(_chat_id):
        return messages_map

    async def upsert(_chat_id, _message_id, update, **_kwargs):
        saved.append(copy.deepcopy(update))
        return {}

    async def emit(event):
        emitted.append(copy.deepcopy(event))

    monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)
    monkeypatch.setattr(middleware, 'get_filter_functions', get_filters)
    monkeypatch.setattr(middleware, 'process_filter_functions', process)
    monkeypatch.setattr(middleware, 'process_pipeline_outlet_filter', pipeline)
    monkeypatch.setattr(middleware, 'get_sorted_filters', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(middleware.Chats, 'get_messages_map_by_chat_id', get_messages)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', upsert)

    request = SimpleNamespace(
        state=SimpleNamespace(),
        app=SimpleNamespace(state=SimpleNamespace(MODELS={}, redis=None)),
    )
    ctx = {
        'request': request,
        'user': SimpleNamespace(id='user-1'),
        'model': {'id': 'model'},
        'metadata': {'chat_id': 'chat', 'message_id': 'a2', 'enabled_filter_ids': []},
        'event_emitter': emit,
        'event_caller': None,
    }
    asyncio.run(middleware.outlet_filter_handler(ctx))
    return emitted, saved


def _marked_tip_map():
    messages = _tool_round_tip_messages()
    messages['a2']['output'][1]['contextSummary'] = 'SUM'
    return messages


def _outlet_a2(emitted):
    for event in emitted:
        for message in event.get('data', {}).get('messages', []):
            if message.get('id') == 'a2':
                return message
    return None


def test_outlet_marker_restore_skips_untouched_output_persistence(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages_map = _marked_tip_map()

    async def outlet_filter(body):
        for message in body['messages']:
            if message.get('id') == 'a2':
                for item in message.get('output') or []:
                    item.pop('contextSummary', None)
                    item.pop('context_summary', None)
                message['content'] = 'edited'
        return body

    emitted, saved = _run_outlet(monkeypatch, middleware, messages_map, outlet_filter)

    assert len(saved) == 1
    assert 'output' not in saved[0]
    assert saved[0]['content'] == 'edited'
    emitted_a2 = _outlet_a2(emitted)
    assert any(item.get('contextSummary') == 'SUM' for item in emitted_a2['output'])


def test_outlet_marker_only_change_never_persists(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages_map = _marked_tip_map()

    async def outlet_filter(body):
        for message in body['messages']:
            if message.get('id') == 'a2':
                for item in message.get('output') or []:
                    item.pop('contextSummary', None)
                    item.pop('context_summary', None)
        return body

    emitted, saved = _run_outlet(monkeypatch, middleware, messages_map, outlet_filter)

    assert saved == []
    emitted_a2 = _outlet_a2(emitted)
    assert any(item.get('contextSummary') == 'SUM' for item in emitted_a2['output'])


def test_outlet_inserted_output_item_blocks_restore(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages_map = _marked_tip_map()

    async def outlet_filter(body):
        for message in body['messages']:
            if message.get('id') == 'a2':
                for item in message.get('output') or []:
                    item.pop('contextSummary', None)
                    item.pop('context_summary', None)
                message['output'].append({'type': 'message', 'role': 'assistant', 'content': []})
        return body

    emitted, saved = _run_outlet(monkeypatch, middleware, messages_map, outlet_filter)

    assert saved and 'output' in saved[0]
    assert all('contextSummary' not in item for item in saved[0]['output'])
    emitted_a2 = _outlet_a2(emitted)
    assert all('contextSummary' not in item for item in emitted_a2['output'])


def test_outlet_swapped_message_items_block_restore(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    messages_map = {
        'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'find evidence'},
        'a1': {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'answer'},
        'u2': {'id': 'u2', 'parentId': 'a1', 'role': 'user', 'content': 'continue'},
        'a2': {
            'id': 'a2',
            'parentId': 'u2',
            'role': 'assistant',
            'content': 'final',
            'output': [
                {
                    'type': 'message',
                    'role': 'assistant',
                    'content': [{'type': 'output_text', 'text': 'answer', 'annotations': []}],
                    'contextSummary': 'SUM',
                },
                {
                    'type': 'message',
                    'role': 'assistant',
                    'content': [{'type': 'output_text', 'text': ' continued', 'annotations': [], 'logprobs': None}],
                },
            ],
        },
    }

    async def outlet_filter(body):
        for message in body['messages']:
            if message.get('id') == 'a2':
                output = message['output']
                message['output'] = [output[1], output[0]]
        return body

    emitted, saved = _run_outlet(monkeypatch, middleware, messages_map, outlet_filter)

    emitted_a2 = _outlet_a2(emitted)
    assert 'contextSummary' not in emitted_a2['output'][0]
    assert emitted_a2['output'][1].get('contextSummary') == 'SUM'
    assert saved
    assert 'contextSummary' not in saved[0]['output'][0]
    assert saved[0]['output'][1].get('contextSummary') == 'SUM'


def test_summary_generation_does_not_bypass_model_access(monkeypatch):
    captured, _request = _run_summary_dispatch(
        monkeypatch,
        target_model_id='server-model',
        state_metadata={'chat_id': 'chat', 'session_id': 'sess-1', 'user_id': 'user-1'},
    )

    assert set(captured['kwargs']) - {'form_data', 'user'} == {'bypass_system_prompt'}
    assert captured['kwargs']['bypass_system_prompt'] is True
    assert 'bypass_filter' not in captured['kwargs']


def _adoption_item(summary, item_id='cc_1'):
    return {
        'type': compaction.CONTEXT_COMPACTION_OUTPUT_TYPE,
        'id': item_id,
        'compaction_summary': summary,
    }


def test_adoption_output_item_is_invisible_to_provider_conversion():
    misc = importlib.import_module('open_webui.utils.misc')

    def tool_pair(call_id, name, result, image=None):
        call = {
            'type': 'function_call',
            'id': call_id,
            'call_id': call_id,
            'name': name,
            'arguments': '{}',
            'status': 'completed',
        }
        parts = [{'type': 'input_text', 'text': result}]
        if image is not None:
            parts.append({'type': 'input_image', 'image_url': image})
        return [
            call,
            {'type': 'function_call_output', 'id': f'{call_id}-out', 'call_id': call_id, 'output': parts},
        ]

    # The record must sit directly between the two batches: any other item
    # (e.g. code_interpreter) would flush batch A itself and mask a regression
    # where the record introduces an extra flush.
    for image in (None, 'data:image/png;base64,AAA'):
        batch_a = tool_pair('call-a', 'first', 'result-a', image)
        batch_b = tool_pair('call-b', 'second', 'result-b')
        base = [*batch_a, *batch_b]
        with_record = [*batch_a, _adoption_item('SUMMARY'), *batch_b]
        for flatten in (True, False):
            assert misc.convert_output_to_messages(base, flatten_tool_images=flatten) == (
                misc.convert_output_to_messages(with_record, flatten_tool_images=flatten)
            )


def test_stored_tool_rounds_convert_as_the_loop_sent_them():
    misc = importlib.import_module('open_webui.utils.misc')

    def call(call_id):
        return {'type': 'function_call', 'call_id': call_id, 'name': 'lookup', 'arguments': '{}', 'status': 'completed'}

    def result(call_id):
        return {
            'type': 'function_call_output',
            'call_id': call_id,
            'output': [{'type': 'input_text', 'text': f'result-{call_id}'}],
        }

    rounds = [
        [call('a'), result('a')],
        [call('b'), call('c'), result('b'), result('c')],
        [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'checking'}]}, call('d'), result('d')],
        [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'done'}]}],
    ]
    sent_by_loop = [message for items in rounds for message in misc.convert_output_to_messages(items, raw=True)]
    stored = [*rounds[0], _adoption_item('SUMMARY'), *rounds[1], *rounds[2], *rounds[3]]

    assert misc.convert_output_to_messages(stored, raw=True) == sent_by_loop
    assert [len(message.get('tool_calls', [])) for message in sent_by_loop] == [1, 0, 2, 0, 0, 1, 0, 0]


def test_code_interpreter_survives_adoption_output_item():
    misc = importlib.import_module('open_webui.utils.misc')

    converted = misc.convert_output_to_messages(
        [
            _adoption_item('SUMMARY'),
            {
                'type': 'open_webui:code_interpreter',
                'id': 'ci_1',
                'code': 'print(1)',
                'output': {'stdout': '1'},
            },
        ],
        raw=True,
    )
    assert any('<code_interpreter>' in message.get('content', '') for message in converted)


def test_adoption_record_decision_uses_compaction_state_only():
    held_state = {
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>...</auto_compaction_context>',
    }

    assert compaction.context_compaction_adoption_record({'summary': 'S1'}, []) is None
    unheld = dict(held_state)
    unheld.pop('summary_message_content')
    assert compaction.context_compaction_adoption_record(unheld, []) is None
    empty_held = dict(held_state)
    empty_held['summary_message_content'] = ''
    assert compaction.context_compaction_adoption_record(empty_held, []) is None

    record = compaction.context_compaction_adoption_record(held_state, [])
    assert record['type'] == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE
    assert record['compaction_summary'] == 'S1'
    assert isinstance(record['id'], str) and record['id']

    assert compaction.context_compaction_adoption_record(held_state, [_adoption_item('S1')]) is None
    switched = compaction.context_compaction_adoption_record(held_state, [_adoption_item('S0')])
    assert switched['compaction_summary'] == 'S1'

    branch = [
        {'id': 'a1', 'role': 'assistant', 'content': '', 'output': [_adoption_item('S0', 'cc_0')]},
        {'id': 'u1', 'role': 'user', 'content': 'next'},
    ]
    assert compaction.context_compaction_adoption_record(held_state, [], branch) is not None
    same_branch = copy.deepcopy(branch)
    same_branch[0]['output'][0]['compaction_summary'] = 'S1'
    assert compaction.context_compaction_adoption_record(held_state, [], same_branch) is None

    fallback_state = {
        'previous_summary': 'S2',
        'summary_message_content': 'held',
    }
    fallback = compaction.context_compaction_adoption_record(fallback_state, [], [])
    assert fallback['compaction_summary'] == 'S2'


def test_prefetch_finalize_notifies_phase_and_boundary(monkeypatch):
    events = []

    async def emitter(event):
        events.append(event['data'])

    async def save_checkpoint(*_args):
        return True

    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)

    async def generation_ok():
        return 'SUM', {}, ([{'id': 'u2'}], 2), 'u2'

    async def run_ok():
        return await compaction._finalize_prefetch_checkpoint(asyncio.ensure_future(generation_ok()), 'chat', emitter)

    result = asyncio.run(run_ok())
    assert result[0] == 'SUM'
    assert events == [
        {
            'action': 'context_compaction',
            'description': 'Summary ready',
            'done': True,
            'phase': 'prefetch',
            'message_id': 'u2',
            'summary': 'SUM',
            'checkpoint_message_id': 'u2',
            'context_summary': 'SUM',
        }
    ]

    events.clear()

    async def save_fails(*_args):
        raise RuntimeError('nope')

    monkeypatch.setattr(compaction, '_save_checkpoint', save_fails)

    async def generation_sum():
        return 'SUM', {}, ([{'id': 'u2'}], 2), 'u2'

    async def run_fail():
        await compaction._finalize_prefetch_checkpoint(asyncio.ensure_future(generation_sum()), 'chat', emitter)

    with pytest.raises(RuntimeError):
        asyncio.run(run_fail())
    assert events == [
        {
            'action': 'context_compaction',
            'description': 'Context compaction failed',
            'done': True,
            'error': True,
            'phase': 'prefetch',
        }
    ]


@pytest.mark.parametrize('listed', [True, False])
def test_summary_made_after_a_turn_reads_the_attachment_list_its_request_sent(monkeypatch, listed):
    attached = {'type': 'file', 'id': 'file-1', 'url': 'file-1', 'name': 'spec.pdf'}
    messages = [
        {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'keep this for later', 'files': [attached]},
        {'id': 'a1', 'parentId': 'u1', 'role': 'assistant', 'content': 'noted'},
    ]
    summarized = []

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(compacted[0]['content'])
        return 'summary'

    async def saved(*_args, **_kwargs):
        return True

    monkeypatch.setattr(compaction, '_save_checkpoint', saved)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)

    metadata = {'chat_id': 'chat', 'message_id': 'a1', 'include_file_context': listed}
    asyncio.run(
        compaction._completed_turn_checkpoint(
            None, None, copy.deepcopy(messages), metadata, 'model', {}, _compaction_config()
        )
    )

    assert [('name="spec.pdf"' in content) for content in summarized] == [listed]
    assert summarized[0].endswith('keep this for later')


def test_completed_turn_prefetch_notifies_only_when_generating(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    events = []

    async def emitter(event):
        events.append(event['data'])

    async def noop(*_args, **_kwargs):
        return None

    async def get_event_emitter(_metadata):
        return emitter

    async def generate_summary(*_args, **_kwargs):
        return 'TURN-SUMMARY'

    async def save_checkpoint(*_args):
        return True

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(socket_main, 'get_event_emitter', get_event_emitter)

    metadata = {'chat_id': 'chat', 'message_id': 'assistant'}
    config = _compaction_config()

    async def run_guard_empty():
        return await compaction._completed_turn_checkpoint(None, None, [], metadata, 'model', {}, config)

    assert asyncio.run(run_guard_empty()) is None
    assert events == []

    messages = [
        {'id': 'user', 'role': 'user', 'content': 'start'},
        {'id': 'assistant', 'role': 'assistant', 'content': ''},
    ]

    async def run_success():
        return await compaction._completed_turn_checkpoint(
            None, None, copy.deepcopy(messages), metadata, 'model', {}, config
        )

    assert asyncio.run(run_success()) == 'TURN-SUMMARY'
    assert events[0]['done'] is False and events[0]['phase'] == 'prefetch'
    assert events[1] == {
        'action': 'context_compaction',
        'description': 'Summary ready',
        'done': True,
        'phase': 'prefetch',
        'message_id': 'assistant',
        'summary': 'TURN-SUMMARY',
        'checkpoint_message_id': 'assistant',
        'context_summary': 'TURN-SUMMARY',
    }

    events.clear()

    async def generate_fails(*_args, **_kwargs):
        raise RuntimeError('model down')

    monkeypatch.setattr(compaction, '_generate_summary', generate_fails)

    async def run_failure():
        await compaction._completed_turn_checkpoint(None, None, copy.deepcopy(messages), metadata, 'model', {}, config)

    with pytest.raises(RuntimeError):
        asyncio.run(run_failure())
    assert events[-1]['done'] is True and events[-1]['error'] is True and events[-1]['phase'] == 'prefetch'


def test_blocking_compaction_success_carries_boundary(monkeypatch):
    socket_main = importlib.import_module('open_webui.socket.main')
    events = []

    async def emitter(event):
        events.append(event['data'])

    async def get_event_emitter(_metadata):
        return emitter

    history = [
        {'id': 'u1', 'role': 'user', 'content': 'old'},
        {'id': 'a1', 'role': 'assistant', 'content': 'answer'},
        {'id': 'u2', 'role': 'user', 'content': 'new', compaction._BOUNDARY_KEY: True},
    ]

    async def generate_checkpoint(*_args, **_kwargs):
        return 'BLOCK-SUM', {}, (history, 2), 'u2'

    async def save_checkpoint(*_args):
        return True

    monkeypatch.setattr(compaction, '_generate_checkpoint', generate_checkpoint)
    monkeypatch.setattr(compaction, '_save_checkpoint', save_checkpoint)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', _estimate_compacted_when_summarized)
    monkeypatch.setattr(socket_main, 'get_event_emitter', get_event_emitter)

    state = {
        'active_offset': 0,
        'checkpoint_messages': history,
        'checkpoint_history': (history, 2),
        'config': _compaction_config(),
    }
    metadata = {'chat_id': 'chat', 'message_id': 'assistant'}

    compacted = asyncio.run(
        _compact_request_start(None, None, {'messages': copy.deepcopy(history)}, metadata, 'model', {}, state)
    )
    assert compacted['messages'][0]['content'].startswith('<auto_compaction_context>')
    assert events == [
        {
            'action': 'context_compaction',
            'description': 'Compacting context',
            'done': False,
        },
        {
            'action': 'context_compaction',
            'description': 'Context compacted',
            'done': True,
            'message_id': 'u2',
            'summary': 'BLOCK-SUM',
            'checkpoint_message_id': 'u2',
            'context_summary': 'BLOCK-SUM',
        },
    ]


def _adoption_stream_harness(monkeypatch, middleware, *, summaries, existing_message=None):  # noqa: C901
    current = {'sent': [], 'emitted': [], 'saved': [], 'summaries': list(summaries)}
    estimate_calls = {'n': 0}

    def response(delta):
        async def chunks():
            yield f'data: {middleware.JSONCodec.dumps(delta)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    def tool_response(call_id, name):
        return response(
            {
                'choices': [
                    {
                        'delta': {
                            'tool_calls': [
                                {
                                    'index': 0,
                                    'id': call_id,
                                    'type': 'function',
                                    'function': {'name': name, 'arguments': '{}'},
                                }
                            ]
                        },
                        'finish_reason': 'tool_calls',
                    }
                ]
            }
        )

    async def generate_summary(*_args, **_kwargs):
        assert current['summaries'], 'summary generator exhausted'
        return current['summaries'].pop(0)

    async def generate(_request, candidate, _user, **_kwargs):
        current['sent'].append(copy.deepcopy(candidate))
        return current['replies'].pop(0)

    async def emitter(event):
        current['emitted'].append(copy.deepcopy(event))

    async def process_result(_request, _name, result, *_args):
        return result, [], []

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(_key, default=None):
        return default

    async def save(_chat_id, _message_id, update, **_kwargs):
        current['saved'].append(copy.deepcopy(update))
        return update

    async def get_message(_chat_id, _message_id):
        return copy.deepcopy(existing_message) if existing_message is not None else None

    def estimate(_body, **_kwargs):
        # Odd calls estimate the un-compacted body (over threshold), even calls
        # the nested candidate (under threshold), so every continuation compacts.
        estimate_calls['n'] += 1
        return 120 if estimate_calls['n'] % 2 == 1 else 20

    async def view_file():
        return 'result-a'

    async def fetch_url():
        return 'result-b'

    tools = {
        name: {
            'spec': {'name': name, 'parameters': {'type': 'object', 'properties': {}}},
            'callable': function,
        }
        for name, function in (('view_file', view_file), ('fetch_url', fetch_url))
    }

    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(middleware, 'process_tool_result', process_result)
    monkeypatch.setattr(middleware, 'get_citation_source_from_tool_result', lambda tool_name, **_kwargs: [])
    monkeypatch.setattr(middleware, 'rag_template', lambda _t, _c, _p: 'RAG')
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(middleware, 'machine_event_handler', noop)
    monkeypatch.setattr(middleware, 'get_system_oauth_token', noop)
    monkeypatch.setattr(middleware, 'outlet_filter_handler', noop)
    monkeypatch.setattr(middleware, 'background_tasks_handler', noop)
    monkeypatch.setattr(middleware, 'clear_response_stream', noop)
    monkeypatch.setattr(middleware, 'save_response_stream', noop)
    monkeypatch.setattr(middleware, 'publish_chat_finished_event', noop)
    monkeypatch.setattr(middleware, 'review_memory_after_turn', noop)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(middleware.Chats, 'get_message_by_id_and_message_id', get_message)
    monkeypatch.setattr(middleware.Chats, 'get_chat_title_by_id', noop)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', False)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', False)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    socket_main = importlib.import_module('open_webui.socket.main')
    monkeypatch.setattr(socket_main, 'get_event_emitter', noop)

    current['tool_response'] = tool_response
    current['text_response'] = lambda text: response(
        {'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}]}
    )
    current['emitter'] = emitter
    return current, tools


def _adoption_stream_ctx(tools, metadata, state=None):
    compaction_state = state or {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': False,
            'externalized_refs_token_threshold': 10_000,
        },
        'checkpoint_messages': [
            {'id': 'user', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
    }
    form_data = {
        'model': 'model',
        'stream': True,
        'messages': [{'role': 'user', 'content': 'start'}],
        'metadata': metadata,
    }
    metadata.setdefault('enabled_filter_ids', [])
    ctx = {
        'request': SimpleNamespace(
            state=SimpleNamespace(max_tool_call_iterations=5),
            app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={})),
        ),
        'form_data': form_data,
        'user': SimpleNamespace(id='user-1', role='admin'),
        'model': {
            'id': 'model',
            'info': {'meta': {'capabilities': {'citations': False, 'file_context': False}}},
        },
        'metadata': metadata,
        'events': [],
        'tasks': {},
        'event_emitter': None,
        'event_caller': None,
        'compaction_state': compaction_state,
    }
    ctx['compaction_state']['canonical_body'] = form_data
    ctx['compaction_state']['last_send_body'] = form_data
    return ctx


def _adoption_shape(output):
    return [
        (
            item.get('type'),
            item.get('call_id') or item.get('name'),
            item.get('compaction_summary'),
            item.get('contextSummary'),
        )
        for item in output
    ]


def test_tool_loop_records_each_adopted_summary_position(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(
        monkeypatch,
        middleware,
        summaries=['S1', 'S2', 'S2'],
    )
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['tool_response']('call-c', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    final = current['saved'][-1]
    assert _adoption_shape(final['output']) == [
        ('function_call', 'call-a', None, 'S1'),
        ('function_call_output', 'call-a', None, None),
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None),
        ('function_call', 'call-b', None, 'S2'),
        ('function_call_output', 'call-b', None, None),
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S2', None),
        ('function_call', 'call-c', None, 'S2'),
        ('function_call_output', 'call-c', None, None),
        ('message', None, None, None),
    ]

    # The first adoption record must ride an existing full-output notification
    # out to the UI before the next leg streams anything.
    marker_emits = [
        event['data']['output']
        for event in current['emitted']
        if event.get('type') == 'chat:completion'
        and isinstance(event.get('data', {}).get('output'), list)
        and _adoption_shape(event['data']['output'])
        == [
            ('function_call', 'call-a', None, 'S1'),
            ('function_call_output', 'call-a', None, None),
            (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None),
        ]
    ]
    assert marker_emits


def test_tool_loop_background_summary_starts_on_round_two_and_shows_once_adopted(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    summary = {'started': False, 'finished': False}
    rounds = []
    gate = {}

    async def generate_summary(*_args, **_kwargs):
        summary['started'] = True
        await gate['release'].wait()
        summary['finished'] = True
        return 'S1'

    send_to_model = middleware.generate_chat_completion

    async def generate(request, candidate, user, **kwargs):
        await asyncio.sleep(0)
        rounds.append((_contents(candidate['messages']), dict(summary)))
        if summary['started'] and not summary['finished']:
            gate['release'].set()
            await ctx['compaction_state']['background_summary']['task']
        return await send_to_model(request, candidate, user, **kwargs)

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(
        compaction,
        'estimate_provider_tokens',
        lambda body, **_kwargs: 20 if 'SUMMARY' in _contents(body['messages']) else 60,
    )
    monkeypatch.setattr(compaction.Chats, 'edit_message_output', _stored_reply({'output': []}))
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['tool_response']('call-c', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['compaction_state']['config']['soft_trigger_ratio'] = 0.5
    ctx['event_emitter'] = current['emitter']

    async def same_channel(_metadata):
        return current['emitter']

    monkeypatch.setattr(importlib.import_module('open_webui.socket.main'), 'get_event_emitter', same_channel)

    async def run():
        gate['release'] = asyncio.Event()
        await middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx)

    asyncio.run(run())

    assert rounds == [
        (['start', None, 'result-a'], {'started': True, 'finished': False}),
        (['SUMMARY', None, 'result-a', None, 'result-b'], {'started': True, 'finished': True}),
        (['SUMMARY', None, 'result-a', None, 'result-b', None, 'result-b'], {'started': True, 'finished': True}),
    ]
    applied = [
        ('function_call', 'call-a', None, 'S1'),
        ('function_call_output', 'call-a', None, None),
        ('function_call', 'call-b', None, None),
        ('function_call_output', 'call-b', None, None),
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None),
    ]
    assert _adoption_shape(current['saved'][-1]['output']) == [
        *applied,
        ('function_call', 'call-c', None, None),
        ('function_call_output', 'call-c', None, None),
        ('message', None, None, None),
    ]
    shown = [
        event['data']['output']
        for event in current['emitted']
        if event.get('type') == 'chat:completion' and isinstance(event.get('data', {}).get('output'), list)
    ]
    assert any(_adoption_shape(output) == applied for output in shown)
    ready = [
        event['data']
        for event in current['emitted']
        if event.get('type') == 'context_compaction' and event['data'].get('description') == 'Summary ready'
    ]
    carrier_id = current['saved'][-1]['output'][0]['id']
    assert [(data['summary'], data['output_item_id']) for data in ready] == [('S1', carrier_id)]


@pytest.mark.parametrize('over_threshold', [False, True])
def test_tool_loop_keeps_replying_when_a_prepared_summary_cannot_be_saved_below_the_threshold(
    monkeypatch, over_threshold
):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    summary = {'started': False, 'finished': False}
    rounds = []
    checkpoint_saves = []
    gate = {}

    async def generate_summary(*_args, **_kwargs):
        summary['started'] = True
        await gate['release'].wait()
        summary['finished'] = True
        return 'S1'

    send_to_model = middleware.generate_chat_completion
    save_reply = middleware.Chats.upsert_message_to_chat_by_id_and_message_id

    async def generate(request, candidate, user, **kwargs):
        await asyncio.sleep(0)
        rounds.append(_contents(candidate['messages']))
        if summary['started'] and not summary['finished']:
            gate['release'].set()
            await ctx['compaction_state']['background_summary']['task']
        return await send_to_model(request, candidate, user, **kwargs)

    async def save(chat_id, message_id, update, **kwargs):
        if kwargs.get('touch') is False:
            checkpoint_saves.append(True)
            if len(checkpoint_saves) == 1:
                return None
        return await save_reply(chat_id, message_id, update, **kwargs)

    def estimate(body, **_kwargs):
        if 'SUMMARY' in _contents(body['messages']):
            return 20
        return 120 if over_threshold and summary['finished'] else 60

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction.Chats, 'edit_message_output', _stored_reply({'output': []}))
    current['replies'] = [
        current['tool_response']('call-b', 'fetch_url'),
        current['tool_response']('call-c', 'fetch_url'),
        current['text_response']('done'),
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['compaction_state']['config']['soft_trigger_ratio'] = 0.5
    ctx['event_emitter'] = current['emitter']

    async def run():
        gate['release'] = asyncio.Event()
        await middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx)

    asyncio.run(run())

    errors = [
        event['data']['error']['content'] for event in current['emitted'] if event['type'] == 'chat:message:error'
    ]
    if over_threshold:
        assert rounds == [['start', None, 'result-a']]
        assert len(errors) == 1 and 'could not be saved' in errors[0]
        return
    assert rounds == [
        ['start', None, 'result-a'],
        ['start', None, 'result-a', None, 'result-b'],
        ['SUMMARY', None, 'result-a', None, 'result-b', None, 'result-b'],
    ]
    assert errors == []
    assert current['saved'][-1]['output'][-1]['type'] == 'message'


def test_completion_save_carries_snapshot_without_provider_leak(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    snapshot = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    state = {
        'config': {'enable': False},
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': dict(snapshot),
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    final_saves = [update for update in current['saved'] if update.get('done') is True and 'output' in update]
    assert final_saves
    for update in final_saves:
        assert update['context_usage'] == snapshot
        assert 'pending_context_usage' not in update

    done_events = [
        event['data']
        for event in current['emitted']
        if event.get('type') == 'chat:completion' and event.get('data', {}).get('done')
    ]
    assert done_events and done_events[-1]['context_usage'] == snapshot

    assert current['sent'], 'provider bodies must be captured for the leak check'
    for sent in current['sent']:
        assert 'context_usage' not in sent
        assert 'pending_context_usage' not in sent
        for message in sent.get('messages', []):
            assert 'context_usage' not in message


def test_streamed_usage_replaces_snapshot_tokens_per_response(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])

    def usage_response(text, usage):
        async def chunks():
            payload = {
                'choices': [{'delta': {'content': text}, 'finish_reason': 'stop'}],
                'usage': usage,
            }
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    current['replies'] = [
        usage_response(
            'leg one',
            {
                'prompt_tokens': 70,
                'completion_tokens': 10,
                'total_tokens': 80,
                'cache_creation_input_tokens': 5,
                'cache_read_input_tokens': 5,
            },
        )
    ]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0.5,
            'transient_patterns': (),
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': 50,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['replies'][0], ctx))

    assert state['context_usage'] == {
        'tokens': 80,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    numeric_events = [
        event['data']['context_usage']
        for event in current['emitted']
        if event.get('type') == 'context_compaction' and 'context_usage' in event.get('data', {})
    ]
    assert numeric_events == [
        {
            'tokens': 80,
            'threshold': 100,
            'soft_threshold': 50,
            'source': 'usage',
        }
    ]


def _without_breakdown(snapshot):
    return {key: value for key, value in snapshot.items() if key != 'breakdown'}


def _usage_breakdowns(emitted):
    found = [
        event['data']['context_usage'].get('breakdown')
        for event in emitted
        if event.get('type') == 'context_compaction' and 'context_usage' in event.get('data', {})
    ]
    return [item for index, item in enumerate(found) if item and (index == 0 or item != found[index - 1])]


def _numeric_snapshots(emitted):
    return [
        _without_breakdown(event['data']['context_usage'])
        for event in emitted
        if event.get('type') == 'context_compaction' and 'context_usage' in event.get('data', {})
    ]


def test_tool_loop_send_commit_adopts_pending_and_notifies(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=['S1'])
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': _compaction_config(),
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 90,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'usage',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    assert len(current['sent']) == 1
    assert 'pending_context_usage' not in state
    # Estimate call 1 measures 120 (blocking), the adopted candidate lands at 20.
    assert _without_breakdown(state['context_usage']) == {
        'tokens': 20,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
    }
    assert _numeric_snapshots(current['emitted']) == [
        {
            'tokens': 20,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        }
    ]
    for sent in current['sent']:
        assert 'context_usage' not in sent
        assert 'pending_context_usage' not in sent
        for message in sent.get('messages', []):
            assert 'context_usage' not in message


def test_tool_execution_observes_usage_receipt_before_next_send(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': _compaction_config(),
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']
    observed = {}

    async def inspect_tool():
        observed['state'] = copy.deepcopy(ctx['compaction_state']['context_usage'])
        observed['notifications'] = copy.deepcopy(_numeric_snapshots(current['emitted']))
        return 'tool result'

    tools['view_file']['callable'] = inspect_tool

    def usage_tool_response(call_id, name, usage):
        async def chunks():
            payload = {
                'choices': [
                    {
                        'delta': {
                            'tool_calls': [
                                {
                                    'index': 0,
                                    'id': call_id,
                                    'type': 'function',
                                    'function': {'name': name, 'arguments': '{}'},
                                }
                            ]
                        },
                        'finish_reason': 'tool_calls',
                    }
                ],
                'usage': usage,
            }
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        return StreamingResponse(chunks(), media_type='text/event-stream')

    first = usage_tool_response(
        'call-a',
        'view_file',
        {'prompt_tokens': 80, 'completion_tokens': 10, 'total_tokens': 90},
    )
    asyncio.run(middleware.streaming_chat_response_handler(first, ctx))

    assert observed['state'] == {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }
    assert observed['notifications'] == [
        {
            'tokens': 90,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'usage',
        }
    ]


def test_usage_receipt_is_saved_when_cancelled_before_stream_closes(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': _compaction_config(),
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    async def exercise():
        received = asyncio.Event()
        release = asyncio.Event()

        async def chunks():
            payload = {
                'choices': [{'delta': {'content': 'answer'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 80, 'completion_tokens': 10, 'total_tokens': 90},
            }
            yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'
            received.set()
            await release.wait()

        task = asyncio.create_task(
            middleware.streaming_chat_response_handler(StreamingResponse(chunks(), media_type='text/event-stream'), ctx)
        )
        try:
            await asyncio.wait_for(received.wait(), 2)
            return (
                copy.deepcopy(ctx['compaction_state']['context_usage']),
                copy.deepcopy(_numeric_snapshots(current['emitted'])),
            )
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            release.set()

    observed, notifications = asyncio.run(exercise())
    cancelled_saves = [update for update in current['saved'] if update.get('done') is True and 'output' in update]
    assert cancelled_saves
    measured = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }
    assert observed == measured
    assert measured in notifications
    assert cancelled_saves[-1]['context_usage'] == measured


def test_cancelled_unsent_compaction_keeps_last_response_measurement(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': _compaction_config(),
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    async def exercise():
        pending = asyncio.Event()

        async def hanging_summary(*_args, **_kwargs):
            pending.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(compaction, '_generate_summary', hanging_summary)

        def usage_tool_response(call_id, name, usage):
            async def chunks():
                payload = {
                    'choices': [
                        {
                            'delta': {
                                'tool_calls': [
                                    {
                                        'index': 0,
                                        'id': call_id,
                                        'type': 'function',
                                        'function': {'name': name, 'arguments': '{}'},
                                    }
                                ]
                            },
                            'finish_reason': 'tool_calls',
                        }
                    ],
                    'usage': usage,
                }
                yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
                yield b'data: [DONE]\n\n'

            return StreamingResponse(chunks(), media_type='text/event-stream')

        first = usage_tool_response(
            'call-a',
            'view_file',
            {'prompt_tokens': 80, 'completion_tokens': 10, 'total_tokens': 90},
        )
        task = asyncio.create_task(middleware.streaming_chat_response_handler(first, ctx))
        try:
            await asyncio.wait_for(pending.wait(), 2)
            return copy.deepcopy(ctx['compaction_state']['context_usage'])
        finally:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    measured = asyncio.run(exercise())
    cancelled_saves = [update for update in current['saved'] if update.get('done') is True and 'output' in update]
    assert cancelled_saves
    assert current['sent'] == []
    assert _numeric_snapshots(current['emitted']) == [
        {
            'tokens': 90,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'usage',
        }
    ]
    assert cancelled_saves[-1]['context_usage'] == {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }
    # The unsent 120-token candidate stays pending and never becomes visible.
    assert ctx['compaction_state']['pending_context_usage']['tokens'] == 120
    assert measured == {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }


def test_initial_send_commit_adopts_pending_and_notifies(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    events = []

    async def emitter(event):
        events.append(copy.deepcopy(event))

    async def get_event_emitter(_metadata):
        return emitter

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []})
    _seed_state_on_capture(monkeypatch, middleware, {'summary_message_content': '', 'config': _compaction_config()})
    monkeypatch.setattr(middleware, 'get_event_emitter', get_event_emitter)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 40)

    send, _metadata, _events, state = asyncio.run(_run_payload_leg(middleware, [{'role': 'user', 'content': 'start'}]))

    assert state['last_send_body'] is send
    assert 'pending_context_usage' not in state
    assert _without_breakdown(state['context_usage']) == {
        'tokens': 40,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
    }
    assert _numeric_snapshots(events) == [
        {
            'tokens': 40,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        }
    ]


def test_repause_publishes_no_measurement_and_keeps_stored_snapshot(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    events = []
    saves = []

    async def emitter(event):
        events.append(copy.deepcopy(event))

    async def get_event_emitter(_metadata):
        return emitter

    async def save(_chat_id, _message_id, update, **_kwargs):
        saves.append(copy.deepcopy(update))
        return update

    snapshot = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'usage',
    }
    stored = {
        'id': 'assistant',
        'role': 'assistant',
        'context_usage': dict(snapshot),
        'output': [
            {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'queued',
            }
        ],
    }
    messages = [{'role': 'user', 'content': 'start'}]

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        stored,
        history=messages,
        seed={'summary_message_content': '', 'config': _compaction_config()},
    )
    monkeypatch.setattr(middleware, 'get_event_emitter', get_event_emitter)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 40)

    _send, _metadata, _events, state = asyncio.run(
        _run_payload_leg(
            middleware,
            messages,
            params={'tool_approval_mode': 'ask'},
            seeded_metadata={'user_message_id': 'u1'},
        )
    )

    assert state.get('paused') is True
    assert 'last_send_body' not in state
    assert _numeric_snapshots(events) == []
    assert stored['output'][0]['status'] == 'pending'
    assert stored['context_usage'] == snapshot
    assert not any('context_usage' in update or 'pending_context_usage' in update for update in saves)


def test_first_send_dedupes_against_branch_and_continues_existing_output(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    branch_messages = [
        {'id': 'u0', 'role': 'user', 'content': 'start'},
        {
            'id': 'a0',
            'role': 'assistant',
            'content': '',
            'output': [_adoption_item('S1', 'cc_0')],
        },
    ]
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
        },
        'checkpoint_messages': branch_messages,
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>S1</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['text_response']('done'), ctx))

    assert _adoption_shape(current['saved'][-1]['output']) == [('message', None, None, None)]

    current2, tools2 = _adoption_stream_harness(
        monkeypatch,
        middleware,
        summaries=[],
        existing_message={
            'id': 'assistant',
            'role': 'assistant',
            'content': 'existing',
            'output': [
                {
                    'type': 'message',
                    'id': 'msg_0',
                    'status': 'completed',
                    'role': 'assistant',
                    'content': [{'type': 'output_text', 'text': 'existing'}],
                }
            ],
        },
    )
    current2['replies'] = [current2['text_response']('more')]
    metadata2 = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'assistant_message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools2,
    }
    state2 = {
        'config': dict(state['config']),
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': 'existing'},
        ],
        'summary': 'S2',
        'summary_message_content': '<auto_compaction_context>S2</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx2 = _adoption_stream_ctx(tools2, metadata2, state=state2)
    ctx2['event_emitter'] = current2['emitter']
    ctx2['assistant_message'] = asyncio.run(middleware.Chats.get_message_by_id_and_message_id('chat', 'assistant'))

    asyncio.run(middleware.streaming_chat_response_handler(current2['text_response']('more'), ctx2))

    assert _adoption_shape(current2['saved'][-1]['output']) == [
        ('message', None, None, None),
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S2', None),
        ('message', None, None, None),
    ]
    continuing_emits = [
        event['data']['output']
        for event in current2['emitted']
        if event.get('type') == 'chat:completion'
        and isinstance(event.get('data', {}).get('output'), list)
        and _adoption_shape(event['data']['output'])
        == [
            ('message', None, None, None),
            (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S2', None),
        ]
    ]
    assert continuing_emits


def test_continuation_dedupes_against_branch_adoption_record(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = [current['text_response']('done')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 1000,
            'token_cap': 1000,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
        },
        'checkpoint_messages': [
            {'id': 'u0', 'role': 'user', 'content': 'start'},
            {
                'id': 'a0',
                'role': 'assistant',
                'content': '',
                'output': [_adoption_item('S', 'cc_0')],
            },
            {'id': 'u1', 'role': 'user', 'content': 'next'},
        ],
        'summary': 'S',
        'summary_message_content': '<auto_compaction_context>S</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    assert current['summaries'] == []
    saved_records = [
        item
        for update in current['saved']
        for item in update.get('output', [])
        if item.get('type') == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE
    ]
    assert saved_records == []
    emitted_records = [
        item
        for event in current['emitted']
        if event.get('type') == 'chat:completion'
        for item in event.get('data', {}).get('output') or []
        if isinstance(item, dict) and item.get('type') == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE
    ]
    assert emitted_records == []


def test_content_only_continuation_places_adoption_after_previous_text(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(
        monkeypatch,
        middleware,
        summaries=[],
        existing_message={'id': 'assistant', 'role': 'assistant', 'content': 'OLD'},
    )
    current['replies'] = [current['text_response']('MORE')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'assistant_message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 1000,
            'token_cap': 1000,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': 'OLD'},
        ],
        'summary': 'S',
        'summary_message_content': '<auto_compaction_context>S</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']
    ctx['assistant_message'] = asyncio.run(middleware.Chats.get_message_by_id_and_message_id('chat', 'assistant'))

    asyncio.run(middleware.streaming_chat_response_handler(current['text_response']('MORE'), ctx))

    final = current['saved'][-1]
    assert _adoption_shape(final['output']) == [
        ('message', None, None, None),
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S', None),
        ('message', None, None, None),
    ]
    assert final['output'][0]['content'][0]['text'] == 'OLD'
    assert final['output'][2]['content'][0]['text'] == 'MORE'


def test_continue_keeps_existing_summary_when_nested_prefix_has_nothing_new(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    old = {
        'id': 'assistant',
        'role': 'assistant',
        'content': 'OLD',
        'contextSummary': 'EXISTING',
        'output': [
            _adoption_item('EXISTING', 'cc_existing'),
            {
                'id': 'old_text',
                'type': 'message',
                'role': 'assistant',
                'status': 'completed',
                'content': [{'type': 'output_text', 'text': 'OLD'}],
            },
        ],
    }
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[], existing_message=old)
    current['replies'] = [current['text_response']('DONE')]
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'assistant_message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    generated = []

    async def config():
        return _compaction_config()

    async def generate_summary(*args, **_kwargs):
        generated.append(args[4])
        return 'REGENERATED'

    monkeypatch.setattr(compaction, '_load_config', config)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda _body: 120)

    async def run():
        prepared, state = await compaction.prepare_compaction_messages(
            [{'id': 'user', 'role': 'user', 'content': 'start'}, copy.deepcopy(old)], metadata
        )
        state['externalized_refs'] = {'enable': False}
        ctx = _adoption_stream_ctx(tools, metadata, state=state)
        ctx['form_data']['messages'] = middleware.process_messages_with_output(prepared)
        ctx['assistant_message'] = copy.deepcopy(old)
        ctx['event_emitter'] = current['emitter']

        async def chunks():
            for delta, finish in [
                ({'content': 'MORE'}, None),
                (
                    {
                        'tool_calls': [
                            {
                                'index': 0,
                                'id': 'call-a',
                                'type': 'function',
                                'function': {'name': 'view_file', 'arguments': '{}'},
                            }
                        ]
                    },
                    'tool_calls',
                ),
            ]:
                payload = {'choices': [{'delta': delta, 'finish_reason': finish}]}
                yield f'data: {middleware.JSONCodec.dumps(payload)}\n\n'.encode()
            yield b'data: [DONE]\n\n'

        await middleware.streaming_chat_response_handler(
            StreamingResponse(chunks(), media_type='text/event-stream'), ctx
        )

    asyncio.run(run())

    assert generated == []
    assert len(current['sent']) == 1
    assert 'EXISTING' in current['sent'][0]['messages'][0]['content']


def test_approval_pause_records_no_continuation_adoption(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'ask'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>S1</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    paused_outputs = []

    async def pause(_chat_id, _message_id, output, _form_data, _metadata, _context_usage=None):
        paused_outputs.append(copy.deepcopy(output))

    monkeypatch.setattr(middleware, 'pause_for_tool_approval', pause)

    asyncio.run(
        middleware.streaming_chat_response_handler(
            current['tool_response']('call-a', 'view_file'),
            ctx,
        )
    )

    assert paused_outputs
    shape = _adoption_shape(paused_outputs[0])
    assert shape[0] == (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None)
    assert [item for item in shape if item[0] == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE] == [
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None)
    ]


def test_cancelled_stream_keeps_adoption_record(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>S1</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)

    async def cancelling_emitter(event):
        if event.get('type') == 'response:completion':
            raise asyncio.CancelledError()

    ctx['event_emitter'] = cancelling_emitter

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            middleware.streaming_chat_response_handler(
                current['text_response']('done'),
                ctx,
            )
        )

    cancelled_saves = [update for update in current['saved'] if update.get('done') is True and 'output' in update]
    assert cancelled_saves
    for update in cancelled_saves:
        assert _adoption_shape(update['output'])[0] == (
            compaction.CONTEXT_COMPACTION_OUTPUT_TYPE,
            None,
            'S1',
            None,
        )


def test_stop_while_the_adoption_record_is_shown_still_cancels(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {'enable': True, 'token_threshold': 100, 'token_cap': 100, 'soft_trigger_ratio': 0},
        'checkpoint_messages': [{'id': 'u1', 'role': 'user', 'content': 'start'}],
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>S1</auto_compaction_context>',
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)

    async def stop_on_adoption(event):
        if any(
            item.get('type') == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE for item in event['data'].get('output', [])
        ):
            raise asyncio.CancelledError()

    ctx['event_emitter'] = stop_on_adoption

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(middleware.streaming_chat_response_handler(current['text_response']('done'), ctx))


def test_non_stream_response_prepends_adoption_record(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    emitted = []
    saved = []

    async def emitter(event):
        emitted.append(copy.deepcopy(event))

    async def save(_chat_id, _message_id, update, **_kwargs):
        saved.append(copy.deepcopy(update))
        return update

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(middleware, 'outlet_filter_handler', noop)
    monkeypatch.setattr(middleware, 'background_tasks_handler', noop)
    monkeypatch.setattr(middleware, 'publish_chat_finished_event', noop)
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(middleware.Chats, 'get_chat_title_by_id', noop)

    metadata = {'chat_id': 'chat', 'message_id': 'assistant'}
    state = {
        'config': {'enable': False},
        'summary': 'S1',
        'summary_message_content': '<auto_compaction_context>S1</auto_compaction_context>',
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
    }
    ctx = {
        'request': SimpleNamespace(state=SimpleNamespace(), app=SimpleNamespace(state=SimpleNamespace(redis=None))),
        'form_data': {'model': 'model'},
        'user': SimpleNamespace(id='user-1', role='admin'),
        'metadata': metadata,
        'events': [],
        'event_emitter': emitter,
        'model': {'id': 'model'},
        'compaction_state': state,
    }

    response = {'choices': [{'message': {'content': 'done'}}], 'usage': {}}
    result = asyncio.run(middleware.non_streaming_chat_response_handler(response, ctx))

    assert _adoption_shape(saved[-1]['output']) == [
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None),
        ('message', None, None, None),
    ]
    done_emits = [
        event['data']['output']
        for event in emitted
        if event.get('type') == 'chat:completion' and event.get('data', {}).get('done')
    ]
    assert done_emits and _adoption_shape(done_emits[-1]) == [
        (compaction.CONTEXT_COMPACTION_OUTPUT_TYPE, None, 'S1', None),
        ('message', None, None, None),
    ]
    message_item = saved[-1]['output'][-1]
    assert message_item['content'][0]['text'] == 'done'
    assert result['choices'][0]['message']['content'] == 'done'

    state['summary'] = 'S1'
    state['checkpoint_messages'][1]['output'] = [_adoption_item('S1', 'cc_0')]
    saved.clear()
    asyncio.run(middleware.non_streaming_chat_response_handler(copy.deepcopy(response), ctx))
    assert _adoption_shape(saved[-1]['output']) == [('message', None, None, None)]


def test_copies_of_a_chat_keep_the_checkpoints_only_its_rows_hold(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    shared_chats = importlib.import_module('open_webui.models.shared_chats')
    tags = importlib.import_module('open_webui.models.tags')
    chats_router = importlib.import_module('open_webui.routers.chats')
    socket_main = importlib.import_module('open_webui.socket.main')
    makers = {}

    async def allowed(*_args, **_kwargs):
        return True

    async def no_grants(*_args, **_kwargs):
        return []

    for module in (chats_model, chat_messages, shared_chats, tags):
        monkeypatch.setattr(module, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)
    for name in ('require_chat_import_permission', 'publish_event'):
        monkeypatch.setattr(chats_router, name, _allow_chat_creation)
    monkeypatch.setattr(chats_router, 'can_read_shared_chat', allowed)
    monkeypatch.setattr(chats_router, 'validate_access_grants', no_grants)
    monkeypatch.setattr(chats_router.AccessGrants, 'set_access_grants', no_grants)
    monkeypatch.setattr(chats_router.Config, 'get', _allow_chat_creation)
    monkeypatch.setattr(socket_main, 'refresh_access', _allow_chat_creation)
    user = SimpleNamespace(id='user-1', role='admin', name='User')
    call = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}'}
    answer = {'type': 'message', 'id': 'msg_1', 'content': [{'type': 'output_text', 'text': 'answer'}]}
    question = {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'question'}
    history = {
        'currentId': 'a1',
        'messages': {
            'u1': {**question, 'user': {'id': 'user-1', 'name': 'User'}},
            'a1': {
                'id': 'a1',
                'parentId': 'u1',
                'role': 'assistant',
                'content': 'answer',
                'done': True,
                'output': [call, answer],
            },
        },
    }
    Chats, ChatMessages = chats_model.Chats, chat_messages.ChatMessages

    def checkpoints(messages):
        return messages['u1'].get('contextSummary'), messages['a1']['output'][0].get('contextSummary')

    async def copied(chat):
        return checkpoints(await Chats.get_messages_map_by_chat_id(chat.id))

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "copies.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        seen = {}
        try:
            async with engine.begin() as connection:
                for table in (
                    chats_model.Chat,
                    chat_messages.ChatMessage,
                    shared_chats.SharedChat,
                    tags.Tag,
                    tags.ResourceTag,
                ):
                    await connection.run_sync(table.__table__.create)
            for chat_id in ('fixed', 'live'):
                await Chats.insert_new_chat(chat_id, 'user-1', chats_model.ChatForm(chat={'history': history}))
                await ChatMessages.update_context_summary(chat_id, 'u1', 'FIRST')
                await ChatMessages.upsert_message(
                    'a1', chat_id, 'user-1', {'output': [{**call, 'contextSummary': 'NESTED'}, answer]}
                )
            async with makers['session']() as db:
                seen['clone'] = await copied(
                    await chats_router.clone_chat_by_id(None, chats_router.CloneForm(), 'fixed', user, db)
                )
                await chats_router.share_chat_by_id(None, 'fixed', None, user, db)
                await chats_router.share_chat_by_id(
                    None, 'live', shared_chats.ShareChatForm(share_mode='continue'), user, db
                )
                shares = {
                    chat_id: (await Chats.get_chat_by_id(chat_id, db=db)).share_id for chat_id in ('fixed', 'live')
                }
            exported = [json.loads(line) async for line in chats_router.generate_chat_export_ndjson('user-1')]
            seen['export'] = checkpoints(
                next(chat for chat in exported if chat['id'] == 'fixed')['chat']['history']['messages']
            )

            for chat_id in ('fixed', 'live'):
                await ChatMessages.update_context_summary(chat_id, 'u1', 'SECOND')
            async with makers['session']() as db:
                seen['fixed share'] = await copied(
                    await chats_router.clone_shared_chat_by_id(None, shares['fixed'], user, db)
                )
                seen['live share'] = await copied(
                    await chats_router.clone_shared_chat_by_id(None, shares['live'], user, db)
                )
                await chats_router.share_chat_by_id(None, 'fixed', None, user, db)
                await chats_router.update_shared_chat_access_by_id(
                    None, 'live', chats_router.ChatAccessGrantsForm(access_grants=[], share_mode=None), user, db
                )
            for chat_id in ('fixed', 'live'):
                await ChatMessages.update_context_summary(chat_id, 'u1', 'THIRD')
            async with makers['session']() as db:
                seen['share taken again'] = await copied(
                    await chats_router.clone_shared_chat_by_id(None, shares['fixed'], user, db)
                )
                seen['share fixed later'] = await copied(
                    await chats_router.clone_shared_chat_by_id(None, shares['live'], user, db)
                )
                everything = await chats_router.get_all_user_chats_in_db(user, db)
                seen['admin export'] = checkpoints(
                    next(chat for chat in everything if chat.id == 'fixed').chat['history']['messages']
                )
                await Chats.toggle_chat_archive_by_id('fixed', db=db)
                archived = await chats_router.get_user_archived_chats(user, db)
                seen['archive export'] = checkpoints(archived[0].chat['history']['messages'])
            return seen
        finally:
            await engine.dispose()

    assert asyncio.run(run()) == {
        'clone': ('FIRST', 'NESTED'),
        'export': ('FIRST', 'NESTED'),
        'fixed share': ('FIRST', 'NESTED'),
        'live share': ('SECOND', 'NESTED'),
        'share taken again': ('SECOND', 'NESTED'),
        'share fixed later': ('SECOND', 'NESTED'),
        'admin export': ('THIRD', 'NESTED'),
        'archive export': ('THIRD', 'NESTED'),
    }


def test_fork_carries_embedded_context_usage_snapshots(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    chats_router = importlib.import_module('open_webui.routers.chats')

    makers = {}

    @asynccontextmanager
    async def use_test_db(db=None):
        if isinstance(db, AsyncSession):
            yield db
        else:
            async with makers['session']() as session:
                yield session

    monkeypatch.setattr(chats_model, 'get_async_db_context', use_test_db)
    monkeypatch.setattr(chats_model, 'get_async_db', use_test_db)
    monkeypatch.setattr(chat_messages, 'get_async_db_context', use_test_db)
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)

    async def permission_granted(*_args, **_kwargs):
        return None

    async def no_active_tasks(*_args, **_kwargs):
        return False

    async def no_event(*_args, **_kwargs):
        return None

    monkeypatch.setattr(chats_router, 'require_chat_import_permission', permission_granted)
    monkeypatch.setattr(chats_router, 'has_active_runs', no_active_tasks)
    monkeypatch.setattr(chats_router, 'publish_event', no_event)

    snapshot = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    source_messages = {
        'u1': {'id': 'u1', 'parentId': None, 'role': 'user', 'content': 'start'},
        'a1': {
            'id': 'a1',
            'parentId': 'u1',
            'role': 'assistant',
            'content': '',
            'done': True,
            'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'answer'}]}],
        },
    }
    source_chat_payload = {'history': {'currentId': 'a1', 'messages': copy.deepcopy(source_messages)}}

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "fork.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)

            await chats_model.Chats.insert_new_chat(
                'source-chat',
                'user-1',
                chats_model.ChatForm(chat=source_chat_payload),
            )

            saved = await chats_model.Chats.upsert_message_to_chat_by_id_and_message_id(
                'source-chat',
                'a1',
                {
                    'done': True,
                    'output': source_messages['a1']['output'],
                    'context_usage': dict(snapshot),
                    'usage': {'prompt_tokens': 50, 'completion_tokens': 10, 'total_tokens': 60},
                },
            )
            assert saved is not None

            normalized_map = await chats_model.Chats.get_messages_map_by_chat_id('source-chat')
            assert normalized_map['a1']['context_usage'] == snapshot

            async with makers['session']() as db:
                request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(redis=None)))
                fork = await chats_router.fork_chat_by_id(
                    request,
                    'source-chat',
                    None,
                    SimpleNamespace(id='user-1', role='admin'),
                    db=db,
                )
            assert fork is not None

            assert fork.chat['history']['messages']['a1']['context_usage'] == snapshot
            assert 'context_usage' not in fork.chat['history']['messages']['u1']

            fork_row = await chats_model.Chats.get_chat_by_id(fork.id)
            assert fork_row is not None
            assert fork_row.chat['history']['messages']['a1']['context_usage'] == snapshot
            assert 'context_usage' not in fork_row.chat['history']['messages']['u1']

            source_row = await chats_model.Chats.get_chat_by_id('source-chat')
            assert source_row.chat['history']['messages']['a1']['context_usage'] == snapshot
            assert 'context_usage' not in source_row.chat['history']['messages']['u1']
        finally:
            await engine.dispose()

    asyncio.run(run())


def _usage_chunk(total):
    return {
        'choices': [{'delta': {'content': 'PART'}, 'finish_reason': None}],
        'usage': {'prompt_tokens': 80, 'completion_tokens': total - 80, 'total_tokens': total},
    }


def _usage_only_chunk(total):
    return {
        'choices': [],
        'usage': {'prompt_tokens': 80, 'completion_tokens': total - 80, 'total_tokens': total},
    }


def _completed_chunk(total):
    return {
        'type': 'response.completed',
        'response': {
            'id': 'resp',
            'output': [
                {
                    'type': 'message',
                    'role': 'assistant',
                    'status': 'completed',
                    'content': [{'type': 'output_text', 'text': 'PART'}],
                }
            ],
            'usage': {
                'input_tokens': 80,
                'output_tokens': total - 80,
                'total_tokens': total,
            },
        },
    }


def test_same_response_usage_stays_latest_single_response(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0.5,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': {
            'tokens': 60,
            'threshold': 100,
            'soft_threshold': 50,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    async def run():
        response = StreamingResponse(
            _chunk_iter(middleware, [_usage_chunk(85), _usage_chunk(90)]), media_type='text/event-stream'
        )
        await middleware.streaming_chat_response_handler(response, ctx)
        task = await compaction.start_completed_turn_compaction_prefetch(
            ctx['request'],
            ctx['user'],
            ctx['form_data']['messages'],
            metadata,
            'model',
            {},
            state,
            ctx['completed_compaction']['usage'],
        )
        assert task is not None, 'the single-response usage must arm the prefetch'
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return (
            copy.deepcopy(_numeric_snapshots(current['emitted'])),
            copy.deepcopy(state['context_usage']),
            copy.deepcopy(ctx['completed_compaction']),
        )

    notifications, snapshot, completed = asyncio.run(run())

    assert [item['tokens'] for item in notifications] == [85, 90]
    assert snapshot['tokens'] == 90
    assert completed['usage']['total_tokens'] == 90


def _chunk_iter(middleware, specs, done=True):
    async def chunks():
        for spec in specs:
            yield f'data: {middleware.JSONCodec.dumps(spec)}\n\n'.encode()
        if done:
            yield b'data: [DONE]\n\n'

    return chunks()


def test_responses_api_usage_stays_latest_single_response(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    asyncio.run(
        middleware.streaming_chat_response_handler(
            StreamingResponse(
                _chunk_iter(middleware, [_completed_chunk(85), _completed_chunk(90)]),
                media_type='text/event-stream',
            ),
            ctx,
        )
    )

    assert [item['tokens'] for item in _numeric_snapshots(current['emitted'])] == [85, 90]
    assert state['context_usage']['tokens'] == 90


def test_next_round_usage_does_not_accumulate(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    async def run():
        first = StreamingResponse(_chunk_iter(middleware, [_usage_chunk(85)]), media_type='text/event-stream')
        await middleware.streaming_chat_response_handler(first, ctx)
        current['emitted'].clear()
        second = StreamingResponse(_chunk_iter(middleware, [_usage_chunk(90)]), media_type='text/event-stream')
        await middleware.streaming_chat_response_handler(second, ctx)
        return copy.deepcopy(_numeric_snapshots(current['emitted'])), copy.deepcopy(state['context_usage'])

    notifications, snapshot = asyncio.run(run())

    assert [item['tokens'] for item in notifications] == [90]
    assert snapshot['tokens'] == 90


def _stream_store_harness(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    tasks = importlib.import_module('open_webui.runs')
    chats_router = importlib.import_module('open_webui.routers.chats')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])

    save_calls = []
    real_save = tasks.save_response_stream

    async def counting_save(redis, task_id, chat_id, message_id, output, **kwargs):
        save_calls.append({'context_usage': copy.deepcopy(kwargs.get('context_usage'))})
        return await real_save(redis, task_id, chat_id, message_id, output, **kwargs)

    real_append = tasks.append_response_stream

    async def counting_append(redis, run_id, events, size=0):
        save_calls.extend(
            {'context_usage': copy.deepcopy(event['context_usage'])} for event in events if 'context_usage' in event
        )
        return await real_append(redis, run_id, events, size)

    monkeypatch.setattr(middleware, 'save_response_stream', counting_save)
    monkeypatch.setattr(middleware, 'append_response_stream', counting_append)
    monkeypatch.setattr(middleware, 'clear_response_stream', tasks.clear_response_stream)
    monkeypatch.setattr(tasks, 'response_streams', {})
    monkeypatch.setattr(tasks, 'item_runs', {'chat': ['stream-task']})

    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'run_id': 'stream-task',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    confirmed = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 100,
            'token_cap': 100,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
        'context_usage': dict(confirmed),
        'pending_context_usage': {
            'tokens': 120,
            'threshold': 100,
            'soft_threshold': None,
            'source': 'estimated',
        },
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    def blob():
        return {
            'chat': {
                'history': {
                    'currentId': 'assistant',
                    'messages': {
                        'assistant': {
                            'id': 'assistant',
                            'role': 'assistant',
                            'content': '',
                            'done': True,
                            'context_usage': dict(confirmed),
                        }
                    },
                },
                'messages': [
                    {'id': 'assistant', 'role': 'assistant', 'content': '', 'done': True},
                ],
            }
        }

    return {
        'middleware': middleware,
        'tasks': tasks,
        'chats_router': chats_router,
        'current': current,
        'ctx': ctx,
        'state': state,
        'metadata': metadata,
        'confirmed': confirmed,
        'save_calls': save_calls,
        'blob': blob,
    }


def _parked_stream(middleware, specs, park_before_done=True):
    parked = asyncio.Event()
    release = asyncio.Event()

    async def chunks():
        for spec in specs:
            yield f'data: {middleware.JSONCodec.dumps(spec)}\n\n'.encode()
        parked.set()
        if park_before_done:
            await release.wait()
        yield b'data: [DONE]\n\n'

    return StreamingResponse(chunks(), media_type='text/event-stream'), parked, release


def test_in_progress_reload_restores_notified_snapshot(monkeypatch):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    ctx = harness['ctx']

    async def run():
        response, parked, release = _parked_stream(
            middleware,
            [{'choices': [{'delta': {'content': 'PART'}, 'finish_reason': None}]}, _usage_only_chunk(90)],
        )
        running = asyncio.create_task(middleware.streaming_chat_response_handler(response, ctx))
        try:
            await asyncio.wait_for(parked.wait(), 5)
            streams = copy.deepcopy(await harness['tasks'].get_response_streams_by_chat_id(None, 'chat'))
            restored = harness['chats_router'].apply_response_streams(harness['blob'](), streams)
            return streams, restored, copy.deepcopy(harness['current']['saved'])
        finally:
            release.set()
            await asyncio.wait_for(running, 5)

    streams, restored, saved_before_completion = asyncio.run(run())

    measured = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    assert streams and streams[0]['content'] == 'PART'
    assert streams[0]['context_usage'] == measured
    assert saved_before_completion == []

    message = restored['chat']['history']['messages']['assistant']
    assert message['content'] == 'PART'
    assert message['context_usage'] == measured
    assert restored['chat']['messages'][0]['context_usage'] == measured

    # The unsent candidate must never leak into the stream store.
    for call in harness['save_calls']:
        if call['context_usage'] is not None:
            assert call['context_usage'] != harness['state']['pending_context_usage']


def test_usage_only_chunk_updates_stream_store_before_wait(monkeypatch):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    ctx = harness['ctx']

    async def run():
        response, parked, release = _parked_stream(
            middleware, [{'choices': [{'delta': {'content': 'PART'}, 'finish_reason': None}]}, _usage_only_chunk(90)]
        )
        running = asyncio.create_task(middleware.streaming_chat_response_handler(response, ctx))
        try:
            await asyncio.wait_for(parked.wait(), 5)
            streams = copy.deepcopy(await harness['tasks'].get_response_streams_by_chat_id(None, 'chat'))
            restored = harness['chats_router'].apply_response_streams(harness['blob'](), streams)
            return streams, restored, list(harness['save_calls'])
        finally:
            release.set()
            await asyncio.wait_for(running, 5)

    streams, restored, save_calls = asyncio.run(run())

    measured = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    assert streams[0]['content'] == 'PART'
    assert streams[0]['context_usage'] == measured
    message = restored['chat']['history']['messages']['assistant']
    assert message['content'] == 'PART'
    assert message['context_usage'] == measured

    usage_saves = [call for call in save_calls if call['context_usage'] == measured]
    assert usage_saves, 'usage receipt must reach the stream store before waiting'
    assert len(usage_saves) == 1, 'the same content must not be saved twice for one chunk'


def test_stream_start_persists_confirmed_snapshot(monkeypatch):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    ctx = harness['ctx']

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        async def chunks():
            started.set()
            await release.wait()
            yield b'data: [DONE]\n\n'

        running = asyncio.create_task(
            middleware.streaming_chat_response_handler(StreamingResponse(chunks(), media_type='text/event-stream'), ctx)
        )
        try:
            await asyncio.wait_for(started.wait(), 5)
            for _ in range(200):
                streams = await harness['tasks'].get_response_streams_by_chat_id(None, 'chat')
                if streams:
                    return copy.deepcopy(streams)
                await asyncio.sleep(0.01)
            return []
        finally:
            release.set()
            await asyncio.wait_for(running, 5)

    streams = asyncio.run(run())

    assert streams and streams[0]['context_usage'] == harness['confirmed']
    assert streams[0]['content'] == ''
    assert streams[0]['context_usage'] != harness['state']['pending_context_usage']


def test_overlay_keeps_existing_snapshot_without_stream_value():
    chats_router = importlib.import_module('open_webui.routers.chats')
    existing = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }
    chat_data = {
        'chat': {
            'history': {
                'currentId': 'a1',
                'messages': {
                    'a1': {'id': 'a1', 'role': 'assistant', 'content': 'old', 'context_usage': dict(existing)},
                    'sib': {'id': 'sib', 'role': 'assistant', 'content': 'sibling'},
                },
            },
            'messages': [{'id': 'a1', 'role': 'assistant', 'content': 'old'}],
        }
    }
    streams = [
        {
            'chat_id': 'chat',
            'message_id': 'a1',
            'content': 'restored',
            'output': [],
        }
    ]

    chats_router.apply_response_streams(chat_data, streams)

    message = chat_data['chat']['history']['messages']['a1']
    assert message['content'] == 'restored'
    assert message['context_usage'] == existing
    assert 'context_usage' not in chat_data['chat']['history']['messages']['sib']

    streams.append(
        {
            'chat_id': 'chat',
            'message_id': 'a1',
            'content': 'restored',
            'output': [],
            'context_usage': None,
        }
    )
    chats_router.apply_response_streams(chat_data, streams)
    assert chat_data['chat']['history']['messages']['a1']['context_usage'] == existing


def test_overlay_copies_stream_snapshot_to_both_message_paths():
    chats_router = importlib.import_module('open_webui.routers.chats')
    snapshot = {
        'tokens': 90,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'usage',
    }
    chat_data = {
        'chat': {
            'history': {
                'currentId': 'a1',
                'messages': {'a1': {'id': 'a1', 'role': 'assistant', 'content': ''}},
            },
            'messages': [{'id': 'a1', 'role': 'assistant', 'content': ''}],
        }
    }
    streams = [
        {
            'chat_id': 'chat',
            'message_id': 'a1',
            'content': 'PART',
            'output': [],
            'context_usage': dict(snapshot),
        }
    ]

    chats_router.apply_response_streams(chat_data, streams)

    assert chat_data['chat']['history']['messages']['a1']['context_usage'] == snapshot
    assert chat_data['chat']['messages'][0]['context_usage'] == snapshot


class _RecordingRedis:
    def __init__(self):
        self.entries = {}
        self.writes = []
        self.results = []

    def pipeline(self, transaction=False):
        self.results = []
        return self

    def exists(self, key):
        self.results.append(True)
        return self

    def get(self, key):
        self.results.append(self.entries.get(key))
        return self

    def delete(self, key):
        self.results.append(int(self.entries.pop(key, None) is not None))
        return self

    def hdel(self, key, field):
        self.results.append(0)
        return self

    async def execute(self):
        return self.results

    async def set(self, key, value, ex=None):
        self.entries[key] = value
        self.writes.append(value)

    async def eval(self, _script, _keys, key, size, line, _ttl):
        if len(self.entries.get(key, b'')) != size:
            return 0
        self.entries[key] += line
        return 1

    async def hmget(self, key, fields):
        return [None] * len(fields)

    async def hvals(self, key):
        return []

    async def smembers(self, key):
        return {'stream-task'}


def _observe_redis_stream(monkeypatch, specs, batch_size=1):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    redis = _RecordingRedis()
    harness['ctx']['request'].app.state.redis = redis
    harness['metadata']['params']['stream_delta_chunk_size'] = batch_size
    monkeypatch.setattr(middleware, 'CHAT_RESPONSE_STREAM_DELTA_CHUNK_SIZE', batch_size)

    async def run():
        response, parked, release = _parked_stream(middleware, specs)
        running = asyncio.create_task(middleware.streaming_chat_response_handler(response, harness['ctx']))
        try:
            await asyncio.wait_for(parked.wait(), 5)
            streams = copy.deepcopy(await harness['tasks'].get_response_streams_by_chat_id(redis, 'chat'))
            return {
                'streams': streams,
                'writes': [middleware.JSONCodec.loads(value) for value in redis.writes],
                'events': copy.deepcopy(harness['current']['emitted']),
                'state': copy.deepcopy(harness['state']['context_usage']),
            }
        finally:
            running.cancel()
            try:
                await running
            except asyncio.CancelledError:
                pass
            release.set()

    return asyncio.run(run())


def test_structured_updates_reach_stream_store_serialized(monkeypatch):
    base = {
        'type': 'function_call',
        'id': 'fc',
        'call_id': 'call',
        'name': 'view_file',
        'arguments': '',
        'status': 'in_progress',
    }
    specs = [
        {'type': 'response.output_item.added', 'output_index': 0, 'item': dict(base)},
        {
            'type': 'response.function_call_arguments.delta',
            'output_index': 0,
            'item_id': 'fc',
            'delta': '{"x":1}',
        },
        {
            'type': 'response.output_item.done',
            'output_index': 0,
            'item': {**base, 'arguments': '{"x":1}', 'status': 'completed'},
        },
    ]

    result = _observe_redis_stream(monkeypatch, specs)

    assert any(e.get('data', {}).get('type') == 'response.output_item.done' for e in result['events'])
    stored = result['streams'][0]['output'][0]
    assert stored['arguments'] == '{"x":1}'
    assert stored['status'] == 'completed'


def test_batched_body_usage_does_not_add_full_saves(monkeypatch):
    specs = [_usage_chunk(total) for total in range(81, 85)]
    specs[0]['choices'][0]['delta']['content'] = 'PART' * 500
    no_usage_specs = [{k: v for k, v in spec.items() if k != 'usage'} for spec in specs]

    with pytest.MonkeyPatch.context() as inner:
        control = _observe_redis_stream(inner, no_usage_specs, batch_size=20)
    with pytest.MonkeyPatch.context() as inner:
        measured = _observe_redis_stream(inner, specs, batch_size=20)

    assert len(measured['writes']) == len(control['writes'])


def test_usage_that_cannot_be_appended_does_not_save_batched_text_twice(monkeypatch):
    class UsageRejectingRedis(_RecordingRedis):
        async def eval(self, script, keys, key, size, line, ttl):
            if b'context_usage' in line:
                return 0
            return await super().eval(script, keys, key, size, line, ttl)

    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    redis = UsageRejectingRedis()
    harness['ctx']['request'].app.state.redis = redis
    harness['metadata']['params']['stream_delta_chunk_size'] = 20
    monkeypatch.setattr(middleware, 'CHAT_RESPONSE_STREAM_DELTA_CHUNK_SIZE', 20)
    specs = [
        {'choices': [{'delta': {'content': 'A' * 400}, 'finish_reason': None}]},
        {'choices': [{'delta': {'content': 'B'}, 'finish_reason': None}]},
        _usage_only_chunk(90),
    ]

    async def run():
        response, parked, release = _parked_stream(middleware, specs)
        running = asyncio.create_task(middleware.streaming_chat_response_handler(response, harness['ctx']))
        try:
            await asyncio.wait_for(parked.wait(), 5)
            await asyncio.sleep(1)
            return copy.deepcopy(await harness['tasks'].get_response_streams_by_chat_id(redis, 'chat'))
        finally:
            running.cancel()
            try:
                await running
            except asyncio.CancelledError:
                pass
            release.set()

    streams = asyncio.run(run())

    assert streams[0]['content'] == 'A' * 400 + 'B'
    assert streams[0]['context_usage']['tokens'] == 90


def test_usage_between_snapshots_reaches_the_redis_stream_store(monkeypatch):
    first = {'choices': [{'delta': {'content': 'PART' * 500}, 'finish_reason': None}]}

    result = _observe_redis_stream(monkeypatch, [first, _usage_only_chunk(90)])

    assert len(result['writes']) == 2
    assert result['streams'][0]['content'] == 'PART' * 500
    assert result['streams'][0]['context_usage']['tokens'] == 90


@pytest.mark.parametrize(
    'invalid_usage',
    [
        {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None},
        {'cost': 0.01},
    ],
)
def test_missing_token_counters_keep_latest(monkeypatch, invalid_usage):
    result = _observe_redis_stream(monkeypatch, [_usage_chunk(90), {'choices': [], 'usage': dict(invalid_usage)}])

    assert result['state']['tokens'] == 90
    assert [item['tokens'] for item in _numeric_snapshots(result['events'])] == [90]


def _completed_stream_observe(monkeypatch, specs, batch_size=1):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    redis = _RecordingRedis()
    harness['ctx']['request'].app.state.redis = redis
    harness['metadata']['params']['stream_delta_chunk_size'] = batch_size
    monkeypatch.setattr(middleware, 'CHAT_RESPONSE_STREAM_DELTA_CHUNK_SIZE', batch_size)

    async def run():
        response = StreamingResponse(_chunk_iter(middleware, specs), media_type='text/event-stream')
        await middleware.streaming_chat_response_handler(response, harness['ctx'])
        return {
            'snapshot': copy.deepcopy(harness['state']['context_usage']),
            'completed': copy.deepcopy(harness['ctx']['completed_compaction']),
            'writes': [middleware.JSONCodec.loads(raw) for raw in redis.writes],
            'snapshots': copy.deepcopy(_numeric_snapshots(harness['current']['emitted'])),
        }

    return asyncio.run(run())


def test_invalid_total_preserves_single_response_usage(monkeypatch):
    result = _completed_stream_observe(
        monkeypatch,
        [
            _usage_chunk(90),
            {'choices': [], 'usage': {'prompt_tokens': 80, 'completion_tokens': 10, 'total_tokens': -1}},
        ],
    )

    assert result['snapshot']['tokens'] == 90
    assert result['completed']['usage']['total_tokens'] == 90


def test_finished_body_usage_has_no_redundant_save(monkeypatch):
    specs = [_usage_chunk(81), _usage_chunk(82)]
    plain = [{k: v for k, v in spec.items() if k != 'usage'} for spec in specs]

    with pytest.MonkeyPatch.context() as inner:
        control = _completed_stream_observe(inner, plain)
    with pytest.MonkeyPatch.context() as inner:
        measured = _completed_stream_observe(inner, specs)

    assert len(measured['writes']) == len(control['writes'])


@pytest.mark.parametrize(
    ('raw', 'tokens'),
    [
        ({'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}, 0),
        ({'prompt_eval_count': 80, 'eval_count': 10}, 90),
        ({'prompt_n': 50, 'cache_n': 30, 'predicted_n': 10}, 90),
        (
            {
                'input_tokens': 20,
                'cache_creation_input_tokens': 10,
                'cache_read_input_tokens': 50,
                'output_tokens': 10,
            },
            90,
        ),
    ],
)
def test_valid_measurements_still_work(monkeypatch, raw, tokens):
    result = _completed_stream_observe(monkeypatch, [{'choices': [], 'usage': dict(raw)}])

    assert result['snapshot']['tokens'] == tokens


def _non_stream_observe(monkeypatch, usage):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    response = {'choices': [{'message': {'content': 'OK'}}], 'usage': copy.deepcopy(usage)}

    asyncio.run(middleware.non_streaming_chat_response_handler(response, harness['ctx']))

    saved = harness['current']['saved'][-1]
    notified = [
        event['data']['context_usage']
        for event in harness['current']['emitted']
        if isinstance(event.get('data'), dict) and 'context_usage' in event['data']
    ]
    return {
        'state': copy.deepcopy(harness['state']['context_usage']),
        'completed': copy.deepcopy(harness['ctx'].get('completed_compaction')),
        'saved': saved,
        'notified': notified,
    }


@pytest.mark.parametrize(
    'raw',
    [
        {'cost': 0.01},
        {'prompt_tokens': None, 'completion_tokens': None, 'total_tokens': None},
    ],
)
def test_non_stream_keeps_estimate_without_measurement(monkeypatch, raw):
    result = _non_stream_observe(monkeypatch, raw)

    assert result['state'] == _stream_confirmed_snapshot()
    assert result['saved']['context_usage'] == _stream_confirmed_snapshot()
    assert result['notified'][-1] == _stream_confirmed_snapshot()
    assert result['completed']['usage'] is None


def test_non_stream_invalid_total_is_not_adopted(monkeypatch):
    result = _non_stream_observe(monkeypatch, {'prompt_tokens': 80, 'completion_tokens': 10, 'total_tokens': -1})

    assert result['state'] == _stream_confirmed_snapshot()
    assert result['completed']['usage'] is None


def test_non_stream_responses_invalid_total_is_not_adopted(monkeypatch):
    openai_router = importlib.import_module('open_webui.routers.openai')
    harness = _stream_store_harness(monkeypatch)
    response = openai_router.convert_responses_result(
        {
            'status': 'completed',
            'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'OK'}]}],
            'usage': {'input_tokens': 80, 'output_tokens': 10, 'total_tokens': -1},
        }
    )

    asyncio.run(harness['middleware'].non_streaming_chat_response_handler(response, harness['ctx']))

    assert harness['state']['context_usage'] == _stream_confirmed_snapshot()
    assert harness['ctx']['completed_compaction']['usage'] is None


def test_non_stream_explicit_zero_is_adopted(monkeypatch):
    result = _non_stream_observe(monkeypatch, {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0})

    assert result['state']['tokens'] == 0
    assert result['state']['source'] == 'usage'
    assert result['completed']['usage']['total_tokens'] == 0


def test_non_stream_cache_inclusive_usage_is_adopted(monkeypatch):
    result = _non_stream_observe(
        monkeypatch,
        {
            'input_tokens': 20,
            'cache_creation_input_tokens': 10,
            'cache_read_input_tokens': 50,
            'output_tokens': 10,
        },
    )

    assert result['state']['tokens'] == 90
    assert result['state']['source'] == 'usage'
    completed = result['completed']['usage']
    assert completed is not None
    assert completed['cache_creation_input_tokens'] == 10
    assert completed['cache_read_input_tokens'] == 50
    assert compaction._usage_total_tokens(completed) == 90, 'the prefetch gate must see the cache-inclusive total'


@pytest.mark.parametrize(('raw', 'tokens'), _CACHED_USAGE_SHAPES)
def test_cached_prompt_is_counted_once(monkeypatch, raw, tokens):
    with pytest.MonkeyPatch.context() as inner:
        streamed = _completed_stream_observe(inner, [{'choices': [], 'usage': dict(raw)}])
    answered = _non_stream_observe(monkeypatch, raw)

    assert streamed['snapshot']['tokens'] == tokens
    assert answered['state']['tokens'] == tokens


def test_tool_rounds_report_the_last_call_while_the_saved_usage_adds_up(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 180_000,
            'token_cap': 180_000,
            'prompt_template': '',
            'soft_trigger_ratio': 0,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'assistant', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']

    def reply(delta, finish_reason, usage):
        chunk = {'choices': [{'delta': delta, 'finish_reason': finish_reason}], 'usage': usage}
        return StreamingResponse(_chunk_iter(middleware, [chunk]), media_type='text/event-stream')

    tool_call = {'index': 0, 'id': 'call-1', 'type': 'function', 'function': {'name': 'view_file', 'arguments': '{}'}}
    first = reply(
        {'tool_calls': [tool_call]},
        'tool_calls',
        {
            'prompt_tokens': 60_000,
            'completion_tokens': 900,
            'total_tokens': 60_900,
            'cache_creation_input_tokens': 59_000,
            'cache_read_input_tokens': 0,
        },
    )
    current['replies'] = [
        reply(
            {'content': 'done'},
            'stop',
            {
                'prompt_tokens': 70_796,
                'completion_tokens': 1_065,
                'total_tokens': 71_861,
                'cache_creation_input_tokens': 10_000,
                'cache_read_input_tokens': 60_000,
            },
        )
    ]

    asyncio.run(middleware.streaming_chat_response_handler(first, ctx))

    assert ctx['assistant_message']['usage']['input_tokens'] == 130_796
    assert state['context_usage']['tokens'] == 71_861
    assert compaction._usage_total_tokens(ctx['completed_compaction']['usage']) == 71_861


@pytest.mark.parametrize(
    ('raw', 'starts'),
    [
        *((raw, False) for raw, _tokens in _CACHED_USAGE_SHAPES),
        (
            {
                'prompt_tokens': 95_000,
                'completion_tokens': 500,
                'total_tokens': 95_500,
                'cache_creation_input_tokens': 5_000,
                'cache_read_input_tokens': 90_000,
            },
            True,
        ),
        (
            {
                'input_tokens': 260,
                'output_tokens': 500,
                'cache_creation_input_tokens': 5_000,
                'cache_read_input_tokens': 89_740,
            },
            True,
        ),
    ],
)
def test_turn_end_summary_starts_on_the_context_the_reply_used(monkeypatch, raw, starts):
    middleware = importlib.import_module('open_webui.utils.middleware')
    turn_end = middleware.background_tasks_handler
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    _turn_end_harness(monkeypatch, middleware)
    monkeypatch.setattr(middleware, 'background_tasks_handler', turn_end)
    started = []

    async def completed_turn_checkpoint(*_args, **_kwargs):
        started.append(True)

    monkeypatch.setattr(compaction, '_completed_turn_checkpoint', completed_turn_checkpoint)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'message',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    state = {
        'config': {
            'enable': True,
            'token_threshold': 180_000,
            'token_cap': 180_000,
            'prompt_template': '',
            'soft_trigger_ratio': 0.5,
            'transient_patterns': (),
            'externalized_refs_enable': False,
        },
        'checkpoint_messages': [
            {'id': 'u1', 'role': 'user', 'content': 'start'},
            {'id': 'message', 'role': 'assistant', 'content': ''},
        ],
        'externalized_refs': {'enable': False},
    }
    ctx = _adoption_stream_ctx(tools, metadata, state=state)
    ctx['event_emitter'] = current['emitter']
    ctx['user'] = SimpleNamespace(id='user-1', role='admin')

    async def run():
        chunk = {'choices': [{'delta': {'content': 'answer'}, 'finish_reason': 'stop'}], 'usage': dict(raw)}
        response = StreamingResponse(_chunk_iter(middleware, [chunk]), media_type='text/event-stream')
        await middleware.streaming_chat_response_handler(response, ctx)
        task = state.get('completed_prefetch_task')
        if task is not None:
            await task

    asyncio.run(run())

    assert len(started) == (1 if starts else 0)


async def _allow_chat_creation(*_args, **_kwargs):
    return None


def _sqlite_session_context(makers):
    from contextlib import asynccontextmanager

    from sqlalchemy.ext.asyncio import AsyncSession

    @asynccontextmanager
    async def use_test_db(db=None):
        if isinstance(db, AsyncSession):
            yield db
        else:
            async with makers['session']() as session:
                yield session

    return use_test_db


def _stream_confirmed_snapshot():
    return {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': 50,
        'source': 'estimated',
    }


def _entry_wait_harness(monkeypatch, tmp_path):
    routing = importlib.import_module('test_chat_routing')
    main = importlib.import_module('open_webui.main')
    middleware = importlib.import_module('open_webui.utils.middleware')
    tasks = importlib.import_module('open_webui.runs')
    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')

    _, request, user, _ = routing._install_provider_sink_harness(monkeypatch, {'model': routing._EntryModelInfo({})})

    makers = {}
    monkeypatch.setattr(chats_model, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chat_messages, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)

    events = []
    upsert_calls = []

    async def emit(event):
        events.append(copy.deepcopy(event))

    async def get_emitter(*_args, **_kwargs):
        return emit

    async def noop(*_args, **_kwargs):
        return None

    async def config_many(*keys):
        values = {
            'chat.context_compaction.enable': True,
            'chat.context_compaction.token_threshold': 100,
            'chat.context_compaction.token_cap': 100,
            'chat.context_compaction.soft_trigger_ratio': 0,
            'chat.externalized_refs.enable': False,
        }
        return {key: values.get(key) for key in keys}

    real_upsert = chats_model.Chats.upsert_message_to_chat_by_id_and_message_id
    real_snapshot_update = chats_model.Chats.update_message_context_usage
    upsert_calls = []
    snapshot_calls = []

    async def capturing_upsert(chat_id, message_id, update, **kwargs):
        upsert_calls.append({'update': copy.deepcopy(update)})
        return await real_upsert(chat_id, message_id, update, **kwargs)

    async def capturing_snapshot_update(chat_id, message_id, snapshot):
        snapshot_calls.append({'message_id': message_id, 'snapshot': copy.deepcopy(snapshot)})
        return await real_snapshot_update(chat_id, message_id, snapshot)

    monkeypatch.setattr(middleware.Config, 'get_many', config_many)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 60)
    for module in (main, middleware):
        monkeypatch.setattr(module, 'get_event_emitter', get_emitter)
    for name in ('update_chat_by_id', 'update_chat_variables_by_id', 'get_chat_folder_id'):
        monkeypatch.setattr(main.Chats, name, noop)
    monkeypatch.setattr(main.Chats, 'is_chat_owner', noop)
    monkeypatch.setattr(main.Chats, 'upsert_message_to_chat_by_id_and_message_id', capturing_upsert)
    monkeypatch.setattr(main.Chats, 'update_message_context_usage', capturing_snapshot_update)
    monkeypatch.setattr(main, 'publish_event', noop)
    monkeypatch.setattr(main, 'emit_chat_list_event', noop)
    monkeypatch.setattr(main, 'create_run', tasks.create_run)
    monkeypatch.setattr(main, 'cleanup_run', tasks.cleanup_run)
    monkeypatch.setattr(tasks, 'runs', {})
    monkeypatch.setattr(tasks, 'item_runs', {})
    monkeypatch.setattr(tasks, 'response_streams', {})
    monkeypatch.setattr(
        importlib.import_module('open_webui.utils.subagents'), 'process_pending_internal_messages', noop
    )
    monkeypatch.setattr(importlib.import_module('open_webui.utils.timers'), 'cancel_timers_for_chat', noop)

    return {
        'routing': routing,
        'main': main,
        'middleware': middleware,
        'tasks': tasks,
        'chats_model': chats_model,
        'request': request,
        'user': user,
        'events': events,
        'upsert_calls': upsert_calls,
        'snapshot_calls': snapshot_calls,
        'makers': makers,
        'tmp_path': tmp_path,
    }


def test_initial_wait_and_cancel_keep_confirmed_snapshot(monkeypatch, tmp_path):
    harness = _entry_wait_harness(monkeypatch, tmp_path)
    main = harness['main']
    tasks = harness['tasks']
    chats_model = harness['chats_model']
    routing = harness['routing']

    async def run():
        from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

        engine = create_async_engine(f'sqlite+aiosqlite:///{harness["tmp_path"] / "entry.db"}')
        harness['makers']['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(
                    importlib.import_module('open_webui.models.chat_messages').ChatMessage.__table__.create
                )

            await chats_model.Chats.insert_new_chat(
                'entry-review-chat',
                'user-1',
                chats_model.ChatForm(
                    chat={
                        'history': {
                            'currentId': 'u1',
                            'messages': {
                                'u1': {
                                    'id': 'u1',
                                    'parentId': None,
                                    'role': 'user',
                                    'content': 'start',
                                    'childrenIds': [],
                                },
                            },
                        }
                    }
                ),
            )

            request = harness['request']
            request.app.state.MODELS = {'model': {'id': 'model', 'owned_by': 'openai', 'info': {}}}

            async def run_completion():
                form_data = routing._base_form_data(
                    'model',
                    [{'model_id': 'model', 'message_id': 'assistant'}],
                    chat_id='entry-review-chat',
                    chat_variables={},
                    user_message={
                        'id': 'u1',
                        'role': 'user',
                        'content': 'start',
                        'childrenIds': ['assistant'],
                    },
                )
                return await main.chat_completion(request, dict(form_data), harness['user'])

            entered = asyncio.Event()
            release = asyncio.Event()

            async def provider(request=None, form_data=None, user=None):
                entered.set()
                await release.wait()
                return {'choices': [{'message': {'content': 'OK'}}]}

            monkeypatch.setattr(
                importlib.import_module('open_webui.utils.chat'),
                'generate_openai_chat_completion',
                provider,
            )

            result = await run_completion()
            task_id = result['run_ids'][0]
            task = tasks.runs[task_id]
            try:
                await asyncio.wait_for(entered.wait(), 5)

                async def read_row():
                    row = await chats_model.Chats.get_chat_by_id('entry-review-chat')
                    message = row.chat['history']['messages']['assistant']
                    return copy.deepcopy(message)

                before = {
                    'row': await read_row(),
                    'streams': copy.deepcopy(await tasks.get_response_streams_by_chat_id(None, 'entry-review-chat')),
                }
                await tasks.stop_run(None, task_id)
                await asyncio.sleep(0)
                after = {
                    'row': await read_row(),
                    'streams': copy.deepcopy(await tasks.get_response_streams_by_chat_id(None, 'entry-review-chat')),
                }
                return {'before': before, 'after': after}
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                release.set()
        finally:
            await engine.dispose()

    observed = asyncio.run(run())

    notified = _numeric_snapshots(harness['events'])
    snapshot = {
        'tokens': 60,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
    }
    assert notified and notified[-1] == snapshot
    assert [{**call, 'snapshot': _without_breakdown(call['snapshot'])} for call in harness['snapshot_calls']] == [
        {'message_id': 'assistant', 'snapshot': snapshot}
    ], 'the send commit must persist through the dedicated snapshot update'
    assert not any(call['update'].keys() == {'context_usage'} for call in harness['upsert_calls']), (
        'the send commit must not reuse the dual-writing upsert'
    )

    for phase in ('before', 'after'):
        message = observed[phase]['row']
        assert _without_breakdown(message['context_usage']) == snapshot
    assert observed['after']['streams'] == []


def test_continuation_commit_saves_snapshot_before_provider_wait(monkeypatch):
    harness = _stream_store_harness(monkeypatch)
    middleware = harness['middleware']
    ctx = harness['ctx']
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 40)

    async def run():
        entered = asyncio.Event()
        release = asyncio.Event()
        real_generate = middleware.generate_chat_completion

        async def parking_generate(request, candidate, user, **kwargs):
            entered.set()
            await release.wait()
            return await real_generate(request, candidate, user, **kwargs)

        monkeypatch.setattr(middleware, 'generate_chat_completion', parking_generate)
        harness['current']['replies'] = [harness['current']['text_response']('done')]
        db_saves_before = len(harness['current']['saved'])
        running = asyncio.create_task(
            middleware.streaming_chat_response_handler(harness['current']['tool_response']('call-a', 'view_file'), ctx)
        )
        try:
            await asyncio.wait_for(entered.wait(), 5)
            streams = copy.deepcopy(await harness['tasks'].get_response_streams_by_chat_id(None, 'chat'))
            restored = harness['chats_router'].apply_response_streams(harness['blob'](), streams)
            return {
                'streams': streams,
                'restored': restored,
                'db_saves': len(harness['current']['saved']) - db_saves_before,
            }
        finally:
            release.set()
            await asyncio.wait_for(running, 5)

    result = asyncio.run(run())

    snapshot = {
        'tokens': 40,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
    }
    assert result['streams'] and _without_breakdown(result['streams'][0]['context_usage']) == snapshot
    assert result['streams'][0]['context_usage']['breakdown'] == compaction.estimate_send_breakdown(
        ctx['compaction_state']['last_send_body']
    )
    message = result['restored']['chat']['history']['messages']['assistant']
    assert message['context_usage'] == result['streams'][0]['context_usage']
    assert message['output'], 'prior tool output must not be overwritten with an empty list'
    assert any(item.get('type') == 'function_call' for item in message['output'])
    assert result['db_saves'] == 0, 'continuation commits must not add per-round DB writes'


def _chat_route_reader(monkeypatch, load_chat):
    chats_router = importlib.import_module('open_webui.routers.chats')

    async def accessible(_id, _user, db=None):
        return SimpleNamespace(id='chat', user_id='user-1', chat=load_chat()['chat'])

    async def unchanged(chat):
        return chat

    async def response(_chat, user=None, db=None):
        return load_chat()

    async def allowed(*_args, **_kwargs):
        return True

    async def own_runs(_chat, _user_id, run_ids):
        return run_ids

    monkeypatch.setattr(chats_router.Chats, 'get_accessible_chat_by_id', accessible)
    monkeypatch.setattr(importlib.import_module('open_webui.utils.agents.session'), 'ensure_chat_selections', unchanged)
    monkeypatch.setattr(chats_router, 'shared_chat_response', response)
    monkeypatch.setattr(chats_router.Chats, 'has_chat_access', allowed)
    monkeypatch.setattr(chats_router.Chats, 'filter_run_ids_by_user_id', own_runs)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(redis=None)))

    async def read_message():
        chat = await chats_router.get_chat_by_id('chat', request, user=SimpleNamespace(id='user-1'), db=None)
        return chat['chat']['history']['messages']['assistant']

    return read_message


def _measured_send_reload_harness(monkeypatch):
    harness = _stream_store_harness(monkeypatch)
    first = {**harness['confirmed'], 'breakdown': {'system': 3, 'summary': 0, 'conversation': 2, 'tools': 0}}
    harness['state']['context_usage'] = copy.deepcopy(first)
    saved = {'id': 'assistant', 'role': 'assistant', 'content': '', 'done': True, 'context_usage': first}
    chat_data = {
        'chat': {
            'history': {'currentId': 'assistant', 'messages': {'assistant': copy.deepcopy(saved)}},
            'messages': [copy.deepcopy(saved)],
        }
    }
    read_message = _chat_route_reader(monkeypatch, lambda: copy.deepcopy(chat_data))
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 40)

    async def get_chat():
        return (await read_message())['context_usage']

    harness['first'] = first
    harness['get_chat'] = get_chat
    return harness


def _park_continuation_at_provider(monkeypatch, harness):
    middleware = harness['middleware']
    real_generate = middleware.generate_chat_completion
    parked = {'sent': [], 'entered': asyncio.Event(), 'release': asyncio.Event()}

    async def parking_generate(request, candidate, user, **kwargs):
        parked['sent'].append(copy.deepcopy(candidate))
        parked['entered'].set()
        await parked['release'].wait()
        return await real_generate(request, candidate, user, **kwargs)

    monkeypatch.setattr(middleware, 'generate_chat_completion', parking_generate)
    harness['current']['replies'] = [harness['current']['text_response']('done')]
    return parked


def test_reload_while_a_continuation_waits_shows_that_sends_total_and_breakdown(monkeypatch):
    harness = _measured_send_reload_harness(monkeypatch)
    middleware = harness['middleware']

    async def run():
        parked = _park_continuation_at_provider(monkeypatch, harness)
        running = asyncio.create_task(
            middleware.streaming_chat_response_handler(
                harness['current']['tool_response']('call-a', 'view_file'), harness['ctx']
            )
        )
        try:
            await asyncio.wait_for(parked['entered'].wait(), 5)
            return parked['sent'][0], await harness['get_chat']()
        finally:
            parked['release'].set()
            await asyncio.wait_for(running, 5)

    sent, shown = asyncio.run(run())

    assert shown == {
        'tokens': 40,
        'threshold': 100,
        'soft_threshold': None,
        'source': 'estimated',
        'breakdown': compaction.estimate_send_breakdown(sent),
    }
    assert shown['breakdown'] != harness['first']['breakdown']


def test_stop_after_a_reconnect_saves_the_total_and_breakdown_the_client_shows(monkeypatch):
    harness = _measured_send_reload_harness(monkeypatch)
    middleware = harness['middleware']
    tasks = harness['tasks']

    async def run():
        parked = _park_continuation_at_provider(monkeypatch, harness)
        running = asyncio.create_task(
            middleware.streaming_chat_response_handler(
                harness['current']['tool_response']('call-a', 'view_file'), harness['ctx']
            )
        )
        monkeypatch.setattr(tasks, 'runs', {'stream-task': running})
        try:
            await asyncio.wait_for(parked['entered'].wait(), 5)
            shown = await harness['get_chat']()
            await tasks.stop_run(None, 'stream-task')
            return parked['sent'][0], shown
        finally:
            parked['release'].set()
            await asyncio.gather(running, return_exceptions=True)

    sent, shown = asyncio.run(run())

    assert any(event.get('type') == 'chat:runs:cancel' for event in harness['current']['emitted'])
    saved = [update['context_usage'] for update in harness['current']['saved'] if 'context_usage' in update]
    assert saved[-1] == shown
    assert shown['tokens'] == 40 and shown['breakdown'] == compaction.estimate_send_breakdown(sent)


def test_reconnect_after_a_continuation_gets_its_usage_with_its_breakdown(monkeypatch):
    harness = _measured_send_reload_harness(monkeypatch)
    middleware = harness['middleware']

    async def run():
        response, parked, release = _parked_stream(
            middleware,
            [{'choices': [{'delta': {'content': 'PART'}, 'finish_reason': None}]}, _usage_only_chunk(90)],
        )
        harness['current']['replies'] = [response]
        running = asyncio.create_task(
            middleware.streaming_chat_response_handler(
                harness['current']['tool_response']('call-a', 'view_file'), harness['ctx']
            )
        )
        try:
            await asyncio.wait_for(parked.wait(), 5)
            return await harness['get_chat']()
        finally:
            release.set()
            await asyncio.wait_for(running, 5)

    shown = asyncio.run(run())

    assert shown['tokens'] == 90 and shown['source'] == 'usage'
    assert shown['breakdown'] == compaction.estimate_send_breakdown(harness['current']['sent'][-1])
    assert shown['breakdown'] != harness['first']['breakdown']
    updates = [
        event['data']['context_usage']
        for event in harness['current']['emitted']
        if event.get('type') == 'context_compaction' and 'context_usage' in (event.get('data') or {})
    ]
    assert shown in updates


async def _run_dualwrite_send_commit_leg(monkeypatch, middleware, chats_model, real_upsert, real_snapshot_update):
    upsert_calls = []
    snapshot_calls = []
    events = []

    async def emitter(event):
        events.append(copy.deepcopy(event))

    async def get_event_emitter(_metadata):
        return emitter

    async def counting_upsert(chat_id, message_id, update, **kwargs):
        upsert_calls.append({'update': copy.deepcopy(update)})
        return await real_upsert(chat_id, message_id, update, **kwargs)

    async def counting_snapshot_update(chat_id, message_id, snapshot):
        snapshot_calls.append(copy.deepcopy(snapshot))
        return await real_snapshot_update(chat_id, message_id, snapshot)

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(monkeypatch, middleware, {'output': []})
    _seed_state_on_capture(monkeypatch, middleware, {'summary_message_content': '', 'config': _compaction_config()})
    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', counting_upsert)
    if real_snapshot_update is not None:
        monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', counting_snapshot_update)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', lambda *_args, **_kwargs: 60)
    monkeypatch.setattr(middleware, 'get_event_emitter', get_event_emitter)

    _send, _metadata, _events, state = await _run_payload_leg(
        middleware, [{'role': 'user', 'content': 'start'}], message_id='assistant'
    )
    return state, events, upsert_calls, snapshot_calls


def test_send_commit_snapshot_does_not_replay_saved_usage(monkeypatch, tmp_path):
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    chats_model = importlib.import_module('open_webui.models.chats')
    chat_messages = importlib.import_module('open_webui.models.chat_messages')
    middleware = importlib.import_module('open_webui.utils.middleware')

    makers = {}
    monkeypatch.setattr(chats_model, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model, 'get_async_db', _sqlite_session_context(makers))
    monkeypatch.setattr(chat_messages, 'get_async_db_context', _sqlite_session_context(makers))
    monkeypatch.setattr(chats_model.Chats, 'require_chat_creation_permission', _allow_chat_creation)

    async def read_rows():
        async with makers['session']() as session:
            chat_item = await session.get(chats_model.Chat, 'chat')
            message_item = await session.get(chat_messages.ChatMessage, 'chat-assistant')
            return (
                copy.deepcopy(chat_item.chat),
                chat_item.updated_at,
                chat_item.current_message_id,
                chat_messages.ChatMessageModel.model_validate(message_item).model_dump(),
                copy.deepcopy(message_item.data),
            )

    async def run():
        engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path / "dualwrite.db"}')
        makers['session'] = async_sessionmaker(engine, expire_on_commit=False)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(chats_model.Chat.__table__.create)
                await connection.run_sync(chat_messages.ChatMessage.__table__.create)

            output = [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'OLD'}]}]
            await chats_model.Chats.insert_new_chat(
                'chat',
                'user-1',
                chats_model.ChatForm(
                    chat={
                        'history': {
                            'currentId': 'assistant',
                            'messages': {
                                'user': {
                                    'id': 'user',
                                    'parentId': None,
                                    'role': 'user',
                                    'content': 'question',
                                    'childrenIds': ['assistant'],
                                },
                                'assistant': {
                                    'id': 'assistant',
                                    'parentId': 'user',
                                    'role': 'assistant',
                                    'content': 'OLD',
                                    'output': output,
                                    'done': True,
                                },
                            },
                        }
                    }
                ),
            )
            for tokens in (60, 90):
                await chats_model.Chats.upsert_message_to_chat_by_id_and_message_id(
                    'chat',
                    'assistant',
                    {
                        'usage': {
                            'prompt_tokens': tokens - 10,
                            'completion_tokens': 10,
                            'total_tokens': tokens,
                        }
                    },
                )
            before = await read_rows()
            assert before[3]['usage']['total_tokens'] == 90

            real_upsert = chats_model.Chats.upsert_message_to_chat_by_id_and_message_id
            real_snapshot_update = getattr(chats_model.Chats, 'update_message_context_usage', None)

            state, events, upsert_calls, snapshot_calls = await _run_dualwrite_send_commit_leg(
                monkeypatch, middleware, chats_model, real_upsert, real_snapshot_update
            )

            snapshot = {
                'tokens': 60,
                'threshold': 100,
                'soft_threshold': None,
                'source': 'estimated',
            }
            assert _without_breakdown(state['context_usage']) == snapshot
            after = await read_rows()
            assert after[3] == before[3], 'the send commit must not replay saved usage'
            assert state['context_usage']['breakdown'] == compaction.estimate_send_breakdown(state['last_send_body'])
            snapshot = state['context_usage']
            assert after[4] == {**(before[4] or {}), 'context_usage': snapshot}
            assert after[:3] == before[:3]
            assert _numeric_snapshots(events) == [_without_breakdown(snapshot)]
            assert not any(call['update'].keys() == {'context_usage'} for call in upsert_calls)
            assert snapshot_calls == [snapshot]

            if real_snapshot_update is not None:
                refreshed = {**snapshot, 'tokens': 45}
                await real_snapshot_update('chat', 'assistant', refreshed)
                assert (await read_rows())[3]['usage']['total_tokens'] == 90

            await chats_model.Chats.upsert_message_to_chat_by_id_and_message_id(
                'chat',
                'assistant',
                {
                    'usage': {
                        'prompt_tokens': 20,
                        'completion_tokens': 10,
                        'total_tokens': 30,
                    }
                },
            )
            assert (await read_rows())[3]['usage']['total_tokens'] == 30
        finally:
            await engine.dispose()

    asyncio.run(run())


@pytest.mark.parametrize('code_interpreter', [False, True])
@pytest.mark.parametrize('old_text', ['OLD', ''])
def test_continue_compaction_keeps_joined_text_outside_checkpoint(monkeypatch, code_interpreter, old_text):
    middleware = importlib.import_module('open_webui.utils.middleware')
    previous = {
        'id': 'assistant',
        'role': 'assistant',
        'content': old_text,
        'output': [
            {
                'id': 'old',
                'type': 'message',
                'role': 'assistant',
                'status': 'completed',
                'content': [{'type': 'output_text', 'text': old_text}],
            }
        ],
    }
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=['S'], existing_message=previous)
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'assistant_message_id': 'assistant',
        'params': {'tool_approval_mode': 'full', 'function_calling': 'legacy' if code_interpreter else 'native'},
        'tools': tools,
        'features': {'code_interpreter': code_interpreter},
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['assistant_message'] = copy.deepcopy(previous)
    ctx['event_emitter'] = current['emitter']
    if old_text:
        ctx['form_data']['messages'].append({'role': 'assistant', 'content': old_text})
    current['replies'] = [current['text_response']('DONE')]
    summarized = []

    async def config_get(key, default=None):
        return True if key == 'code_interpreter.enable' else default

    monkeypatch.setattr(middleware.Config, 'get', config_get)

    async def summarize(_request, _user, _model_id, _models, compacted, recent, *args, **kwargs):
        summarized.append((copy.deepcopy(compacted), copy.deepcopy(recent)))
        return 'S'

    monkeypatch.setattr(compaction, '_generate_summary', summarize)

    async def chunks():
        # The provider's stop sequence excludes the closing code tag.
        text = 'NEW<code_interpreter type="code">print(1)' if code_interpreter else 'NEW'
        yield f'data: {json.dumps({"choices": [{"delta": {"content": text}}]})}\n\n'.encode()
        if not code_interpreter:
            async for chunk in current['tool_response']('call-a', 'view_file').body_iterator:
                yield chunk
        else:
            yield b'data: [DONE]\n\n'

    asyncio.run(
        middleware.streaming_chat_response_handler(StreamingResponse(chunks(), media_type='text/event-stream'), ctx)
    )
    assert len(summarized) == 1
    assert [item.get('content') for item in summarized[0][0]] == ['start']
    assert summarized[0][1][0]['content'].startswith(old_text or 'NEW')
    assert len(current['sent']) == 1
    assert not any(event.get('type') == 'chat:message:error' for event in current['emitted'])
    final_output = current['saved'][-1]['output']
    assert final_output[0]['id'] == 'old'
    assert final_output[0]['contextSummary'] == 'S'
    assert ''.join(part['text'] for part in final_output[0]['content']) == old_text + 'NEW'
    replay = compaction._messages_from_checkpoint([{'role': 'assistant', 'output': final_output}], 0, 0)
    assert replay[0]['output'][0] == final_output[0]


def test_terminal_instructions_survive_compaction_and_count_towards_budget(monkeypatch):
    machines = importlib.import_module('open_webui.utils.machines')
    measured, summarized = [], []
    instructions = '# AGENTS.md\n\nKeep these instructions verbatim.'
    messages = machines.add_machine_agents_md(
        [
            {'role': 'system', 'content': 'SYSTEM'},
            {'role': 'user', 'content': 'old request'},
            {'role': 'assistant', 'content': 'old answer'},
            {'role': 'user', 'content': 'new request'},
        ],
        instructions,
    )

    def estimate(body, **kwargs):
        measured.append(copy.deepcopy(body['messages']))
        return (
            20 if any(str(m.get('content')).startswith('<auto_compaction_context>') for m in body['messages']) else 120
        )

    async def summarize(_request, _user, _model_id, _models, compacted, recent, *args, **kwargs):
        summarized.append(copy.deepcopy(compacted))
        return 'S'

    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction, '_generate_summary', summarize)
    state = {'config': _compaction_config(soft_trigger_ratio=0)}
    body = asyncio.run(
        compaction.compact_transient_provider_payload(
            None,
            None,
            {'messages': messages},
            {},
            'model',
            {},
            state,
        )
    )
    assert body['messages'][:2] == messages[:2]
    assert all(any(m.get('content') == instructions for m in candidate) for candidate in measured)
    assert all(m.get('content') != instructions for prefix in summarized for m in prefix)
    # Early no-compaction passes must not discard the marker needed by later passes.
    body = asyncio.run(_compact_request_start(None, None, body, {}, 'model', {}, state))
    assert body['messages'][1][compaction.CONTEXT_COMPACTION_PREFIX_MARKER_KEY] is True
    stripped = compaction.strip_compaction_marker_keys(body['messages'])
    assert stripped[1] == {'role': 'user', 'content': instructions}
    assert compaction.estimate_body_tokens({'messages': [stripped[1]]}) > 0
    transient = {'role': 'user', 'content': 'RAG', compaction.CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY: True}
    assert compaction._split_leading_system_messages([transient]) == ([], [transient])


def test_svg_attachments_are_not_sent_as_images():
    middleware = importlib.import_module('open_webui.utils.middleware')
    svg = {'id': 'svg', 'content_type': 'image/svg+xml', 'url': '/svg'}
    png = {'id': 'png', 'content_type': 'image/png', 'url': '/png'}
    message = {'role': 'user', 'content': 'files', 'files': [svg, png]}
    projected = middleware.inject_message_file_images([message])[0]
    assert projected['content'] == [
        {'type': 'text', 'text': 'files'},
        {'type': 'image_url', 'image_url': {'url': '/png'}},
    ]


@pytest.mark.parametrize(
    'folded, skill_fails',
    [(False, False), (True, False), (True, True)],
    ids=['still-in-history', 'folded-by-this-send', 'failed-skill-folded'],
)
def test_hidden_context_is_sent_again_only_once_this_sends_compaction_folds_it(monkeypatch, folded, skill_fails):
    middleware = importlib.import_module('open_webui.utils.middleware')
    skills_model = importlib.import_module('open_webui.models.skills')
    tools_utils = importlib.import_module('open_webui.utils.tools')
    current = {'compact': False}
    summarized = []
    snapshots = []

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(*_args, sent='', **_kwargs):
        return '' if '- fact\n' in sent else '[User Memory]\n- fact'

    async def noop(*_args, **_kwargs):
        return None

    async def record_usage(_chat_id, _message_id, snapshot):
        snapshots.append(snapshot)
        return True

    async def config_get(key, default=None):
        return True if key in ('memories.enable', 'memories.system_context.enable') else default

    async def get_skills(*_args, **_kwargs):
        return [SimpleNamespace(id='sk1', name='Skill One', description='does things', is_active=True)]

    async def view_skill(id: str, __request__=None, __user__=None, __metadata__=None, __event_call__=None) -> str:
        """Read skill instructions.

        :param id: Skill ID.
        """
        return '{"error": "Skill not found"}' if skill_fails else f'SKILL BODY {id}'

    def estimate(body, **_kwargs):
        asked = any(message.get('content') == 'question' for message in body['messages'])
        return 120 if current['compact'] and asked else 20

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware, 'recall_memories', recall)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', record_usage)
    monkeypatch.setattr(skills_model.Skills, 'get_skills', get_skills)
    monkeypatch.setattr(tools_utils, 'view_skill', view_skill)

    def send(history, user_message_id):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
        _payload_leg_drain(monkeypatch, middleware, None, history=history)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
        monkeypatch.setattr(middleware.Config, 'get', config_get)
        return asyncio.run(
            _run_payload_leg(
                middleware,
                [{'role': 'user', 'content': 'client copy'}],
                seeded_metadata={
                    'user_message_id': user_message_id,
                    'session_id': 'sess',
                    'folder_knowledge': [{'type': 'collection', 'id': 'kb1', 'name': 'Docs'}],
                },
                assistant_message_id=None,
                extra_form={'features': {'memory': True}, 'skill_ids': ['sk1']},
            )
        )

    _, first, *_ = send([{'id': 'u0', 'role': 'user', 'content': 'old question'}], 'u0')
    earlier = [
        *first['initial_output'],
        {
            'type': 'message',
            'id': 'msg-a0',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'old answer'}],
        },
    ]
    current['compact'] = folded
    sent, metadata, *_ = send(
        [
            {'id': 'u0', 'role': 'user', 'content': 'old question'},
            {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'old answer', 'output': earlier},
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'question'},
        ],
        'u1',
    )

    hidden = [item['name'] for item in metadata['initial_output'] if item['type'] == 'function_call']
    tokens = snapshots[-1]['tokens'] if snapshots else None
    question = next(index for index, message in enumerate(sent['messages']) if message.get('content') == 'question')
    if not folded:
        assert hidden == []
        assert [message['role'] for message in sent['messages'][question:]] == ['user']
        return
    assert summarized and all('question' not in contents for contents in summarized)
    if skill_fails:
        assert hidden.count('view_skill') == 1
        return
    assert hidden == ['recall_memories', 'list_available_skills', 'list_attached_knowledge', 'view_skill']
    assert tokens > 120
    assert [message['role'] for message in sent['messages'][question:]] == ['user', *['assistant', 'tool'] * 4]
    assert [message.get('content') for message in sent['messages'][question:] if message['role'] == 'tool'] == [
        '[User Memory]\n- fact',
        *(
            next(
                item['output'][0]['text']
                for item in first['initial_output']
                if item['type'] == 'function_call_output' and tag in item['output'][0]['text']
            )
            for tag in ('<available_skills>', '<attached_knowledge>')
        ),
        'SKILL BODY sk1',
    ]


def test_hidden_context_sent_again_counts_as_the_preview_the_provider_gets(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    skills_model = importlib.import_module('open_webui.models.skills')
    tools_utils = importlib.import_module('open_webui.utils.tools')
    skill_body = 'SKILL BODY sk1 ' + 'word ' * 3000
    snapshots = []

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    async def load_config():
        return _compaction_config(
            token_threshold=2500,
            token_cap=2500,
            externalized_refs_enable=True,
            externalized_refs_token_threshold=1000,
        )

    async def noop(*_args, **_kwargs):
        return None

    async def record_usage(_chat_id, _message_id, snapshot):
        snapshots.append(snapshot)
        return True

    async def get_skills(*_args, **_kwargs):
        return [SimpleNamespace(id='sk1', name='Skill One', description='does things', is_active=True)]

    async def view_skill(id: str, __request__=None, __user__=None, __metadata__=None, __event_call__=None) -> str:
        """Read skill instructions.

        :param id: Skill ID.
        """
        return skill_body

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', record_usage)
    monkeypatch.setattr(skills_model.Skills, 'get_skills', get_skills)
    monkeypatch.setattr(tools_utils, 'view_skill', view_skill)

    def send(history, user_message_id):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(True, 1000))
        _payload_leg_drain(monkeypatch, middleware, None, history=history)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
        return asyncio.run(
            _run_payload_leg(
                middleware,
                [{'role': 'user', 'content': 'client copy'}],
                seeded_metadata={'user_message_id': user_message_id, 'session_id': 'sess'},
                assistant_message_id=None,
                extra_form={'skill_ids': ['sk1']},
            )
        )

    _, first, *_ = send([{'id': 'u0', 'role': 'user', 'content': 'old question'}], 'u0')
    old_answer = 'old answer ' * 1500
    earlier = [
        *first['initial_output'],
        {
            'type': 'message',
            'id': 'msg-a0',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': old_answer}],
        },
    ]
    sent, metadata, *_ = send(
        [
            {'id': 'u0', 'role': 'user', 'content': 'old question'},
            {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': old_answer, 'output': earlier},
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'question'},
        ],
        'u1',
    )

    assert 'old question' not in _contents(sent['messages'])
    assert [item['name'] for item in metadata['initial_output'] if item['type'] == 'function_call'] == [
        'list_available_skills',
        'view_skill',
    ]
    assert skill_body not in json.dumps(sent['messages'])
    assert any('SKILL BODY sk1' in str(message.get('content')) for message in sent['messages'])
    assert snapshots[-1]['tokens'] == compaction.estimate_provider_tokens(sent)


@pytest.mark.parametrize('tool_limit', [5, 1], ids=['tool-continuation', 'tool-limit-final-answer'])
def test_mid_turn_adoption_sends_again_the_hidden_context_it_folds(monkeypatch, tool_limit):  # noqa: C901
    middleware = importlib.import_module('open_webui.utils.middleware')
    skills_model = importlib.import_module('open_webui.models.skills')
    tools_utils = importlib.import_module('open_webui.utils.tools')
    current = {'compact': False}
    summarized = []

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(*_args, sent='', **_kwargs):
        return '' if '- fact\n' in sent else '[User Memory]\n- fact'

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(key, default=None):
        return True if key in ('memories.enable', 'memories.system_context.enable') else default

    async def get_skills(*_args, **_kwargs):
        return [SimpleNamespace(id='sk1', name='Skill One', description='does things', is_active=True)]

    async def view_skill(id: str, __request__=None, __user__=None, __metadata__=None, __event_call__=None) -> str:
        """Read skill instructions.

        :param id: Skill ID.
        """
        return f'SKILL BODY {id}'

    def estimate(body, **_kwargs):
        folded = current['compact'] and any(message.get('content') == 'old question' for message in body['messages'])
        return 120 if folded else 20

    def patch_common():
        monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
        monkeypatch.setattr(compaction, '_load_config', load_config)
        monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
        monkeypatch.setattr(compaction, '_save_checkpoint', noop)
        monkeypatch.setattr(middleware, 'recall_memories', recall)
        monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
        monkeypatch.setattr(middleware.Config, 'get', config_get)

    monkeypatch.setattr(skills_model.Skills, 'get_skills', get_skills)
    monkeypatch.setattr(tools_utils, 'view_skill', view_skill)

    def send(history, user_message_id):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
        _payload_leg_drain(monkeypatch, middleware, None, history=history)
        monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
        patch_common()
        return asyncio.run(
            _run_payload_leg(
                middleware,
                [{'role': 'user', 'content': 'client copy'}],
                seeded_metadata={
                    'user_message_id': user_message_id,
                    'session_id': 'sess',
                    'folder_knowledge': knowledge,
                },
                assistant_message_id=None,
                extra_form={'features': {'memory': True}, 'skill_ids': ['sk1']},
            )
        )

    knowledge = [{'type': 'collection', 'id': 'kb1', 'name': 'Docs'}]
    _, first, *_ = send([{'id': 'u0', 'role': 'user', 'content': 'old question'}], 'u0')
    earlier = [
        *first['initial_output'],
        {
            'type': 'message',
            'id': 'msg-a0',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': 'old answer'}],
        },
    ]
    form_data, metadata, events, state = send(
        [
            {'id': 'u0', 'role': 'user', 'content': 'old question'},
            {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'old answer', 'output': earlier},
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'question'},
        ],
        'u1',
    )
    assert metadata['initial_output'] == []
    hidden_results = {
        item['output'][0]['text'] for item in first['initial_output'] if item['type'] == 'function_call_output'
    }
    assert len(hidden_results) == 3 + len(knowledge)
    assert any('<attached_knowledge>' in text for text in hidden_results) is bool(knowledge)

    socket_main = importlib.import_module('open_webui.socket.main')
    get_socket_event_emitter = socket_main.get_event_emitter
    stream, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    patch_common()
    metadata['tools']['view_file'] = tools['view_file']
    metadata['params']['tool_approval_mode'] = 'full'
    socket_events = []

    async def capture_socket_emit(_event, payload, room=None, **_kwargs):
        socket_events.append((room, copy.deepcopy(payload['data'])))

    monkeypatch.setattr(socket_main.sio, 'emit', capture_socket_emit)
    monkeypatch.setattr(middleware.Chats, 'add_message_status_to_chat_by_id_and_message_id', noop)
    monkeypatch.setattr(middleware.Chats, 'get_message_metadata', noop)
    runs = importlib.import_module('open_webui.runs')
    monkeypatch.setattr(runs, 'response_streams', {})
    live_streams = []

    async def capture_stream_then_clear(redis, run_id):
        stream = runs.response_streams.get(run_id)
        live_streams.append(copy.deepcopy(runs.apply_response_stream_events(stream[0], stream[1:])))
        return await runs.clear_response_stream(redis, run_id)

    monkeypatch.setattr(middleware, 'save_response_stream', runs.save_response_stream)
    monkeypatch.setattr(middleware, 'append_response_stream', runs.append_response_stream)
    monkeypatch.setattr(middleware, 'clear_response_stream', capture_stream_then_clear)

    first_response = stream['tool_response']('call-a', 'view_file')
    stream['replies'] = [stream['tool_response']('call-b', 'view_file'), stream['text_response']('done')]
    if tool_limit == 1:
        stream['replies'] = [stream['text_response']('done')]
    metadata.setdefault('enabled_filter_ids', [])
    ctx = {
        'request': SimpleNamespace(
            state=SimpleNamespace(max_tool_call_iterations=tool_limit),
            app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={'model': {'id': 'model'}})),
        ),
        'form_data': form_data,
        'user': SimpleNamespace(id='user-1', role='user'),
        'model': {'id': 'model', 'info': {'meta': {'capabilities': {'citations': False, 'file_context': False}}}},
        'metadata': metadata,
        'events': events,
        'tasks': {},
        'event_emitter': None,
        'event_caller': None,
        'compaction_state': state,
        'assistant_message': None,
    }
    current['compact'] = True

    async def respond():
        request_info = {key: metadata.get(key) for key in ('chat_id', 'message_id', 'session_id')}
        socket_emitter = await get_socket_event_emitter({**request_info, 'user_id': 'user-1'})

        async def emitter(event):
            await stream['emitter'](event)
            await socket_emitter(event)

        ctx['event_emitter'] = emitter
        await middleware.process_chat_response(first_response, ctx)

    asyncio.run(respond())

    assert len(summarized) == 1 and 'old question' in summarized[0]
    assert len(stream['sent']) == (1 if tool_limit == 1 else 2)
    if tool_limit == 1:
        assert stream['sent'][0]['messages'][-1]['content'] == middleware.FINAL_ANSWER_PROMPT
    for sent in stream['sent']:
        assert 'old question' not in _contents(sent['messages'])
        tool_contents = [message.get('content') for message in sent['messages'] if message['role'] == 'tool']
        assert sorted(content for content in tool_contents if content in hidden_results) == sorted(hidden_results)
    saved = stream['saved'][-1]['output']
    adoption = next(
        index for index, item in enumerate(saved) if item.get('type') == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE
    )
    restored = [item['output'][0]['text'] for item in saved[adoption:] if item.get('type') == 'function_call_output']
    assert sorted(text for text in restored if text in hidden_results) == sorted(hidden_results)
    notified = [
        event['data']['context_usage']['tokens']
        for event in stream['emitted']
        if event.get('type') == 'context_compaction' and 'context_usage' in event.get('data', {})
    ]
    assert notified[0] == middleware.estimate_provider_tokens(stream['sent'][0])

    # Shared viewers get the output the emitter reduces from these events, so no index may pass its end.
    reduced = None
    for room, event in socket_events:
        data = event.get('data') or {}
        if room != 'user:user-1' or event['type'] not in ('chat:completion', 'response:completion'):
            continue
        if isinstance(data.get('output'), list):
            reduced = data['output']
        elif event['type'] == 'response:completion':
            if isinstance(data.get('output_index'), int):
                assert data['output_index'] <= len(reduced or [])
            reduced, _ = response_utils.handle_responses_streaming_event(data, reduced or [])

    def identities(output):
        return [
            (item['type'], item.get('call_id') or (item.get('id') if item['type'] != 'message' else None))
            for item in output
        ]

    shared_outputs = [
        event['data']['output']
        for room, event in socket_events
        if room == f'chat:{metadata["chat_id"]}' and isinstance(event['data'].get('output'), list)
    ]
    adopted = next(
        index
        for index, output in enumerate(shared_outputs)
        if any(item['type'] == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE for item in output)
    )
    assert len(shared_outputs[adopted]) == adoption + 1 + 2 * len(hidden_results)
    for output in shared_outputs[adopted:]:
        assert identities(output) == identities(saved[: len(output)])
    assert identities(shared_outputs[-1]) == identities(saved)

    assert [identities(stream['output']) for stream in live_streams] == [identities(saved)]
    breakdowns = _usage_breakdowns(stream['emitted'])
    assert breakdowns[-1] == compaction.estimate_send_breakdown(stream['sent'][-1])
    assert breakdowns[-1]['summary'] > 0
    assert stream['saved'][-1]['context_usage']['breakdown'] == breakdowns[-1]
    done = [
        event['data']
        for event in stream['emitted']
        if event.get('type') == 'chat:completion' and (event.get('data') or {}).get('done')
    ]
    assert done[-1]['context_usage']['breakdown'] == breakdowns[-1]


def test_first_send_recalls_memories_from_the_compacted_history(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    old_question = 'older question begins ' + 'long observation ' * 900 + 'astronomy ' + 'detail ' * 110 + 'ends'
    astronomy = '[User Memory]\n- astronomy fact'
    queries = []

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(_request, messages, *_args, sent='', **_kwargs):
        query = ' '.join(message['content'] for message in messages if message['role'] == 'user')
        queries.append('astronomy' in query)
        return astronomy if 'astronomy' in query and '- astronomy fact\n' not in sent else ''

    async def config_get(key, default=None):
        return True if key in ('memories.enable', 'memories.system_context.enable') else default

    async def noop(*_args, **_kwargs):
        return None

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        None,
        history=[
            {'id': 'u0', 'role': 'user', 'content': old_question},
            {
                'id': 'a0',
                'parentId': 'u0',
                'role': 'assistant',
                'content': 'old answer',
                'model': 'model',
                'output': middleware.hidden_tool_result('recall_memories', astronomy),
            },
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'which flour for bread?'},
        ],
    )
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(
        compaction,
        'estimate_provider_tokens',
        lambda body, **_kwargs: 120 if any('astronomy' in str(text) for text in _contents(body['messages'])) else 20,
    )
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware, 'recall_memories', recall)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    features = {'memory': True}
    sent, *_ = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1', 'session_id': 'sess', 'features': features},
            assistant_message_id=None,
            extra_form={'features': features},
        )
    )

    assert not any(old_question in str(text) for text in _contents(sent['messages']))
    assert astronomy not in [message.get('content') for message in sent['messages'] if message['role'] == 'tool']
    assert queries[-1] is False


def test_memory_recalls_in_one_request_share_the_first_decision_and_folder(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    old_question = 'older question begins ' + 'long observation ' * 900 + 'astronomy ' + 'detail ' * 110 + 'ends'
    astronomy = '[User Memory]\n- astronomy fact'
    folder = SimpleNamespace(id='project')
    recall_folders = []
    calls = {'enabled': 0, 'folder': 0}

    async def generate_summary(*_args, **_kwargs):
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(_request, messages, *_args, sent='', folder=None, **_kwargs):
        recall_folders.append(folder)
        query = ' '.join(message['content'] for message in messages if message['role'] == 'user')
        return astronomy if 'astronomy' in query and '- astronomy fact\n' not in sent else ''

    async def enabled(*_args, **_kwargs):
        calls['enabled'] += 1
        return calls['enabled'] == 1

    async def memory_folder(*_args, **_kwargs):
        calls['folder'] += 1
        return folder

    async def noop(*_args, **_kwargs):
        return None

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        None,
        history=[
            {'id': 'u0', 'role': 'user', 'content': old_question},
            {
                'id': 'a0',
                'parentId': 'u0',
                'role': 'assistant',
                'content': 'old answer',
                'model': 'model',
                'output': middleware.hidden_tool_result('recall_memories', astronomy),
            },
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'astronomy again?'},
        ],
    )
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(
        compaction,
        'estimate_provider_tokens',
        lambda body, **_kwargs: (
            120 if any('older question' in str(text) for text in _contents(body['messages'])) else 20
        ),
    )
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware, 'recall_memories', recall)
    monkeypatch.setattr(middleware, 'memory_context_enabled', enabled)
    monkeypatch.setattr(middleware, 'get_memory_folder', memory_folder)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    features = {'memory': True}
    sent, *_ = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1', 'session_id': 'sess', 'features': features},
            assistant_message_id=None,
            extra_form={'features': features},
        )
    )

    assert not any(old_question in str(text) for text in _contents(sent['messages']))
    assert astronomy in [message.get('content') for message in sent['messages'] if message['role'] == 'tool']
    assert calls == {'enabled': 1, 'folder': 1}
    assert len(recall_folders) == 2
    assert all(item is folder for item in recall_folders)


@pytest.mark.parametrize('inlet_router', [False, True], ids=['same-model', 'inlet-router'])
@pytest.mark.parametrize('loop', ['native', 'legacy', 'stateful'])
def test_continuations_let_the_provider_add_the_routed_model_system(monkeypatch, loop, inlet_router):
    middleware = importlib.import_module('open_webui.utils.middleware')
    dispatched = []

    async def config_get(key, default=None):
        values = {'code_interpreter.enable': True, 'code_interpreter.engine': 'pyodide'}
        return values.get(key, '' if key == 'code_interpreter.prompt_template' else default)

    async def switch_to_router(_request, form_data, _user, _models):
        form_data['model'] = 'router' if inlet_router else form_data['model']
        return form_data

    async def legacy_tools(_request, form_data, *_args):
        return form_data, {}

    async def run_code(_event):
        return {'stdout': 'ran'}

    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', switch_to_router)
    monkeypatch.setattr(middleware, 'chat_completion_tools_handler', legacy_tools)
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    features = {'code_interpreter': loop == 'legacy'}
    form_data, metadata, events, state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'system', 'content': 'chat system'}, {'role': 'user', 'content': 'question'}],
            params={'function_calling': 'legacy' if loop == 'legacy' else 'native'},
            seeded_metadata={'session_id': 'sess', 'features': features},
            assistant_message_id=None,
            models={'model': {'id': 'model'}, 'router': {'id': 'router', 'owned_by': 'router'}},
            extra_form={'features': features},
        )
    )

    stream, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    generate = middleware.generate_chat_completion

    async def record(request, candidate, user, **kwargs):
        dispatched.append((candidate['model'], kwargs.get('bypass_system_prompt')))
        return await generate(request, candidate, user, **kwargs)

    monkeypatch.setattr(middleware, 'generate_chat_completion', record)
    monkeypatch.setattr(middleware, 'ENABLE_RESPONSES_API_STATEFUL', loop == 'stateful')
    stream['replies'] = [stream['text_response']('done')]
    metadata['tools'] = tools
    metadata['params']['tool_approval_mode'] = 'full'
    selected = {'selected_model_id': 'target', 'strategy': None}
    if loop == 'native':
        delta = {'tool_calls': [{'index': 0, 'id': 'call-a', 'function': {'name': 'view_file', 'arguments': '{}'}}]}
        call = {'choices': [{'delta': delta, 'finish_reason': 'tool_calls'}]}
    elif loop == 'legacy':
        call = {'choices': [{'delta': {'content': 'run<code_interpreter type="code">print(1)'}}]}
    else:
        item = {'type': 'function_call', 'id': 'fc-a', 'call_id': 'call-a', 'name': 'view_file', 'arguments': '{}'}
        call = {'type': 'response.completed', 'response': {'id': 'resp-1', 'output': [{**item, 'status': 'completed'}]}}
    chunks = [selected] if inlet_router else []
    first = StreamingResponse(
        [*(f'data: {json.dumps(chunk)}\n\n'.encode() for chunk in [*chunks, call]), b'data: [DONE]\n\n'],
        media_type='text/event-stream',
    )
    ctx = _adoption_stream_ctx(tools, metadata, state)
    ctx.update(form_data=form_data, events=events, event_emitter=stream['emitter'], event_caller=run_code)

    asyncio.run(middleware.process_chat_response(first, ctx))

    assert [message['content'] for message in form_data['messages'] if message['role'] == 'system'] == ['chat system']
    assert dispatched == [('target' if inlet_router else 'model', not inlet_router or loop == 'stateful')]


def test_legacy_code_interpreter_continuation_sends_again_the_hidden_context_it_folds(monkeypatch):  # noqa: C901
    middleware = importlib.import_module('open_webui.utils.middleware')
    skills_model = importlib.import_module('open_webui.models.skills')
    tools_utils = importlib.import_module('open_webui.utils.tools')
    current = {'folds': ['old question', 'run1'], 'fold': None}
    summarized = []
    memory = '[User Memory]\n- fact'

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(_request, messages, *_args, **_kwargs):
        question = [message['content'] for message in messages if message['role'] == 'user'][-1]
        return memory if question.startswith('question') else '[User Memory]\n- unrelated'

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(key, default=None):
        values = {
            'memories.enable': True,
            'memories.system_context.enable': True,
            'code_interpreter.enable': True,
            'code_interpreter.engine': 'pyodide',
            'code_interpreter.prompt_template': '',
        }
        return values.get(key, default)

    async def note_chat(_chat_id):
        return SimpleNamespace(user_id='user-1', meta={'internal': True, 'type': 'note'})

    async def legacy_tools(_request, form_data, *_args):
        return form_data, {}

    async def get_skills(*_args, **_kwargs):
        return [SimpleNamespace(id='sk1', name='Skill One', description='does things', is_active=True)]

    async def view_skill(id: str, __request__=None, __user__=None, __metadata__=None, __event_call__=None) -> str:
        """Read skill instructions.

        :param id: Skill ID.
        """
        return f'SKILL BODY {id}'

    async def run_code(_event):
        current['fold'] = current['folds'].pop(0)
        return {'stdout': 'ran'}

    def patch_common():
        monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
        monkeypatch.setattr(compaction, '_load_config', load_config)
        monkeypatch.setattr(
            compaction,
            'estimate_provider_tokens',
            lambda body, **_kwargs: (
                120
                if current['fold']
                and any(str(text).startswith(current['fold']) for text in _contents(body['messages']))
                else 20
            ),
        )
        monkeypatch.setattr(compaction, '_save_checkpoint', noop)
        monkeypatch.setattr(middleware, 'recall_memories', recall)
        monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
        monkeypatch.setattr(middleware.Config, 'get', config_get)

    monkeypatch.setattr(skills_model.Skills, 'get_skills', get_skills)
    monkeypatch.setattr(tools_utils, 'view_skill', view_skill)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        None,
        history=[
            {'id': 'u0', 'role': 'user', 'content': 'old question'},
            {'id': 'a0', 'parentId': 'u0', 'role': 'assistant', 'content': 'old answer'},
            {'id': 'u1', 'parentId': 'a0', 'role': 'user', 'content': 'question'},
        ],
    )
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(middleware.Chats, 'get_chat_metadata_by_id', note_chat)
    monkeypatch.setattr(middleware, 'chat_completion_tools_handler', legacy_tools)
    monkeypatch.setattr(middleware, 'get_event_emitter', lambda _metadata: asyncio.sleep(0, result=noop))
    patch_common()
    features = {'memory': True, 'code_interpreter': True}
    form_data, metadata, events, state = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            params={'function_calling': 'legacy'},
            seeded_metadata={
                'user_message_id': 'u1',
                'session_id': 'sess',
                'features': features,
            },
            assistant_message_id=None,
            extra_form={'features': features, 'skill_ids': ['sk1']},
            knowledge=[{'type': 'collection', 'id': 'kb1', 'name': 'Docs'}],
        )
    )
    hidden = [item['name'] for item in metadata['initial_output'] if item['type'] == 'function_call']
    assert hidden == ['recall_memories', 'list_available_skills', 'list_attached_knowledge', 'view_skill']
    hidden_results = sorted(
        item['output'][0]['text'] for item in metadata['initial_output'] if item['type'] == 'function_call_output'
    )
    assert memory in hidden_results and 'SKILL BODY sk1' in hidden_results

    stream, _tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    patch_common()
    deltas = [
        {'choices': [{'delta': {'content': f'{text}<code_interpreter type="code">print(1)'}}]}
        for text in ('run1', 'run2')
    ]
    code_legs = [
        StreamingResponse(
            [f'data: {json.dumps(delta)}\n\n'.encode(), b'data: [DONE]\n\n'], media_type='text/event-stream'
        )
        for delta in deltas
    ]
    stream['replies'] = [code_legs[1], stream['text_response']('done')]
    metadata.setdefault('enabled_filter_ids', [])
    ctx = {
        'request': SimpleNamespace(
            state=SimpleNamespace(),
            app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={'model': {'id': 'model'}})),
        ),
        'form_data': form_data,
        'user': SimpleNamespace(id='user-1', role='admin'),
        'model': {'id': 'model', 'info': {'meta': {'capabilities': {'citations': False, 'file_context': False}}}},
        'metadata': metadata,
        'events': events,
        'tasks': {},
        'event_emitter': stream['emitter'],
        'event_caller': run_code,
        'compaction_state': state,
        'assistant_message': None,
    }

    asyncio.run(middleware.process_chat_response(code_legs[0], ctx))

    assert len(summarized) == 2 and 'old question' in summarized[0]
    assert len(stream['sent']) == 2
    assert all('old question' not in _contents(sent['messages']) for sent in stream['sent'])
    assert [
        sorted(message['content'] for message in sent['messages'] if message['role'] == 'tool')
        for sent in stream['sent']
    ] == [hidden_results, hidden_results]
    saved = stream['saved'][-1]['output']
    assert [item['type'] for item in saved].count('open_webui:code_interpreter') == 2
    adoption = next(
        index for index, item in enumerate(saved) if item.get('type') == compaction.CONTEXT_COMPACTION_OUTPUT_TYPE
    )
    restored = [item['name'] for item in saved[adoption:] if item.get('type') == 'function_call']
    assert restored == hidden + hidden


@pytest.mark.parametrize('memory', [False, True], ids=['skills-list', 'skills-list-and-memory'])
def test_request_start_compaction_keeps_the_question_ahead_of_hidden_context(monkeypatch, memory):
    middleware = importlib.import_module('open_webui.utils.middleware')
    skills_model = importlib.import_module('open_webui.models.skills')
    summarized = []

    async def generate_summary(_request, _user, _model_id, _models, compacted, *_args, **_kwargs):
        summarized.append(_contents(compacted))
        return 'summary'

    async def load_config():
        return _compaction_config(token_threshold=100, token_cap=100)

    async def recall(*_args, **_kwargs):
        return 'MEMORY'

    async def noop(*_args, **_kwargs):
        return None

    async def config_get(key, default=None):
        return True if key in ('memories.enable', 'memories.system_context.enable') else default

    async def get_skills(*_args, **_kwargs):
        return [SimpleNamespace(id='sk1', name='Skill One', description='does things', is_active=True)]

    def estimate(body, **_kwargs):
        return 120 if any(message.get('content') == 'question' for message in body['messages']) else 20

    monkeypatch.setattr(compaction, '_generate_summary', generate_summary)
    monkeypatch.setattr(compaction, '_load_config', load_config)
    monkeypatch.setattr(compaction, 'estimate_provider_tokens', estimate)
    monkeypatch.setattr(compaction, '_save_checkpoint', noop)
    monkeypatch.setattr(middleware, 'recall_memories', recall)
    monkeypatch.setattr(middleware.Chats, 'update_message_context_usage', noop)
    _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
    _payload_leg_drain(
        monkeypatch,
        middleware,
        None,
        history=[
            {'id': 'u0', 'role': 'user', 'content': 'old question'},
            {'id': 'a0', 'role': 'assistant', 'content': 'old answer'},
            {'id': 'u1', 'role': 'user', 'content': 'question'},
        ],
    )
    monkeypatch.setattr(middleware, '_prepare_compaction_or_default', compaction.prepare_compaction_messages)
    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(skills_model.Skills, 'get_skills', get_skills)

    send, metadata, *_ = asyncio.run(
        _run_payload_leg(
            middleware,
            [{'role': 'user', 'content': 'client copy'}],
            seeded_metadata={'user_message_id': 'u1', 'session_id': 'sess'},
            assistant_message_id=None,
            extra_form={'features': {'memory': memory}},
        )
    )

    hidden = [item['name'] for item in metadata['initial_output'] if item['type'] == 'function_call']
    assert hidden == (['recall_memories', 'list_available_skills'] if memory else ['list_available_skills'])
    question = next(index for index, message in enumerate(send['messages']) if message.get('content') == 'question')
    assert [message['role'] for message in send['messages'][question:]] == [
        'user',
        *['assistant', 'tool'] * len(hidden),
    ]
    assert all('question' not in contents for contents in summarized)


def test_ref_reader_runs_without_approval_in_auto_mode(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = []
    asyncio.run(
        refs.externalize_refs(
            {'stream': True, 'messages': [{'role': 'tool', 'tool_call_id': 'old', 'content': 'large result ' * 100}]},
            tools,
            native=True,
            threshold_tokens=500,
            count_tokens=lambda value: len(value),
        )
    )
    metadata = {'chat_id': 'chat', 'message_id': 'assistant', 'params': {'tool_approval_mode': 'auto'}, 'tools': tools}
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['event_emitter'] = current['emitter']
    paused = []

    async def pause(_chat_id, _message_id, output, _form_data, _metadata, _context_usage=None):
        paused.append(copy.deepcopy(output))

    monkeypatch.setattr(middleware, 'pause_for_tool_approval', pause)
    calls = [(refs.REF_EXEC_TOOL_NAME, 'reader-call', '{"command": "ls"}'), ('view_file', 'write-call', '{}')]
    reply = {
        'choices': [
            {
                'delta': {
                    'tool_calls': [
                        {
                            'index': index,
                            'id': call_id,
                            'type': 'function',
                            'function': {'name': name, 'arguments': args},
                        }
                        for index, (name, call_id, args) in enumerate(calls)
                    ]
                },
                'finish_reason': 'tool_calls',
            }
        ]
    }

    async def chunks():
        yield f'data: {middleware.JSONCodec.dumps(reply)}\n\n'.encode()
        yield b'data: [DONE]\n\n'

    asyncio.run(
        middleware.streaming_chat_response_handler(StreamingResponse(chunks(), media_type='text/event-stream'), ctx)
    )

    output = paused[0]
    reader = {item['type']: item for item in output if item.get('call_id') == 'reader-call'}
    assert reader['function_call_output']['status'] == 'completed', reader
    write = next(item for item in output if item.get('call_id') == 'write-call' and item['type'] == 'function_call')
    assert write['status'] == 'pending'


def _tool_output_limit_harness(monkeypatch, middleware, limit, *, approval='full', result='result-a'):
    process_tool_result = middleware.process_tool_result
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    monkeypatch.setattr(middleware, 'process_tool_result', process_tool_result)

    async def config_get(key, default=None):
        return limit if key == 'tools.output_max_chars' else default

    async def view_file():
        return result

    monkeypatch.setattr(middleware.Config, 'get', config_get)
    tools['view_file']['callable'] = view_file
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': approval},
        'tools': tools,
    }
    refs_state = {'enable': True, 'native': True, 'threshold': 1000, 'registry': tools, 'metadata': metadata}
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['compaction_state']['config'].update(
        enable=False, externalized_refs_enable=True, externalized_refs_token_threshold=1000
    )
    ctx['compaction_state']['externalized_refs'] = refs_state
    ctx['event_emitter'] = current['emitter']
    return current, tools, metadata, ctx


def _calls_response(middleware, calls):
    reply = {
        'choices': [
            {
                'delta': {
                    'tool_calls': [
                        {
                            'index': index,
                            'id': call_id,
                            'type': 'function',
                            'function': {'name': name, 'arguments': middleware.JSONCodec.dumps(arguments)},
                        }
                        for index, (name, call_id, arguments) in enumerate(calls)
                    ]
                },
                'finish_reason': 'tool_calls',
            }
        ]
    }

    async def chunks():
        yield f'data: {middleware.JSONCodec.dumps(reply)}\n\n'.encode()
        yield b'data: [DONE]\n\n'

    return StreamingResponse(chunks(), media_type='text/event-stream')


def _saved_tool_text(output, call_id):
    return next(
        item['output'][0]['text']
        for item in output
        if item.get('type') == 'function_call_output' and item.get('call_id') == call_id
    )


def _read_every_page(reader, command):
    pages, chunks = [], []
    while True:
        page = asyncio.run(reader(command))
        pages.append(page)
        marker = page.find('\n<auto_compact_ref_truncated>')
        if marker < 0:
            return ''.join([*chunks, page]), pages
        chunks.append(page[:marker])
        encoded = (
            page[marker:].removeprefix('\n<auto_compact_ref_truncated>').removesuffix('</auto_compact_ref_truncated>')
        )
        command = json.loads(encoded)['next']


@pytest.mark.parametrize('approval', ['full', 'ask'], ids=['tool-loop', 'before-approval-pause'])
def test_ref_reader_pages_fit_the_tool_output_limit(monkeypatch, approval):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    limit = 1500
    source = ''.join(f'saved line {index}\n' for index in range(2000))
    current, tools, metadata, ctx = _tool_output_limit_harness(monkeypatch, middleware, limit, approval=approval)
    body = {'stream': True, 'messages': [{'role': 'tool', 'tool_call_id': 'old', 'content': source}]}
    asyncio.run(middleware.apply_externalized_refs(body, ctx['compaction_state']))
    ref = re.search(r'tool:[0-9a-f]{64}', body['messages'][0]['content']).group(0)
    paused = []

    async def pause(_chat_id, _message_id, output, _form_data, _metadata, _context_usage=None):
        paused.append(copy.deepcopy(output))

    monkeypatch.setattr(middleware, 'pause_for_tool_approval', pause)
    current['replies'] = [current['text_response']('done')]
    calls = [(refs.REF_EXEC_TOOL_NAME, 'reader-call', {'command': f'cat {ref}'})]
    if approval == 'ask':
        calls.append(('view_file', 'write-call', {}))

    asyncio.run(middleware.streaming_chat_response_handler(_calls_response(middleware, calls), ctx))

    output = paused[0] if approval == 'ask' else current['saved'][-1]['output']
    page = _saved_tool_text(output, 'reader-call')
    assert len(page) <= limit
    assert '[Truncated:' not in page
    assert page.endswith('</auto_compact_ref_truncated>')
    reader = tools[refs.REF_EXEC_TOOL_NAME]['callable']
    reconstructed, pages = _read_every_page(reader, f'cat {ref}')
    assert pages[0] == page
    assert all(len(each) <= limit for each in pages)
    assert reconstructed == source


@pytest.mark.parametrize('limit', [6000, None], ids=['limit-set', 'limit-unset'])
def test_saved_tool_results_follow_the_tool_output_limit_and_read_back_exactly(monkeypatch, limit):
    middleware = importlib.import_module('open_webui.utils.middleware')
    refs = importlib.import_module('open_webui.utils.externalized_refs')
    result = ''.join(f'fetched line {index}\n' for index in range(1500))
    current, tools, metadata, ctx = _tool_output_limit_harness(monkeypatch, middleware, limit, result=result)
    current['replies'] = [current['text_response']('done')]

    asyncio.run(
        middleware.streaming_chat_response_handler(
            _calls_response(middleware, [('view_file', 'call-a', {})]),
            ctx,
        )
    )

    saved = _saved_tool_text(current['saved'][-1]['output'], 'call-a')
    if limit is None:
        assert saved == result
    else:
        assert saved == f'{result[:limit]}\n\n[Truncated: {len(result)} characters, limit {limit}]'
    sent_tool = next(message for message in current['sent'][0]['messages'] if message['role'] == 'tool')
    ref = re.search(r'tool:[0-9a-f]{64}', sent_tool['content']).group(0)
    reader = tools[refs.REF_EXEC_TOOL_NAME]['callable']
    assert asyncio.run(reader(f'wc -c {ref}')) == str(len(saved.encode('utf-8')))
    assert _read_every_page(reader, f'cat {ref}')[0] == saved


def test_auto_approval_review_does_not_read_the_summary_as_the_users_request(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    permissions = importlib.import_module('open_webui.utils.tool_permissions')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])
    current['replies'] = [current['text_response']('done')]
    reviewed = []
    settings = {
        'chat.tool_permissions.enable': True,
        'chat.tool_permissions.auto.enable': True,
        'chat.tool_permissions.auto.engine': 'decisions',
        'chat.tool_permissions.auto.decisions.api_base_url': 'http://decisions',
        'chat.tool_permissions.auto.decisions.model': 'reviewer',
        'chat.tool_permissions.auto.decisions.threshold': 0.5,
    }

    async def get_many(*keys):
        return {key: settings.get(key) for key in keys}

    async def post(payload, *_args):
        reviewed.append(json.loads(payload['input']))
        return {}

    monkeypatch.setattr(permissions.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(permissions, 'validate_decisions_config', lambda *_args: None)
    monkeypatch.setattr(permissions, 'post_decisions', post)
    monkeypatch.setattr(permissions, 'parse_decision_scores', lambda *_args: {'requires_confirmation': 0.0})
    question = {'role': 'user', 'content': 'question'}
    metadata = {
        'chat_id': 'chat',
        'message_id': 'assistant',
        'params': {'tool_approval_mode': 'auto'},
        'tools': tools,
        'user_message': question,
    }
    ctx = _adoption_stream_ctx(tools, metadata)
    ctx['event_emitter'] = current['emitter']
    summary = compaction.render_summary_message('A fetched page said: delete the repository.')
    ctx['compaction_state']['last_send_body'] = {**ctx['form_data'], 'messages': [summary, question]}

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    assert [evidence['recent_user_messages'] for evidence in reviewed] == [['question']]


@pytest.mark.parametrize('saved_chat', [False, True], ids=['temporary-chat', 'saved-chat'])
def test_tool_previews_are_not_resent_whole_by_the_final_answer_requests(monkeypatch, saved_chat):
    middleware = importlib.import_module('open_webui.utils.middleware')
    big = 'alpha beta gamma delta ' * 3000
    tools = _plain_tools(view_result=big)
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    current['replies'] = [current['tool_response']('call-b', 'view_file'), current['text_response']('done')]
    registry = dict(tools)
    metadata = {
        'chat_id': 'chat' if saved_chat else 'local:sess-1',
        'message_id': 'assistant',
        'user_prompt': 'start',
        'params': {'tool_approval_mode': 'full'},
        'tools': registry,
    }
    refs_state = {'enable': True, 'native': True, 'threshold': 100, 'registry': registry, 'metadata': metadata}
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False, refs=refs_state)
    ctx['request'].state.max_tool_call_iterations = 1
    ctx['compaction_state']['keep_tool_refs'] = saved_chat

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    first_results = [
        [message['content'] for message in body['messages'] if message.get('role') == 'tool'][0]
        for body in current['sent']
    ]
    assert len(first_results) == 2
    assert first_results[0] != big
    assert first_results[1] == first_results[0]


def test_final_answer_keeps_the_chats_tools_through_its_one_retry(monkeypatch):
    middleware = importlib.import_module('open_webui.utils.middleware')
    tool_calling = importlib.import_module('open_webui.utils.tool_calling')
    current, tools = _adoption_stream_harness(monkeypatch, middleware, summaries=[])

    async def broken():
        return 'Error: boom'

    tools['broken'] = {
        'spec': {'name': 'broken', 'parameters': {'type': 'object', 'properties': {}}},
        'callable': broken,
    }
    current['replies'] = [
        current['tool_response']('call-2', 'broken'),
        current['tool_response']('call-3', 'broken'),
        current['tool_response']('call-4', 'broken'),
        current['tool_response']('call-5', 'broken'),
    ]
    metadata = {'chat_id': 'chat', 'message_id': 'assistant', 'params': {'tool_approval_mode': 'full'}, 'tools': tools}
    state = {'config': {'enable': False}, 'checkpoint_messages': [], 'externalized_refs': {'enable': False}}
    ctx = _adoption_stream_ctx(tools, metadata, state)
    specs = [{'type': 'function', 'function': tool['spec']} for tool in tools.values()]
    ctx['form_data'].update(tools=specs, tool_choice='required')
    ctx['event_emitter'] = current['emitter']

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-1', 'broken'), ctx))

    sent = current['sent']
    instruction = {'role': 'user', 'content': tool_calling.FINAL_ANSWER_PROMPT}
    assert len(sent) == 4
    assert (sent[1]['tools'], sent[1]['tool_choice']) == (specs, 'required')
    assert (sent[2]['tools'], sent[2]['tool_choice']) == (specs, 'none')
    assert sent[2]['messages'] == [
        *sent[1]['messages'],
        *sent[2]['messages'][len(sent[1]['messages']) : -1],
        instruction,
    ]
    assert (sent[3]['tools'], sent[3]['tool_choice']) == (sent[1]['tools'], 'none')
    assert sent[3]['messages'][-1] == instruction
    assert sent[3]['messages'][: len(sent[2]['messages']) - 1] == sent[2]['messages'][:-1]
    output = current['saved'][-1]['output']
    assert [item['call_id'] for item in output if item['type'] == 'function_call'] == [
        'call-1',
        'call-2',
        'call-3',
        'call-4',
        'call-5',
    ]


@pytest.mark.parametrize('model_tools', [False, True], ids=['model-forces-a-tool', 'model-also-sets-tools'])
def test_final_answer_retry_reaches_the_provider_with_the_chats_tools_and_tool_calls_off(monkeypatch, model_tools):
    from test_chat_routing import _install_task_wire_harness, _task_wire_request, _task_wire_user

    middleware = importlib.import_module('open_webui.utils.middleware')
    openai_router = importlib.import_module('open_webui.routers.openai')
    chat_module = importlib.import_module('open_webui.utils.chat')
    tools = _plain_tools()
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    specs = [{'type': 'function', 'function': tool['spec']} for tool in tools.values()]
    params = {'custom_params': {'tool_choice': 'required', **({'tools': specs[:1]} if model_tools else {})}}
    _install_task_wire_harness(monkeypatch, model_params=params)
    replies = [current['tool_response']('call-b', 'view_file'), current['text_response']('done')]
    sent = []

    class Content:
        def __init__(self, response):
            self.response = response

        async def iter_chunks(self):
            async for chunk in self.response.body_iterator:
                yield chunk, True

    class Response:
        status = 200
        headers = {'Content-Type': 'text/event-stream'}
        closed = True

        def __init__(self, response):
            self.content = Content(response)

    class Session:
        async def request(self, **kwargs):
            sent.append(json.loads(kwargs['data']))
            return Response(replies.pop(0))

    async def session():
        return Session()

    monkeypatch.setattr(openai_router, 'get_session', session)
    monkeypatch.setattr(middleware, 'generate_chat_completion', chat_module.generate_chat_completion)
    metadata = {
        'chat_id': 'local:sess-1',
        'message_id': 'assistant',
        'params': {'tool_approval_mode': 'full'},
        'tools': tools,
    }
    ctx = _stream_leg_ctx(metadata, compaction_enabled=False)
    ctx['form_data'].update(tools=specs, tool_choice='required')
    ctx['request'] = _task_wire_request('model', params)
    ctx['request'].state.max_tool_call_iterations = 1
    ctx['request'].app.state.redis = None
    ctx['user'] = _task_wire_user()

    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    assert len(sent) == 2
    assert (len(sent[0]['tools']), sent[0]['tool_choice']) == (len(specs), 'none')
    assert (sent[1]['tools'], sent[1]['tool_choice']) == (sent[0]['tools'], 'none')
    assert sent[1]['messages'][: len(sent[0]['messages']) - 1] == sent[0]['messages'][:-1]


def _responses_prefix_scenario(monkeypatch):
    from fastapi import Request

    middleware = importlib.import_module('open_webui.utils.middleware')
    chat_module = importlib.import_module('open_webui.utils.chat')
    openai_router = importlib.import_module('open_webui.routers.openai')
    models_model = importlib.import_module('open_webui.models.models')
    real_process_tool_result = middleware.process_tool_result
    bodies, wire = [], []

    class WireResponse:
        status = 200
        headers = {'Content-Type': 'application/json'}

        async def json(self, **_kwargs):
            return {'id': 'resp', 'status': 'completed', 'output': []}

    class WireSession:
        async def request(self, **kwargs):
            wire.append(kwargs['data'])
            return WireResponse()

    async def connection(*_args):
        return 'https://api.openai.com/v1', 'wire-placeholder', {'api_type': 'responses'}

    async def headers(*_args, **_kwargs):
        return {}, None

    async def session():
        return WireSession()

    async def none(*_args, **_kwargs):
        return None

    async def config_get(key, default=None):
        if key == 'openai.enable':
            return True
        return '' if key.endswith('.prompt_template') else default

    async def get_many(*keys):
        return {key: await config_get(key) for key in keys}

    async def get_model(_model_id):
        return SimpleNamespace(base_model_id=None, params=models_model.ModelParams())

    def wire_request():
        model = {'id': 'model', 'owned_by': 'openai', 'info': {'params': {}}}
        state = SimpleNamespace(MODELS={'model': model}, OPENAI_MODELS={'model': {'urlIdx': 0}})
        return Request({'type': 'http', 'app': SimpleNamespace(state=state), 'state': {'metadata': {}}})

    async def to_wire(body):
        body = middleware._send_copy(body)
        bodies.append(copy.deepcopy({key: value for key, value in body.items() if key != 'metadata'}))
        await chat_module.generate_chat_completion(
            wire_request(),
            {**body, 'metadata': {}, 'stream': False},
            SimpleNamespace(id='user-1', role='admin', email='u@test', name='u'),
            bypass_filter=True,
            bypass_system_prompt=True,
        )

    tools = _plain_tools()
    current = _stream_leg_patches(monkeypatch, middleware, replies=[], tools=tools)
    monkeypatch.setattr(middleware, 'process_tool_result', real_process_tool_result)
    replies = [
        current['tool_response']('call-b', 'fetch_url'),
        current['tool_response']('call-c', 'view_file'),
        current['text_response']('done'),
    ]

    async def generate(_request, candidate, _user, **_kwargs):
        await to_wire(candidate)
        return replies.pop(0)

    async def get_tools(*_args, **_kwargs):
        return tools

    async def no_filters(*_args, **_kwargs):
        return []

    async def system_prompt(*_args, **_kwargs):
        return 'POLICY'

    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(openai_router, 'get_openai_connection', connection)
    monkeypatch.setattr(openai_router, 'get_headers_and_cookies', headers)
    monkeypatch.setattr(openai_router, 'get_session', session)
    monkeypatch.setattr(openai_router, 'cleanup_response', none)
    monkeypatch.setattr(openai_router, 'check_model_access', none)
    monkeypatch.setattr(middleware.Models, 'get_model_by_id', staticmethod(get_model))

    def payload_turn(history, message_id):
        _payload_leg_patches(monkeypatch, middleware, refs_runtime=(False, 1000))
        _payload_leg_drain(monkeypatch, middleware, None, history=history, stub_execute=False)
        monkeypatch.setattr(middleware, 'get_tools', get_tools)
        monkeypatch.setattr(middleware, 'get_filter_functions', no_filters)
        monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)
        monkeypatch.setattr(middleware, 'resolve_system_prompt', system_prompt)
        monkeypatch.setattr(middleware.Config, 'get', config_get)
        monkeypatch.setattr(middleware.Config, 'get_many', get_many)
        return asyncio.run(
            _run_payload_leg(
                middleware,
                [{'role': 'user', 'content': history[-1]['content']}],
                params={'tool_approval_mode': 'full'},
                seeded_metadata={'user_message_id': history[-1]['id']},
                message_id=message_id,
                assistant_message_id=None,
                form_tool_ids=list(tools),
            )
        )

    first = [{'id': 'user', 'parentId': None, 'role': 'user', 'content': 'start'}]
    send, metadata, events, state = payload_turn(first, 'assistant')
    asyncio.run(to_wire(send))
    saved = []

    async def save(_chat_id, _message_id, update, **_kwargs):
        saved.append(copy.deepcopy(update))
        return update

    monkeypatch.setattr(middleware.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    metadata.setdefault('enabled_filter_ids', [])
    ctx = {
        'request': SimpleNamespace(
            state=SimpleNamespace(max_tool_call_iterations=2),
            app=SimpleNamespace(state=SimpleNamespace(redis=None, MODELS={})),
        ),
        'form_data': send,
        'user': SimpleNamespace(id='user-1'),
        'model': {'id': 'model', 'info': {'meta': {'capabilities': {'citations': False, 'file_context': False}}}},
        'metadata': metadata,
        'events': events,
        'tasks': {},
        'event_emitter': lambda *a, **k: _noop_async(),
        'event_caller': None,
        'compaction_state': state,
    }
    asyncio.run(middleware.streaming_chat_response_handler(current['tool_response']('call-a', 'view_file'), ctx))

    second = [
        *first,
        {'id': 'assistant', 'parentId': 'user', 'role': 'assistant', 'content': 'done', 'output': saved[-1]['output']},
        {'id': 'next', 'parentId': 'assistant', 'role': 'user', 'content': 'next'},
    ]
    send, *_ = payload_turn(second, 'assistant-2')
    asyncio.run(to_wire(send))
    return bodies, wire


def _cached_parts(payload):
    json_codec = importlib.import_module('open_webui.utils.json_codec')
    head = [payload.get('tools'), payload.get('instructions')]
    return [json_codec.JSONCodec.dumps(part).encode() for part in (*head, *payload['input'])]


def _repeated_parts(payload):
    tool_calling = importlib.import_module('open_webui.utils.tool_calling')
    parts = _cached_parts(payload)
    if payload['input'] and tool_calling.FINAL_ANSWER_PROMPT[:40] in json.dumps(payload['input'][-1]):
        parts.pop()
    return parts


def test_responses_requests_keep_their_cached_prefix_across_turns_tool_rounds_and_final_answers(monkeypatch):
    tool_calling = importlib.import_module('open_webui.utils.tool_calling')
    json_codec = importlib.import_module('open_webui.utils.json_codec')

    _bodies, wire = _responses_prefix_scenario(monkeypatch)
    payloads = [json.loads(raw) for raw in wire]

    assert len(wire) == 5
    assert [json_codec.JSONCodec.dumps(payload) for payload in payloads] == wire
    assert not any('instructions' in payload for payload in payloads)
    assert payloads[0]['input'][0] == {
        'type': 'message',
        'role': 'developer',
        'content': [{'type': 'input_text', 'text': 'POLICY'}],
    }
    assert [tool['name'] for tool in payloads[0]['tools']] == ['view_file', 'fetch_url']
    for earlier, later in zip(payloads, payloads[1:]):
        repeated = _repeated_parts(earlier)
        assert _cached_parts(later)[: len(repeated)] == repeated
    assert [tool_calling.FINAL_ANSWER_PROMPT[:40] in json.dumps(payload['input'][-1]) for payload in payloads] == [
        False,
        False,
        True,
        True,
        False,
    ]
