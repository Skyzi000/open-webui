import asyncio
import contextlib
import copy
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import Request
from fastapi.responses import StreamingResponse

for name in ('data', 'static'):
    path = Path(f'/tmp/open-webui-chat-routing-{name}')
    path.mkdir(parents=True, exist_ok=True)
    os.environ[name.upper() + '_DIR'] = str(path)
os.environ.setdefault('WEBUI_SECRET_KEY', 'local-test-only')

main = importlib.import_module('open_webui.main')
middleware = importlib.import_module('open_webui.utils.middleware')
chat = importlib.import_module('open_webui.utils.chat')
compaction = importlib.import_module('open_webui.utils.context_compaction')
system_model_router = importlib.import_module('open_webui.routers.system_model')
openai_router = importlib.import_module('open_webui.routers.openai')
ollama_router = importlib.import_module('open_webui.routers.ollama')
config_model = importlib.import_module('open_webui.models.config')
models_model = importlib.import_module('open_webui.models.models')
users_model = importlib.import_module('open_webui.models.users')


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


def _install_provider_sink_harness(monkeypatch, model_infos, config_values=None):
    """Keep process_chat_payload and chat.py REAL; stub only the provider sink.

    The sink sits behind chat.py's request.state.metadata merge, so captures
    prove per-call values actually reach the provider.
    """
    captured = {}
    seen_keys = []
    config_values = {
        'models.default_params': {},
        'chat.tool_permissions.enable': False,
        'ui.default_models': 'fallback-model',
        'user.permissions': {},
        **(config_values or {}),
    }

    async def openai_sink(request=None, form_data=None, user=None):
        metadata = form_data['metadata']
        captured[metadata['message_id']] = {
            'model': form_data['model'],
            'stream': form_data.get('stream', '<absent>'),
            'stream_options': form_data.get('stream_options', '<absent>'),
            'params': copy.deepcopy(metadata.get('params')),
            'params_ref': metadata.get('params'),
            'options_ref': form_data.get('stream_options'),
            'system_prompt': next(
                (message['content'] for message in form_data.get('messages', []) if message.get('role') == 'system'),
                None,
            ),
            'messages': copy.deepcopy(form_data.get('messages')),
        }
        if form_data.get('stream'):
            # chat.py's router streaming wrapper reads body_iterator.
            async def chunks():
                yield b'data: [DONE]\n\n'

            return StreamingResponse(chunks(), media_type='text/event-stream')
        return {'choices': [{'message': {'content': 'ok'}}]}

    async def build_ctx(_request, form_data, _user, model, metadata, *_args, **_kwargs):
        entry = captured.setdefault(
            metadata['message_id'],
            {'model': None, 'stream': None, 'stream_options': None, 'params': None},
        )
        entry['ctx_model_id'] = (model or {}).get('id')
        entry['chat_context_params'] = copy.deepcopy(metadata['chat_context']['params'])
        return {}

    async def respond(*_args, **_kwargs):
        return {'status': True}

    async def fake_create_task(_redis, process, id=None, run_id=None):
        await process
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        return run_id, done

    async def fake_noop(*_args, **_kwargs):
        return None

    async def config_get(key, default=None):
        seen_keys.append(key)
        return config_values.get(key, default)

    async def get_model(model_id):
        return model_infos.get(model_id)

    async def get_many(*keys):
        return {key: config_values.get(key) for key in keys}

    monkeypatch.setattr(chat, 'generate_openai_chat_completion', openai_sink)
    monkeypatch.setattr(main, 'build_chat_response_context', build_ctx)
    monkeypatch.setattr(main, 'process_chat_response', respond)
    monkeypatch.setattr(main, 'create_run', fake_create_task)
    monkeypatch.setattr(main, 'get_event_emitter', fake_noop)
    monkeypatch.setattr(main, 'cleanup_run', fake_create_task)
    monkeypatch.setattr(main, 'has_active_runs', fake_noop)
    monkeypatch.setattr(main.Config, 'get', staticmethod(config_get))
    monkeypatch.setattr(main.Models, 'get_model_by_id', staticmethod(get_model))
    monkeypatch.setattr(main, 'check_model_access', fake_noop)
    monkeypatch.setattr(main, 'BYPASS_MODEL_ACCESS_CONTROL', False)
    monkeypatch.setattr(main, 'BYPASS_ADMIN_ACCESS_CONTROL', True)
    monkeypatch.setattr(main, 'ENABLE_CUSTOM_MODEL_FALLBACK', True)
    monkeypatch.setattr(middleware.Config, 'get_many', staticmethod(get_many))
    monkeypatch.setattr(main, 'get_user_id_from_session_pool', lambda session_id: asyncio.sleep(0, result='user-1'))

    request = SimpleNamespace(
        headers={},
        client=None,
        state=SimpleNamespace(internal=False),
        app=SimpleNamespace(state=SimpleNamespace(MODELS={}, redis=None)),
    )
    user = users_model.UserModel(
        id='user-1', role='admin', email='u@test', name='u', last_active_at=0, updated_at=0, created_at=0
    )
    return captured, request, user, seen_keys


def _run_chat_completion(request, user, form_data):
    result = asyncio.run(main.chat_completion(request, dict(form_data), user))
    assert result['status'] is True


def _base_form_data(model, message_ids, **overrides):
    form_data = {
        'model': model,
        'stream': True,
        'messages': [{'role': 'user', 'content': 'hi'}],
        'session_id': 'sess-1',
        'chat_id': 'local:sess-1',
        'message_ids': message_ids,
    }
    form_data.update(overrides)
    return form_data


def test_fanout_sibling_controls_reach_provider(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo(
            {'function_calling': 'native', 'compact_token_threshold': 80000, 'stream_response': True}
        ),
        'sibling-model': _EntryModelInfo(
            {'function_calling': 'legacy', 'compact_token_threshold': 32000, 'stream_response': False}
        ),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
        ),
    )

    primary, sibling = captured['m1'], captured['m2']
    assert sibling['model'] == 'sibling-model'
    assert sibling['stream'] is False
    assert sibling['stream_options'] == '<absent>'
    assert sibling['params']['compact_token_threshold'] == 32000
    assert sibling['params']['function_calling'] == 'legacy'
    assert primary['stream'] is True
    assert primary['params']['compact_token_threshold'] == 80000
    assert primary['params']['function_calling'] == 'native'

    # The compaction threshold reader consumes exactly this per-call block.
    assert compaction._resolve_token_threshold(80000, 80000, {'params': sibling['params']}) == 32000

    assert sibling['params_ref'] is not primary['params_ref']


def test_fanout_target_without_values_falls_to_core_defaults(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'bare-model': {'id': 'bare-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'compact_token_threshold': 80000, 'reasoning_tags': ['p', 'q']}),
        'bare-model': _EntryModelInfo({}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'bare-model', 'message_id': 'm2'},
            ],
        ),
    )

    bare = captured['m2']['params']
    assert bare['compact_token_threshold'] is None
    assert bare['reasoning_tags'] is None
    assert bare['stream_delta_chunk_size'] is None
    assert bare['function_calling'] == 'native'


def test_model_controls_reach_each_column(monkeypatch):
    def controls(**extra):
        options = {name: {'label': name, 'params': {'reasoning_effort': name}} for name in ('low', 'high')}
        return {'effort': {'label': 'Effort', 'options': options, **extra}}

    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'model_controls': controls()}),
        'sibling-model': _EntryModelInfo({'model_controls': controls(default='low')}),
    }
    _captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    bodies = {}

    async def sink(request=None, form_data=None, user=None):
        bodies[form_data['metadata']['message_id']] = form_data
        return {'choices': [{'message': {'content': 'ok'}}]}

    monkeypatch.setattr(chat, 'generate_openai_chat_completion', sink)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            params={'model_controls': {'primary-model': {'effort': 'high'}}},
        ),
    )

    assert bodies['m1']['reasoning_effort'] == 'high'
    assert bodies['m2']['reasoning_effort'] == 'low'


def test_caller_stream_restored_per_column(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'stream_response': True}),
        'sibling-model': _EntryModelInfo({}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    columns = [
        {'model_id': 'primary-model', 'message_id': 'm1'},
        {'model_id': 'sibling-model', 'message_id': 'm2'},
    ]

    _run_chat_completion(
        request,
        user,
        _base_form_data('primary-model', columns, stream=False),
    )
    assert captured['m1']['stream'] is True
    assert captured['m2']['stream'] is False

    captured.clear()
    form_data = _base_form_data('primary-model', columns)
    del form_data['stream']
    _run_chat_completion(request, user, form_data)
    assert captured['m1']['stream'] is True
    assert captured['m2']['stream'] == '<absent>'


def test_stream_options_rebuilt_per_column(monkeypatch):
    models_map = {
        'primary-model': {
            'id': 'primary-model',
            'owned_by': 'openai',
            'info': {'meta': {'capabilities': {'usage': True}}},
        },
        'sibling-model': {
            'id': 'sibling-model',
            'owned_by': 'openai',
            'info': {'meta': {'capabilities': {'usage': False}}},
        },
        'unset-sibling': {'id': 'unset-sibling', 'owned_by': 'openai', 'info': {}},
        'capable-sibling': {
            'id': 'capable-sibling',
            'owned_by': 'openai',
            'info': {'meta': {'capabilities': {'usage': True}}},
        },
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'stream_response': True}),
        'sibling-model': _EntryModelInfo({'stream_response': True}),
        'unset-sibling': _EntryModelInfo({'stream_response': True}),
        'capable-sibling': _EntryModelInfo({'stream_response': True}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    original_options = {'custom': 1}

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
                {'model_id': 'capable-sibling', 'message_id': 'm3'},
                {'model_id': 'unset-sibling', 'message_id': 'm4'},
            ],
            stream_options=original_options,
        ),
    )

    assert captured['m2']['stream_options'] == {'custom': 1}
    assert captured['m4']['stream_options'] == {'custom': 1, 'include_usage': True}
    assert captured['m3']['stream_options'] == {'custom': 1, 'include_usage': True}
    assert captured['m1']['stream_options'] == {'custom': 1, 'include_usage': True}
    # Every column gets its own copy — including one distinct from the
    # caller's original dict object.
    assert captured['m2']['options_ref'] is not original_options
    assert captured['m1']['options_ref'] is not original_options
    assert captured['m3']['options_ref'] is not original_options
    assert captured['m1']['options_ref'] is not captured['m3']['options_ref']

    # A caller-explicit include_usage stays intact on a non-capability column.
    captured.clear()
    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            stream_options={'include_usage': True, 'custom': 1},
        ),
    )

    assert captured['m2']['stream_options'] == {'include_usage': True, 'custom': 1}
    assert captured['m1']['stream_options'] == {'include_usage': True, 'custom': 1}


def test_a_column_that_does_not_stream_sends_no_stream_options(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({}),
        'sibling-model': _EntryModelInfo({'stream_response': False}),
    }
    captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            stream_options={'custom': 1},
        ),
    )

    assert captured['m1']['stream_options'] == {'custom': 1, 'include_usage': True}
    assert captured['m2']['stream'] is False
    assert captured['m2']['stream_options'] == '<absent>'


@pytest.mark.parametrize(
    ('column', 'routed_to', 'missing', 'entry', 'stopped'),
    [
        ('sibling-model', None, 'sibling-model', {'preset': True}, True),
        ('sibling-model', None, 'sibling-model', {'info': {'user_id': 'owner'}}, True),
        ('router-model', 'sibling-model', 'sibling-model', {'preset': True}, True),
        ('router-model', 'primary-model', 'primary-model', {'preset': True}, True),
        ('router-model', 'sibling-model', 'router-model', {'info': {'user_id': 'owner'}}, True),
        ('sibling-model', None, 'sibling-model', {}, False),
    ],
)
def test_a_column_whose_saved_model_is_missing_stops_before_the_provider(
    monkeypatch, column, routed_to, missing, entry, stopped
):
    models_map = {
        model_id: {
            'id': model_id,
            'owned_by': 'router' if model_id == 'router-model' else 'openai',
            'info': {},
            **(entry if model_id == missing else {}),
        }
        for model_id in ('primary-model', 'sibling-model', 'router-model')
    }
    model_infos = {model_id: _EntryModelInfo({}) for model_id in models_map if model_id != missing}
    captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    errors = {}

    async def route(_request, _model_id, _form_data, _user):
        return routed_to, None

    async def emitter_for(metadata, *_args, **_kwargs):
        async def emit(event):
            if event.get('type') == 'chat:message:error':
                errors[metadata['message_id']] = event['data']['error']['content']

        return emit

    monkeypatch.setattr(middleware, 'resolve_router_model', route)
    monkeypatch.setattr(main, 'get_event_emitter', emitter_for)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': column, 'message_id': 'm2'},
            ],
        ),
    )

    assert captured['m1']['model'] == 'primary-model'
    if stopped:
        assert 'm2' not in captured
        assert errors == {'m2': f'Could not resolve saved parameters for model {missing}'}
    else:
        assert captured['m2']['model'] == 'sibling-model'
        assert errors == {}


def test_fallback_primary_uses_custom_capabilities_for_include_usage(monkeypatch):
    models_map = {
        'custom-model': {
            'id': 'custom-model',
            'owned_by': 'openai',
            'info': {'meta': {'capabilities': {'usage': True}}},
            'preset': True,
        },
        'fallback-model': {'id': 'fallback-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'custom-model': _EntryModelInfo(
            {'stream_response': True, 'compact_token_threshold': 12345}, base_model_id='missing-base'
        ),
        'fallback-model': _EntryModelInfo({}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data('custom-model', [{'model_id': 'custom-model', 'message_id': 'm1'}]),
    )

    primary = captured['m1']
    assert primary['model'] == 'fallback-model'
    assert primary['stream'] is True
    assert primary['stream_options'] == {'include_usage': True}
    assert primary['params']['compact_token_threshold'] == 12345


def test_fanout_column_of_the_users_own_tether_model_is_sent_as_that_model(monkeypatch):
    models_map = {
        'preset-model': {
            'id': 'preset-model',
            'owned_by': 'openai',
            'preset': True,
            'info': {'base_model_id': 'base-model', 'meta': {'capabilities': {'usage': False}}},
        },
        'base-model': {'id': 'base-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {'preset-model': _EntryModelInfo({}, base_model_id='base-model')}
    tether_model = {'id': 'tether-model', 'owned_by': 'openai', 'owner_id': 'user-1', 'connection_type': 'local'}

    async def get_tether_model(_request, _user, model_id):
        return tether_model if model_id == 'tether-model' else None

    captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    monkeypatch.setattr(main, 'get_tether_model', get_tether_model)
    monkeypatch.setattr(openai_router, 'get_tether_model', get_tether_model)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'preset-model',
            [
                {'model_id': 'preset-model', 'message_id': 'm1'},
                {'model_id': 'tether-model', 'message_id': 'm2'},
            ],
        ),
    )

    assert captured['m1']['stream_options'] == '<absent>'
    assert captured['m2']['model'] == 'tether-model'
    assert captured['m2']['stream_options'] == {'include_usage': True}

    _run_chat_completion(
        request,
        user,
        _base_form_data('tether-model', [{'model_id': 'tether-model', 'message_id': 'm3'}]),
    )

    assert captured['m3']['model'] == 'tether-model'


def test_inlet_reroute_resolves_final_model_system(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'rerouted-model': {'id': 'rerouted-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'system': 'primary system'}),
        'rerouted-model': _EntryModelInfo({'system': 'rerouted system'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)

    async def rerouting_inlet(_request, form_data, _user, _models):
        form_data['model'] = 'rerouted-model'
        return form_data

    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', rerouting_inlet)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data('primary-model', [{'model_id': 'primary-model', 'message_id': 'm1'}]),
    )

    assert captured['m1']['model'] == 'rerouted-model'
    assert captured['m1']['system_prompt'] == 'rerouted system'


@pytest.mark.parametrize(
    ('reroute', 'system', 'messages', 'expected'),
    [
        (False, 'chat system', [{'role': 'system', 'content': 'chat system'}], 'primary system\nchat system'),
        (True, 'chat system', [{'role': 'system', 'content': 'chat system'}], 'rerouted system\nchat system'),
        (False, 'chat system', [], 'primary system'),
        (False, '', [{'role': 'system', 'content': ''}], 'primary system'),
        (
            False,
            'chat system',
            [{'role': 'system', 'content': 'chat system\nsubagent'}],
            'primary system\nchat system\nsubagent',
        ),
    ],
    ids=['chat-controls', 'inlet-reroute', 'params-only', 'empty', 'subagent-first-request'],
)
def test_chat_controls_system_keeps_the_model_system(monkeypatch, reroute, system, messages, expected):
    model_infos = {
        'primary-model': _EntryModelInfo({'system': 'primary system'}),
        'rerouted-model': _EntryModelInfo({'system': 'rerouted system'}),
    }
    captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)

    async def rerouting_inlet(_request, form_data, _user, _models):
        form_data['model'] = 'rerouted-model'
        return form_data

    if reroute:
        monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', rerouting_inlet)
    request.app.state.MODELS = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'rerouted-model': {'id': 'rerouted-model', 'owned_by': 'openai', 'info': {}},
    }

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [{'model_id': 'primary-model', 'message_id': 'm1'}],
            params={'system': system},
            messages=[*messages, {'role': 'user', 'content': 'hi'}],
        ),
    )

    assert captured['m1']['system_prompt'] == expected


@pytest.mark.parametrize(
    ('case', 'expected'),
    [
        ({'start': 'router'}, ('target', ['target system\nchat system'], 'target', [])),
        ({'router_params': {}}, ('target', ['target system\nchat system'], 'target', [])),
        ({}, ('target', ['target system\nchat system'], 'target', [])),
        ({'denied': ('router',)}, (None, None, None, ['access denied router'])),
        ({'denied': ('target',)}, (None, None, None, ['access denied target'])),
        ({'denied': ('router', 'target'), 'bypass': True}, ('target', ['target system\nchat system'], 'target', [])),
        ({'tether': True}, ('tether-target', ['chat system'], 'tether-target', [])),
        ({'saved': True}, ('target', ['target system\nchat system'], 'target', [])),
        ({'saved': True, 'inlet_word': True}, ('target', ['target system\nchat system'], 'target', [])),
        ({'request_word': True}, ('target', ['target system\nchat system'], 'target', [])),
        ({'request_model': 'other'}, ('other', ['other system\nchat system'], None, [])),
    ],
    ids=[
        'router-selected',
        'inlet-router',
        'inlet-router-with-system',
        'router-denied',
        'target-denied',
        'access-bypass',
        'tether-target',
        'saved-chat',
        'saved-chat-inlet-word',
        'request-filter-word',
        'request-filter-model',
    ],
)
def test_router_target_system_reaches_provider(monkeypatch, case, expected):  # noqa: C901
    model_infos = {
        'primary-model': _EntryModelInfo({'system': 'primary system'}),
        'router': _EntryModelInfo(case.get('router_params', {'system': 'router system'})),
        'target': _EntryModelInfo({'system': 'target system'}),
        'other': _EntryModelInfo({'system': 'other system'}),
    }
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, {'openai.enable': True, 'ollama.enable': True}
    )
    user.role = 'user'
    request.app.state.MODELS = {
        model_id: {'id': model_id, 'owned_by': 'router' if model_id == 'router' else 'openai', 'info': {}}
        for model_id in model_infos
    }
    request.app.state.OPENAI_MODELS = {model_id: {'urlIdx': 0} for model_id in model_infos}
    sent, responses, errors = [], [], []
    words = ('stored question', 'inlet word', 'request word')

    async def send(request=None, form_data=None, user=None):
        if form_data['model'] == 'tether-target':
            sent.append({'model': form_data['model'], 'messages': copy.deepcopy(form_data['messages'])})
            return {'choices': [{'message': {'content': 'ok'}}]}
        return await send_to_openai(request=request, form_data=form_data, user=user)

    async def resolve(_request, _model_id, form_data, _user):
        if case.get('tether'):
            return 'tether-target', None
        texts = ' '.join(str(message.get('content')) for message in form_data['messages'])
        wanted = [word for word, flag in zip(words, ('saved', 'inlet_word', 'request_word')) if case.get(flag)]
        return ('target' if all(word in texts for word in wanted) else 'other'), None

    async def switch_to_router(_request, form_data, _user, _models):
        form_data['model'] = 'router'
        if case.get('inlet_word'):
            form_data['messages'][-1]['content'] += ' inlet word'
        return form_data

    async def request_filter(**kwargs):
        form_data = kwargs['form_data']
        if kwargs.get('filter_type') == 'request':
            if case.get('request_word'):
                form_data['messages'][-1]['content'] += ' request word'
            form_data['model'] = case.get('request_model', form_data['model'])
        return form_data, {}

    async def filters(*_args, **_kwargs):
        return [object()]

    async def check_access(_user, model, *_args, **_kwargs):
        if model.get('id') in case.get('denied', ()):
            raise Exception(f'access denied {model["id"]}')

    async def add_tether_model(request, _user, _model_id):
        owned = {'id': 'tether-target', 'owned_by': 'openai', 'owner_id': 'user-1', 'info': {}}
        return {**request.app.state.MODELS, 'tether-target': owned}

    async def get_emitter(*_args, **_kwargs):
        async def emit(event):
            if event.get('type') == 'chat:message:error':
                errors.append(event['data']['error']['content'])

        return emit

    async def respond(response, *_args, **_kwargs):
        responses.append(response)
        return {'status': True}

    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send)
    monkeypatch.setattr(main, 'process_chat_response', respond)
    for module in (middleware, chat):
        monkeypatch.setattr(module, 'resolve_router_model', resolve)
    for module in (middleware, chat, main):
        monkeypatch.setattr(module, 'check_model_access', check_access)
        monkeypatch.setattr(module, 'BYPASS_MODEL_ACCESS_CONTROL', case.get('bypass', False))
    monkeypatch.setattr(main, 'get_event_emitter', get_emitter)
    if case.get('start') != 'router':
        monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', switch_to_router)
    if case.get('request_word') or case.get('request_model'):
        monkeypatch.setattr(middleware, 'ENABLE_FUNCTIONS', True)
        monkeypatch.setattr(middleware, 'get_filter_functions', filters)
        monkeypatch.setattr(middleware, 'process_filter_functions', request_filter)
    if case.get('tether'):
        monkeypatch.setattr(importlib.import_module('open_webui.utils.models'), 'add_tether_model', add_tether_model)
        monkeypatch.setattr(chat, 'add_tether_model', add_tether_model)
    form_data = _base_form_data(
        case.get('start', 'primary-model'),
        [{'model_id': case.get('start', 'primary-model'), 'message_id': 'm1'}],
        stream=False,
        params={'system': 'chat system'},
        messages=[{'role': 'system', 'content': 'chat system'}, {'role': 'user', 'content': 'hi'}],
    )
    if case.get('saved'):
        chats_model = importlib.import_module('open_webui.models.chats')

        async def get_chat(_chat_id, *_args, **_kwargs):
            return chats_model.ChatModel(id='chat-1', user_id='user-1', title='t', chat={}, created_at=0, updated_at=0)

        async def insert_turn(*_args, **_kwargs):
            return {'currentId': 'm1', 'messages': {}}

        async def allow_chat(*_args, **_kwargs):
            return True

        async def stored_history(*_args):
            return [
                {'id': 'u0', 'role': 'user', 'content': 'stored question'},
                {'id': 'a0', 'role': 'assistant', 'content': 'old answer'},
                {'id': 'u1', 'role': 'user', 'content': 'hi'},
            ]

        monkeypatch.setattr(main.Chats, 'get_chat_by_id', get_chat)
        monkeypatch.setattr(main.Chats, 'insert_chat_turn', insert_turn)
        monkeypatch.setattr(middleware.Chats, 'get_chat_metadata_by_id', get_chat)
        monkeypatch.setattr(main.Chats, 'has_chat_access', allow_chat)
        monkeypatch.setattr(middleware, 'load_messages_from_db', stored_history)
        form_data.update(
            chat_id='chat-1',
            user_message={'id': 'u1', 'role': 'user', 'content': 'hi'},
            messages=[{'role': 'system', 'content': 'chat system'}],
        )

    _run_chat_completion(request, user, form_data)

    sent += [{'model': payload['model'], 'messages': payload['messages']} for payload in wire]
    model = sent[0]['model'] if sent else None
    systems = [message['content'] for message in sent[0]['messages'] if message['role'] == 'system'] if sent else None
    selected = responses[0].get('selected_model_id') if responses and isinstance(responses[0], dict) else None
    assert (model, systems, selected, errors) == expected


def test_inlet_mid_chain_system_reaches_provider_in_place(monkeypatch):
    models_map = {'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}}}
    model_infos = {'primary-model': _EntryModelInfo({'system': 'primary system'})}
    captured, request, user, _ = _install_provider_sink_harness(monkeypatch, model_infos)

    async def inserting_inlet(_request, form_data, _user, _models):
        messages = form_data['messages']
        form_data['messages'] = [*messages[:-1], {'role': 'system', 'content': 'turn note'}, messages[-1]]
        return form_data

    monkeypatch.setattr(middleware, 'process_pipeline_inlet_filter', inserting_inlet)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [{'model_id': 'primary-model', 'message_id': 'm1'}],
            messages=[
                {'role': 'user', 'content': 'old'},
                {'role': 'assistant', 'content': 'answer'},
                {'role': 'user', 'content': 'hi'},
            ],
        ),
    )

    assert [(m['role'], m['content']) for m in captured['m1']['messages']] == [
        ('system', 'primary system'),
        ('user', 'old'),
        ('assistant', 'answer'),
        ('system', 'turn note'),
        ('user', 'hi'),
    ]


def test_rag_context_joins_latest_user_before_trailing_system(monkeypatch):
    async def config_get(key, default=None):
        return None if key == 'rag.chunk_size' else 'template'

    async def rag(_template, context, query):
        return f'<context>{context.strip()}</context> for {query}'

    monkeypatch.setattr(middleware.Config, 'get', config_get)
    monkeypatch.setattr(middleware, 'rag_template', rag)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', False)

    messages = asyncio.run(
        middleware.apply_source_context_to_messages(
            None,
            [
                {'role': 'system', 'content': 'policy'},
                {'role': 'user', 'content': 'hi'},
                {'role': 'system', 'content': 'turn note'},
            ],
            [{'source': {'id': 'doc'}, 'document': ['fact'], 'metadata': [{}]}],
            {},
            'hi',
        )
    )

    assert [(m['role'], m['content']) for m in messages] == [
        ('system', 'policy'),
        ('user', '<context><source id="1" resource-id="doc">fact</source></context> for hi\nhi'),
        ('system', 'turn note'),
    ]


def test_normalize_drops_only_empty_system_messages():
    form_data = middleware.normalize_messages_for_model(
        {
            'messages': [
                {'role': 'system', 'content': ''},
                {'role': 'user', 'content': 'hi'},
                {'role': 'system', 'content': 'turn note'},
                {'role': 'system', 'content': [{'type': 'text', 'text': ''}]},
            ]
        }
    )

    assert form_data['messages'] == [{'role': 'user', 'content': 'hi'}, {'role': 'system', 'content': 'turn note'}]


def test_tool_selection_prompt_drops_latest_user_before_trailing_system(monkeypatch):
    captured = []

    async def generate(_request, form_data, user=None, **_kwargs):
        captured.append(form_data)
        return {'choices': [{'message': {'content': ''}}]}

    async def get_many(*_args, **_kwargs):
        return {'system_model.tools.prompt_template': '{{TOOLS}}'}

    monkeypatch.setattr(middleware, 'generate_chat_completion', generate)
    monkeypatch.setattr(middleware.Config, 'get_many', get_many)
    monkeypatch.setattr(middleware, 'get_system_model_id', lambda *_args, **_kwargs: 'task')
    body = {
        'model': 'model',
        'messages': [
            {'role': 'user', 'content': 'old'},
            {'role': 'assistant', 'content': 'answer'},
            {'role': 'user', 'content': 'hi'},
            {'role': 'system', 'content': 'turn note'},
        ],
    }
    extra_params = {'__event_call__': None, '__event_emitter__': None, '__metadata__': {}}

    asyncio.run(
        middleware.chat_completion_tools_handler(None, body, extra_params, None, {}, {'t': {'spec': {'name': 't'}}})
    )

    assert captured[0]['messages'][1]['content'] == (
        'History:\nUSER: """old"""\nASSISTANT: """answer"""\nSYSTEM: """turn note"""\nQuery: hi'
    )


def test_zero_stream_delta_chunk_size_does_not_override_request(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'compact_token_threshold': 80000}),
        'sibling-model': _EntryModelInfo({'stream_delta_chunk_size': 0}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            params={'stream_delta_chunk_size': 5},
        ),
    )

    assert captured['m2']['params']['stream_delta_chunk_size'] == 5
    assert captured['m1']['params']['stream_delta_chunk_size'] == 5


def test_per_call_priority_pins_at_provider(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'compact_token_threshold': 80000}),
        'sibling-model': _EntryModelInfo(
            {
                'compact_token_threshold': 32000,
                'reasoning_tags': ['x', 'y'],
                'stream_delta_chunk_size': 2,
                'function_calling': 'legacy',
                'tool_approval_mode': 'ask',
            }
        ),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            params={
                'compact_token_threshold': 999999,
                'reasoning_tags': ['a', 'b'],
                'stream_delta_chunk_size': 5,
                'function_calling': 'native',
            },
        ),
    )

    sibling = captured['m2']['params']
    assert sibling['compact_token_threshold'] == 32000
    assert sibling['reasoning_tags'] == ['x', 'y']
    assert sibling['stream_delta_chunk_size'] == 2
    assert sibling['function_calling'] == 'native'
    # Feature is disabled in config → forced 'full' wins over any target value.
    assert sibling['tool_approval_mode'] == 'full'


def test_nonforced_tool_approval_derives_from_target(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'tool_approval_mode': 'full'}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, config_values={'chat.tool_permissions.enable': True}
    )
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
        ),
    )

    assert captured['m2']['params']['tool_approval_mode'] == 'ask'
    assert captured['m1']['params']['tool_approval_mode'] == 'full'


def test_each_column_passes_its_own_tool_approval_to_later_requests(monkeypatch):
    models_map = {
        model_id: {'id': model_id, 'owned_by': 'router' if model_id == 'router-model' else 'openai', 'info': {}}
        for model_id in ('primary-model', 'sibling-model', 'router-model', 'target-model')
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'tool_approval_mode': 'full'}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
        'router-model': _EntryModelInfo({'tool_approval_mode': 'auto'}),
        'target-model': _EntryModelInfo({'tool_approval_mode': 'full'}),
    }
    captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch,
        model_infos,
        config_values={'chat.tool_permissions.enable': True, 'chat.tool_permissions.auto.enable': True},
    )
    request.app.state.MODELS = models_map

    async def resolve_router_model(_request, _model_id, _form_data, _user):
        return 'target-model', None

    monkeypatch.setattr(middleware, 'resolve_router_model', resolve_router_model)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
                {'model_id': 'router-model', 'message_id': 'm3'},
            ],
        ),
    )

    assert captured['m3']['model'] == 'target-model'
    for message_id, mode in (('m1', 'full'), ('m2', 'ask'), ('m3', 'auto')):
        assert captured[message_id]['params']['tool_approval_mode'] == mode
        assert captured[message_id]['chat_context_params']['tool_approval_mode'] == mode


def test_a_column_takes_its_tool_approval_from_the_saved_model_it_was_checked_against(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}, 'preset': True},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'tool_approval_mode': 'full'}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
    }
    captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, config_values={'chat.tool_permissions.enable': True}
    )
    request.app.state.MODELS = models_map
    sibling_reads = []

    async def flaky_get_model(model_id):
        if model_id == 'sibling-model':
            sibling_reads.append(model_id)
            return model_infos[model_id] if len(sibling_reads) == 1 else None
        return model_infos.get(model_id)

    monkeypatch.setattr(main.Models, 'get_model_by_id', staticmethod(flaky_get_model))

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
        ),
    )

    assert captured['m2']['params']['tool_approval_mode'] == 'ask'


def test_tool_approval_request_wins_over_target_model_level(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'full'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, config_values={'chat.tool_permissions.enable': True}
    )
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            params={'tool_approval_mode': 'ask'},
        ),
    )

    assert captured['m2']['params']['tool_approval_mode'] == 'ask'


def test_automation_columns_resolve_tool_approval_like_other_chats(monkeypatch):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, config_values={'chat.tool_permissions.enable': True}
    )
    request.app.state.MODELS = models_map

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'primary-model',
            [
                {'model_id': 'primary-model', 'message_id': 'm1'},
                {'model_id': 'sibling-model', 'message_id': 'm2'},
            ],
            params={'tool_approval_mode': 'ask'},
            automation_id='auto-1',
        ),
    )

    assert captured['m1']['params']['tool_approval_mode'] == 'ask'
    assert captured['m2']['params']['tool_approval_mode'] == 'ask'


def test_tool_approval_forced_by_channel_chat_pins_full(monkeypatch):
    subagents = importlib.import_module('open_webui.utils.subagents')
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
        'sibling-model': {'id': 'sibling-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
        'sibling-model': _EntryModelInfo({'tool_approval_mode': 'ask'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(
        monkeypatch, model_infos, config_values={'chat.tool_permissions.enable': True}
    )
    request.app.state.MODELS = models_map

    async def get_channel(channel_id):
        return SimpleNamespace(id=channel_id, type='public')

    async def get_message(_message_id):
        return None

    async def noop(*_args, **_kwargs):
        return None

    monkeypatch.setattr(main.Channels, 'get_channel_by_id', get_channel)
    monkeypatch.setattr(main.Messages, 'get_message_by_id', get_message)
    monkeypatch.setattr(subagents, 'process_pending_internal_messages', noop)

    form_data = _base_form_data(
        'primary-model',
        [
            {'model_id': 'primary-model', 'message_id': 'm1'},
            {'model_id': 'sibling-model', 'message_id': 'm2'},
        ],
        chat_id='channel:ch1',
    )
    _run_chat_completion(request, user, form_data)

    assert captured['m1']['params']['tool_approval_mode'] == 'full'
    assert captured['m2']['params']['tool_approval_mode'] == 'full'
    assert 'chat.tool_permissions.enable' not in seen_keys


def test_single_model_fanout_fallback_does_not_rewrite_message_ids(monkeypatch):
    models_map = {
        'custom-model': {'id': 'custom-model', 'owned_by': 'openai', 'info': {}, 'preset': True},
        'fallback-model': {'id': 'fallback-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'custom-model': _EntryModelInfo(
            {'system': 'custom policy', 'compact_token_threshold': 4321}, base_model_id='missing-base'
        ),
        'fallback-model': _EntryModelInfo({'system': 'fallback policy'}),
    }
    captured, request, user, seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    columns = [{'model_id': 'custom-model', 'message_id': 'm1'}]

    _run_chat_completion(
        request,
        user,
        _base_form_data('custom-model', columns),
    )

    primary = captured['m1']
    assert primary['model'] == 'fallback-model'
    assert primary['ctx_model_id'] == 'fallback-model'
    assert primary['system_prompt'] == 'custom policy'
    assert primary['params']['compact_token_threshold'] == 4321
    assert [(column['model_id'], column['message_id']) for column in columns] == [('custom-model', 'm1')]


def test_new_router_chat_answers_and_titles_with_the_selected_model(monkeypatch):
    models_map = {
        'router-model': {'id': 'router-model', 'owned_by': 'router', 'info': {}},
        'target-model': {'id': 'target-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'router-model': _EntryModelInfo({'system': 'router policy'}),
        'target-model': _EntryModelInfo({'system': 'target policy'}),
    }
    captured, request, user, _seen_keys = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map
    titled = []
    title_done = asyncio.Event()

    async def resolve_router_model(_request, _model_id, _form_data, _user):
        return 'target-model', None

    async def generate_title(ctx):
        titled.append((ctx['form_data']['model'], ctx['tasks']))
        title_done.set()

    async def no_emitter(_metadata):
        return None, None

    async def insert_new_chat(chat_id, *_args, **_kwargs):
        return SimpleNamespace(id=chat_id)

    monkeypatch.setattr(main.Chats, 'insert_new_chat', insert_new_chat)
    monkeypatch.setattr(middleware, 'resolve_router_model', resolve_router_model)
    monkeypatch.setattr(main, 'build_chat_response_context', middleware.build_chat_response_context)
    monkeypatch.setattr(main, 'background_tasks_handler', generate_title)
    monkeypatch.setattr(middleware, 'get_event_emitter_and_caller', no_emitter)

    async def run():
        await main.chat_completion(
            request,
            _base_form_data(
                'router-model',
                [{'model_id': 'router-model', 'message_id': 'm1'}],
                chat_id=None,
                parent_id=None,
                user_message={'id': 'u1', 'role': 'user', 'content': 'hi'},
                background_tasks={'title_generation': True},
            ),
            user,
        )
        await asyncio.wait_for(title_done.wait(), 5)

    asyncio.run(run())

    assert captured['m1']['model'] == 'target-model'
    assert captured['m1']['system_prompt'] == 'target policy'
    assert titled == [('target-model', {'title_generation': True})]


@pytest.mark.parametrize(
    'marker_key',
    [
        compaction.CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY,
        compaction.CONTEXT_COMPACTION_PREFIX_MARKER_KEY,
    ],
)
def test_generate_chat_completion_strips_markers_without_mutating_canonical_body(monkeypatch, marker_key):
    models_map = {
        'primary-model': {'id': 'primary-model', 'owned_by': 'openai', 'info': {}},
    }
    model_infos = {
        'primary-model': _EntryModelInfo({'function_calling': 'native', 'stream_response': True}),
    }
    original_build = main.build_chat_response_context
    captured, request, user, _seen = _install_provider_sink_harness(monkeypatch, model_infos)
    request.app.state.MODELS = models_map

    async def build_ctx(request, form_data, user, model, metadata, *args, **kwargs):
        ctx = await original_build(request, form_data, user, model, metadata, *args, **kwargs)
        captured['ctx'] = ctx
        return ctx

    monkeypatch.setattr(main, 'build_chat_response_context', build_ctx)

    marked = {'role': 'user', 'content': 'please summarize', marker_key: True}
    form_data = _base_form_data(
        'primary-model',
        [{'model_id': 'primary-model', 'message_id': 'm1'}],
        messages=[marked],
    )

    _run_chat_completion(request, user, form_data)

    assert 'm1' in captured
    sink_messages = captured['m1']['messages']
    assert sink_messages
    assert all(marker_key not in message for message in sink_messages)
    assert any(
        message.get('role') == 'user' and message.get('content') == 'please summarize' for message in sink_messages
    )

    canonical = captured['ctx']['compaction_state']['canonical_body']['messages']
    assert any(message.get(marker_key) is True for message in canonical)


# Task token-limit tests assert on the FINAL wire payload (after provider
# conversion); only config/model-fetch/HTTP boundaries may be stubbed.

_TASK_LIMIT_KINDS = ['title', 'emoji', 'summary']

_TASK_LIMIT_FIELDS = ('max_tokens', 'max_completion_tokens', 'max_output_tokens')


class _WireResponse:
    status = 200
    headers = {'Content-Type': 'application/json'}

    def __init__(self, api_type):
        self._api_type = api_type

    async def json(self, **_kwargs):
        if self._api_type == 'responses':
            return {
                'id': 'resp-wire',
                'status': 'completed',
                'output': [
                    {
                        'type': 'message',
                        'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': 'ok'}],
                    }
                ],
            }
        return {'choices': [{'message': {'role': 'assistant', 'content': 'ok'}, 'finish_reason': 'stop'}]}


class _WireSession:
    def __init__(self, captured, api_type):
        self._captured = captured
        self._api_type = api_type

    async def request(self, **kwargs):
        self._captured.append(json.loads(kwargs['data']))
        return _WireResponse(self._api_type)


class _WireSink:
    """Provider-side boundary stubs capturing the final serialized payloads."""

    def __init__(self, *, values, model_params=None, api_type='chat'):
        self.values = values
        self.model_params = copy.deepcopy(model_params or {})
        self.api_type = api_type
        self.captured = []

    async def get_config(self, key, default=None):
        if key in self.values:
            return copy.deepcopy(self.values[key])
        if key.endswith('.enable'):
            return True
        if key.endswith('.prompt_template'):
            return ''
        return default

    async def get_many(self, *keys):
        return {key: await self.get_config(key) for key in keys}

    async def get_model(self, _model_id):
        return SimpleNamespace(base_model_id=None, params=models_model.ModelParams(**self.model_params))

    async def check_access(self, *_args, **_kwargs):
        return None

    async def connection(self, *_args):
        return 'https://api.openai.com/v1', 'wire-placeholder', {'api_type': self.api_type}

    async def headers(self, *_args, **_kwargs):
        return {}, None

    async def ollama_url(self, *_args, **_kwargs):
        return 'http://localhost:11434', 0

    async def session(self):
        return _WireSession(self.captured, self.api_type)

    async def cleanup(self, *_args):
        return None

    async def ollama_send_request(self, _url, _method='POST', *, payload=None, **_kwargs):
        self.captured.append(json.loads(payload))
        return {'model': 'wire-model', 'message': {'role': 'assistant', 'content': 'ok'}, 'done': True}


def _install_task_wire_harness(monkeypatch, *, model_params=None, task_params=None, api_type='chat'):
    sink = _WireSink(
        values={'system_model.params': copy.deepcopy(task_params or {})},
        model_params=model_params,
        api_type=api_type,
    )

    monkeypatch.setattr(config_model.Config, 'get', staticmethod(sink.get_config))
    monkeypatch.setattr(config_model.Config, 'get_many', staticmethod(sink.get_many))
    monkeypatch.setattr(models_model.Models, 'get_model_by_id', staticmethod(sink.get_model))
    monkeypatch.setattr(system_model_router, 'process_pipeline_inlet_filter', _task_pipeline_passthrough)
    monkeypatch.setattr(openai_router, 'check_model_access', sink.check_access)
    monkeypatch.setattr(openai_router, 'get_openai_connection', sink.connection)
    monkeypatch.setattr(openai_router, 'get_headers_and_cookies', sink.headers)
    monkeypatch.setattr(openai_router, 'get_session', sink.session)
    monkeypatch.setattr(openai_router, 'cleanup_response', sink.cleanup)
    monkeypatch.setattr(ollama_router, 'check_model_access', sink.check_access)
    monkeypatch.setattr(ollama_router, 'get_ollama_url', sink.ollama_url)
    monkeypatch.setattr(ollama_router, 'send_request', sink.ollama_send_request)
    return sink.captured


async def _task_pipeline_passthrough(_request, payload, *_args):
    return payload


def _task_wire_request(model_id, model_params, *, owned_by='openai'):
    model = {
        'id': model_id,
        'owned_by': owned_by,
        'info': {'params': copy.deepcopy(model_params or {})},
    }
    state = {'metadata': {}}
    return Request(
        {
            'type': 'http',
            'app': SimpleNamespace(
                state=SimpleNamespace(
                    MODELS={model_id: model},
                    OPENAI_MODELS={model_id: {'urlIdx': 0}},
                )
            ),
            'state': state,
        }
    )


def _task_wire_user():
    return SimpleNamespace(id='wire-1', role='admin', email='wire@test', name='wire')


def _wire_token_limits(payload):
    return {key: payload[key] for key in _TASK_LIMIT_FIELDS if key in payload}


def _ollama_token_limits(payload):
    options = payload.get('options') or {}
    limits = {}
    if 'num_predict' in payload:
        limits['num_predict'] = payload['num_predict']
    if 'num_predict' in options:
        limits['options.num_predict'] = options['num_predict']
    return limits


def _summary_models(request):
    return dict(request.app.state.MODELS.items())


def _run_task_generation(kind, request, user, model_id):
    messages = [{'role': 'user', 'content': 'Please describe the result.'}]
    if kind == 'normal_chat':
        return asyncio.run(
            chat.generate_chat_completion(request, {'model': model_id, 'messages': messages, 'stream': False}, user)
        )
    if kind == 'summary':
        summary = asyncio.run(
            compaction._generate_summary(request, user, model_id, _summary_models(request), messages, [], None, '')
        )
        assert summary == 'ok'
        return summary
    body = {'model': model_id, 'messages': messages, 'prompt': 'Please describe the result.'}
    fn = {
        'title': system_model_router.generate_title,
        'emoji': system_model_router.generate_emoji,
        'follow_up': system_model_router.generate_follow_ups,
    }[kind]
    result = asyncio.run(fn(request, body, user))
    assert not hasattr(result, 'status_code'), (kind, getattr(result, 'body', None))
    return result


@pytest.mark.parametrize('kind', _TASK_LIMIT_KINDS)
def test_task_generation_without_token_limits_sends_none(monkeypatch, kind):
    captured = _install_task_wire_harness(monkeypatch)
    request = _task_wire_request('gpt-4.1', {})

    _run_task_generation(kind, request, _task_wire_user(), 'gpt-4.1')

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == {}


@pytest.mark.parametrize('task_params', [{'temperature': 0.2}, {'max_tokens': None}, {'max_tokens': ''}])
@pytest.mark.parametrize('kind', ['title', 'summary'])
def test_task_generation_empty_task_params_add_no_limit(monkeypatch, kind, task_params):
    captured = _install_task_wire_harness(monkeypatch, task_params=task_params)
    request = _task_wire_request('gpt-4.1', {})

    _run_task_generation(kind, request, _task_wire_user(), 'gpt-4.1')

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == {}


@pytest.mark.parametrize('max_tokens', [32768, 65536, 131072])
@pytest.mark.parametrize('kind', _TASK_LIMIT_KINDS)
def test_task_generation_preserves_explicit_task_token_limits(monkeypatch, kind, max_tokens):
    captured = _install_task_wire_harness(monkeypatch, task_params={'max_tokens': max_tokens})
    request = _task_wire_request('gpt-4.1', {})

    _run_task_generation(kind, request, _task_wire_user(), 'gpt-4.1')

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == {'max_tokens': max_tokens}


@pytest.mark.parametrize(
    'model_max_tokens, expected',
    [(None, {}), (8192, {'max_tokens': 8192})],
)
@pytest.mark.parametrize('kind', ['title', 'summary'])
def test_task_generation_inherits_explicit_model_max_tokens(monkeypatch, kind, model_max_tokens, expected):
    model_params = {} if model_max_tokens is None else {'max_tokens': model_max_tokens}
    captured = _install_task_wire_harness(monkeypatch, model_params=model_params)
    request = _task_wire_request('gpt-4.1', model_params)

    _run_task_generation(kind, request, _task_wire_user(), 'gpt-4.1')

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == expected


@pytest.mark.parametrize(
    'reason, expected', [(None, 'tool_calls'), ('max_output_tokens', 'length'), ('content_filter', 'content_filter')]
)
def test_responses_tool_calls_keep_incomplete_finish_reason(reason, expected):
    result = openai_router.convert_responses_result(
        {
            'status': 'incomplete' if reason else 'completed',
            **({'incomplete_details': {'reason': reason}} if reason else {}),
            'output': [{'type': 'function_call', 'call_id': 'call', 'name': 'lookup', 'arguments': {'q': 'x'}}],
        }
    )
    choice = result['choices'][0]
    assert choice['finish_reason'] == expected
    function = choice['message']['tool_calls'][0]['function']
    assert function['name'] == 'lookup'
    assert json.loads(function['arguments']) == {'q': 'x'}


def test_responses_payload_keeps_every_system_message():
    payload = openai_router.convert_to_responses_payload(
        {
            'model': 'gpt',
            'messages': [
                {'role': 'system', 'content': 'primary'},
                {'role': 'system', 'content': 'second'},
                {'role': 'user', 'content': 'old'},
                {'role': 'system', 'content': 'turn note'},
                {'role': 'user', 'content': 'hi'},
            ],
        }
    )
    assert 'instructions' not in payload
    assert [(item['role'], item['content'][0]['text']) for item in payload['input']] == [
        ('developer', 'primary'),
        ('developer', 'second'),
        ('user', 'old'),
        ('developer', 'turn note'),
        ('user', 'hi'),
    ]


@pytest.mark.parametrize('saved', [False, True])
def test_continue_context_keeps_temporary_output_and_approved_results(monkeypatch, saved):
    real_build = main.build_chat_response_context
    captured, request, user, _ = _install_provider_sink_harness(monkeypatch, {'model': _EntryModelInfo({})})
    request.app.state.MODELS = {'model': {'id': 'model', 'owned_by': 'openai', 'info': {}}}
    original = {
        'id': 'm1',
        'parentId': 'u1',
        'role': 'assistant',
        'content': 'OLD',
        'output': [
            {'type': 'message', 'id': 'old', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'OLD'}]}
        ],
    }
    if saved:
        original['output'].append(
            {
                'type': 'function_call',
                'call_id': 'call',
                'name': 'lookup',
                'arguments': '{}',
                'status': 'queued',
                'approved': True,
            }
        )
    stored = copy.deepcopy(original)

    async def noop(*args, **kwargs):
        return None

    async def get_message(*args, **kwargs):
        return copy.deepcopy(stored)

    async def save(_chat_id, _message_id, update, **kwargs):
        stored.update(copy.deepcopy(update))
        return stored

    async def execute(*args, **kwargs):
        return {}, 'RESULT', None, None

    @contextlib.asynccontextmanager
    async def edit_output(*args, **kwargs):
        yield stored

    async def get_chat(*args, **kwargs):
        return SimpleNamespace(id='saved', user_id=user.id, chat={}, variables=None, meta={})

    async def allow_chat(*args, **kwargs):
        return True

    async def load_history(*args, **kwargs):
        return [{'id': 'u1', 'role': 'user', 'content': 'start'}]

    async def build(*args, **kwargs):
        ctx = await real_build(*args, **kwargs)
        captured['ctx'] = ctx
        return ctx

    for name in (
        'is_chat_owner',
        'update_chat_by_id',
        'update_chat_variables_by_id',
        'get_chat_by_id',
        'get_chat_folder_id',
    ):
        monkeypatch.setattr(main.Chats, name, noop)
    monkeypatch.setattr(main.Chats, 'get_message_by_id_and_message_id', get_message)
    monkeypatch.setattr(main.Chats, 'upsert_message_to_chat_by_id_and_message_id', save)
    monkeypatch.setattr(main.Chats, 'edit_message_output', edit_output)
    monkeypatch.setattr(main.Chats, 'get_chat_metadata_by_id', get_chat)
    monkeypatch.setattr(main.Chats, 'has_chat_access', allow_chat)
    monkeypatch.setattr(middleware, 'execute_tool_call', execute)
    monkeypatch.setattr(middleware, 'load_messages_from_db', load_history)
    monkeypatch.setattr(main, 'build_chat_response_context', build)
    monkeypatch.setattr(middleware, 'get_event_emitter', noop)
    monkeypatch.setattr(middleware, 'get_event_call', noop)
    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'model',
            [{'model_id': 'model', 'message_id': 'm1'}],
            chat_id='saved' if saved else 'local:sess-1',
            assistant_message_id='m1',
            messages=[{'role': 'user', 'content': 'start'}, original],
        ),
    )
    preserved = captured['ctx']['assistant_message']['output']
    assert preserved[0] == original['output'][0]
    assert all('output' not in message for message in captured['m1']['messages'])
    results = [item for item in preserved if item['type'] == 'function_call_output']
    assert len(results) == int(saved)
    if saved:
        assert results[0]['output'][0]['text'] == 'RESULT'


@pytest.mark.parametrize('kind', _TASK_LIMIT_KINDS)
@pytest.mark.parametrize(
    'field, model_id, api_type, wire_key',
    [
        ('max_completion_tokens', 'gpt-5', 'chat', 'max_completion_tokens'),
        ('max_output_tokens', 'gpt-4.1', 'responses', 'max_output_tokens'),
    ],
)
def test_task_generation_native_limit_fields_not_overwritten(monkeypatch, kind, field, model_id, api_type, wire_key):
    model_params = {'custom_params': {field: 65536}}
    captured = _install_task_wire_harness(monkeypatch, model_params=model_params, api_type=api_type)
    request = _task_wire_request(model_id, model_params)

    _run_task_generation(kind, request, _task_wire_user(), model_id)

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == {wire_key: 65536}


@pytest.mark.parametrize('kind', _TASK_LIMIT_KINDS)
def test_ollama_task_generation_unset_adds_no_num_predict(monkeypatch, kind):
    captured = _install_task_wire_harness(monkeypatch)
    request = _task_wire_request('llama3.1', {}, owned_by='ollama')

    _run_task_generation(kind, request, _task_wire_user(), 'llama3.1')

    assert len(captured) == 1
    assert _ollama_token_limits(captured[0]) == {}
    assert _wire_token_limits(captured[0]) == {}


@pytest.mark.parametrize('kind', _TASK_LIMIT_KINDS)
def test_ollama_task_generation_explicit_limit_maps_to_num_predict(monkeypatch, kind):
    captured = _install_task_wire_harness(monkeypatch, task_params={'max_tokens': 65536})
    request = _task_wire_request('llama3.1', {}, owned_by='ollama')

    _run_task_generation(kind, request, _task_wire_user(), 'llama3.1')

    assert len(captured) == 1
    assert _ollama_token_limits(captured[0]) == {'options.num_predict': 65536}


@pytest.mark.parametrize(
    ('kind', 'expected'),
    [('normal_chat', ['MODEL SYSTEM']), ('title', ['MODEL SYSTEM']), ('summary', [])],
)
def test_ollama_model_system_prompt_reaches_the_wire_once(monkeypatch, kind, expected):
    model_params = {'system': 'MODEL SYSTEM'}
    captured = _install_task_wire_harness(monkeypatch, model_params=model_params)
    request = _task_wire_request('llama3.1', model_params, owned_by='ollama')

    _run_task_generation(kind, request, _task_wire_user(), 'llama3.1')

    assert len(captured) == 1
    assert [m['content'] for m in captured[0]['messages'] if m['role'] == 'system'] == expected


@pytest.mark.parametrize('owned_by', ['openai', 'ollama'])
def test_main_chat_sends_the_model_system_prompt_once(monkeypatch, owned_by):
    model_params = {'system': 'MODEL SYSTEM'}
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch, model_params=model_params)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, {'wire-model': _EntryModelInfo(model_params)}, {'openai.enable': True, 'ollama.enable': True}
    )
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send_to_openai)
    request.app.state.MODELS = {
        'wire-model': {'id': 'wire-model', 'owned_by': owned_by, 'info': {'params': copy.deepcopy(model_params)}}
    }
    request.app.state.OPENAI_MODELS = {'wire-model': {'urlIdx': 0}}

    _run_chat_completion(
        request,
        user,
        _base_form_data('wire-model', [{'model_id': 'wire-model', 'message_id': 'm1'}], stream=False),
    )

    assert len(wire) == 1
    assert [message['content'] for message in wire[0]['messages'] if message['role'] == 'system'] == ['MODEL SYSTEM']


@pytest.mark.parametrize('texts', [['A', 'B'], ['A', '', 'B'], ['A', '  \n', 'B']])
@pytest.mark.parametrize(('model_params', 'expected'), [({}, 'A\nB'), ({'system': 'MODEL'}, 'MODEL\nA\nB')])
def test_main_chat_sends_every_text_block_of_a_split_system_message(monkeypatch, texts, model_params, expected):
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch, model_params=model_params)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, {'wire-model': _EntryModelInfo(model_params)}, {'openai.enable': True}
    )
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send_to_openai)
    request.app.state.MODELS = {
        'wire-model': {'id': 'wire-model', 'owned_by': 'openai', 'info': {'params': copy.deepcopy(model_params)}}
    }
    request.app.state.OPENAI_MODELS = {'wire-model': {'urlIdx': 0}}
    system = {'role': 'system', 'content': [{'type': 'text', 'text': text} for text in texts]}

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'wire-model',
            [{'model_id': 'wire-model', 'message_id': 'm1'}],
            stream=False,
            messages=[system, {'role': 'user', 'content': 'hi'}],
        ),
    )

    assert [message['content'] for message in wire[0]['messages'] if message['role'] == 'system'] == [expected]


_CACHE_MARK = {'type': 'ephemeral'}
_HOUR_MARK = {'type': 'ephemeral', 'ttl': '1h'}
_MARKED_BLOCKS = [{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': 'B', 'cache_control': _CACHE_MARK}]


@pytest.mark.parametrize('api_type', ['chat', 'responses'])
@pytest.mark.parametrize(
    ('system', 'model_params', 'expected'),
    [
        ({'role': 'system', 'content': _MARKED_BLOCKS}, {}, _MARKED_BLOCKS),
        (
            {'role': 'system', 'content': _MARKED_BLOCKS},
            {'system': 'MODEL'},
            [{'type': 'text', 'text': 'MODEL\nA'}, {'type': 'text', 'text': 'B', 'cache_control': _CACHE_MARK}],
        ),
        (
            {'role': 'system', 'content': 'RULES', 'cache_control': _CACHE_MARK},
            {'system': 'MODEL'},
            [{'type': 'text', 'text': 'MODEL\nRULES', 'cache_control': _CACHE_MARK}],
        ),
        ({'role': 'system', 'content': _MARKED_BLOCKS, 'cache_control': _HOUR_MARK}, {}, _MARKED_BLOCKS),
    ],
)
def test_main_chat_keeps_cache_marked_system_blocks_after_the_model_prompt(
    monkeypatch, api_type, system, model_params, expected
):
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch, model_params=model_params, api_type=api_type)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, {'wire-model': _EntryModelInfo(model_params)}, {'openai.enable': True}
    )

    async def gateway(*_args):
        return 'https://gateway.example/v1', 'wire-placeholder', {'api_type': api_type}

    monkeypatch.setattr(openai_router, 'get_openai_connection', gateway)
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send_to_openai)
    request.app.state.MODELS = {
        'wire-model': {'id': 'wire-model', 'owned_by': 'openai', 'info': {'params': copy.deepcopy(model_params)}}
    }
    request.app.state.OPENAI_MODELS = {'wire-model': {'urlIdx': 0}}
    later = {'role': 'system', 'content': 'LATER', 'cache_control': _HOUR_MARK}
    sent_system = copy.deepcopy(system)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'wire-model',
            [{'model_id': 'wire-model', 'message_id': 'm1'}],
            stream=False,
            messages=[sent_system, {'role': 'user', 'content': 'hi'}, copy.deepcopy(later)],
        ),
    )

    assert sent_system == system
    if api_type == 'chat':
        assert [message['role'] for message in wire[0]['messages']] == ['system', 'user', 'system']
        assert [message for message in wire[0]['messages'] if message['role'] == 'system'] == [
            {'role': 'system', 'content': expected},
            later,
        ]
    else:
        assert [item.get('role') for item in wire[0]['input']] == ['developer', 'user', 'developer']
        assert [item for item in wire[0]['input'] if item.get('role') == 'developer'] == [
            {
                'type': 'message',
                'role': 'developer',
                'content': [{**block, 'type': 'input_text'} for block in expected],
            },
            {
                'type': 'message',
                'role': 'developer',
                'content': [{'type': 'input_text', 'text': 'LATER'}],
                'cache_control': _HOUR_MARK,
            },
        ]


@pytest.mark.parametrize(
    ('blocks', 'model_params', 'expected'),
    [
        ([{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': ''}], {}, 'A\n\nR'),
        ([{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': ''}], {'system': 'MODEL'}, 'MODEL\nA\n\nR'),
        ([{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': ''}, {'type': 'text', 'text': 'B'}], {}, 'A\nB\nR'),
        (
            [{'type': 'text', 'text': ' '}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}}],
            {},
            ' \nR',
        ),
        (
            [{'type': 'text', 'text': ' '}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA'}}],
            {'system': 'MODEL'},
            'MODEL\n \nR',
        ),
    ],
)
def test_main_chat_adds_retrieved_context_to_the_system_blocks_before_joining_them(
    monkeypatch, blocks, model_params, expected
):
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch, model_params=model_params)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch, {'wire-model': _EntryModelInfo(model_params)}, {'openai.enable': True}
    )
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send_to_openai)
    request.app.state.MODELS = {
        'wire-model': {'id': 'wire-model', 'owned_by': 'openai', 'info': {'params': copy.deepcopy(model_params)}}
    }
    request.app.state.OPENAI_MODELS = {'wire-model': {'urlIdx': 0}}

    async def retrieve(_request, form_data, *_args):
        return form_data, {'sources': [{'source': {'id': 'doc', 'name': 'doc'}, 'document': ['x'], 'metadata': [{}]}]}

    async def rag(_template, _context, _query):
        return 'R'

    monkeypatch.setattr(middleware, 'is_file_context_enabled', lambda *_args: True)
    monkeypatch.setattr(middleware, 'chat_completion_files_handler', retrieve)
    monkeypatch.setattr(middleware, 'get_source_context', lambda *_args, **_kwargs: 'CONTEXT')
    monkeypatch.setattr(middleware, 'rag_template', rag)
    monkeypatch.setattr(middleware, 'RETRIEVAL_SYSTEM_CONTEXT', True)

    _run_chat_completion(
        request,
        user,
        _base_form_data(
            'wire-model',
            [{'model_id': 'wire-model', 'message_id': 'm1'}],
            stream=False,
            messages=[{'role': 'system', 'content': copy.deepcopy(blocks)}, {'role': 'user', 'content': 'hi'}],
        ),
    )

    assert [message['content'] for message in wire[0]['messages'] if message['role'] == 'system'] == [expected]


@pytest.mark.parametrize(
    ('owned_by', 'model_params', 'chat_system', 'expected'),
    [
        ('openai', {}, 'CHAT', ['CHAT']),
        ('openai', {}, None, []),
        ('ollama', {}, 'CHAT', ['CHAT']),
        ('ollama', {}, None, []),
        ('openai', {'system': 'MODEL SYSTEM'}, 'CHAT', ['MODEL SYSTEM\nCHAT']),
    ],
)
def test_main_chat_never_sends_the_default_params_system(monkeypatch, owned_by, model_params, chat_system, expected):
    send_to_openai = chat.generate_openai_chat_completion
    wire = _install_task_wire_harness(monkeypatch, model_params=model_params)
    _captured, request, user, _seen_keys = _install_provider_sink_harness(
        monkeypatch,
        {'wire-model': _EntryModelInfo(model_params)},
        {'openai.enable': True, 'ollama.enable': True, 'models.default_params': {'system': 'GLOBAL'}},
    )
    monkeypatch.setattr(chat, 'generate_openai_chat_completion', send_to_openai)
    request.app.state.MODELS = {
        'wire-model': {'id': 'wire-model', 'owned_by': owned_by, 'info': {'params': copy.deepcopy(model_params)}}
    }
    request.app.state.OPENAI_MODELS = {'wire-model': {'urlIdx': 0}}
    extra = {}
    if chat_system:
        extra = {
            'params': {'system': chat_system},
            'messages': [{'role': 'system', 'content': chat_system}, {'role': 'user', 'content': 'hi'}],
        }

    _run_chat_completion(
        request,
        user,
        _base_form_data('wire-model', [{'model_id': 'wire-model', 'message_id': 'm1'}], stream=False, **extra),
    )

    assert len(wire) == 1
    assert [message['content'] for message in wire[0]['messages'] if message['role'] == 'system'] == expected


@pytest.mark.parametrize('kind', ['normal_chat', 'follow_up'])
def test_unchanged_generation_paths_gain_no_fixed_limit(monkeypatch, kind):
    captured = _install_task_wire_harness(monkeypatch)
    request = _task_wire_request('gpt-4.1', {})

    _run_task_generation(kind, request, _task_wire_user(), 'gpt-4.1')

    assert len(captured) == 1
    assert _wire_token_limits(captured[0]) == {}
