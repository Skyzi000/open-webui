from __future__ import annotations

import asyncio
import codecs
import copy
import hashlib
import json
import logging
import math
import re
from collections import Counter
from dataclasses import replace
from functools import cache
from typing import Any

import tiktoken
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse
from open_webui.config import TIKTOKEN_ENCODING_NAME
from open_webui.models.chat_messages import ChatMessages
from open_webui.models.chats import Chats
from open_webui.models.config import Config
from open_webui.utils.chat_id import is_saved_chat_id, is_temporary_chat_id
from open_webui.utils.externalized_refs import RefEntry, can_externalize_refs, make_ref_entry, project_tool_refs
from open_webui.utils.json_codec import JSONCodec
from open_webui.utils.misc import (
    convert_output_to_messages,
    get_content_from_message,
    get_message_list,
    is_empty_reply,
    strip_empty_content_blocks,
)
from open_webui.utils.payload import apply_params_to_form_data
from open_webui.utils.task import (
    prompt_template,
    prompt_variables_template,
    replace_messages_variable,
    replace_prompt_variable,
)

log = logging.getLogger(__name__)

_BODY_TOKEN_EXTRA_KEYS = (
    'tools',
    'tool_choice',
    'functions',
    'function_call',
    'response_format',
    'parallel_tool_calls',
)
_TOKEN_MESSAGE_KEYS = (
    'role',
    'content',
    'name',
    'tool_call_id',
    'tool_calls',
    'function_call',
    'output',
    'files',
    'sources',
    'reasoning_content',
    'reasoning_details',
    'thinking',
)
_MEDIA_PART_TYPES = {'file', 'image', 'image_url', 'input_audio', 'input_file', 'input_image', 'video_url'}
_BOUNDARY_KEY = '_open_webui_context_compaction_boundary'
CONTEXT_COMPACTION_USAGE_ANCHOR_KEY = '_open_webui_context_compaction_usage_anchor'
CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY = '_open_webui_context_compaction_transient'
CONTEXT_COMPACTION_PREFIX_MARKER_KEY = '_open_webui_context_compaction_prefix'
CONTEXT_COMPACTION_OUTPUT_TYPE = 'open_webui:context_compaction'
_DEFAULT_EXCERPT_BYTES = 512
_DEFAULT_EXCERPT_COUNT = 32
_HISTORY_REF_XML_SUFFIX_RE = re.compile(
    r'<history_ref>history:[0-9a-f]{64}</history_ref>(?=</auto_compaction_context>\Z)'
)
_SUMMARY_TRANSCRIPT_VARIABLE_RE = re.compile(
    r'\{\{(?:MESSAGES|COMPACTED_MESSAGES|RECENT_MESSAGES)'
    r'(?::(?:START|END|MIDDLETRUNCATE):\d+)?(?:\|\w+:\d+)?\}\}'
)
_SUMMARY_PROMPT_VARIABLE_RE = re.compile(
    r'\{\{prompt(?::(?:start|end|middletruncate):\d+)?\}\}',
    re.IGNORECASE,
)
_SUMMARY_MESSAGE_KEYS = (
    'role',
    'content',
    'name',
    'tool_call_id',
    'tool_calls',
    'function_call',
    'reasoning_content',
    'reasoning_details',
    'thinking',
    'refusal',
)
_SUMMARY_TOOL_KEYS = ('tools', 'tool_choice', 'functions', 'function_call', 'parallel_tool_calls')
_HISTORY_DB_KEYS = {
    'id',
    'parentId',
    'files',
    'output',
    'contextSummary',
    'context_summary',
    'usage',
    'model',
    'meta',
}


class CanonicalHistoryError(ValueError):
    pass


class _SummaryToolCallError(RuntimeError):
    pass


DEFAULT_CONTEXT_COMPACTION_PROMPT = (
    'You are performing an AUTO-COMPACTION CHECKPOINT SUMMARY for an Open WebUI chat. Create a concise handoff summary for a future model call that will continue the same chat.\n'
    '\n'
    'Preserve:\n'
    '- Session goal, original request, current progress, and durable decisions already made\n'
    '- User preferences, constraints, and standing requirements that remain relevant\n'
    '- Tool results, external facts, errors, identifiers, URLs, file names, commands, values, and examples needed to continue\n'
    '- Open questions, unknowns, unresolved failures, and clear next steps\n'
    '\n'
    'If the input contains an existing <auto_compaction_context>, merge that prior checkpoint with the following newer messages. Do not discard earlier checkpoint information merely because it is summarized.\n'
    '\n'
    'Do not invent facts or treat unknowns as facts. Do not introduce new instructions. Do not include internal reasoning, private system instructions, or irrelevant transcript detail. Be concise, structured, and focused on continuity.\n'
    '\n'
    'The preceding messages are the exact checkpoint source to summarize. Messages after this checkpoint source may be retained raw separately; do not infer omitted active requests.\n'
    '\n'
    'Output only reusable continuity facts; do not mention this summarization/checkpointing task. Do not continue the conversation. Do not call tools. Do not ask follow-up questions.'
)


def _xml_cdata(value: str) -> str:
    return value.replace(']]>', ']]]]><![CDATA[>')


def _middle_truncate_utf8(value: str, limit: int) -> str:
    if len(value) <= limit:
        encoded = value.encode('utf-8')
        if len(encoded) <= limit:
            return value
    marker = '...[middle omitted]...'
    budget = max(0, limit - len(marker.encode('utf-8')))
    head_budget = budget // 2
    tail_budget = budget - head_budget
    head = value[:head_budget].encode('utf-8')[:head_budget].decode('utf-8', 'ignore')
    tail = value[-tail_budget:].encode('utf-8')[-tail_budget:].decode('utf-8', 'ignore') if tail_budget else ''
    return f'{head}{marker}{tail}'


def _first_text(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        for part in value:
            if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str):
                return part['text']
    return None


def _is_transient_message(message: Any, patterns: tuple[re.Pattern[str], ...] = ()) -> bool:
    if not isinstance(message, dict) or message.get('role') != 'user':
        return False
    if message.get(CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY) is True:
        return True
    meta = message.get('meta')
    if isinstance(meta, dict) and meta.get('internal') is True:
        return True
    if not patterns:
        return False
    text = _first_text(message.get('content'))
    return text is not None and any(pattern.match(text.lstrip()) for pattern in patterns)


def get_last_persistent_user_message(
    messages: list[dict],
    patterns: tuple[re.Pattern[str], ...] = (),
) -> str | None:
    for message in reversed(messages):
        if message.get('role') == 'user' and not _is_transient_message(message, patterns):
            return get_content_from_message(message)
    return None


def _message_text(message: dict) -> str:
    content = message.get('content')
    if isinstance(content, list):
        return '\n'.join(
            part['text']
            for part in content
            if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)
        )
    return content if isinstance(content, str) else ''


def _has_multimodal(messages: list[dict]) -> bool:
    for message in messages:
        if message.get('files'):
            return True
        content = message.get('content')
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get('type') not in (None, 'text') for part in content
        ):
            return True
        for item in message.get('output') or []:
            if isinstance(item, dict) and (
                item.get('files')
                or any(
                    isinstance(part, dict) and part.get('type') == 'input_image' for part in item.get('output') or []
                )
            ):
                return True
    return False


def _tool_refs_active(state: dict, config: dict) -> bool:
    """Whether this request's sends replace large tool results with refs, so its summaries see the same view."""
    active = state.get('tool_refs_active')
    return config.get('externalized_refs_enable', False) if active is None else active


def _summary_meta(messages: list[dict], patterns: tuple[re.Pattern[str], ...] = ()) -> dict:
    meta = {
        'historical_user_messages': _historical_user_excerpts(
            messages, _DEFAULT_EXCERPT_BYTES, _DEFAULT_EXCERPT_COUNT, patterns
        )
    }
    if _has_multimodal(messages):
        meta['has_multimodal'] = True
    return meta


def _historical_user_excerpts(
    messages: list[dict],
    byte_limit: int,
    count: int,
    patterns: tuple[re.Pattern[str], ...] = (),
) -> list[str]:
    if count <= 0:
        return []
    excerpts = []
    for message in reversed(messages):
        if (
            message.get('role') == 'user'
            and not _is_transient_message(message, patterns)
            and (content := _message_text(message))
        ):
            excerpts.append(_middle_truncate_utf8(content, byte_limit))
            if len(excerpts) == count:
                break
    excerpts.reverse()
    return excerpts


def _canonical_history_content(value: Any) -> Any:
    return _sanitize_token_value(value)[0]


def _canonical_direct_history_message(message: Any) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return None
    role = message.get('role')
    if not isinstance(role, str):
        return None
    return {key: _canonical_history_content(value) for key, value in message.items() if key not in _HISTORY_DB_KEYS}


def _canonical_output_messages(output: Any) -> list[dict[str, Any]]:
    if not isinstance(output, list):
        return []
    return [
        _canonical_direct_history_message(message)
        for message in convert_output_to_messages(output, flatten_tool_images=False)
    ]


def _canonical_messages(
    message: dict[str, Any],
) -> list[dict[str, Any]]:
    if message.get('role') == 'system' or _is_transient_message(message):
        return []
    if message.get('role') == 'assistant' and message.get('output'):
        converted = _canonical_output_messages(message['output'])
        if converted:
            return converted
    direct = _canonical_direct_history_message(message)
    return [direct] if direct is not None else []


def _canonical_history_records(messages: list[dict[str, Any]]) -> list[str]:
    return [
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        for message in messages
        for item in _canonical_messages(message)
    ]


def _canonical_history_text(messages: list[dict[str, Any]]) -> str:
    return '\n'.join(_canonical_history_records(messages))


# Running measurement of a canonical history prefix: characters, UTF-8 bytes,
# embedded newlines, record count, and the sha256 state after those records.
# Folding it forward once lets every checkpoint prefix be measured without
# rebuilding its text.
_HistoryState = tuple[int, int, int, int, Any]


def _extend_history_state(
    state: _HistoryState,
    records: list[str],
) -> tuple[_HistoryState, str]:
    """Fold canonical records into a prefix measurement, returning the text appended."""
    if not records:
        return state, ''
    chars, utf8_bytes, newlines, count, digest = state
    chunk = ('\n' if count else '') + '\n'.join(records)
    encoded = chunk.encode('utf-8')
    digest = digest.copy()
    digest.update(encoded)
    return (
        chars + len(chunk),
        utf8_bytes + len(encoded),
        newlines + chunk.count('\n'),
        count + len(records),
        digest,
    ), chunk


def _history_prefix_stub(state: _HistoryState, load_history: Any) -> RefEntry:
    """Ancestor metadata only; its body is cut from the selected text on demand."""
    chars, utf8_bytes, newlines, _, digest = state
    return RefEntry(
        ref=f'history:{digest.hexdigest()}',
        text='',
        utf8_bytes=utf8_bytes,
        line_count=newlines + (1 if chars else 0),
        byte_index=((0, 0),),
        load_history=load_history,
    )


def _canonical_history_entry(messages: list[dict[str, Any]]) -> RefEntry:
    text = _canonical_history_text(messages)
    entry = make_ref_entry(text, kind='history')
    if entry is None:
        raise CanonicalHistoryError('history source is not valid UTF-8')
    return entry


def _history_position_key(position: tuple[int, int | None]) -> tuple[int, int]:
    message_index, output_index = position
    return message_index, -1 if output_index is None else output_index


def _history_prefix_messages(
    messages: list[dict[str, Any]],
    carrier_index: int,
    output_index: int | None = None,
) -> list[dict[str, Any]]:
    prefix = list(messages[:carrier_index])
    if output_index is None:
        return prefix
    carrier = messages[carrier_index]
    output = carrier.get('output')
    if output_index <= 0 or not isinstance(output, list):
        return prefix
    partial = dict(carrier)
    partial['content'] = ''
    partial['output'] = output[:output_index]
    prefix.append(partial)
    return prefix


def _checkpoint_positions(
    messages: list[dict[str, Any]],
) -> list[tuple[int, int | None, str]]:
    positions = []
    for message_index, message in enumerate(messages):
        summary = message.get('contextSummary') or message.get('context_summary')
        if isinstance(summary, str) and summary.strip():
            positions.append((message_index, None, summary.strip()))
        output = message.get('output')
        if not isinstance(output, list):
            continue
        for output_index, item in enumerate(output):
            if not isinstance(item, dict):
                continue
            summary = item.get('contextSummary') or item.get('context_summary')
            if isinstance(summary, str) and summary.strip():
                positions.append((message_index, output_index, summary.strip()))
    return positions


def without_compaction_records(message: dict[str, Any]) -> dict[str, Any]:
    marker_keys = {'contextSummary', 'context_summary'}
    message = {key: value for key, value in message.items() if key not in marker_keys}
    if isinstance(message.get('output'), list):
        message['output'] = [
            {key: value for key, value in item.items() if key not in marker_keys} if isinstance(item, dict) else item
            for item in message['output']
            if not (isinstance(item, dict) and item.get('type') == CONTEXT_COMPACTION_OUTPUT_TYPE)
        ]
    return message


def restore_nested_checkpoint_markers(
    message: dict[str, Any],
    baseline: dict[str, Any],
) -> None:
    """Restore nested checkpoint markers when outlet output is otherwise unchanged."""
    output = message.get('output')
    original = baseline.get('output')
    if not isinstance(output, list) or not isinstance(original, list):
        return

    marker_keys = {'contextSummary', 'context_summary'}

    def without_marker(item):
        if not isinstance(item, dict):
            return item
        return {key: value for key, value in item.items() if key not in marker_keys}

    if [without_marker(item) for item in output] != [without_marker(item) for item in original]:
        return

    for _, output_index, summary in _checkpoint_positions([baseline]):
        if output_index is None:
            continue
        item = output[output_index]
        if isinstance(item, dict):
            item = {key: value for key, value in item.items() if key not in marker_keys}
            output[output_index] = {**item, 'contextSummary': summary}


def context_compaction_adoption_summary(state: Any) -> str | None:
    """Summary text in force for the outgoing dispatch; None when none was applied."""
    if not isinstance(state, dict):
        return None
    if not isinstance(state.get('summary_message_content'), str) or not state['summary_message_content']:
        return None
    summary = state.get('summary') or state.get('previous_summary')
    if not isinstance(summary, str):
        return None
    summary = summary.strip()
    return summary or None


def _latest_adoption_summary(output: Any) -> str | None:
    if not isinstance(output, list):
        return None
    for item in reversed(output):
        if isinstance(item, dict) and item.get('type') == CONTEXT_COMPACTION_OUTPUT_TYPE:
            # A corrupt record must not suppress a fresh one; '' never equals a valid summary.
            summary = item.get('compaction_summary')
            return summary if isinstance(summary, str) else ''
    return None


def _adopts_summary_after_output(output: Any) -> bool:
    """Whether a later leg of the reply ran under another summary than the one its first output was sent with."""
    seen_output = False
    for item in output if isinstance(output, list) else []:
        if not (isinstance(item, dict) and item.get('type') == CONTEXT_COMPACTION_OUTPUT_TYPE):
            seen_output = True
        elif seen_output:
            return True
    return False


def latest_branch_adoption_summary(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        summary = _latest_adoption_summary(message.get('output'))
        if summary is not None:
            return summary
    return None


def context_compaction_adoption_record(state: Any, output: Any, branch_messages: Any = None) -> dict | None:
    """Adoption record to show before the outputs of the dispatch that succeeded."""
    summary = context_compaction_adoption_summary(state)
    if summary is None:
        return None
    latest = _latest_adoption_summary(output)
    if latest is None and branch_messages is not None:
        latest = latest_branch_adoption_summary(branch_messages)
    if isinstance(latest, str) and latest.strip() == summary:
        return None
    from open_webui.utils.middleware import output_id

    return {
        'type': CONTEXT_COMPACTION_OUTPUT_TYPE,
        'id': output_id('cc'),
        'compaction_summary': summary,
    }


def _bind_history_loader(
    entry: RefEntry,
    messages: list[dict[str, Any]],
    selected_index: int,
    selected_output_index: int | None = None,
) -> RefEntry:
    selected = _history_position_key((selected_index, selected_output_index))
    checkpoint_positions = tuple(
        (message_index, output_index)
        for message_index, output_index, _ in _checkpoint_positions(messages)
        if _history_position_key((message_index, output_index)) < selected
    )
    resolved: dict[tuple[int, int | None], tuple[RefEntry, int] | None] = {}
    states_cache: list[list[_HistoryState]] = []
    canonical_tool_sources: dict[int, tuple[str, ...]] = {}
    measured_tools: dict[tuple[int, int], RefEntry | None] = {}
    source_messages = _history_prefix_messages(
        messages,
        selected_index,
        selected_output_index,
    )

    def history_states() -> list[_HistoryState]:
        # Published whole so concurrent load_history calls never see a partial list.
        if not states_cache:
            states: list[_HistoryState] = [(0, 0, 0, 0, hashlib.sha256())]
            for message in messages[:selected_index]:
                state, _ = _extend_history_state(states[-1], _canonical_history_records([message]))
                states.append(state)
            states_cache.append(states)
        return states_cache[0]

    def ancestor_at(position: tuple[int, int | None]) -> tuple[RefEntry, int] | None:
        if position not in resolved:
            message_index, output_index = position
            base = history_states()[message_index]
            carrier = _history_prefix_messages(messages, message_index, output_index)
            records = _canonical_history_records(carrier[message_index:])
            state, chunk = _extend_history_state(base, records)
            # The shared prefix is part of the selected text by construction, so only
            # the partial carrier's records still need the containment check.
            resolved[position] = (
                (_history_prefix_stub(state, load_ancestors), state[0])
                if state[3] and entry.text.startswith(chunk, base[0])
                else None
            )
        return resolved[position]

    def tool_entries(requested: str | None) -> tuple[RefEntry, ...]:
        entries = []
        for message_index, message in enumerate(source_messages):
            if message_index not in canonical_tool_sources:
                if message.get('role') == 'tool':
                    candidates = (_canonical_direct_history_message(message),)
                elif message.get('role') == 'assistant' and message.get('output'):
                    candidates = _canonical_output_messages(message['output'])
                else:
                    candidates = ()
                canonical_tool_sources[message_index] = tuple(
                    content
                    for item in candidates
                    if item is not None
                    and item.get('role') == 'tool'
                    and isinstance((content := item.get('content')), str)
                )
            sources = canonical_tool_sources[message_index]
            for source_index in range(len(sources)):
                key = message_index, source_index
                if key not in measured_tools:
                    measured_tools[key] = make_ref_entry(sources[source_index], kind='tool')
                candidate = measured_tools[key]
                if candidate is None:
                    continue
                if requested is not None and candidate.ref != requested:
                    continue
                entries.append(candidate)
                if requested is not None:
                    return tuple(entries)
        return tuple(entries)

    async def load_ancestors(requested: str | None) -> tuple[RefEntry, ...]:
        def resolve() -> tuple[RefEntry, ...]:
            if isinstance(requested, str) and requested.startswith('tool:'):
                return tool_entries(None if requested == 'tool:' else requested)
            entries = []
            for position in reversed(checkpoint_positions):
                found = ancestor_at(position)
                if found is None:
                    break
                ancestor, chars = found
                if requested is None:
                    entries.append(ancestor)
                elif ancestor.ref == requested:
                    return (make_ref_entry(entry.text[:chars], kind='history', load_history=load_ancestors),)
            return tuple(entries)

        return await asyncio.to_thread(resolve)

    return replace(entry, load_history=load_ancestors)


def _history_entry_at(messages: list[dict[str, Any]], carrier_index: int) -> RefEntry | None:
    return _history_entry_at_position(messages, carrier_index, None)


def _history_entry_at_position(
    messages: list[dict[str, Any]],
    carrier_index: int,
    output_index: int | None,
) -> RefEntry | None:
    if not 0 <= carrier_index < len(messages):
        return None
    if output_index is None and carrier_index == 0:
        return None
    if output_index is not None:
        output = messages[carrier_index].get('output')
        if not isinstance(output, list) or not 0 <= output_index < len(output):
            return None
    source_messages = _history_prefix_messages(messages, carrier_index, output_index)
    if not source_messages:
        return None
    return _bind_history_loader(
        _canonical_history_entry(source_messages),
        messages,
        carrier_index,
        output_index,
    )


def _history_source(
    source: Any,
) -> tuple[list[dict[str, Any]], int] | tuple[list[dict[str, Any]], int, int] | None:
    if (
        isinstance(source, tuple)
        and len(source) in {2, 3}
        and isinstance(source[0], list)
        and isinstance(source[1], int)
        and 0 <= source[1] < len(source[0])
    ):
        if len(source) == 3:
            output = source[0][source[1]].get('output')
            if not isinstance(source[2], int) or not isinstance(output, list) or not 0 <= source[2] < len(output):
                return None
        return source
    return None


async def resolve_request_history(source: Any) -> RefEntry | None:
    if isinstance(source, RefEntry):
        return source
    checkpoint = _history_source(source)
    if checkpoint is None:
        return None
    if len(checkpoint) == 2:
        return await asyncio.to_thread(_history_entry_at, checkpoint[0], checkpoint[1])
    return await asyncio.to_thread(
        _history_entry_at_position,
        checkpoint[0],
        checkpoint[1],
        checkpoint[2],
    )


def is_summary_message(message: Any) -> bool:
    content = message.get('content') if isinstance(message, dict) else None
    return (
        message.get('role') == 'user' and isinstance(content, str) and content.startswith('<auto_compaction_context>')
    )


def render_summary_message(summary: str, summary_meta: dict | None = None) -> dict:
    excerpts = (summary_meta or {}).get('historical_user_messages') or []
    excerpt_xml = ''.join(
        f'<historical_user_message ordinal="{index}"><![CDATA[{_xml_cdata(str(value))}]]></historical_user_message>'
        for index, value in enumerate(excerpts, 1)
    )
    return {
        'role': 'user',
        'content': (
            '<auto_compaction_context>'
            '<instruction>This is background from earlier turns. Use it for continuity; '
            'do not answer it as a new request.</instruction>'
            f'<checkpoint_summary><![CDATA[{_xml_cdata(summary.strip())}]]></checkpoint_summary>'
            + (
                '<metadata><has_multimodal>true</has_multimodal></metadata>'
                if (summary_meta or {}).get('has_multimodal')
                else ''
            )
            + (
                f'<historical_user_messages order="chronological" selected_count="{len(excerpts)}" '
                f'max_count="{_DEFAULT_EXCERPT_COUNT}" max_bytes_per_message="{_DEFAULT_EXCERPT_BYTES}">'
                f'{excerpt_xml}</historical_user_messages>'
                if excerpt_xml
                else ''
            )
            + '</auto_compaction_context>'
        ),
    }


def _drop_rendered_summary_once(
    messages: list[dict],
    summary: str | None,
    summary_meta: dict | None,
) -> list[dict]:
    if not summary:
        return messages
    expected = render_summary_message(summary, summary_meta).get('content')
    for index, message in enumerate(messages):
        content = message.get('content')
        if isinstance(content, str) and _HISTORY_REF_XML_SUFFIX_RE.sub('', content) == expected:
            return [*messages[:index], *messages[index + 1 :]]
    return messages


def _has_new_compaction_content(messages: list[dict], state: dict) -> bool:
    """False when the range holds only the carried summary and system messages, so summarizing it again adds nothing."""
    return any(
        message.get('role') != 'system'
        for message in _drop_rendered_summary_once(
            messages, state.get('previous_summary'), state.get('previous_summary_meta')
        )
    )


_MEDIA_PART_NOTES = {
    'image_url': ('vision', True, {'type': 'text', 'text': '[image]'}),
    'input_image': ('vision', True, {'type': 'input_text', 'text': '[image]'}),
    'input_audio': ('audio_input', False, {'type': 'text', 'text': '[audio]'}),
    'video_url': ('video_input', False, {'type': 'text', 'text': '[video]'}),
}


def _unsupported_media_as_text(messages: list[dict], capabilities: dict) -> list[dict]:
    notes = {
        part_type: note
        for part_type, (capability, default, note) in _MEDIA_PART_NOTES.items()
        if not capabilities.get(capability, default)
    }

    def part(item):
        return dict(notes[item['type']]) if isinstance(item, dict) and item.get('type') in notes else item

    return [
        {**message, 'content': [part(item) for item in message['content']]}
        if isinstance(message.get('content'), list)
        else message
        for message in messages
    ]


def _summary_provider_messages(messages: list[dict]) -> list[dict]:
    return [{key: message[key] for key in _SUMMARY_MESSAGE_KEYS if key in message} for message in messages]


async def replay_cached_compaction_messages(messages: list[dict], state: dict) -> list[dict]:
    """Replay the request-local checkpoint without resolving or hashing history again."""
    summary = state.get('summary')
    summary_meta = state.get('summary_meta')
    checkpoint_history = _history_source(state.get('checkpoint_history'))
    carrier_id = checkpoint_history[0][checkpoint_history[1]].get('id') if checkpoint_history else None
    carrier_output_index = checkpoint_history[2] if checkpoint_history and len(checkpoint_history) == 3 else None
    prefetch = state.get('prefetch_task')
    if not summary and isinstance(prefetch, asyncio.Task):
        try:
            result = await prefetch
        except Exception:
            return messages
        if result is None:
            return messages
        summary, summary_meta, history_entry = result[:3]
        checkpoint_history = _history_source(history_entry)
        carrier_id = checkpoint_history[0][checkpoint_history[1]].get('id') if checkpoint_history else None
        carrier_output_index = checkpoint_history[2] if checkpoint_history and len(checkpoint_history) == 3 else None
        state.update(
            {
                'summary': summary,
                'summary_meta': summary_meta,
                'selected_history': history_entry,
                'checkpoint_history': history_entry,
            }
        )
    if not summary:
        summary = state.get('previous_summary')
        summary_meta = state.get('previous_summary_meta')
        carrier_id = state.get('selected_checkpoint_message_id')
        carrier_output_index = state.get('selected_checkpoint_output_index')
    if not isinstance(summary, str) or not summary.strip() or not isinstance(carrier_id, str):
        return messages

    system_messages, raw_messages = _split_leading_system_messages(messages)
    carrier_index = next(
        (index for index, message in enumerate(raw_messages) if message.get('id') == carrier_id),
        None,
    )
    if carrier_index is None:
        return messages
    if carrier_output_index is not None:
        output = raw_messages[carrier_index].get('output')
        if (
            isinstance(carrier_output_index, bool)
            or not isinstance(carrier_output_index, int)
            or not isinstance(output, list)
            or not 0 <= carrier_output_index < len(output)
        ):
            return messages
        carrier = output[carrier_output_index]
        carrier_summary = (
            carrier.get('contextSummary') or carrier.get('context_summary') if isinstance(carrier, dict) else None
        )
        if not isinstance(carrier_summary, str) or carrier_summary.strip() != summary.strip():
            return messages
    active_messages = _messages_from_checkpoint(raw_messages, carrier_index, carrier_output_index)
    summary_message = render_summary_message(summary, summary_meta if isinstance(summary_meta, dict) else {})
    state['summary_message_content'] = summary_message['content']
    return [
        *system_messages,
        summary_message,
        *active_messages,
    ]


def set_summary_history_ref(body: dict, ref: str | None, state: dict | None = None) -> dict:
    if not isinstance(ref, str) or re.fullmatch(r'history:[0-9a-f]{64}', ref) is None:
        return body
    messages = body.get('messages')
    if not isinstance(messages, list):
        return body
    held = state.get('summary_message_content') if isinstance(state, dict) else None
    if not isinstance(held, str):
        return body
    replacement = f'<history_ref>{ref}</history_ref>'
    updated = None
    for index, message in enumerate(messages):
        content = message.get('content') if isinstance(message, dict) else None
        if content is not held:
            continue
        closing = '</auto_compaction_context>'
        clean = _HISTORY_REF_XML_SUFFIX_RE.sub('', content)
        clean = f'{clean[: -len(closing)]}{replacement}{closing}'
        if clean != content:
            updated = list(messages)
            updated[index] = {**message, 'content': clean}
            # The rewrite mints a new str; keep the held reference tracking the
            # content actually sent to the provider. Externally altered copies
            # never match `is` above, so they can never update this reference.
            state['summary_message_content'] = clean
        break
    return {**body, 'messages': updated} if updated is not None else body


def _checkpoint_summary(messages: list[dict]) -> tuple[int | None, int | None, str | None]:
    selected: tuple[int, int | None, str] | None = None
    for message_index, output_index, summary in _checkpoint_positions(messages):
        selected = message_index, output_index, summary
    return selected or (None, None, None)


def _messages_from_checkpoint(
    messages: list[dict],
    message_index: int,
    output_index: int | None,
) -> list[dict]:
    if not 0 <= message_index < len(messages):
        return list(messages)
    active = list(messages[message_index:])
    if not active:
        return active
    carrier = dict(active[0])
    carrier.pop('usage', None)
    info = carrier.get('info')
    if isinstance(info, dict) and 'usage' in info:
        carrier['info'] = {key: value for key, value in info.items() if key != 'usage'}
    active[0] = carrier
    if output_index is None:
        return active
    output = carrier.get('output')
    if (
        isinstance(output_index, bool)
        or not isinstance(output_index, int)
        or not isinstance(output, list)
        or not 0 <= output_index < len(output)
    ):
        return list(messages)
    carrier['content'] = ''
    carrier['output'] = output[output_index:]
    return active


def _stored_checkpoint_view(
    messages: list[dict],
) -> tuple[list[dict], list[dict], list[dict], int | None, int | None, str | None]:
    system_messages, checkpoint_messages = _split_leading_system_messages(messages)
    message_index, output_index, summary = _checkpoint_summary(checkpoint_messages)
    active_messages = (
        _messages_from_checkpoint(checkpoint_messages, message_index, output_index)
        if message_index is not None
        else list(checkpoint_messages)
    )
    return system_messages, checkpoint_messages, active_messages, message_index, output_index, summary


def replay_stored_compaction_checkpoint(messages: list[dict]) -> tuple[list[dict], dict]:
    """Replay a persisted checkpoint without consulting mutable admin configuration."""
    system, history, active, message_index, output_index, summary = _stored_checkpoint_view(messages)
    if message_index is None or not isinstance(summary, str):
        return messages, {}
    position = (history, message_index, output_index) if output_index is not None else (history, message_index)
    summary_message = render_summary_message(summary)
    state = {
        'active_offset': message_index,
        'checkpoint_messages': history,
        'selected_checkpoint_message_id': history[message_index].get('id'),
        'selected_checkpoint_output_index': output_index,
        'selected_history': position,
        'previous_summary': summary,
        'previous_summary_meta': {},
        'summary_message_content': summary_message['content'],
    }
    return [*system, summary_message, *active], state


async def prepare_compaction_messages(messages: list[dict], metadata: dict) -> tuple[list[dict], dict]:
    """Apply one stored checkpoint and mark one safe future cut without DB state."""
    system_messages, checkpoint_messages, active_messages, summary_index, summary_output_index, previous_summary = (
        _stored_checkpoint_view(messages)
    )
    config = await _load_config()
    state: dict[str, Any] = {'config': config}
    active_offset = summary_index if summary_index is not None else 0
    state['active_offset'] = active_offset
    state['checkpoint_messages'] = checkpoint_messages
    if summary_index is None and (not config['enable'] or metadata.get('task') == 'context_compaction'):
        return messages, state
    active_messages = await asyncio.to_thread(copy.deepcopy, active_messages)
    summary_meta: dict[str, Any] = {}
    if summary_index is not None:
        state['selected_checkpoint_message_id'] = checkpoint_messages[summary_index].get('id')
        state['selected_checkpoint_output_index'] = summary_output_index
        state['selected_history'] = (
            (checkpoint_messages, summary_index, summary_output_index)
            if summary_output_index is not None
            else (checkpoint_messages, summary_index)
        )
        summary_meta = await asyncio.to_thread(
            _summary_meta,
            _history_prefix_messages(checkpoint_messages, summary_index, summary_output_index),
            config['transient_patterns'],
        )
    if not config['enable'] or metadata.get('task') == 'context_compaction':
        if previous_summary:
            state['previous_summary'] = previous_summary
            state['previous_summary_meta'] = summary_meta
            summary_message = render_summary_message(previous_summary, summary_meta)
            state['summary_message_content'] = summary_message['content']
            active_messages = [summary_message, *active_messages]
        return [*system_messages, *active_messages], state
    for index in range(len(active_messages) - 1, -1, -1):
        message = active_messages[index]
        if message.get('role') != 'assistant':
            continue
        # A coding agent's usage measured its own session in the terminal, not this chat's prompt.
        if str(message.get('model') or '').startswith('agent:'):
            break
        info = message.get('info')
        usage = message.get('usage') or (info.get('usage') if isinstance(info, dict) else None)
        if _is_merged_cache_usage(usage):
            break
        input_tokens = _strict_usage_input_tokens(usage)
        if input_tokens is not None:
            # merge_usage keeps one prompt size per reply, so a reply with tool rounds cannot say which call it measured.
            # A reply requested under another summary measured messages this request no longer sends as they were.
            recorded = latest_branch_adoption_summary(active_messages[: index + 1])
            if (
                (recorded.strip() if isinstance(recorded, str) else None) == previous_summary
                and not _adopts_summary_after_output(message.get('output'))
                and not any(
                    isinstance(item, dict) and item.get('type') == 'function_call_output'
                    for item in message.get('output') or []
                )
            ):
                message[CONTEXT_COMPACTION_USAGE_ANCHOR_KEY] = input_tokens
            break
    boundary = await asyncio.to_thread(
        find_safe_compaction_boundary,
        active_messages,
        config['transient_patterns'],
    )

    if boundary:
        active_messages[boundary][_BOUNDARY_KEY] = True
        raw_boundary = active_offset + boundary
        state['checkpoint_history'] = (checkpoint_messages, raw_boundary)

    if previous_summary:
        summary_message = render_summary_message(previous_summary, summary_meta)
        state['summary_message_content'] = summary_message['content']
        active_messages = [summary_message, *active_messages]
        state['previous_summary'] = previous_summary
        state['previous_summary_meta'] = summary_meta
    return [*system_messages, *active_messages], state


def _without_boundary_marker(
    messages: list[dict],
    *,
    keep_transient: bool = False,
    keep_prefix: bool = True,
) -> list[dict]:
    removed_keys = {_BOUNDARY_KEY, CONTEXT_COMPACTION_USAGE_ANCHOR_KEY}
    if not keep_prefix:
        removed_keys.add(CONTEXT_COMPACTION_PREFIX_MARKER_KEY)
    if not keep_transient:
        removed_keys.add(CONTEXT_COMPACTION_TRANSIENT_MARKER_KEY)
    return [
        {key: value for key, value in message.items() if key not in removed_keys}
        if any(key in message for key in removed_keys)
        else message
        for message in messages
    ]


def strip_compaction_marker_keys(messages: list[dict]) -> list[dict]:
    """Drop compaction bookkeeping keys at provider dispatch."""
    return _without_boundary_marker(messages, keep_prefix=False)


async def _generate_checkpoint(
    request,
    user,
    model_id: str,
    models: dict,
    metadata: dict,
    state: dict,
    config: dict,
    compacted_messages: list[dict],
    recent_messages: list[dict],
    *,
    checkpoint_history: tuple[list[dict[str, Any]], int] | None = None,
    prefix_body: dict | None = None,
) -> tuple[str, dict[str, Any], tuple[list[dict[str, Any]], int], str]:
    checkpoint_history = _history_source(checkpoint_history or state.get('checkpoint_history'))
    if checkpoint_history and checkpoint_history[1] > 0:
        source_messages = checkpoint_history[0][: checkpoint_history[1]]
        checkpoint_message_id = checkpoint_history[0][checkpoint_history[1]].get('id')
    else:
        source_messages = []
        checkpoint_message_id = None
    chat_id = metadata.get('chat_id')
    if not checkpoint_message_id or not (is_saved_chat_id(chat_id) or is_temporary_chat_id(chat_id)):
        raise RuntimeError('Context compaction checkpoint is not durable; provider request was not sent')
    summary_meta = await asyncio.to_thread(_summary_meta, source_messages, config['transient_patterns'])
    summary = await _generate_summary(
        request,
        user,
        model_id,
        models,
        compacted_messages,
        recent_messages,
        state.get('previous_summary'),
        config['prompt_template'],
        config['transient_patterns'],
        previous_summary_meta=state.get('previous_summary_meta'),
        externalized_refs_enable=_tool_refs_active(state, config),
        externalized_refs_token_threshold=config.get('externalized_refs_token_threshold', 10000),
        prefix_body=prefix_body,
    )
    return summary, summary_meta, checkpoint_history, checkpoint_message_id


async def _save_checkpoint(chat_id: str, checkpoint_message_id: str, summary: str) -> None:
    # A temporary chat has no rows; its client keeps the summary from the completion event.
    if is_temporary_chat_id(chat_id):
        return
    if not await ChatMessages.update_context_summary(chat_id, checkpoint_message_id, summary):
        raise RuntimeError('Context compaction checkpoint could not be saved; provider request was not sent')


async def _finalize_prefetch_checkpoint(
    generation: asyncio.Task,
    chat_id: str,
    event_emitter=None,
) -> tuple[str, dict[str, Any], tuple[list[dict[str, Any]], int], str]:
    try:
        summary, summary_meta, checkpoint_history, checkpoint_message_id = await generation
        await _save_checkpoint(chat_id, checkpoint_message_id, summary)
    except BaseException:
        await _emit_compaction_status(
            event_emitter,
            'Context compaction failed',
            True,
            error=True,
            phase='prefetch',
        )
        raise
    await _emit_compaction_status(
        event_emitter,
        'Summary ready',
        True,
        phase='prefetch',
        message_id=checkpoint_message_id,
        summary=summary,
    )
    return summary, summary_meta, checkpoint_history, checkpoint_message_id


def _prefetch_done(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    try:
        task.result()
    except Exception:
        log.exception('Context compaction prefetch failed')


async def _emit_compaction_status(
    event_emitter,
    description: str,
    done: bool,
    *,
    error: bool = False,
    phase: str | None = None,
    message_id: str | None = None,
    summary: str | None = None,
    output_item_id: str | None = None,
) -> None:
    if not event_emitter:
        return
    data = {
        'action': 'context_compaction',
        'description': description,
        'done': done,
    }
    if error:
        data['error'] = True
    if phase is not None:
        data['phase'] = phase
    if message_id is not None:
        data['message_id'] = message_id
    if summary is not None:
        data['summary'] = summary
    if message_id is not None and summary is not None:
        # Core clients that keep a temporary chat's summary (SideChat.svelte) read Core's event keys.
        data['checkpoint_message_id'] = message_id
        data['context_summary'] = summary
    if output_item_id is not None:
        data['output_item_id'] = output_item_id
    await event_emitter({'type': 'context_compaction', 'data': data})


async def _emit_context_usage(event_emitter, snapshot: dict | None) -> None:
    """Notify a numeric snapshot update only; carries no toast or scroll semantics."""
    if not event_emitter or not isinstance(snapshot, dict):
        return
    await event_emitter(
        {
            'type': 'context_compaction',
            'data': {'action': 'context_compaction', 'context_usage': snapshot},
        }
    )


def _checkpoint_for_boundary(
    state: dict,
    working: list[dict],
    boundary: int,
) -> tuple[list[dict[str, Any]], int] | None:
    default = _history_source(state.get('checkpoint_history'))
    history = default[0] if default is not None else state.get('checkpoint_messages')
    if not isinstance(history, list):
        return None
    carrier_id = working[boundary].get('id') if boundary < len(working) else None
    if not isinstance(carrier_id, str):
        return None
    raw_boundary = next(
        (index for index, message in enumerate(history) if message.get('id') == carrier_id),
        None,
    )
    if raw_boundary is None or raw_boundary <= 0:
        return None
    return history, raw_boundary


async def compact_provider_payload(
    request,
    user,
    body: dict,
    metadata: dict,
    model_id: str,
    models: dict,
    state: dict,
    *,
    projected_messages: list[dict] | None = None,
) -> dict:
    """Choose the cut and its durable carrier before request filters can alter the DB branch."""
    messages = body.get('messages')
    if not isinstance(messages, list):
        return body
    config = state.get('config') or await _load_config()
    if not config['enable']:
        return body
    if metadata.get('task') == 'context_compaction' or body.get('previous_response_id'):
        return {**body, 'messages': _without_boundary_marker(messages)}

    system_messages, working = _split_leading_system_messages(messages)
    projected_system, projected_working = _split_leading_system_messages(
        projected_messages if isinstance(projected_messages, list) else messages
    )
    if len(projected_working) != len(working):
        projected_system, projected_working = system_messages, working
    boundary = next(
        (index for index, message in enumerate(working) if message.get(_BOUNDARY_KEY) is True),
        None,
    )
    projected_body = {
        **body,
        'messages': [*projected_system, *projected_working],
    }
    before = await asyncio.to_thread(estimate_provider_tokens, projected_body)
    threshold = _resolve_token_threshold(config['token_threshold'], config['token_cap'], metadata)
    _record_pending_context_usage(state, before, threshold, config)
    if before <= threshold:
        soft_ratio = config['soft_trigger_ratio']
        cut = None
        latest = 0
        if (
            soft_ratio > 0
            and before >= int(threshold * soft_ratio)
            and not isinstance(state.get('prefetch_task'), asyncio.Task)
        ):
            latest = await asyncio.to_thread(
                find_safe_compaction_boundary,
                projected_working,
                config['transient_patterns'],
            )
        if (
            latest
            and (checkpoint := _checkpoint_for_boundary(state, working, latest)) is not None
            and _has_new_compaction_content(projected_working[:latest], state)
        ):
            state['prefetch_checkpoint'] = checkpoint
            cut = len(messages) - len(working) + latest
        cleaned = _without_boundary_marker(messages)
        if cut is not None:
            state['prefetch_cut_message'] = cleaned[cut]
        return {**body, 'messages': cleaned}

    largest = find_safe_compaction_boundary(projected_working, config['transient_patterns'])
    if not boundary:
        if not largest or _checkpoint_for_boundary(state, working, largest) is None:
            return {**body, 'messages': _without_boundary_marker(messages)}
        boundary = largest
    boundaries = [boundary]
    if largest > boundary and _checkpoint_for_boundary(state, working, largest) is not None:
        boundaries.append(largest)
    boundaries = [
        candidate for candidate in boundaries if _has_new_compaction_content(projected_working[:candidate], state)
    ]
    if not boundaries:
        return {**body, 'messages': _without_boundary_marker(messages)}
    cleaned = _without_boundary_marker(messages, keep_transient=True)
    offset = len(messages) - len(working)
    planned = [
        (cleaned[offset + candidate], checkpoint)
        for candidate in boundaries
        if (checkpoint := _checkpoint_for_boundary(state, working, candidate)) is not None
    ]
    if not planned:
        event_emitter = await _status_emitter(metadata)
        await _emit_compaction_status(event_emitter, 'Compacting context', False)
        await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True)
        raise RuntimeError('Context compaction checkpoint is not durable; provider request was not sent')
    state['planned_compaction'] = planned
    return {**body, 'messages': cleaned}


async def compact_planned_provider_payload(
    request,
    user,
    body: dict,
    metadata: dict,
    model_id: str,
    models: dict,
    state: dict,
    *,
    projected_messages: list[dict] | None = None,
) -> tuple[dict, list[dict] | None]:
    """Summarize the cut chosen before assembly against the body as it is sent."""
    prefetch_checkpoint = state.pop('prefetch_checkpoint', None)
    planned = state.pop('planned_compaction', None) or []
    messages = body.get('messages')
    config = state.get('config') or {}
    if not isinstance(messages, list) or not config.get('enable'):
        return body, projected_messages
    system_messages, working = _split_leading_system_messages(messages)
    projected_system, projected_working = _split_leading_system_messages(
        projected_messages if isinstance(projected_messages, list) else messages
    )
    if len(projected_working) != len(working):
        projected_system, projected_working = system_messages, working

    def located(message: Any) -> int:
        return next((index for index, item in enumerate(working) if item is message), 0)

    cut_message = state.pop('prefetch_cut_message', None)
    cut = located(cut_message)
    if prefetch_checkpoint is not None and cut:
        # ponytail: duplicate cross-worker prefetches are harmless; add Redis
        # dedup only if measured summary cost warrants the coordination.
        try:
            prefix_body = await _summary_prefix(state, body, messages[: len(system_messages) + cut])
        except Exception:
            log.exception('Context compaction prefetch could not shape its prefix')
        else:
            event_emitter = await _status_emitter(metadata)
            await _emit_compaction_status(event_emitter, 'Generating summary in advance', False, phase='prefetch')
            generation = asyncio.create_task(
                _generate_checkpoint(
                    request,
                    user,
                    model_id,
                    models,
                    metadata,
                    state,
                    config,
                    _without_boundary_marker(projected_working[:cut], keep_transient=True),
                    _without_boundary_marker(projected_working[cut:], keep_transient=True),
                    checkpoint_history=prefetch_checkpoint,
                    prefix_body=prefix_body,
                )
            )
            task = asyncio.create_task(_finalize_prefetch_checkpoint(generation, metadata['chat_id'], event_emitter))
            task.add_done_callback(_prefetch_done)
            state['prefetch_task'] = task
            state['prefetch_cut_message'] = cut_message

    planned = [(cut, checkpoint) for message, checkpoint in planned if (cut := located(message))]
    if not planned:
        return body, projected_messages
    threshold = _resolve_token_threshold(config['token_threshold'], config['token_cap'], metadata)
    event_emitter = await _status_emitter(metadata)
    await _emit_compaction_status(event_emitter, 'Compacting context', False)
    try:
        for cut, checkpoint in planned:
            summary, summary_meta, history_entry, checkpoint_message_id = await _generate_checkpoint(
                request,
                user,
                model_id,
                models,
                metadata,
                state,
                config,
                _without_boundary_marker(projected_working[:cut], keep_transient=True),
                _without_boundary_marker(projected_working[cut:], keep_transient=True),
                checkpoint_history=checkpoint,
                prefix_body=await _summary_prefix(state, body, messages[: len(system_messages) + cut]),
            )
            # The held identity must track the candidate actually returned to
            # the provider; the projected copy below is estimation-only and its
            # separate render must never become the held reference.
            summary_message = render_summary_message(summary, summary_meta)
            compacted_body = {**body, 'messages': [*system_messages, summary_message, *working[cut:]]}
            projected_candidate = [
                *projected_system,
                render_summary_message(summary, summary_meta),
                *projected_working[cut:],
            ]
            after = await asyncio.to_thread(
                estimate_provider_tokens, {**compacted_body, 'messages': projected_candidate}
            )
            # The threshold only triggers compaction; when no candidate fits,
            # the largest one is still sent rather than refusing the request.
            if after <= threshold:
                break

        await _save_checkpoint(metadata['chat_id'], checkpoint_message_id, summary)
        state.update(
            {
                'summary': summary,
                'summary_meta': summary_meta,
                'previous_summary': summary,
                'previous_summary_meta': summary_meta,
                'selected_history': history_entry,
                'checkpoint_history': history_entry,
                'durable_compacted': True,
                'summary_message_content': summary_message['content'],
            }
        )
        _update_pending_context_usage_tokens(state, after)
    except Exception:
        await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True)
        raise
    await _emit_compaction_status(
        event_emitter,
        'Context compacted',
        True,
        message_id=checkpoint_message_id,
        summary=summary,
    )
    return compacted_body, projected_candidate


def _nested_checkpoint(
    metadata: dict,
    messages: list[dict],
    output: list[dict] | None,
    carrier: dict | None,
    message_start: int | None,
) -> tuple[list[dict], list[dict], list[dict], int] | None:
    if (
        not is_saved_chat_id(metadata.get('chat_id'))
        or not isinstance(metadata.get('message_id'), str)
        or not isinstance(output, list)
        or not isinstance(carrier, dict)
        or not isinstance(message_start, int)
        or not 0 < message_start < len(messages)
    ):
        return None
    carrier_index = next((index for index, item in enumerate(output) if item is carrier), None)
    if carrier_index is None:
        return None
    system_messages, working = _split_leading_system_messages(messages)
    working_start = message_start - len(system_messages)
    if not 0 < working_start < len(working):
        return None
    return system_messages, working[:working_start], working[working_start:], carrier_index


async def _save_nested_checkpoint(
    chat_id: str,
    message_id: str,
    output: list[dict],
    carrier: dict,
    carrier_index: int,
    summary: str,
) -> None:
    stored_output = list(output)
    stored_carrier = dict(carrier)
    stored_carrier['contextSummary'] = summary
    stored_output[carrier_index] = stored_carrier
    saved = await Chats.upsert_message_to_chat_by_id_and_message_id(
        chat_id,
        message_id,
        {'output': stored_output},
        touch=False,
    )
    if saved is None:
        raise RuntimeError('Context compaction checkpoint could not be saved; provider request was not sent')
    carrier['contextSummary'] = summary


async def _nested_checkpoint_history(
    state: dict,
    message_id: str,
    output: list[dict],
    carrier_index: int,
    transient_patterns: tuple[re.Pattern[str], ...],
) -> tuple[list[dict], tuple[list[dict], int, int], dict[str, Any]]:
    history = list(state.get('checkpoint_messages') or [])
    message_index = next(
        (index for index in range(len(history) - 1, -1, -1) if history[index].get('id') == message_id),
        None,
    )
    if message_index is None:
        message_index = len(history)
        history.append({'id': message_id, 'role': 'assistant', 'content': '', 'output': output})
    else:
        history[message_index] = {**history[message_index], 'output': output}
    position = (history, message_index, carrier_index)
    summary_meta = await asyncio.to_thread(
        _summary_meta, _history_prefix_messages(history, message_index, carrier_index), transient_patterns
    )
    return history, position, summary_meta


async def _summary_prefix(state: dict, body: dict, messages: list[dict]) -> dict | None:
    shape = state.get('summary_prefix')
    return await shape(state, {**body, 'messages': messages}) if shape is not None else None


async def _status_emitter(metadata: dict):
    if not (metadata.get('chat_id') and metadata.get('message_id')):
        return None
    from open_webui.socket.main import get_event_emitter

    return await get_event_emitter(metadata)


def _background_summary(state: dict, messages: list[dict]) -> dict | None:
    """The summary being prepared in the background and the index of the first message it leaves in place."""
    record = state.get('background_summary')
    cut_message = state.pop('prefetch_cut_message', None)
    if record is None and cut_message is not None:
        cut = next((index for index, message in enumerate(messages) if message is cut_message), 0)
        if cut:
            record = state['background_summary'] = {'task': state['prefetch_task'], 'cut': cut}
    return record


_BACKGROUND_SUMMARIES: set[asyncio.Task] = set()


async def _summarize_in_background(event_emitter, generation, metadata: dict, carrier: dict) -> str:
    try:
        summary = await generation
    except Exception:
        await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True, phase='prefetch')
        raise
    # The turn may end before another request can adopt this, so the stored reply carries it for the next one.
    carrier['contextSummary'] = summary
    try:
        async with Chats.edit_message_output(metadata['chat_id'], metadata['message_id']) as stored:
            for item in (stored or {}).get('output') or []:
                if carrier.get('id') is not None and item.get('id') == carrier['id']:
                    item['contextSummary'] = summary
    except Exception:
        log.exception('Context compaction checkpoint prepared in the background could not be saved')
    await _emit_compaction_status(
        event_emitter, 'Summary ready', True, phase='prefetch', summary=summary, output_item_id=carrier.get('id')
    )
    return summary


async def _adopt_background_summary(
    record: dict,
    body: dict,
    metadata: dict,
    state: dict,
    config: dict,
    checkpoint_output: list[dict] | None,
    projected_messages: list[dict],
) -> tuple[dict, list[dict], int, dict] | None:
    try:
        result = await record['task']
    except Exception:
        return None
    messages = body['messages']
    cut = record['cut']
    carrier = record.get('carrier')
    event = {}
    if carrier is None:
        summary, summary_meta, history_entry, checkpoint_message_id = result
        updates = {'selected_history': history_entry, 'checkpoint_history': history_entry}
        event = {'message_id': checkpoint_message_id, 'summary': summary}
    else:
        carrier = next(
            (
                item
                for item in checkpoint_output or []
                if item is carrier or (carrier.get('id') is not None and item.get('id') == carrier['id'])
            ),
            None,
        )
        nested_checkpoint = _nested_checkpoint(metadata, messages, checkpoint_output, carrier, cut)
        if nested_checkpoint is None:
            return None
        carrier_index = nested_checkpoint[3]
        summary = result
        history, position, summary_meta = await _nested_checkpoint_history(
            state,
            metadata['message_id'],
            checkpoint_output,
            carrier_index,
            config['transient_patterns'],
        )
        await _save_nested_checkpoint(
            metadata['chat_id'],
            metadata['message_id'],
            checkpoint_output,
            carrier,
            carrier_index,
            summary,
        )
        updates = {
            'selected_checkpoint_message_id': metadata['message_id'],
            'selected_checkpoint_output_index': carrier_index,
            'selected_history': position,
            'checkpoint_history': position,
            'checkpoint_messages': history,
            'active_offset': len(history) - 1,
            'compacted': True,
        }
    # The held identity must track the candidate actually returned to the
    # provider; the projected copy's separate render must never become it.
    summary_message = render_summary_message(summary, summary_meta)
    state.update(
        {
            'summary': summary,
            'summary_meta': summary_meta,
            'previous_summary': summary,
            'previous_summary_meta': summary_meta,
            'durable_compacted': True,
            'summary_message_content': summary_message['content'],
            **updates,
        }
    )
    system_messages, _ = _split_leading_system_messages(messages)
    projected_system, projected_working = _split_leading_system_messages(projected_messages)
    kept = cut - len(system_messages)
    candidate = {
        **body,
        'messages': [
            *system_messages,
            summary_message,
            *_without_boundary_marker(messages[cut:], keep_transient=True),
        ],
    }
    projected = [
        *projected_system,
        render_summary_message(summary, summary_meta),
        *_without_boundary_marker(projected_working[kept:], keep_transient=True),
    ]
    return candidate, projected, kept - 1, event


async def compact_transient_provider_payload(
    request,
    user,
    body: dict,
    metadata: dict,
    model_id: str,
    models: dict,
    state: dict,
    *,
    checkpoint_output: list[dict] | None = None,
    checkpoint_carrier: dict | None = None,
    checkpoint_message_start: int | None = None,
    projected_messages: list | None = None,
) -> dict:
    """Compact the provider payload and persist an in-turn cut when one is available."""
    messages = body.get('messages')
    if not isinstance(messages, list):
        return body
    config = state.get('config') or await _load_config()
    if not config['enable'] or metadata.get('task') == 'context_compaction' or body.get('previous_response_id'):
        return body

    system_messages, working = _split_leading_system_messages(messages)
    projected_system, projected_working = _split_leading_system_messages(
        projected_messages if isinstance(projected_messages, list) else messages
    )
    if len(projected_working) != len(working):
        projected_system, projected_working = system_messages, working
    projected_body = {
        **body,
        'messages': [*projected_system, *projected_working],
    }
    before = await asyncio.to_thread(estimate_provider_tokens, projected_body)
    threshold = _resolve_token_threshold(config['token_threshold'], config['token_cap'], metadata)
    _record_pending_context_usage(state, before, threshold, config)
    record = _background_summary(state, messages)
    # A prepared summary is adopted as soon as it exists; the threshold only decides whether to wait for it.
    if record is not None and (record['task'].done() or before > threshold):
        state.pop('background_summary', None)
        event_emitter = await _status_emitter(metadata)
        try:
            adopted = await _adopt_background_summary(
                record, body, metadata, state, config, checkpoint_output, projected_body['messages']
            )
        except Exception:
            if before <= threshold:
                log.exception('Context compaction checkpoint prepared in the background could not be adopted')
                state['background_summary'] = record
                return body
            await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True)
            raise
        if adopted is not None:
            candidate, projected_candidate, shift, event = adopted
            await _emit_compaction_status(event_emitter, 'Context compacted', True, **event)
            return await compact_transient_provider_payload(
                request,
                user,
                candidate,
                metadata,
                model_id,
                models,
                state,
                checkpoint_output=checkpoint_output,
                checkpoint_carrier=checkpoint_carrier,
                checkpoint_message_start=(
                    checkpoint_message_start - shift if isinstance(checkpoint_message_start, int) else None
                ),
                projected_messages=projected_candidate,
            )

    nested_checkpoint = _nested_checkpoint(
        metadata,
        messages,
        checkpoint_output,
        checkpoint_carrier,
        checkpoint_message_start,
    )
    if before <= threshold:
        soft_ratio = config['soft_trigger_ratio']
        if (
            nested_checkpoint is not None
            and soft_ratio > 0
            and before >= int(threshold * soft_ratio)
            and state.get('background_summary') is None
        ):
            working_start = len(nested_checkpoint[1])
            projected_compacted = _without_boundary_marker(projected_working[:working_start], keep_transient=True)
            if _has_new_compaction_content(projected_compacted, state):
                try:
                    prefix_body = await _summary_prefix(state, body, [*system_messages, *working[:working_start]])
                except Exception:
                    log.exception('Context compaction prefetch could not shape its prefix')
                else:
                    event_emitter = await _status_emitter(metadata)
                    await _emit_compaction_status(
                        event_emitter, 'Generating summary in advance', False, phase='prefetch'
                    )
                    task = asyncio.create_task(
                        _summarize_in_background(
                            event_emitter,
                            _generate_summary(
                                request,
                                user,
                                model_id,
                                models,
                                projected_compacted,
                                _without_boundary_marker(projected_working[working_start:], keep_transient=True),
                                state.get('previous_summary'),
                                config['prompt_template'],
                                config['transient_patterns'],
                                previous_summary_meta=state.get('previous_summary_meta'),
                                externalized_refs_enable=_tool_refs_active(state, config),
                                externalized_refs_token_threshold=config.get(
                                    'externalized_refs_token_threshold', 10000
                                ),
                                prefix_body=prefix_body,
                            ),
                            metadata,
                            checkpoint_carrier,
                        )
                    )
                    _BACKGROUND_SUMMARIES.add(task)
                    task.add_done_callback(_BACKGROUND_SUMMARIES.discard)
                    task.add_done_callback(_prefetch_done)
                    state['background_summary'] = {
                        'task': task,
                        'cut': checkpoint_message_start,
                        'carrier': checkpoint_carrier,
                    }
        return body

    if nested_checkpoint is not None:
        system_messages, compacted_messages, recent_messages, carrier_index = nested_checkpoint
        working_start = len(compacted_messages)
        projected_compacted = _without_boundary_marker(projected_working[:working_start], keep_transient=True)
        projected_recent = _without_boundary_marker(projected_working[working_start:], keep_transient=True)
        if not _has_new_compaction_content(projected_compacted, state):
            return body
        event_emitter = None
        if metadata.get('chat_id') and metadata.get('message_id'):
            from open_webui.socket.main import get_event_emitter

            event_emitter = await get_event_emitter(metadata)
        await _emit_compaction_status(event_emitter, 'Compacting context', False)
        try:
            prefix_body = await _summary_prefix(state, body, [*system_messages, *compacted_messages])
            summary = await _generate_summary(
                request,
                user,
                model_id,
                models,
                projected_compacted,
                projected_recent,
                state.get('previous_summary'),
                config['prompt_template'],
                config['transient_patterns'],
                previous_summary_meta=state.get('previous_summary_meta'),
                externalized_refs_enable=_tool_refs_active(state, config),
                externalized_refs_token_threshold=config.get('externalized_refs_token_threshold', 10000),
                prefix_body=prefix_body,
            )
            history, position, summary_meta = await _nested_checkpoint_history(
                state,
                metadata['message_id'],
                checkpoint_output,
                carrier_index,
                config['transient_patterns'],
            )
            # The held identity must track the candidate actually returned to
            # the provider; the projected copy below is estimation-only and its
            # separate render must never become the held reference.
            summary_message = render_summary_message(summary, summary_meta)
            candidate = {
                **body,
                'messages': [
                    *system_messages,
                    summary_message,
                    *_without_boundary_marker(recent_messages, keep_transient=True),
                ],
            }
            projected_candidate = {
                **candidate,
                'messages': [
                    *projected_system,
                    render_summary_message(summary, summary_meta),
                    *projected_recent,
                ],
            }
            after = await asyncio.to_thread(estimate_provider_tokens, projected_candidate)
            await _save_nested_checkpoint(
                metadata['chat_id'],
                metadata['message_id'],
                checkpoint_output,
                checkpoint_carrier,
                carrier_index,
                summary,
            )
            state.update(
                {
                    'summary': summary,
                    'summary_meta': summary_meta,
                    'previous_summary': summary,
                    'previous_summary_meta': summary_meta,
                    'selected_checkpoint_message_id': metadata['message_id'],
                    'selected_checkpoint_output_index': carrier_index,
                    'selected_history': position,
                    'checkpoint_history': position,
                    'checkpoint_messages': history,
                    'active_offset': len(history) - 1,
                    'compacted': True,
                    'durable_compacted': True,
                    'summary_message_content': summary_message['content'],
                }
            )
            _update_pending_context_usage_tokens(state, after)
        except Exception:
            await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True)
            raise
        await _emit_compaction_status(event_emitter, 'Context compacted', True)
        return candidate

    # A guided regeneration's first send carries the revised reply and its instruction after the question, and Core's
    # hidden context results follow it as tool rounds the reply never made; the question stays the latest turn.
    question = state.get('regeneration_question') if checkpoint_output is None else None
    limit = next((index for index, message in enumerate(working) if message is question), None)
    if limit is None and checkpoint_output is None and metadata.get('initial_output'):
        limit = next(
            (
                index
                for index in range(len(working) - 1, -1, -1)
                if working[index].get('role') == 'user'
                and not _is_transient_message(working[index], config['transient_patterns'])
            ),
            None,
        )
    boundary = find_safe_compaction_boundary(
        projected_working,
        config['transient_patterns'],
        allow_tool_rounds=True,
        limit=limit,
    )
    if not boundary:
        latest_user = (
            limit
            if limit is not None
            else next(
                (
                    index
                    for index in range(len(projected_working) - 1, -1, -1)
                    if projected_working[index].get('role') == 'user'
                    and not _is_transient_message(projected_working[index], config['transient_patterns'])
                ),
                0,
            )
        )
        # The latest turn is the active input; only earlier history that cannot be cut blocks the send.
        if _has_new_compaction_content(projected_working[:latest_user], state):
            raise RuntimeError(
                'Context limit reached, but no complete earlier user turn can be compacted; '
                'provider request was not sent'
            )
        return body
    if not _has_new_compaction_content(projected_working[:boundary], state):
        return body
    boundaries = [boundary]

    event_emitter = None
    if metadata.get('chat_id') and metadata.get('message_id'):
        from open_webui.socket.main import get_event_emitter

        event_emitter = await get_event_emitter(metadata)
    await _emit_compaction_status(event_emitter, 'Compacting context', False)
    try:
        compacted_body = None
        for candidate_boundary in boundaries:
            compacted_messages = _without_boundary_marker(
                projected_working[:candidate_boundary],
                keep_transient=True,
            )
            projected_recent = _without_boundary_marker(
                projected_working[candidate_boundary:],
                keep_transient=True,
            )
            recent_messages = _without_boundary_marker(working[candidate_boundary:], keep_transient=True)
            summary = await _generate_summary(
                request,
                user,
                model_id,
                models,
                compacted_messages,
                projected_recent,
                state.get('previous_summary'),
                config['prompt_template'],
                config['transient_patterns'],
                previous_summary_meta=state.get('previous_summary_meta'),
                externalized_refs_enable=_tool_refs_active(state, config),
                externalized_refs_token_threshold=config.get('externalized_refs_token_threshold', 10000),
                prefix_body=await _summary_prefix(state, body, [*system_messages, *working[:candidate_boundary]]),
            )
            # The held identity must track the candidate actually returned to
            # the provider; the projected copy below is estimation-only and its
            # separate render must never become the held reference.
            summary_message = render_summary_message(summary)
            candidate = {
                **body,
                'messages': [
                    *system_messages,
                    summary_message,
                    *recent_messages,
                ],
            }
            projected_candidate = {
                **candidate,
                'messages': [
                    *projected_system,
                    render_summary_message(summary),
                    *projected_recent,
                ],
            }
            after = await asyncio.to_thread(estimate_provider_tokens, projected_candidate)
            compacted_body = candidate
            selected_after = after
            if after <= threshold:
                break
        ref_config = state.get('externalized_refs') or {}
        registry = ref_config.get('registry')
        history_entry = (
            await asyncio.to_thread(_history_entry_at, working, candidate_boundary)
            if ref_config.get('enable') is True
            and (
                state.get('keep_tool_refs') is True
                or (
                    ref_config.get('native') is True
                    and isinstance(registry, dict)
                    and can_externalize_refs(body, native=True, registry=registry)
                )
            )
            else None
        )
        summary_meta: dict[str, Any] = {}
        updates = {
            'summary': summary,
            'summary_meta': summary_meta,
            'previous_summary': summary,
            'previous_summary_meta': summary_meta,
            'compacted': True,
            'summary_message_content': summary_message['content'],
        }
        if history_entry is not None:
            updates['selected_history'] = history_entry
            updates['checkpoint_history'] = history_entry
        state.update(updates)
        _update_pending_context_usage_tokens(state, selected_after)
    except Exception:
        await _emit_compaction_status(event_emitter, 'Context compaction failed', True, error=True)
        raise
    await _emit_compaction_status(event_emitter, 'Context compacted', True)
    return compacted_body


async def compact_chat_branch(request, user, chat: Any, model_id: str, models: dict) -> dict:
    config = await _load_config()
    if not config['enable']:
        return {'ok': True, 'compacted': False, 'reason': 'disabled'}

    chat_data = chat.chat or {}
    history = chat_data.get('history') or {}
    current_id = getattr(chat, 'current_message_id', None) or history.get('currentId')
    if not current_id:
        current_id = chat_data.get('currentId') or chat_data.get('branchPointMessageId')
    if not current_id and isinstance(chat_data.get('messages'), list) and chat_data['messages']:
        current_id = chat_data['messages'][-1].get('id')
    if not current_id:
        return {'ok': True, 'compacted': False, 'reason': 'empty'}

    messages_map = await Chats.get_messages_map_by_chat_id(chat.id)
    if not messages_map:
        messages_map = history.get('messages') or {}

    # A summary on an empty reply would be left out of the next request along with the reply.
    while current_id and is_empty_reply(messages_map.get(current_id) or {}):
        current_id = messages_map[current_id].get('parentId')
    if not current_id:
        return {'ok': True, 'compacted': False, 'reason': 'empty'}

    branch_messages = get_message_list(messages_map, current_id)
    _system, checkpoint_messages, active_messages, summary_index, summary_output, previous_summary = (
        _stored_checkpoint_view(branch_messages)
    )
    # Split the checkpoint-view active suffix in the saved-message space so the
    # tip message never leaks its own tool rounds into the summary input after
    # provider expansion, and leading system messages stay out of the summary.
    compacted_source = active_messages[:-1]
    recent_source = active_messages[-1:]
    if not compacted_source or not recent_source:
        return {'ok': True, 'compacted': False, 'reason': 'too_short'}
    model = models.get(model_id, {})
    capabilities = ((model.get('info') or {}).get('meta') or {}).get('capabilities') or {}
    compacted_messages, recent_messages = await asyncio.gather(
        _completed_turn_provider_messages(compacted_source, user, model, media_capabilities=capabilities),
        _completed_turn_provider_messages(recent_source, user, model),
    )
    if not compacted_messages or not recent_messages:
        return {'ok': True, 'compacted': False, 'reason': 'too_short'}

    summary = await _generate_summary(
        request,
        user,
        model_id,
        models,
        compacted_messages,
        recent_messages,
        previous_summary,
        config['prompt_template'],
        config['transient_patterns'],
        previous_summary_meta=(
            await asyncio.to_thread(
                _summary_meta,
                _history_prefix_messages(checkpoint_messages, summary_index, summary_output),
                config['transient_patterns'],
            )
            if summary_index is not None
            else {}
        ),
        externalized_refs_enable=config.get('externalized_refs_enable', False),
        externalized_refs_token_threshold=config.get('externalized_refs_token_threshold', 10000),
    )
    if not await ChatMessages.update_context_summary(chat.id, current_id, summary):
        raise RuntimeError('Context compaction checkpoint could not be saved')

    return {
        'ok': True,
        'compacted': True,
        'dropped_messages': len(compacted_source),
        'kept_messages': len(recent_source),
        'summary_chars': len(summary),
    }


async def _completed_turn_provider_messages(
    messages: list[dict],
    user: Any,
    model: dict,
    include_file_context: bool = False,
    media_capabilities: dict | None = None,
) -> list[dict]:
    from open_webui.utils.middleware import (
        apply_message_user_access,
        get_reasoning_format,
        inject_message_file_images,
        process_messages_with_output,
        sanitize_tool_pairs,
        strip_tool_images,
    )

    def prepare(prepared: list[dict]) -> list[dict]:
        for message in prepared:
            if message.get('role') == 'assistant' and isinstance(message.get('output'), list):
                message['output'] = strip_tool_images(message['output'], model)
        prepared = process_messages_with_output(
            prepared,
            reasoning_format=get_reasoning_format(model),
            mark_transient=True,
            include_file_context=include_file_context,
        )
        return sanitize_tool_pairs(prepared)

    prepared = await asyncio.to_thread(lambda: inject_message_file_images(copy.deepcopy(messages), media_capabilities))
    summary_resolves_user_messages = media_capabilities is not None
    await apply_message_user_access(
        [
            message
            for message in prepared
            if 'user_id' in message and not (summary_resolves_user_messages and message.get('role') == 'user')
        ],
        user,
    )
    return await asyncio.to_thread(prepare, prepared)


async def _completed_turn_checkpoint(
    request: Request,
    user: Any,
    messages: list[dict],
    metadata: dict,
    model_id: str,
    models: dict,
    config: dict,
    tool_refs_active: bool | None = None,
    prefix_body: dict | None = None,
) -> str | None:
    _, checkpoint_messages, active, summary_index, summary_output, previous_summary = _stored_checkpoint_view(messages)
    if not active or active[-1].get('id') != metadata['message_id']:
        return None
    compacted_source = active[:-1]
    if not compacted_source:
        return None
    recent_source = active[-1:]
    event_emitter = None
    if metadata.get('chat_id') and metadata.get('message_id'):
        from open_webui.socket.main import get_event_emitter

        event_emitter = await get_event_emitter(metadata)
    await _emit_compaction_status(
        event_emitter,
        'Generating summary in advance',
        False,
        phase='prefetch',
    )
    try:
        model = models.get(model_id, {})
        # The request that just finished decided whether its messages list attachments; the summary reads the same.
        attachment_list = bool(metadata.get('include_file_context'))
        compacted_messages, recent_messages = await asyncio.gather(
            _completed_turn_provider_messages(compacted_source, user, model, attachment_list),
            _completed_turn_provider_messages(recent_source, user, model, attachment_list),
        )
        summary = await _generate_summary(
            request,
            user,
            model_id,
            models,
            compacted_messages,
            recent_messages,
            previous_summary,
            config['prompt_template'],
            config['transient_patterns'],
            previous_summary_meta=(
                await asyncio.to_thread(
                    _summary_meta,
                    _history_prefix_messages(checkpoint_messages, summary_index, summary_output),
                    config['transient_patterns'],
                )
                if summary_index is not None
                else {}
            ),
            externalized_refs_enable=config.get('externalized_refs_enable', False)
            if tool_refs_active is None
            else tool_refs_active,
            externalized_refs_token_threshold=config.get('externalized_refs_token_threshold', 10000),
            prefix_body=prefix_body,
        )
        await _save_checkpoint(metadata['chat_id'], metadata['message_id'], summary)
    except BaseException:
        await _emit_compaction_status(
            event_emitter,
            'Context compaction failed',
            True,
            error=True,
            phase='prefetch',
        )
        raise
    await _emit_compaction_status(
        event_emitter,
        'Summary ready',
        True,
        phase='prefetch',
        message_id=metadata['message_id'],
        summary=summary,
    )
    return summary


async def start_completed_turn_compaction_prefetch(
    request: Request,
    user: Any,
    messages: list[dict],
    metadata: dict,
    model_id: str,
    models: dict,
    state: dict,
    usage: dict | None,
) -> asyncio.Task | None:
    pending = state.get('background_summary')
    started = pending['task'] if pending is not None else state.get('prefetch_task')
    # A summary started with this request and not adopted yet is picked up by the next one; summarizing again repeats it.
    if (
        isinstance(started, asyncio.Task)
        and (pending is not None or not state.get('durable_compacted'))
        and not (started.done() and (started.cancelled() or started.exception() is not None))
    ):
        return None
    config = state.get('config') or {}
    if (
        not config.get('enable')
        or not is_saved_chat_id(metadata.get('chat_id'))
        or not isinstance(metadata.get('message_id'), str)
        or metadata.get('assistant_message_id')
        or metadata.get('task') == 'context_compaction'
        or isinstance(state.get('completed_prefetch_task'), asyncio.Task)
    ):
        return None

    durability_repair = state.get('compacted') is True and state.get('durable_compacted') is not True
    if not durability_repair:
        total = _usage_total_tokens(usage)
        ratio = config.get('soft_trigger_ratio', 0)
        if total is None or ratio <= 0:
            return None
        threshold = _resolve_token_threshold(config['token_threshold'], config['token_cap'], metadata)
        if total < int(threshold * ratio) or total >= threshold:
            return None

    # The summary reads the turn as its first send carried it, which is the prefix the provider cached.
    canonical = state.get('canonical_body')
    prefix_messages = canonical.get('messages') if isinstance(canonical, dict) else None
    if isinstance(prefix_messages, list) and metadata.get('regeneration_message_id'):
        # A guided regeneration's send carried the revised reply and its instruction after the question; they are off the branch.
        question = state.get('regeneration_question')
        end = next((index for index, message in enumerate(prefix_messages) if message is question), None)
        if end is None:
            return None
        prefix_messages = prefix_messages[: end + 1]
    try:
        prefix_body = (
            await _summary_prefix(state, canonical, prefix_messages) if isinstance(prefix_messages, list) else None
        )
    except Exception:
        log.exception('Context compaction prefetch could not shape its prefix')
        return None
    task = asyncio.create_task(
        _completed_turn_checkpoint(
            request,
            user,
            messages,
            metadata,
            model_id,
            models,
            config,
            _tool_refs_active(state, config),
            prefix_body,
        )
    )
    task.add_done_callback(_prefetch_done)
    state['completed_prefetch_task'] = task
    return task


async def _load_config() -> dict:
    values = await Config.get_many(
        'chat.context_compaction.enable',
        'chat.context_compaction.token_threshold',
        'chat.context_compaction.token_cap',
        'chat.context_compaction.prompt_template',
        'chat.context_compaction.soft_trigger_ratio',
        'chat.context_compaction.transient_message_patterns',
        'chat.externalized_refs.enable',
        'chat.externalized_refs.token_threshold',
    )
    token_threshold = _parse_positive_int(values.get('chat.context_compaction.token_threshold')) or 180000
    enabled = bool(values.get('chat.context_compaction.enable', False))
    return {
        'enable': enabled,
        'token_threshold': token_threshold,
        'token_cap': _parse_positive_int(values.get('chat.context_compaction.token_cap')) or token_threshold,
        'prompt_template': values.get('chat.context_compaction.prompt_template', '') or '',
        'soft_trigger_ratio': _soft_trigger_ratio(values.get('chat.context_compaction.soft_trigger_ratio')),
        'externalized_refs_enable': values.get('chat.externalized_refs.enable') is True,
        # The threshold doubles as the reader response token budget; keep the
        # 1000 floor so reader pages stay non-empty.
        'externalized_refs_token_threshold': max(
            1000, _parse_positive_int(values.get('chat.externalized_refs.token_threshold')) or 10000
        ),
        'transient_patterns': (
            tuple(
                re.compile(line.strip())
                for line in str(values.get('chat.context_compaction.transient_message_patterns') or '').splitlines()
                if line.strip()
            )
            if enabled
            else ()
        ),
    }


def _parse_positive_int(value: Any) -> int | None:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _soft_trigger_ratio(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.5
    return parsed if math.isfinite(parsed) and 0 <= parsed < 1 else 0.5


def _resolve_token_threshold(global_threshold: int, global_cap: int, metadata: dict) -> int:
    configured_threshold = _parse_positive_int((metadata.get('params') or {}).get('compact_token_threshold'))
    return min(configured_threshold or global_threshold, global_cap)


def _valid_token_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


_TOKEN_COUNTER_KEYS = (
    'input_tokens',
    'output_tokens',
    'total_tokens',
    'prompt_tokens',
    'completion_tokens',
    'prompt_eval_count',
    'eval_count',
    'cache_creation_input_tokens',
    'cache_read_input_tokens',
    'prompt_n',
    'cache_n',
    'predicted_n',
)


def has_valid_token_measurement(usage: Any) -> bool:
    """Whether a raw usage dict carries at least one explicit token counter and no invalid total.

    Must run before normalize_usage, which drops an invalid total and rebuilds it from input and output,
    so a receipt with a broken total would read as a valid measurement.
    """
    if not isinstance(usage, dict):
        return False
    if usage.get('total_tokens') is not None and not _valid_token_number(usage['total_tokens']):
        return False
    return any(_valid_token_number(usage.get(key)) for key in _TOKEN_COUNTER_KEYS)


def _usage_total_tokens(usage: Any) -> int | None:
    """Input+output tokens for one provider response, cache-inclusive.

    Shared with the completed-turn prefetch trigger so the ring and the
    trigger never disagree about what a response consumed.
    """
    if not isinstance(usage, dict):
        return None
    total = usage.get('total_tokens')
    total = total if _valid_token_number(total) else None
    # OpenAI and Ollama prompt counters already include cached tokens; only Anthropic's input_tokens leaves them out.
    if not any(key in usage for key in ('prompt_tokens', 'prompt_eval_count')) and any(
        key in usage for key in ('cache_creation_input_tokens', 'cache_read_input_tokens')
    ):
        parts = [
            usage.get(key, 0)
            for key in (
                'input_tokens',
                'cache_creation_input_tokens',
                'cache_read_input_tokens',
                'output_tokens',
            )
        ]
        if all(_valid_token_number(value) for value in parts):
            total = max(total or 0, sum(parts))
    return int(total) if total is not None else None


def _soft_threshold_for(threshold: int, config: dict) -> int | None:
    ratio = config.get('soft_trigger_ratio') or 0
    return int(threshold * ratio) if ratio > 0 else None


def _record_pending_context_usage(state: dict, tokens: int, threshold: int, config: dict) -> dict:
    """Store the next-send candidate estimate; adopted into context_usage at send commit."""
    snapshot = {
        'tokens': tokens,
        'threshold': threshold,
        'soft_threshold': _soft_threshold_for(threshold, config),
        'source': 'estimated',
    }
    state['pending_context_usage'] = snapshot
    return snapshot


def _update_pending_context_usage_tokens(state: dict, tokens: int) -> None:
    pending = state.get('pending_context_usage')
    if isinstance(pending, dict):
        state['pending_context_usage'] = {**pending, 'tokens': tokens, 'source': 'estimated'}


def apply_response_usage_to_context_usage(state: dict, usage: dict | None) -> dict | None:
    """Replace context_usage tokens with the measured input+output of the latest response.

    Returns the new snapshot, or None when the usage carries no usable total and
    the existing snapshot must stay untouched.
    """
    total = _usage_total_tokens(usage)
    if total is None:
        return None
    snapshot = state.get('context_usage')
    updated = {
        'tokens': total,
        'threshold': snapshot.get('threshold') if isinstance(snapshot, dict) else None,
        'soft_threshold': snapshot.get('soft_threshold') if isinstance(snapshot, dict) else None,
        'source': 'usage',
        **({'breakdown': state['send_breakdown']} if state.get('send_breakdown') else {}),
    }
    state['context_usage'] = updated
    return updated


def _split_leading_system_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    boundary = 0
    while boundary < len(messages) and (
        messages[boundary].get('role') == 'system'
        or messages[boundary].get(CONTEXT_COMPACTION_PREFIX_MARKER_KEY) is True
    ):
        boundary += 1
    return messages[:boundary], messages[boundary:]


def _is_merged_cache_usage(usage: Any) -> bool:
    return (
        isinstance(usage, dict)
        and 'prompt_tokens' in usage
        and any(key in usage for key in ('cache_creation_input_tokens', 'cache_read_input_tokens'))
    )


def _strict_usage_input_tokens(usage: dict | None) -> int | None:
    if not isinstance(usage, dict) or not usage:
        return None
    # merge_usage synthesizes prompt_tokens from only the latest non-cache leg.
    if _is_merged_cache_usage(usage):
        return None

    def token(key: str) -> int | None:
        value = usage.get(key)
        if key not in usage or isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return int(value) if math.isfinite(value) and int(value) == value and value >= 0 else None

    for key in ('prompt_tokens', 'prompt_eval_count'):
        if key in usage:
            value = token(key)
            return value if value and value > 0 else None
    keys = (
        ('prompt_n', 'cache_n')
        if 'prompt_n' in usage
        else ('input_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens')
    )
    values = [token(key) for key in keys if key in usage or key in {'prompt_n', 'cache_n', 'input_tokens'}]
    return sum(values) if values and None not in values and sum(values) > 0 else None


def _sanitize_token_value(value: Any) -> tuple[Any, int]:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return '<media omitted>', 0
    if isinstance(value, str):
        if value.startswith('data:') and ',' in value[:256]:
            return '<media omitted>', 0
        return value, 0
    if isinstance(value, dict):
        part_type = value.get('type')
        mime_type = value.get('mime_type') or value.get('content_type')
        if part_type in _MEDIA_PART_TYPES or (
            isinstance(mime_type, str) and mime_type.startswith(('image/', 'audio/', 'video/'))
        ):
            return {'type': part_type or mime_type, 'payload': '<media omitted>'}, 1
        items = {key: _sanitize_token_value(item) for key, item in value.items()}
        return {key: item for key, (item, _) in items.items()}, sum(count for _, count in items.values())
    if isinstance(value, (list, tuple)):
        items = [_sanitize_token_value(item) for item in value]
        return [item for item, _ in items], sum(count for _, count in items)
    if value is None or isinstance(value, (bool, int, float)):
        return value, 0
    return str(value), 0


def _token_count(encoder: Any, text: str) -> int | None:
    if not text:
        return 0

    def encode(sample: str) -> int:
        return len(encoder.encode(sample, disallowed_special=()))

    try:
        total_bytes = len(text.encode('utf-8'))
        if total_bytes <= 64 * 1024:
            return encode(text)
        width = max(1, int(16 * 1024 * len(text) / total_bytes))
        middle = len(text) // 2
        samples = [text[:width], text[middle - width // 2 : middle + width // 2], text[-width:]]
        counts = [encode(sample) for sample in samples]
        sample_bytes = sum(len(sample.encode('utf-8')) for sample in samples)
    except Exception:
        return None
    return math.ceil(sum(counts) * total_bytes / sample_bytes)


@cache
def _token_encoder() -> Any | None:
    try:
        encoder = tiktoken.get_encoding(TIKTOKEN_ENCODING_NAME)
        encoder.encode('', disallowed_special=())
        return encoder
    except Exception:
        log.exception('tiktoken is unavailable; falling back to approximate token estimation')
        return None


def _serialized_token_count(encoder: Any | None, value: Any) -> int:
    try:
        text = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    except (TypeError, ValueError):
        return _estimate_tokens(value)
    count = _token_count(encoder, text) if encoder is not None else None
    return count if count is not None else _estimate_tokens(text)


def estimate_body_tokens(body: dict) -> int:
    """Estimate tokens in provider-visible messages and request extras."""
    if not isinstance(body, dict) or not isinstance(body.get('messages'), list):
        return 0
    encoder = _token_encoder()

    total = 3
    extras = {key: body[key] for key in _BODY_TOKEN_EXTRA_KEYS if key in body and body[key] not in (None, {}, [])}
    for message in body['messages']:
        if not isinstance(message, dict):
            continue
        payload = {key: message[key] for key in _TOKEN_MESSAGE_KEYS if key in message}
        sanitized, media_count = _sanitize_token_value(payload)
        total += 4 + _serialized_token_count(encoder, sanitized) + media_count * 1000
    if extras:
        total += 4 + _serialized_token_count(encoder, extras)
    return total


def estimate_send_breakdown(body: dict) -> dict:
    groups: dict[str, list[dict]] = {'system': [], 'summary': [], 'conversation': []}
    for message in body.get('messages') or []:
        if not isinstance(message, dict):
            continue
        if message.get('role') == 'system':
            groups['system'].append(message)
        elif message.get('role') == 'user' and (get_content_from_message(message) or '').startswith(
            '<auto_compaction_context>'
        ):
            groups['summary'].append(message)
        else:
            groups['conversation'].append(message)
    breakdown = {
        key: estimate_body_tokens({'messages': messages}) - 3 if messages else 0 for key, messages in groups.items()
    }
    breakdown['tools'] = estimate_body_tokens({'messages': [], 'tools': body['tools']}) - 3 if body.get('tools') else 0
    return breakdown


def estimate_text_tokens(text: str) -> int:
    encoder = _token_encoder()
    count = _token_count(encoder, text) if encoder is not None else None
    return count if count is not None else _estimate_tokens(text)


def estimate_provider_tokens(body: dict) -> int:
    messages = body.get('messages')
    if not isinstance(messages, list):
        return 0
    for index in range(len(messages) - 1, -1, -1):
        input_tokens = messages[index].get(CONTEXT_COMPACTION_USAGE_ANCHOR_KEY)
        if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens <= 0:
            continue
        suffix = estimate_body_tokens({'messages': messages[index:]})
        return input_tokens + max(0, suffix - 3)
    return estimate_body_tokens(body)


def find_safe_compaction_boundary(
    messages: list[dict],
    transient_patterns: tuple[re.Pattern[str], ...] = (),
    *,
    allow_tool_rounds: bool = False,
    limit: int | None = None,
) -> int:
    """Return the latest user-turn boundary that keeps tool pairs intact; system messages never block a cut."""
    target = len(messages) - 1 if limit is None else limit
    events = []
    right_requested: Counter[str] = Counter()
    right_completed: Counter[str] = Counter()
    for message in messages:
        requested = Counter(
            call['id']
            for call in message.get('tool_calls') or []
            if isinstance(call, dict) and isinstance(call.get('id'), str)
        )
        completed = Counter(
            [message['tool_call_id']]
            if message.get('role') == 'tool' and isinstance(message.get('tool_call_id'), str)
            else []
        )
        persistent_user = message.get('role') == 'user' and not _is_transient_message(message, transient_patterns)
        events.append((requested, completed, persistent_user))
        right_requested.update(requested)
        right_completed.update(completed)

    left_requested: Counter[str] = Counter()
    left_completed: Counter[str] = Counter()

    def invalid(tool_id: str) -> bool:
        left_request = left_requested[tool_id] > 0
        left_result = left_completed[tool_id] > 0
        right_request = right_requested[tool_id] > 0
        right_result = right_completed[tool_id] > 0
        return (
            left_request != left_result
            or (right_result and not right_request)
            or (left_request and right_result)
            or (right_request and left_result)
        )

    invalid_ids = {tool_id for tool_id in right_requested.keys() | right_completed.keys() if invalid(tool_id)}
    persistent_users = 0
    selected = 0
    completed_round = 0

    def follows_complete_tool_round(boundary: int) -> bool:
        cursor = boundary - 1
        while cursor >= 0 and messages[cursor].get('role') == 'system':
            cursor -= 1
        completed: Counter[str] = Counter()
        while cursor >= 0 and messages[cursor].get('role') == 'tool':
            tool_id = messages[cursor].get('tool_call_id')
            if isinstance(tool_id, str):
                completed[tool_id] += 1
            cursor -= 1
        if not completed or cursor < 0:
            return False
        requested = Counter(
            call['id']
            for call in messages[cursor].get('tool_calls') or []
            if isinstance(call, dict) and isinstance(call.get('id'), str)
        )
        return messages[cursor].get('role') == 'assistant' and requested == completed

    for boundary, message in enumerate(messages):
        if boundary > target:
            break
        if persistent_users > 0 and events[boundary][2] and not invalid_ids:
            selected = boundary
        if (
            allow_tool_rounds
            and persistent_users > 0
            and boundary > 0
            and message.get('role') == 'assistant'
            and follows_complete_tool_round(boundary)
            and not invalid_ids
        ):
            completed_round = boundary

        requested, completed, persistent_user = events[boundary]
        for tool_id in requested.keys() | completed.keys():
            left_requested[tool_id] += requested[tool_id]
            left_completed[tool_id] += completed[tool_id]
            right_requested[tool_id] -= requested[tool_id]
            right_completed[tool_id] -= completed[tool_id]
            if invalid(tool_id):
                invalid_ids.add(tool_id)
            else:
                invalid_ids.discard(tool_id)
        if persistent_user:
            persistent_users += 1
    return max(selected, completed_round)


def _is_forced_tool_choice(value: Any) -> bool:
    if isinstance(value, dict):
        return value.get('type') not in {'auto', 'none'}
    return isinstance(value, str) and value not in {'auto', 'none'}


def _is_forced_function_call(value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value.get('name'))
    return isinstance(value, str) and value not in {'auto', 'none'}


_SUMMARY_RESPONSE_CONTROL_KEYS = (
    'max_tokens',
    'max_completion_tokens',
    'max_output_tokens',
    'num_predict',
    'stop',
    'response_format',
    'format',
    'n',
)


def _shared_prefix_payload(prefix_body: dict) -> dict:
    """The chat's send as a summary request, without the controls that would cut or shape the summary."""
    payload = {key: value for key, value in prefix_body.items() if key not in {'messages', 'metadata'}}
    payload.pop('previous_response_id', None)
    payload.pop('stream_options', None)
    for values in (payload, payload.get('params'), payload.get('options')):
        if isinstance(values, dict):
            for scope in (values, values.get('custom_params')):
                if isinstance(scope, dict):
                    for key in _SUMMARY_RESPONSE_CONTROL_KEYS:
                        scope.pop(key, None)
                    if isinstance(scope.get('text'), dict):
                        scope['text'] = {key: value for key, value in scope['text'].items() if key != 'format'}
    if payload.get('tools') and _is_forced_tool_choice(payload.get('tool_choice')):
        payload['tool_choice'] = 'none'
    elif not payload.get('tools'):
        payload.pop('tool_choice', None)
    if payload.get('functions') and _is_forced_function_call(payload.get('function_call')):
        payload['function_call'] = 'none'
    elif not payload.get('functions'):
        payload.pop('function_call', None)
    return payload


def _inherit_model_max_tokens(task_model_params: dict, model: dict) -> dict:
    if task_model_params:
        return task_model_params
    max_tokens = model.get('info', {}).get('params', {}).get('max_tokens')
    if max_tokens is None or max_tokens == '':
        return {}
    return {'max_tokens': max_tokens}


async def _generate_summary(
    request,
    user,
    model_id: str,
    models: dict,
    compacted_messages: list[dict],
    recent_messages: list[dict],
    previous_summary: str | None,
    summary_prompt_template: str,
    transient_patterns: tuple[re.Pattern[str], ...] = (),
    *,
    previous_summary_meta: dict | None = None,
    externalized_refs_enable: bool = False,
    externalized_refs_token_threshold: int = 10000,
    prefix_body: dict | None = None,
) -> str:
    from open_webui.utils.chat import generate_chat_completion
    from open_webui.utils.middleware import apply_message_user_access, convert_url_images_to_base64
    from open_webui.utils.models import add_tether_model

    models = await add_tether_model(request, user, model_id, models)

    task_config = await Config.get_many(
        'system_model.params',
        'chat.context_compaction.model',
    )
    context_compaction_model = task_config.get('chat.context_compaction.model')
    compaction_model_id = context_compaction_model if context_compaction_model in models else model_id
    if compaction_model_id not in models:
        raise ValueError('No available model for context compaction')

    custom_prompt = summary_prompt_template.strip()
    legacy_transcript_prompt = bool(
        custom_prompt
        and (
            _SUMMARY_TRANSCRIPT_VARIABLE_RE.search(custom_prompt)
            or '{{PREVIOUS_SUMMARY}}' in custom_prompt
            or _SUMMARY_PROMPT_VARIABLE_RE.search(custom_prompt)
        )
    )
    compacted_messages = _drop_rendered_summary_once(
        compacted_messages,
        previous_summary,
        previous_summary_meta,
    )
    recent_messages = _drop_rendered_summary_once(
        recent_messages,
        previous_summary,
        previous_summary_meta,
    )
    all_messages = [*compacted_messages, *recent_messages]
    if externalized_refs_enable and (prefix_body is None or legacy_transcript_prompt):
        all_messages = await project_tool_refs(
            all_messages,
            threshold_tokens=externalized_refs_token_threshold,
            count_tokens=estimate_text_tokens,
        )
        compacted_messages = all_messages[: len(compacted_messages)]
        recent_messages = all_messages[len(compacted_messages) :]

    summary_prompt_template = custom_prompt or DEFAULT_CONTEXT_COMPACTION_PROMPT
    summary_prompt_template = await prompt_template(summary_prompt_template, user)
    prompt_compacted_messages = compacted_messages
    prompt_all_messages = [*prompt_compacted_messages, *recent_messages]
    prompt = replace_prompt_variable(
        summary_prompt_template,
        get_last_persistent_user_message(prompt_all_messages, transient_patterns) or '',
    )
    if custom_prompt:

        def with_tool_calls(messages: list[dict]) -> list[dict]:
            # The text-only prompt formatter otherwise omits tool names and arguments.
            return [
                {
                    **message,
                    'content': f'{get_content_from_message(message) or ""}\n[TOOL CALLS] {JSONCodec.dumps(message["tool_calls"])}',
                }
                if message.get('tool_calls')
                else message
                for message in messages
            ]

        prompt = replace_messages_variable(prompt, with_tool_calls(prompt_all_messages))
        prompt = replace_messages_variable(prompt, with_tool_calls(prompt_compacted_messages), 'COMPACTED_MESSAGES')
        prompt = replace_messages_variable(prompt, with_tool_calls(recent_messages), 'RECENT_MESSAGES')
        prompt = prompt_variables_template(prompt, {'{{PREVIOUS_SUMMARY}}': previous_summary or ''})
    if legacy_transcript_prompt and previous_summary and '{{PREVIOUS_SUMMARY}}' not in custom_prompt:
        prompt = f'{render_summary_message(previous_summary, previous_summary_meta)["content"]}\n\n{prompt}'

    shared_prefix = (
        prefix_body is not None and not legacy_transcript_prompt and compaction_model_id == prefix_body.get('model')
    )
    if legacy_transcript_prompt:
        summary_messages = [{'role': 'user', 'content': prompt}]
    elif prefix_body is not None:
        summary_messages = [*prefix_body['messages'], {'role': 'user', 'content': prompt}]
        if not shared_prefix:
            summary_messages = _split_leading_system_messages(summary_messages)[1]
    else:
        summary_messages = _without_boundary_marker(
            await asyncio.to_thread(copy.deepcopy, compacted_messages),
        )
        if previous_summary:
            summary_messages.insert(0, render_summary_message(previous_summary, previous_summary_meta))
        summary_messages.append({'role': 'user', 'content': prompt})
    summary_metadata = dict(request.state.metadata) if hasattr(request.state, 'metadata') else {}
    summary_metadata.pop('tools', None)
    summary_metadata.pop('files', None)
    summary_metadata.pop('message_id', None)
    summary_metadata['task'] = 'context_compaction'
    summary_scope = {
        **request.scope,
        'state': {**(request.scope.get('state') or {}), 'metadata': summary_metadata},
    }
    summary_request = Request(summary_scope, receive=request.receive)
    if shared_prefix:
        # Tools, system prompt and request parameters such as thinking all lead the provider's cached prefix.
        payload = {
            **_shared_prefix_payload(prefix_body),
            'model': compaction_model_id,
            'messages': summary_messages,
            'stream': False,
            'metadata': summary_metadata,
        }
    else:
        system_model_params = task_config.get('system_model.params') or {}
        if not isinstance(system_model_params, dict):
            system_model_params = {}
        system_model_params = {
            key: value for key, value in system_model_params.items() if value is not None and value != ''
        }
        system_model_params = _inherit_model_max_tokens(system_model_params, models[compaction_model_id])
        task_capabilities = models[compaction_model_id].get('info', {}).get('meta', {}).get('capabilities') or {}
        if compaction_model_id != model_id:
            summary_messages = _unsupported_media_as_text(summary_messages, task_capabilities)
        if prefix_body is None and not legacy_transcript_prompt:
            await apply_message_user_access([message for message in summary_messages if 'user_id' in message], user)
            summary_messages = strip_empty_content_blocks(
                (await convert_url_images_to_base64({'messages': summary_messages}, user=user))['messages']
            )
        payload_messages = _summary_provider_messages(summary_messages)
        payload = {
            'model': compaction_model_id,
            'messages': payload_messages,
            'stream': False,
            'metadata': summary_metadata,
        }
        payload = apply_params_to_form_data(payload, models[compaction_model_id], system_model_params)
        for key in _SUMMARY_TOOL_KEYS:
            payload.pop(key, None)
    # Keep bypass_system_prompt: the router must not add the model's system prompt; a shared prefix already carries the chat's.
    response = await generate_chat_completion(summary_request, form_data=payload, user=user, bypass_system_prompt=True)
    try:
        return await _response_text(response)
    except _SummaryToolCallError:
        if not any(key in payload for key in _SUMMARY_TOOL_KEYS):
            raise
    response = await generate_chat_completion(
        summary_request,
        form_data={key: value for key, value in payload.items() if key not in _SUMMARY_TOOL_KEYS},
        user=user,
        bypass_system_prompt=True,
    )
    return await _response_text(response)


async def _stream_summary_payload(response: StreamingResponse) -> dict:
    from open_webui.utils.response import handle_responses_streaming_event

    iterator = response.body_iterator.__aiter__()
    parser = _SSEParser()
    mode = None
    output = []
    chat_parts: list[str] = []
    completed = False

    def consume(tokens: list[tuple[str, Any]]) -> None:
        nonlocal mode, output, completed
        for kind, value in tokens:
            if kind == 'unsafe':
                raise RuntimeError('Context compaction model returned an invalid event stream')
            event_name, data = value
            if data.strip() == '[DONE]':
                continue
            try:
                payload = JSONCodec.loads(data)
            except Exception as exc:
                raise RuntimeError('Context compaction model returned an invalid event stream') from exc
            if not isinstance(payload, dict):
                raise RuntimeError('Context compaction model returned an invalid event stream')
            if event_name == 'error' or payload.get('error') or payload.get('type') == 'error':
                raise RuntimeError(f'Context compaction model failed: {payload.get("error") or payload}')

            event_type = payload.get('type') or event_name
            if isinstance(event_type, str) and event_type.startswith('response.'):
                if mode == 'chat':
                    raise RuntimeError('Context compaction model returned an invalid event stream')
                mode = 'responses'
                response_data = payload.get('response')
                if event_type in {'response.failed', 'response.incomplete'} or (
                    isinstance(response_data, dict)
                    and (
                        response_data.get('status') not in (None, 'completed', 'in_progress')
                        or response_data.get('incomplete_details')
                    )
                ):
                    raise RuntimeError('Context compaction model stopped before completing the summary')
                if payload.get('type') != event_type:
                    payload = {**payload, 'type': event_type}
                output, metadata = handle_responses_streaming_event(payload, output)
                if metadata and metadata.get('error'):
                    raise RuntimeError(f'Context compaction model failed: {metadata["error"]}')
                if metadata and metadata.get('done'):
                    completed = True
                continue

            if mode == 'responses':
                raise RuntimeError('Context compaction model returned an invalid event stream')
            mode = 'chat'
            choices = payload.get('choices')
            if not choices and payload.get('usage') is not None:
                continue
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise RuntimeError('Context compaction model returned multiple choices')
            choice = choices[0]
            if choice.get('index', 0) != 0:
                raise RuntimeError('Context compaction model returned multiple choices')
            delta = choice.get('delta') or choice.get('message') or {}
            if not isinstance(delta, dict):
                raise RuntimeError('Context compaction model returned an invalid event stream')
            if delta.get('tool_calls') or delta.get('function_call'):
                raise _SummaryToolCallError('Context compaction model requested a tool instead of returning a summary')
            content = delta.get('content')
            if isinstance(content, str):
                chat_parts.append(content)
            finish_reason = choice.get('finish_reason')
            if finish_reason in (None, ''):
                continue
            if finish_reason in {'tool_calls', 'function_call'}:
                raise _SummaryToolCallError('Context compaction model requested a tool instead of returning a summary')
            if finish_reason != 'stop':
                raise RuntimeError('Context compaction model stopped before completing the summary')
            completed = True

    try:
        async for chunk in iterator:
            if not isinstance(chunk, (bytes, str)):
                raise RuntimeError('Context compaction model returned an invalid event stream')
            consume(parser.feed(chunk))
        consume(parser.flush())
    finally:
        await _close_stream_response(response, iterator)

    if not completed:
        raise RuntimeError('Context compaction model stopped before completing the summary')
    if mode == 'responses':
        return {'status': 'completed', 'output': output}
    return {
        'choices': [
            {
                'message': {'content': ''.join(chat_parts)},
                'finish_reason': 'stop',
            }
        ]
    }


async def _response_text(response: Any) -> str:
    if isinstance(response, list) and len(response) == 1:
        response = response[0]

    if isinstance(response, StreamingResponse):
        if response.status_code >= 400:
            await _close_stream_response(response, response.body_iterator.__aiter__())
            raise RuntimeError(f'Context compaction model returned HTTP {response.status_code}')
        response = await _stream_summary_payload(response)

    if isinstance(response, JSONResponse):
        if response.status_code >= 400:
            raise RuntimeError(f'Context compaction model returned HTTP {response.status_code}')
        try:
            response = JSONCodec.loads(response.body.decode('utf-8', 'replace'))
        except Exception as exc:
            raise RuntimeError('Context compaction model returned invalid JSON') from exc

    if not isinstance(response, dict):
        raise RuntimeError('Context compaction model returned an unsupported response')
    if response.get('error'):
        raise RuntimeError(f'Context compaction model failed: {response["error"]}')

    choices = response.get('choices') or []
    if choices:
        if len(choices) != 1:
            raise RuntimeError('Context compaction model returned multiple choices')
        choice = choices[0]
        message = choice.get('message') or {}
        if message.get('tool_calls') or message.get('function_call'):
            raise _SummaryToolCallError('Context compaction model requested a tool instead of returning a summary')
        if choice.get('finish_reason') not in (None, 'stop'):
            raise RuntimeError('Context compaction model stopped before completing the summary')
        content = message.get('content')
        if isinstance(content, str) and content.strip():
            return content.strip()
        raise RuntimeError('Context compaction model returned an empty summary')

    if response.get('status') not in (None, 'completed') or response.get('incomplete_details'):
        raise RuntimeError('Context compaction model stopped before completing the summary')
    parts = []
    for item in response.get('output') or []:
        if not isinstance(item, dict):
            continue
        if item.get('type') in {'function_call', 'tool_call'}:
            raise _SummaryToolCallError('Context compaction model requested a tool instead of returning a summary')
        if item.get('status') not in (None, 'completed'):
            raise RuntimeError('Context compaction model stopped before completing the summary')
        for content in item.get('content') or []:
            if isinstance(content, dict):
                parts.append(content.get('text') or content.get('content') or '')
    summary = '\n'.join(part for part in parts if isinstance(part, str) and part.strip()).strip()
    if not summary:
        raise RuntimeError('Context compaction model returned an empty summary')
    return summary


def _estimate_tokens(value: Any) -> int:
    if value is None:
        return 0

    if not isinstance(value, str):
        try:
            value = JSONCodec.dumps(value, ensure_ascii=False)
        except Exception:
            value = str(value)

    if not value:
        return 0

    return max(1, len(value) // 4)


_SSE_FIELDS = ('data', 'event', 'id', 'retry')


class _SSEParser:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder('utf-8')('replace')
        self._buffer = ''
        self._data: list[str] = []
        self._event = ''

    def feed(self, chunk: bytes | str) -> list[tuple[str, Any]]:
        text = self._decoder.decode(chunk, final=False) if isinstance(chunk, bytes) else str(chunk)
        return self._process(text, final=False)

    def flush(self) -> list[tuple[str, Any]]:
        return self._process(self._decoder.decode(b'', final=True), final=True)

    def _process(self, text: str, *, final: bool) -> list[tuple[str, Any]]:
        self._buffer += text
        tokens: list[tuple[str, Any]] = []
        while self._buffer:
            cr = self._buffer.find('\r')
            lf = self._buffer.find('\n')
            positions = [position for position in (cr, lf) if position >= 0]
            if not positions:
                break
            index = min(positions)
            if self._buffer[index] == '\r' and index == len(self._buffer) - 1 and not final:
                break
            width = 2 if self._buffer[index : index + 2] == '\r\n' else 1
            line = self._buffer[:index]
            self._buffer = self._buffer[index + width :]
            tokens.extend(self._process_line(line))

        if final and self._buffer:
            line, self._buffer = self._buffer, ''
            tokens.extend(self._process_line(line))
        if final:
            event = self._consume_event()
            if event is not None:
                tokens.append(('event', event))
        return tokens

    def _process_line(self, line: str) -> list[tuple[str, Any]]:
        if line == '':
            event = self._consume_event()
            return [('event', event)] if event is not None else []
        if line.startswith(':'):
            return []
        field, separator, value = line.partition(':')
        if field not in _SSE_FIELDS:
            return [('unsafe', None)]
        if separator and value.startswith(' '):
            value = value[1:]
        if field == 'data':
            self._data.append(value if separator else '')
        elif field == 'event':
            self._event = value if separator else ''
        return []

    def _consume_event(self) -> tuple[str, str] | None:
        if not self._data:
            self._event = ''
            return None
        event = self._event, '\n'.join(self._data)
        self._data = []
        self._event = ''
        return event


async def _close_stream_response(response: StreamingResponse, iterator) -> None:
    close = getattr(iterator, 'aclose', None)
    if callable(close):
        try:
            await close()
        except Exception:
            log.debug('Failed to close context compaction stream iterator', exc_info=True)
    background = response.background
    response.background = None
    if background is not None:
        try:
            await background()
        except Exception:
            log.debug('Failed to close context compaction stream background task', exc_info=True)
