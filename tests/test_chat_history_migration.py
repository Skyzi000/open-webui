import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa

BACKEND = Path(__file__).resolve().parents[1] / 'backend'
OLD_SCHEMA = '9f6c2a8d1b43'
POSTGRES_URL = os.environ.get('FORK_TEST_POSTGRES_URL')

UPGRADE_TO = """
import sys
from alembic import command
from alembic.config import Config
from open_webui.config import OPEN_WEBUI_DIR, run_migrations

if sys.argv[1] == 'head':
    run_migrations()
else:
    config = Config(OPEN_WEBUI_DIR / 'alembic.ini')
    config.set_main_option('script_location', str(OPEN_WEBUI_DIR / 'migrations'))
    command.upgrade(config, sys.argv[1])
"""


def _upgrade(url: str, revision: str) -> None:
    env = {
        **os.environ,
        'DATABASE_URL': url,
        'ENABLE_DB_MIGRATIONS': 'False',
        'PYTHONPATH': str(BACKEND),
        'WEBUI_SECRET_KEY': 'local-test-only',
    }
    result = subprocess.run(
        [sys.executable, '-c', UPGRADE_TO, revision], env=env, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-3000:]


def _row_values(table: sa.Table, values: dict) -> dict:
    now = int(time.time())
    defaults = {sa.Boolean: False, sa.BigInteger: now, sa.Integer: now, sa.JSON: {}, sa.Text: '', sa.String: ''}
    row = dict(values)
    for column in table.columns:
        if column.name in row or column.nullable or column.server_default is not None:
            continue
        row[column.name] = next((value for kind, value in defaults.items() if isinstance(column.type, kind)), '')
    return row


def _seed_old_fork_chat(url: str) -> None:
    call = {'type': 'function_call', 'id': 'fc_1', 'call_id': 'call-1', 'name': 'lookup', 'arguments': '{}'}
    answer = {'type': 'message', 'id': 'msg_1', 'content': [{'type': 'output_text', 'text': 'answer'}]}
    blob_messages = {
        'u1': {'id': 'u1', 'parentId': None, 'childrenIds': ['a1'], 'role': 'user', 'content': 'q1'},
        'a1': {'id': 'a1', 'parentId': 'u1', 'childrenIds': ['u2'], 'role': 'assistant', 'content': 'answer'},
        'u2': {'id': 'u2', 'parentId': 'a1', 'childrenIds': ['a2'], 'role': 'user', 'content': 'q2'},
        'a2': {'id': 'a2', 'parentId': 'u2', 'childrenIds': ['u3'], 'role': 'assistant', 'content': 'a2'},
        'u3': {'id': 'u3', 'parentId': 'a2', 'childrenIds': ['a3'], 'role': 'user', 'content': 'q3'},
        'a3': {'id': 'a3', 'parentId': 'u3', 'childrenIds': [], 'role': 'assistant', 'content': 'a3'},
    }
    blob_messages['u1']['contextSummary'] = None
    blob_messages['a1']['output'] = [call, answer]
    blob_messages['u2']['contextSummary'] = 'STALE'
    blob_messages['a2']['contextSummary'] = 'BLOB-A2'
    blob_messages['u3']['context_summary'] = None
    blob_messages['a3']['contextSummary'] = 'BLOB-ONLY'
    row_summaries = {'u1': 'ROW-U1', 'a1': 'ROW-A1', 'u2': 'ROW-U2', 'a2': None, 'u3': None}

    engine = sa.create_engine(url)
    try:
        metadata = sa.MetaData()
        chat = sa.Table('chat', metadata, autoload_with=engine)
        chat_message = sa.Table('chat_message', metadata, autoload_with=engine)
        assert 'data' not in chat_message.columns
        with engine.begin() as connection:
            connection.execute(
                sa.insert(chat),
                _row_values(
                    chat,
                    {
                        'id': 'chat',
                        'user_id': 'user-1',
                        'title': 'chat',
                        'chat': {'title': 'chat', 'history': {'currentId': 'a3', 'messages': blob_messages}},
                        'current_message_id': 'a3',
                    },
                ),
            )
            for message_id, summary in row_summaries.items():
                message = blob_messages[message_id]
                output = [{**call, 'contextSummary': 'NESTED'}, answer] if message_id == 'a1' else None
                connection.execute(
                    sa.insert(chat_message),
                    _row_values(
                        chat_message,
                        {
                            'id': f'chat-{message_id}',
                            'chat_id': 'chat',
                            'user_id': 'user-1',
                            'role': message['role'],
                            'parent_id': message['parentId'],
                            'content': message['content'],
                            'output': output,
                            'context_summary': summary,
                        },
                    ),
                )
    finally:
        engine.dispose()


def _messages(url: str) -> tuple[dict, dict]:
    from open_webui.models.chat_messages import ChatMessage, ChatMessages

    engine = sa.create_engine(url)
    try:
        with engine.connect() as connection:
            rows = connection.execute(sa.select(ChatMessage.__table__).where(ChatMessage.chat_id == 'chat')).all()
    finally:
        engine.dispose()
    messages = {row.id.removeprefix('chat-'): ChatMessages.to_message(row) for row in rows}
    data = {row.id.removeprefix('chat-'): row.data or {} for row in rows}
    return messages, data


def _check_upgrade_keeps_row_checkpoints(url: str) -> None:
    _upgrade(url, OLD_SCHEMA)
    _seed_old_fork_chat(url)
    _upgrade(url, 'head')

    messages, data = _messages(url)
    assert {message_id: message.get('contextSummary') for message_id, message in messages.items()} == {
        'u1': 'ROW-U1',
        'a1': 'ROW-A1',
        'u2': 'ROW-U2',
        'a2': 'BLOB-A2',
        'u3': None,
        'a3': 'BLOB-ONLY',
    }
    assert messages['a1']['output'][0]['contextSummary'] == 'NESTED'
    assert not any('contextSummary' in row or 'context_summary' in row for row in data.values())

    # The fork sets a later checkpoint on the column alone; nothing the upgrade left may hide it.
    engine = sa.create_engine(url)
    try:
        with engine.begin() as connection:
            connection.execute(sa.text("UPDATE chat_message SET context_summary = 'LATER' WHERE id = 'chat-u3'"))
    finally:
        engine.dispose()
    assert _messages(url)[0]['u3']['contextSummary'] == 'LATER'


def test_upgrading_a_fork_database_keeps_the_checkpoints_only_its_rows_hold_sqlite(tmp_path):
    _check_upgrade_keeps_row_checkpoints(f'sqlite:///{tmp_path / "webui.db"}')


@pytest.mark.skipif(not POSTGRES_URL, reason='set FORK_TEST_POSTGRES_URL to a PostgreSQL server to run this')
def test_upgrading_a_fork_database_keeps_the_checkpoints_only_its_rows_hold_postgresql():
    admin = sa.create_engine(POSTGRES_URL, isolation_level='AUTOCOMMIT')
    database = f'fork_migration_{uuid.uuid4().hex[:12]}'
    try:
        with admin.connect() as connection:
            connection.execute(sa.text(f'CREATE DATABASE {database}'))
        url = sa.engine.make_url(POSTGRES_URL).set(database=database).render_as_string(hide_password=False)
        _check_upgrade_keeps_row_checkpoints(url)
    finally:
        with admin.connect() as connection:
            connection.execute(sa.text(f'DROP DATABASE IF EXISTS {database} WITH (FORCE)'))
        admin.dispose()
