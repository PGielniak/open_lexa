"""Route transcripts to one MCP tool call.

One Chat Completions request with every tool (function calling) produces a
:class:`Decision`, which is then validated against the tool's JSON Schema,
announced and dispatched.

Before that, :mod:`fast_path` recognises fixed transport/volume phrases
("stop", "głośność na 20") when the LLM settings enable it (``source=fast``,
no model call).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator

from . import fast_path
from .announce import FAILED, NOT_UNDERSTOOD, order as announce_order
from .handlers.base import ANNOUNCEMENT, AnnouncementGate
from .metrics import endpoint_host, record_usage

LOG = logging.getLogger('open_lexa.tool_agent')
SYSTEM = ('Jesteś polskim asystentem głosowym. Użyj dostępnego narzędzia tylko, '
          'gdy wypowiedź jednoznacznie o to prosi. Dla szumu, rozmowy w tle lub '
          'nieobsługiwanej prośby nie wywołuj narzędzia. Nie wymyślaj parametrów.')


@dataclass
class Decision:
    """The tool to run (``None`` = nothing understood) and its arguments."""

    tool: str | None
    arguments: dict = field(default_factory=dict)
    source: str = 'llm'
    reply: str | None = None
    duration_ms: int | None = None

    def meta(self) -> dict:
        meta = {'source': self.source, 'tool': self.tool}
        if self.duration_ms is not None:
            meta['duration_ms'] = self.duration_ms
        return meta


def _announce(announce, key, session, error=None):
    """Spoken confirmation or error; announcer failures never block the tool."""
    if announce is None:
        return
    try:
        if error is None:
            announce(key, session=session)
        else:
            announce(key, session=session, error=error)
    except Exception:
        LOG.warning('announce_error session=%s key=%s', session or '-', key, exc_info=True)


def _dispatch_announced(announce, dispatcher, decision, *, text, session, stem):
    """Run the tool with its confirmation clip; returns ``(execution, finished, mode)``.

    The clip must not hold up the action (see :func:`announce.order`):

    * ``after``: the tool runs first; :func:`process` plays the clip only when
      it was handled (a failed stop says only FAILED).
    * ``overlap``: the clip plays on a thread while the handler resolves the
      station/favorite/Spotify item; the handler waits on the gate (opened when
      the clip has ended) before it changes playback, so the clip is never cut
      and the stream start does not race the clip.
    * ``before``: clip, then tool, as before.

    ``finished`` is the monotonic time the dispatch completed. An overlapping clip
    is always joined before returning, so it never overlaps a FAILED clip or
    the next command.
    """
    name = decision.tool
    handler = (getattr(dispatcher, 'routes', None) or {}).get(name)
    mode = announce_order(name, overlaps=bool(getattr(handler, 'overlaps_announcement', False)))
    waited = 0.0
    thread = None
    if mode == 'before':
        started = time.monotonic()
        _announce(announce, name, session)
        waited = time.monotonic() - started
    gate = AnnouncementGate()
    if mode == 'overlap' and announce is not None:
        def play():
            try:
                _announce(announce, name, session)
            finally:
                gate.done.set()
        thread = threading.Thread(target=play, name='announce', daemon=True)
        thread.start()
    token = ANNOUNCEMENT.set(gate if thread is not None else None)
    try:
        execution = dispatcher.dispatch(decision.tool, decision.arguments,
                                        source=decision.source, text=text,
                                        session=session, stem=stem)
    finally:
        finished = time.monotonic()
        ANNOUNCEMENT.reset(token)
        if thread is not None:
            thread.join()
            waited = gate.waited
    LOG.info('announce_wait session=%s tool=%s order=%s duration_ms=%d',
             session or '-', name, mode, round(waited * 1000))
    return execution, finished, mode


def _stat(llm, key, value=None, increment=0):
    stats = getattr(llm, 'stats', None)
    if not isinstance(stats, dict):
        return
    if increment:
        stats[key] = stats.get(key, 0) + increment
    else:
        stats[key] = value


def _record(api, model, llm, usage) -> None:
    """Token metrics; called before any validation, since rejected answers are billed too."""
    record_usage(api, model, endpoint_host(getattr(llm, 'settings', {}).get('url')), usage)


def decide_chat(text, tools, llm, session=None) -> Decision:
    """Chat Completions tool calling over every tool."""
    params = {'model': llm.model, 'messages': [
        {'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}]}
    if tools:
        params.update(tools=[tool.to_openai() for tool in tools], tool_choice='auto',
                      parallel_tool_calls=False)
    started = time.monotonic()
    request_status = 'failed'
    try:
        result = llm.client.chat.completions.create(**params)
        request_status = 'ok'
        _record('chat', llm.model, llm, getattr(result, 'usage', None))
    finally:
        duration = round((time.monotonic() - started) * 1000)
        _stat(llm, 'latency_ms', duration)
        LOG.info('llm_request session=%s model=%s status=%s duration_ms=%d',
                 session or '-', llm.model, request_status, duration)
    if not result.choices:
        raise ValueError('LLM returned no choices')
    if getattr(result.choices[0], 'finish_reason', None) in ('length', 'content_filter'):
        raise ValueError('LLM response was truncated or filtered')
    message = result.choices[0].message
    calls = getattr(message, 'tool_calls', None) or []
    if len(calls) > 1:
        raise ValueError('LLM returned more than one tool call')
    if not calls:
        return Decision(None, source='llm', reply=getattr(message, 'content', None),
                        duration_ms=duration)
    arguments = json.loads(calls[0].function.arguments)
    return Decision(calls[0].function.name, arguments, source='llm', duration_ms=duration)


def process(text, llm, dispatcher, *, session=None, stem=None, announce=None,
            receive_started=None):
    """Decide on at most one MCP tool call and run it.

    Fixed phrases go through :func:`fast_path.match` when ``llm.fast_path`` is
    set; everything else is decided by the model, never by regex.

    ``announce(key, session=...)`` is called with the tool name after the call
    was validated (before, while or after it runs, see
    :func:`_dispatch_announced`), with ``'not_understood'`` when no tool was
    chosen, and with ``'failed'`` (plus ``error=``) when the decision, the tool
    call validation or the tool itself failed or was skipped.

    ``receive_started`` is the monotonic time of the first accepted UDP packet.
    Log end-to-end latency only when a tool dispatch completes, before any
    failure announcement. Missing receive timestamps are not approximated.
    """
    if not text or not text.strip():
        LOG.info('agent_result session=%s status=empty', session or '-')
        return {'status': 'empty', 'executions': []}
    if llm is None:
        LOG.warning('agent_result session=%s status=unavailable', session or '-')
        _announce(announce, FAILED, session, error='LLM is not configured')
        return {'status': 'unavailable', 'error': 'LLM is not configured', 'executions': []}
    discovery_started = time.monotonic()
    tools = dispatcher.list_tools() if dispatcher else []
    LOG.info('mcp_discovery session=%s tools=%d duration_ms=%d', session or '-',
             len(tools), round((time.monotonic() - discovery_started) * 1000))
    by_name = {tool.name: tool for tool in tools}
    fast = fast_path.match(text, by_name) if getattr(llm, 'fast_path', False) else None
    if fast is not None:
        _stat(llm, 'fast_path_hits', increment=1)
    else:
        _stat(llm, 'calls', increment=1)
    try:
        if fast is not None:
            decision = Decision(fast[0], fast[1], source='fast', duration_ms=0)
        else:
            decision = decide_chat(text, tools, llm, session)
        # One line per decision, labelled by path (fast / llm), for Grafana.
        LOG.info('agent_decision session=%s source=%s tool=%s duration_ms=%d', session or '-',
                 decision.source, decision.tool or 'none', decision.duration_ms or 0)
        meta = decision.meta()
        if decision.tool is None:
            LOG.info('agent_result session=%s status=no_tool source=%s', session or '-',
                     decision.source)
            _announce(announce, NOT_UNDERSTOOD, session)
            return {'status': 'no_tool', 'reply': decision.reply, 'decision': meta,
                    'executions': []}
        name, arguments = decision.tool, decision.arguments
        if name not in by_name:
            raise ValueError(f'unknown MCP tool {name!r}')
        if not isinstance(arguments, dict):
            raise ValueError('tool arguments must be an object')
        Draft202012Validator.check_schema(dict(by_name[name].input_schema))
        Draft202012Validator(dict(by_name[name].input_schema)).validate(arguments)
        execution, tool_finished, mode = _dispatch_announced(
            announce, dispatcher, decision, text=text, session=session, stem=stem)
        if execution is None:
            raise ValueError(f'MCP tool {name!r} is no longer available')
        if receive_started is not None:
            LOG.info('request_tool_total session=%s tool=%s status=%s duration_ms=%d',
                     session or '-', name, execution['status'],
                     round(max(0, tool_finished - receive_started) * 1000))
        if execution['status'] != 'handled':
            _announce(announce, FAILED, session,
                      error=execution.get('error') or f"tool {name} {execution['status']}")
        elif mode == 'after':
            _announce(announce, name, session)
        return {'status': execution['status'], 'decision': meta,
                'executions': [execution]}
    except Exception as exc:
        _stat(llm, 'failures', increment=1)
        LOG.exception('agent_result session=%s status=failed', session or '-')
        _announce(announce, FAILED, session, error=str(exc))
        return {'status': 'failed', 'error': str(exc)[:500], 'executions': []}
