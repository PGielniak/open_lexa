"""Route transcripts to one MCP tool call.

Two deciders produce the same :class:`Decision`, which is then validated against
the tool's JSON Schema, announced and dispatched:

* ``chat``: one Chat Completions request with every tool (function calling).
* ``decisions``: one OpenAI Decisions API request (``POST /v1/decisions``) picks
  the tool and every closed-set argument (enums, booleans, ``examples`` such as
  radio stations). Integers come from the transcript (:mod:`numbers`). Only
  free-text arguments (e.g. a Spotify query) need a second, small Chat
  Completions request restricted to the chosen tool.

``shadow`` executes the ``chat`` decision and runs ``decisions`` alongside it in
a background thread, logging whether both agree (``decision_shadow``).

Before either, :mod:`fast_path` recognises fixed transport/volume phrases
("stop", "głośność na 20") when the LLM settings enable it (``source=fast``,
no model call, no shadow request).
"""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from . import fast_path
from .announce import FAILED, NOT_UNDERSTOOD, order as announce_order
from .handlers.base import ANNOUNCEMENT, AnnouncementGate
from .metrics import endpoint_host, record_usage
from .numbers import find_integers

LOG = logging.getLogger('open_lexa.tool_agent')
SYSTEM = ('Jesteś polskim asystentem głosowym. Użyj dostępnego narzędzia tylko, '
          'gdy wypowiedź jednoznacznie o to prosi. Dla szumu, rozmowy w tle lub '
          'nieobsługiwanej prośby nie wywołuj narzędzia. Nie wymyślaj parametrów.')
TOOL_INSTRUCTIONS = (
    'Wejście to transkrypcja (po polsku, z rozpoznawania mowy, może zawierać błędy) '
    'wypowiedzi skierowanej do asystenta głosowego sterującego muzyką i domem. '
    'Wybierz narzędzie, które wykonuje polecenie, tylko gdy wypowiedź jednoznacznie '
    'o to prosi. Dla szumu, rozmowy w tle, pytań i próśb, których żadne narzędzie '
    'nie obsługuje, wybierz „none”.')
NONE = 'none'
OTHER = '__other__'
ABSENT = '__absent__'
PRESENT_PROBABILITY = 0.5
MAX_CHOICES = 200
MAX_QUESTIONS = 400  # Decisions API limit per request
SHADOW_WAIT_S = 2.0  # how long the archive waits for the shadow comparison

_SHADOW = ThreadPoolExecutor(max_workers=2, thread_name_prefix='decisions-shadow')
_PLAN_CACHE: dict[str, 'Plan'] = {}
_PLAN_LOCK = threading.Lock()


@dataclass
class Decision:
    """The tool to run (``None`` = nothing understood) and its arguments."""

    tool: str | None
    arguments: dict = field(default_factory=dict)
    source: str = 'llm'
    confidence: float | None = None
    reply: str | None = None
    duration_ms: int | None = None

    @property
    def command(self) -> str | None:  # Dispatcher.dispatch reads ``command``
        return self.tool

    def meta(self) -> dict:
        meta = {'source': self.source, 'tool': self.tool}
        if self.confidence is not None:
            meta['confidence'] = round(self.confidence, 4)
        if self.duration_ms is not None:
            meta['duration_ms'] = self.duration_ms
        return meta


@dataclass(frozen=True)
class ArgPlan:
    """How one tool argument is filled on the Decisions path."""

    name: str
    kind: str  # 'choice' | 'integer' | 'presence' | 'extract'
    required: bool
    question: str | None = None
    values: Mapping[str, Any] = field(default_factory=dict)  # choice value -> argument
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class Plan:
    questions: list
    arguments: Mapping[str, list]  # tool name -> [ArgPlan]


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
        execution = dispatcher.dispatch(decision, text=text, session=session, stem=stem)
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


# --- Decisions question plan -------------------------------------------------------

def _value_key(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _choice(name: str, instructions: str, values: Mapping[str, str | None]) -> dict:
    choices = []
    for value, description in values.items():
        choice = {'value': value}
        if description:
            choice['description'] = description
        choices.append(choice)
    return {'type': 'choice', 'name': name, 'instructions': instructions, 'choices': choices}


def _arg_label(tool, arg: str, schema: Mapping) -> str:
    description = str(schema.get('description') or '').strip()
    label = f'parametr „{arg}”' + (f' ({description})' if description else '')
    return (f'Zakładając, że wypowiedź to polecenie „{tool.name}” ({tool.description}): '
            f'{label}')


def _plan_tool(tool, counter: list, budget: list) -> tuple[list, list]:
    """Questions and argument plans for one tool; ``budget`` = questions left."""
    schema = tool.input_schema if isinstance(tool.input_schema, Mapping) else {}
    properties = schema.get('properties') if isinstance(schema.get('properties'), Mapping) else {}
    required = set(schema.get('required') or ())
    questions, plans = [], []
    for arg, prop in properties.items():
        prop = prop if isinstance(prop, Mapping) else {}
        is_required = arg in required
        kind = prop.get('type')
        values: dict[str, Any] = {}
        open_set = False
        if isinstance(prop.get('enum'), list) and prop['enum']:
            values = {_value_key(v): v for v in prop['enum']}
        elif kind == 'boolean':
            values = {'true': True, 'false': False}
        elif kind == 'string' and isinstance(prop.get('examples'), list) and prop['examples']:
            values = {str(v).strip(): str(v).strip() for v in prop['examples'] if str(v).strip()}
            open_set = True
        if not budget[0] and (values or not is_required) and kind != 'integer':
            # Over the per-request question limit: let the extractor decide.
            plans.append(ArgPlan(arg, 'extract', is_required))
        elif values and len(values) <= MAX_CHOICES:
            budget[0] -= 1
            counter[0] += 1
            question = f'a{counter[0]}'
            labels: dict[str, str | None] = {value: None for value in values}
            if open_set:
                labels[OTHER] = 'Inna wartość, której nie ma na liście.'
                values[OTHER] = OTHER
            if not is_required:
                labels[ABSENT] = 'Wypowiedź nie podaje tej wartości.'
                values[ABSENT] = ABSENT
            questions.append(_choice(question, _arg_label(tool, arg, prop)
                                     + '. Wybierz wartość podaną w wypowiedzi.', labels))
            plans.append(ArgPlan(arg, 'choice', is_required, question, values))
        elif kind == 'integer':
            plans.append(ArgPlan(arg, 'integer', is_required,
                                 minimum=prop.get('minimum'), maximum=prop.get('maximum')))
        elif not is_required:
            budget[0] -= 1
            counter[0] += 1
            question = f'a{counter[0]}'
            questions.append({'type': 'predicate', 'name': question, 'instructions':
                              _arg_label(tool, arg, prop) + '. Czy wypowiedź podaje tę wartość?'})
            plans.append(ArgPlan(arg, 'presence', False, question))
        else:
            plans.append(ArgPlan(arg, 'extract', True))
    return questions, plans


def build_plan(tools) -> Plan:
    """Decisions questions for a tool list; cached until the tools change."""
    key = json.dumps([[t.name, t.description, t.input_schema] for t in tools],
                     ensure_ascii=False, sort_keys=True, default=str)
    with _PLAN_LOCK:
        cached = _PLAN_CACHE.get(key)
    if cached is not None:
        return cached
    tool_choices = {tool.name: tool.description for tool in tools}
    tool_choices[NONE] = ('Brak polecenia: szum, rozmowa w tle, pytanie albo prośba, '
                          'której żadne narzędzie nie obsługuje.')
    questions = [_choice('tool', TOOL_INSTRUCTIONS, tool_choices)]
    arguments, counter, budget = {}, [0], [MAX_QUESTIONS - 1]
    for tool in tools:
        tool_questions, plans = _plan_tool(tool, counter, budget)
        questions += tool_questions
        arguments[tool.name] = plans
    plan = Plan(questions, arguments)
    with _PLAN_LOCK:
        if len(_PLAN_CACHE) >= 8:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = plan
    return plan


def _confidence(answer: Mapping) -> float:
    if answer.get('confidence') is not None:
        return float(answer['confidence'])
    probabilities = [float(p.get('probability') or 0) for p in answer.get('probabilities') or []
                     if isinstance(p, Mapping) and p.get('value') == answer.get('choice')]
    return max(probabilities, default=0.0)


def _integer(text: str, plan: ArgPlan) -> tuple[bool, int | None]:
    """(resolved, value); unresolved means the extractor has to decide."""
    found = []
    for number in find_integers(text):
        if plan.minimum is not None and number < plan.minimum:
            continue
        if plan.maximum is not None and number > plan.maximum:
            continue
        if number not in found:
            found.append(number)
    if len(found) == 1:
        return True, found[0]
    if not found and not plan.required:
        return True, None
    return False, None


# --- deciders ----------------------------------------------------------------------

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


def _extract(text, tool, pending, known, llm, session=None) -> dict:
    """Fill free-text arguments with Chat Completions, forced to the chosen tool."""
    hint = (f' Polecenie to „{tool.name}”. Podaj argumenty: {", ".join(pending)}.'
            + (f' Znane już: {json.dumps(known, ensure_ascii=False)}.' if known else ''))
    started = time.monotonic()
    status = 'failed'
    try:
        result = llm.client.chat.completions.create(
            model=llm.model, messages=[{'role': 'system', 'content': SYSTEM + hint},
                                       {'role': 'user', 'content': text}],
            tools=[tool.to_openai()], parallel_tool_calls=False,
            tool_choice={'type': 'function', 'function': {'name': tool.name}})
        status = 'ok'
        _record('chat', llm.model, llm, getattr(result, 'usage', None))
    finally:
        LOG.info('extract_request session=%s model=%s tool=%s args=%s status=%s duration_ms=%d',
                 session or '-', llm.model, tool.name, ','.join(pending), status,
                 round((time.monotonic() - started) * 1000))
    if not result.choices:
        raise ValueError('LLM returned no choices')
    calls = getattr(result.choices[0].message, 'tool_calls', None) or []
    if not calls:
        return {}
    arguments = json.loads(calls[0].function.arguments)
    if not isinstance(arguments, dict):
        raise ValueError('tool arguments must be an object')
    return arguments


def decide_decisions(text, tools, llm, session=None) -> Decision:
    """Decisions API picks the tool and closed-set arguments in one request."""
    by_name = {tool.name: tool for tool in tools}
    if not tools:
        return Decision(None, source='decisions')
    plan = build_plan(tools)
    threshold = float(getattr(llm, 'decision_threshold', 0.6))
    model = getattr(llm, 'decision_model', 'gpt-6-luna')
    started = time.monotonic()
    status = 'failed'
    try:
        response = llm.decide({'model': model, 'input': text, 'questions': plan.questions})
        status = 'ok'
        _record('decisions', model, llm, (response or {}).get('usage')
                if isinstance(response, Mapping) else getattr(response, 'usage', None))
    finally:
        decided_ms = round((time.monotonic() - started) * 1000)
        _stat(llm, 'decision_latency_ms', decided_ms)
        LOG.info('decision_request session=%s model=%s questions=%d status=%s duration_ms=%d',
                 session or '-', model, len(plan.questions), status, decided_ms)
    answers = {answer.get('name'): answer for answer in (response or {}).get('answers') or []
               if isinstance(answer, Mapping)}
    tool_answer = answers.get('tool')
    if not tool_answer or tool_answer.get('type') != 'choice':
        raise ValueError('Decisions API returned no tool choice')
    name, confidence = tool_answer.get('choice'), _confidence(tool_answer)
    if name != NONE and name not in by_name:
        raise ValueError(f'Decisions API chose unknown tool {name!r}')
    if name == NONE or confidence < threshold:
        LOG.info('decision_result session=%s tool=%s confidence=%.3f status=no_tool',
                 session or '-', name, confidence)
        return Decision(None, source='decisions', confidence=confidence, duration_ms=decided_ms)

    arguments: dict = {}
    pending: list[str] = []
    for arg in plan.arguments.get(name, []):
        answer = answers.get(arg.question) if arg.question else None
        if arg.kind == 'choice':
            if not answer or answer.get('type') != 'choice' or _confidence(answer) < threshold \
                    or answer.get('choice') not in arg.values:
                pending.append(arg.name)
                continue
            value = arg.values[answer['choice']]
            if value == OTHER:
                pending.append(arg.name)
            elif value != ABSENT:
                arguments[arg.name] = value
        elif arg.kind == 'integer':
            resolved, value = _integer(text, arg)
            if not resolved:
                pending.append(arg.name)
            elif value is not None:
                arguments[arg.name] = value
        elif arg.kind == 'presence':
            probability = float((answer or {}).get('probability') or 0)
            if (answer or {}).get('type') != 'predicate' or probability >= PRESENT_PROBABILITY:
                pending.append(arg.name)
        else:
            pending.append(arg.name)
    source = 'decisions'
    if pending:
        extracted = _extract(text, by_name[name], pending, arguments, llm, session)
        arguments.update({key: extracted[key] for key in pending if key in extracted})
        source = 'decisions+extract'
    duration = round((time.monotonic() - started) * 1000)
    LOG.info('decision_result session=%s tool=%s confidence=%.3f extracted=%s duration_ms=%d',
             session or '-', name, confidence, ','.join(pending) or '-', duration)
    return Decision(name, arguments, source=source, confidence=confidence, duration_ms=duration)


def _comparable(value):
    if isinstance(value, str):
        return ' '.join(value.casefold().split())
    if isinstance(value, Mapping):
        return {key: _comparable(item) for key, item in value.items()}
    return value


def _shadow_done(future: Future, primary: Decision | None, llm, session, out: dict) -> None:
    try:
        shadow = future.result()
    except Exception as exc:
        out.update(status='failed', error=str(exc)[:200])
        LOG.warning('decision_shadow session=%s status=failed error=%s', session or '-', exc)
        return
    agree_tool = primary is not None and shadow.tool == primary.tool
    agree_args = agree_tool and _comparable(shadow.arguments) == _comparable(primary.arguments)
    _stat(llm, 'shadow_agree' if agree_args else 'shadow_disagree', increment=1)
    out.update(status='ok', **shadow.meta(), arguments=shadow.arguments,
               agree_tool=agree_tool, agree_args=agree_args)
    LOG.info('decision_shadow session=%s chat_tool=%s decisions_tool=%s agree_tool=%s '
             'agree_args=%s confidence=%s source=%s duration_ms=%s', session or '-',
             primary.tool if primary else '-', shadow.tool or '-', agree_tool, agree_args,
             f'{shadow.confidence:.3f}' if shadow.confidence is not None else '-',
             shadow.source, shadow.duration_ms)


# --- entry point -------------------------------------------------------------------

def _decide(text, tools, llm, session) -> Decision:
    if getattr(llm, 'decider', 'chat') != 'decisions':
        return decide_chat(text, tools, llm, session)
    try:
        return decide_decisions(text, tools, llm, session)
    except Exception:
        LOG.warning('decision_fallback session=%s to=chat', session or '-', exc_info=True)
        _stat(llm, 'decision_fallbacks', increment=1)
        decision = decide_chat(text, tools, llm, session)
        decision.source = 'llm_fallback'
        return decision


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
    shadow_future, shadow_meta = None, {}
    if fast is None and getattr(llm, 'decider', 'chat') == 'shadow' and tools:
        shadow_future = _SHADOW.submit(decide_decisions, text, tools, llm, session)
    decision = None

    def finish(result: dict) -> dict:
        if shadow_future is not None:
            # Usually done already (it ran alongside chat); keeps it in the archive.
            wait([shadow_future], timeout=SHADOW_WAIT_S)
            shadow_future.add_done_callback(
                lambda future: _shadow_done(future, decision, llm, session, shadow_meta))
            result['shadow'] = dict(shadow_meta) if shadow_future.done() else {'status': 'pending'}
        return result

    try:
        if fast is not None:
            decision = Decision(fast[0], fast[1], source='fast', duration_ms=0)
        else:
            decision = _decide(text, tools, llm, session)
        # One line per decision, labelled by path, for the Grafana comparison.
        LOG.info('agent_decision session=%s source=%s tool=%s duration_ms=%d', session or '-',
                 decision.source, decision.tool or 'none', decision.duration_ms or 0)
        meta = decision.meta()
        if decision.tool is None:
            LOG.info('agent_result session=%s status=no_tool source=%s', session or '-',
                     decision.source)
            _announce(announce, NOT_UNDERSTOOD, session)
            return finish({'status': 'no_tool', 'reply': decision.reply, 'decision': meta,
                           'executions': []})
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
        return finish({'status': execution['status'], 'decision': meta,
                       'executions': [execution]})
    except Exception as exc:
        _stat(llm, 'failures', increment=1)
        LOG.exception('agent_result session=%s status=failed', session or '-')
        _announce(announce, FAILED, session, error=str(exc))
        return finish({'status': 'failed', 'error': str(exc)[:500], 'executions': []})
