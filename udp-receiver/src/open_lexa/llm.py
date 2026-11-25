"""Configuration and client lifecycle for LLM tool calling."""
from __future__ import annotations

import os
from typing import Mapping
from urllib.parse import urlparse

SETTINGS_PATH = '_config/llm.json'
# Accept legacy fallback settings, but all enabled modes call the LLM directly.
MODES = ('off', 'fallback', 'always')
# How the tool is chosen: 'chat' = Chat Completions tool calling (the whole
# decision), 'decisions' = OpenAI Decisions API picks the tool and closed-set
# arguments, Chat Completions only fills free-text arguments, 'shadow' = 'chat'
# executes while 'decisions' runs alongside and is only logged for comparison.
DECIDERS = ('chat', 'decisions', 'shadow')
DECISIONS_HOST = 'api.openai.com'
DEFAULTS = {'mode': '', 'url': 'https://api.openai.com/v1', 'model': '',
            'api_key': '', 'timeout': '15', 'decider': 'chat',
            'decision_model': 'gpt-6-luna', 'decision_threshold': '0.6',
            'fast_path': 'on'}
# 'on': fixed phrases ("stop", "głośność na 20") pick their tool without a model call.
FAST_PATH_VALUES = ('on', 'off')


class LLMConfigError(ValueError):
    """Invalid LLM settings."""


def settings_from_env(env: Mapping[str, str] | None = None, mode_override: str | None = None) -> dict:
    env = os.environ if env is None else env
    return {'mode': (mode_override or env.get('LLM_INTENT_MODE') or '').strip().lower(),
            'url': (env.get('LLM_URL') or DEFAULTS['url']).strip(),
            'model': (env.get('LLM_MODEL') or '').strip(),
            'api_key': (env.get('LLM_API_KEY') or '').strip(),
            'timeout': (env.get('LLM_TIMEOUT') or '15').strip(),
            'decider': (env.get('LLM_DECIDER') or DEFAULTS['decider']).strip().lower(),
            'decision_model': (env.get('LLM_DECISION_MODEL') or DEFAULTS['decision_model']).strip(),
            'decision_threshold': (env.get('LLM_DECISION_THRESHOLD')
                                   or DEFAULTS['decision_threshold']).strip(),
            'fast_path': (env.get('LLM_FAST_PATH') or DEFAULTS['fast_path']).strip().lower()}


def validate_settings(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        raise LLMConfigError('LLM settings must be a JSON object')
    settings = {key: str(raw.get(key) if raw.get(key) is not None else default).strip()
                for key, default in DEFAULTS.items()}
    if not settings['mode']:
        settings['mode'] = 'always' if settings['api_key'] and settings['model'] else 'off'
    if settings['mode'] not in MODES:
        raise LLMConfigError(f'LLM_INTENT_MODE must be one of: {", ".join(MODES)}')
    if settings['mode'] == 'off':
        return None
    for key in ('model', 'api_key'):
        if not settings[key]:
            raise LLMConfigError(f'LLM_{key.upper()} is required when LLM is on')
    if not settings['url'].startswith(('http://', 'https://')):
        raise LLMConfigError('LLM_URL must start with http:// or https://')
    settings['url'] = settings['url'].rstrip('/').removesuffix('/chat/completions')
    try:
        settings['timeout'] = str(int(max(2.0, min(120.0, float(settings['timeout'] or '15')))))
    except ValueError as exc:
        raise LLMConfigError('LLM_TIMEOUT must be a number') from exc
    for key in ('decider', 'decision_model', 'decision_threshold', 'fast_path'):  # optional, newer keys
        settings[key] = settings[key] or DEFAULTS[key]
    settings['decider'] = settings['decider'].lower()
    if settings['decider'] not in DECIDERS:
        raise LLMConfigError(f'LLM_DECIDER must be one of: {", ".join(DECIDERS)}')
    if settings['decider'] != 'chat':
        # The Decisions API exists only on OpenAI (not hailo-ollama / Gemma).
        if urlparse(settings['url']).hostname != DECISIONS_HOST:
            raise LLMConfigError(f'LLM_DECIDER={settings["decider"]} needs LLM_URL on '
                                 f'https://{DECISIONS_HOST}/v1')
        if not settings['decision_model']:
            raise LLMConfigError('LLM_DECISION_MODEL is required for the Decisions API')
    try:
        threshold = float(settings['decision_threshold'])
    except ValueError as exc:
        raise LLMConfigError('LLM_DECISION_THRESHOLD must be a number') from exc
    if not 0.0 <= threshold <= 1.0:
        raise LLMConfigError('LLM_DECISION_THRESHOLD must be between 0 and 1')
    settings['decision_threshold'] = str(threshold)
    settings['fast_path'] = settings['fast_path'].lower()
    if settings['fast_path'] not in FAST_PATH_VALUES:
        raise LLMConfigError(f'LLM_FAST_PATH must be one of: {", ".join(FAST_PATH_VALUES)}')
    return settings


class ToolLLM:
    def __init__(self, settings: dict, client=None):
        settings = validate_settings(settings)
        if settings is None:
            raise LLMConfigError('LLM is disabled')
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=settings['api_key'], base_url=settings['url'],
                            timeout=float(settings['timeout']), max_retries=1)
        self.settings, self.client = settings, client
        self.mode, self.model = settings['mode'], settings['model']
        self.decider = settings['decider']
        self.decision_model = settings['decision_model']
        self.decision_threshold = float(settings['decision_threshold'])
        self.fast_path = settings['fast_path'] == 'on'
        self.stats = {'mode': self.mode, 'model': self.model, 'enabled': True,
                      'decider': self.decider, 'decision_model': self.decision_model,
                      'fast_path': self.fast_path, 'fast_path_hits': 0,
                      'calls': 0, 'failures': 0, 'latency_ms': None,
                      'decision_latency_ms': None, 'shadow_agree': 0, 'shadow_disagree': 0}

    def decide(self, body: dict) -> dict:
        """``POST /v1/decisions``; returns the JSON body (``{'answers': [...]}``).

        The pinned SDK has no ``decisions`` resource yet, so fall back to the
        client's generic ``post`` (same key, timeout and retries).
        """
        resource = getattr(self.client, 'decisions', None)
        if resource is not None:
            response = resource.create(**body)
            dump = getattr(response, 'model_dump', None)
            return dump() if dump is not None else response
        return self.client.post('/decisions', body=body, cast_to=object)

    def close(self):
        close = getattr(self.client, 'close', None)
        if close is not None:
            close()


def create_llm(env: Mapping[str, str] | None = None, *, mode: str | None = None, client=None):
    settings = validate_settings(settings_from_env(env, mode))
    return ToolLLM(settings, client=client) if settings is not None else None


def create_llm_from_file(data: dict | None, env: Mapping[str, str] | None = None, *, client=None):
    if data is None:
        return create_llm(env, client=client)
    settings = validate_settings(data)
    return ToolLLM(settings, client=client) if settings is not None else None
