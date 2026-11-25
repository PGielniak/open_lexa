"""LLM connection settings published to the receiver."""
from __future__ import annotations

from urllib.parse import urlparse

from open_lexa.llm import DECIDERS, DECISIONS_HOST, FAST_PATH_VALUES

LLM_DEFAULTS = {'url': 'https://api.openai.com/v1', 'model': 'gpt-4o-mini',
                'api_key': '', 'timeout': '60', 'receiver_mode': 'off',
                'decider': 'chat', 'decision_model': 'gpt-6-luna', 'decision_threshold': '0.6',
                'fast_path': 'on'}
RECEIVER_MODES = ('off', 'fallback', 'always')


class LLMConfigError(ValueError):
    pass


def validate_llm(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise LLMConfigError('settings must be a JSON object')
    settings = {key: str(raw.get(key) if raw.get(key) is not None else default).strip()
                for key, default in LLM_DEFAULTS.items()}
    if not settings['url'].startswith(('http://', 'https://')):
        raise LLMConfigError('LLM URL musi zaczynać się od http:// lub https://')
    settings['url'] = settings['url'].rstrip('/')
    if not settings['model']:
        raise LLMConfigError('model LLM jest wymagany')
    settings['receiver_mode'] = settings['receiver_mode'] or 'off'
    if settings['receiver_mode'] not in RECEIVER_MODES:
        raise LLMConfigError('niepoprawny tryb odbiornika LLM')
    try:
        settings['timeout'] = str(int(max(5.0, min(600.0, float(settings['timeout'] or 60)))))
    except ValueError as exc:
        raise LLMConfigError('timeout musi być liczbą') from exc
    for key in ('decider', 'decision_model', 'decision_threshold', 'fast_path'):  # newer, optional
        settings[key] = settings[key] or LLM_DEFAULTS[key]
    settings['decider'] = settings['decider'].lower()
    if settings['decider'] not in DECIDERS:
        raise LLMConfigError('niepoprawny sposób wyboru narzędzia')
    if settings['decider'] != 'chat':
        if urlparse(settings['url']).hostname != DECISIONS_HOST:
            raise LLMConfigError(f'Decisions API działa tylko z https://{DECISIONS_HOST}/v1')
        if not settings['decision_model']:
            raise LLMConfigError('model Decisions jest wymagany')
    try:
        threshold = float(settings['decision_threshold'])
    except ValueError as exc:
        raise LLMConfigError('próg pewności musi być liczbą') from exc
    if not 0.0 <= threshold <= 1.0:
        raise LLMConfigError('próg pewności musi być w zakresie 0–1')
    settings['decision_threshold'] = str(threshold)
    settings['fast_path'] = settings['fast_path'].lower()
    if settings['fast_path'] not in FAST_PATH_VALUES:
        raise LLMConfigError('niepoprawne ustawienie szybkiej ścieżki')
    return settings


def publish_payload(settings: dict) -> dict:
    settings = validate_llm(settings)
    payload = {'mode': settings['receiver_mode'], 'url': settings['url'],
               'model': settings['model'], 'timeout': settings['timeout'],
               'decider': settings['decider'], 'decision_model': settings['decision_model'],
               'decision_threshold': settings['decision_threshold'],
               'fast_path': settings['fast_path']}
    if settings['receiver_mode'] != 'off':
        payload['api_key'] = settings['api_key']
    return payload


class ConnectionTest:
    def __init__(self, settings: dict, client=None):
        self.settings = validate_llm(settings)
        if not self.settings['api_key']:
            raise LLMConfigError('brak klucza API LLM')
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=self.settings['api_key'], base_url=self.settings['url'],
                            timeout=float(self.settings['timeout']), max_retries=1)
        self.client = client

    def test(self) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.settings['model'],
                messages=[{'role': 'user', 'content': 'Respond with OK.'}], max_tokens=16)
            if not response.choices:
                raise LLMConfigError('model nie zwrócił odpowiedzi')
            message = f'OK: model {self.settings["model"]} odpowiada'
            if self.settings['decider'] != 'chat':
                model = self.settings['decision_model']
                # Same question shapes as the receiver (choice + predicate).
                answer = self.client.post('/decisions', cast_to=object, body={
                    'model': model, 'input': 'Ścisz trochę.',
                    'questions': [
                        {'type': 'choice', 'name': 'tool',
                         'instructions': 'Które narzędzie wykonuje polecenie?',
                         'choices': [{'value': 'volume_down', 'description': 'Zmniejsz głośność.'},
                                     {'value': 'stop', 'description': 'Zatrzymaj muzykę.'},
                                     {'value': 'none', 'description': 'Brak polecenia.'}]},
                        {'type': 'predicate', 'name': 'command',
                         'instructions': 'Czy to polecenie dla asystenta głosowego?'}]})
                answers = {a.get('name'): a for a in (answer or {}).get('answers') or []
                           if isinstance(a, dict)} if isinstance(answer, dict) else {}
                if 'choice' not in answers.get('tool', {}) \
                        or 'probability' not in answers.get('command', {}):
                    raise LLMConfigError(f'Decisions API ({model}) zwróciło nieoczekiwaną '
                                         f'odpowiedź: {str(answer)[:200]}')
                message += f'; Decisions {model} odpowiada'
            return message
        finally:
            close = getattr(self.client, 'close', None)
            if close:
                close()
