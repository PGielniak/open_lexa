# LLM i narzędzia MCP

Receiver wysyła każdą niepustą transkrypcję do modelu Chat Completions
zgodnego z OpenAI, razem z nazwami, opisami i schematami narzędzi włączonych
serwerów MCP. Model może wybrać narzędzie; odbiornik waliduje argumenty i
wykonuje najwyżej jedno wywołanie dla nagrania. Brak LLM, niepoprawna odpowiedź
lub błąd serwera nie uruchamiają żadnego awaryjnego NLU. Wynik znajduje się w
polu `agent` sidecara JSON i w szczegółach nagrania w panelu.

## Konfiguracja

W panelu **Ustawienia → LLM** podaj URL, model z obsługą tool calling i klucz,
następnie włącz LLM w odbiorniku. Panel publikuje ustawienia w
`_config/llm.json` na SMB. Bez SMB można użyć `LLM_MODEL`, `LLM_API_KEY`,
`LLM_URL` i `LLM_TIMEOUT`. `--llm-mode` przypina konfigurację środowiskową;
historyczny tryb `fallback` jest traktowany jak `always`.

## Wybór narzędzia: Chat Completions albo Decisions API

Pole **Wybór narzędzia** (`decider` w `_config/llm.json`, `LLM_DECIDER` w
środowisku) ma trzy wartości:

| Wartość | Co się dzieje |
| --- | --- |
| `chat` (domyślnie) | Jedno zapytanie Chat Completions ze wszystkimi narzędziami (tool calling). |
| `decisions` | Jedno zapytanie [Decisions API](https://developers.openai.com/api/docs/guides/decisions) (`POST /v1/decisions`, model `decision_model`, domyślnie `gpt-6-luna`) wybiera narzędzie i argumenty z zamkniętej listy. Chat Completions uzupełnia tylko argumenty tekstowe. |
| `shadow` | Wykonuje decyzję `chat`, a `decisions` liczy w tle i tylko loguje porównanie. Do sprawdzenia zgodności przed przełączeniem. |

Decisions API zwraca wyłącznie wybór z listy, prawdopodobieństwo albo ocenę, więc
argumenty narzędzia są uzupełniane według ich JSON Schema
(`udp-receiver/src/open_lexa/tool_agent.py`):

| Argument w schemacie | Skąd wartość |
| --- | --- |
| brak argumentów (stop, pauza, następny…) | nic do uzupełnienia, jedno zapytanie |
| `enum`, `boolean` | pytanie `choice` w tym samym zapytaniu |
| `string` z `examples` (np. stacje radiowe z ustawień Sonos) | `choice` z listy + „inna”; „inna” → Chat Completions |
| `integer` | liczba z transkrypcji (cyfry i liczebniki: „na trzydzieści”, „o pięć”) w zakresie `minimum`/`maximum`; brak albo kilka liczb → Chat Completions (dla opcjonalnych brak = pominięty) |
| opcjonalny tekst (np. `play_spotify.search_query`) | pytanie `predicate` „czy wypowiedź podaje wartość”; tak → Chat Completions |
| wymagany tekst (np. `queue_spotify.search_query`) | Chat Completions |

Chat Completions w tym kroku dostaje tylko wybrane narzędzie z wymuszonym
`tool_choice`, więc prompt jest krótki. Wybór `none` albo pewność poniżej
**progu pewności** (`decision_threshold`, domyślnie 0,6) kończy się komunikatem
„nie zrozumiałam”; niepewny argument z listy trafia do Chat Completions. Gdy
zapytanie Decisions się nie powiedzie, odbiornik wraca do pełnego Chat Completions
(log `decision_fallback`).

### Szybka ścieżka bez modelu

Krótkie polecenia sterujące rozpoznaje stała lista fraz
(`udp-receiver/src/open_lexa/fast_path.py`), bez zapytania do modelu (~1,2 s mniej).
Dotyczy to „stop”, „zatrzymaj muzykę”, „pauza”, „wznów”, „następny/poprzedni
utwór”, „głośność na 20”, „głośniej”, „ciszej o pięć” i podobnych. Fraza musi być
**całą** transkrypcją (bez znaków diakrytycznych, interpunkcji i wielkości liter).
Wszystko dłuższe lub inne, np. „nie zatrzymuj”, „stop i włącz radio” albo
„głośność na maksa”, idzie do modelu jak dotąd. Fraza zostaje użyta tylko wtedy,
gdy jej narzędzie jest włączone, a liczba mieści się w `minimum`/`maximum`.
Taka decyzja ma `source=fast` i nie uruchamia zapytania `shadow`. Licznik
`fast_path_hits` jest w `/healthz`. Wyłączenie: `fast_path: "off"` w
`_config/llm.json` albo `LLM_FAST_PATH=off`.

Decisions API jest dostępne tylko w OpenAI, więc `decisions` i `shadow` wymagają
URL-a `https://api.openai.com/v1`; Gemma na Hailo (`open-lexa-llm`) zostaje
modelem do rozmowy w Open WebUI. Wynik `agent` w archiwum zawiera pole
`decision` (`source`: `fast`, `llm`, `decisions`, `decisions+extract` albo
`llm_fallback`, oraz `confidence` i `duration_ms`), a w trybie `shadow` także
`shadow` z porównaniem (`agree_tool`, `agree_args`; odbiornik czeka na nie do 2 s,
liczniki `shadow_agree`/`shadow_disagree` są w `/healthz`). Logi:
`decision_request`, `decision_result`, `extract_request`, `decision_shadow`.

Sekcja **Sonos / Spotify** konfiguruje wbudowany serwer narzędzi. W sekcji
**Zewnętrzne serwery MCP** można dodać URL Streamable HTTP i opcjonalny token
Bearer. Konfiguracja jest publikowana w `_config/handlers.json`, np.:

```json
{"mcp_servers": {"home": {"enabled": true, "url": "http://home:8000/mcp"}}}
```

Podłączaj tylko zaufane serwery: ich narzędzia mogą wykonywać działania, a ich
opisy trafiają do modelu. Zabezpiecz dostęp do panelu i udziału SMB — pliki
konfiguracyjne mogą zawierać klucze. Klient HTTP obsługuje podstawowe metody
`initialize`, `tools/list` i `tools/call`; zgodność z konkretnym zewnętrznym
serwerem należy sprawdzić w danym wdrożeniu.

## Sonos i Spotify

Podaj adres IP głośnika i ustaw `default_favorite` na nazwę osobistej playlisty
w Ulubionych Sonos. Polecenie „włącz Spotify” lub „włącz muzykę” odtworzy ją;
bez niej jest pomijane. Ulubione będące playlistą lub albumem
(`x-rincon-cpcontainer:`) zastępują kolejkę i grają od pierwszego utworu —
Sonos odrzuca je jako bezpośrednie źródło (UPnP 714 „Illegal MIME-Type”).
Spotify musi być połączone w aplikacji Sonos.
Wyszukiwanie katalogu po nazwie wymaga dodatkowo Spotify Client ID i Secret.
Obsługiwane są odtwarzanie i kolejka, pauza/wznowienie, następny/poprzedni
utwór oraz głośność ograniczona przez `volume_max`.

Radio (TuneIn) ma trzy narzędzia MCP:

| Narzędzie | Przykład | Działanie |
|---|---|---|
| `play_default_radio` | „włącz radio” | stacja z `default_radio` (domyślnie Radio Zet) |
| `play_radio` | „włącz RMF FM” | najpierw Ulubione Sonos (dokładna nazwa, potem fragment nazwy stacji radiowej), potem wyszukiwarka TuneIn |
| `play_random_radio` | „włącz losowe radio” | losuje z `radio_stations` i stacji radiowych w Ulubionych, pomijając aktualnie graną |

Wyszukiwanie TuneIn nie wymaga klucza. Akceptowane jest tylko dokładne lub
zawierające się dopasowanie nazwy, więc stację, której TuneIn nie zna (np.
Trójkę), dodaj do Ulubionych Sonos pod nazwą, którą wypowiadasz. Sonos
przekierowuje odtwarzanie na konto TuneIn połączone w aplikacji Sonos.

## Komunikaty głosowe na Sonos

Gdy LLM wybierze narzędzie, receiver odtwarza na głośniku krótką frazę (np.
„Okej, uruchamiam Spotify.”), tak by nie opóźniała samej akcji:

- `stop`, `pause`, głośność, następny/poprzedni utwór: najpierw akcja, potem
  fraza (dla nieudanej akcji tylko fraza `failed`). Po `stop`/`pause` kolejka
  (Spotify, playlisty) wraca od razu po frazie do utworu i pozycji. Strumień
  radia nie jest przywracany (to trwa kilka sekund): klip zostaje na głośniku,
  a stację uruchamia od nowa dopiero głosowe „wznów” — przycisk play w
  aplikacji lub na głośniku odtworzyłby klip, a po restarcie receivera „wznów”
  nie ma czego wznowić. Spotify Connect, AirPlay i TV nie dostają frazy, bo
  klip zakończyłby ich sesję.
- `play_music`, `play_spotify`, `play_radio`, …: fraza gra, a w tym czasie
  handler Sonos wyszukuje stację/ulubione/Spotify; nowe odtwarzanie startuje
  dopiero po końcu frazy.
- pozostałe narzędzia (`resume`, `queue_spotify`, zdalne MCP): fraza, potem akcja.

Gdy LLM nie wybierze narzędzia, odtwarza „Sorry, nie zrozumiałam.”. Gdy STT, zapytanie do
LLM, walidacja wywołania albo samo narzędzie się nie powiedzie (status `failed`
lub `skipped`), odtwarza frazę `failed` — domyślnie „Przepraszam, coś poszło
nie tak, spróbuj ponownie.”. Fraza może zawierać `{error}`, np. „Przepraszam,
błąd: {error}” — zostanie on zastąpiony treścią błędu (max 160 znaków); takie
klipy są syntetyzowane przy każdym nowym błędzie i trzymane tylko w pamięci
(ostatnie 16), bez zapisu na SMB. Pusta transkrypcja (szum, fałszywe wybudzenie) nie wywołuje
komunikatu. Błąd TTS albo głośnika jest logowany (`announce_failed`) i nigdy nie
blokuje samej akcji.

Konfiguracja: **Ustawienia → Sonos / Spotify → Komunikaty głosowe**, zapisywana
w `_config/handlers.json` jako `sonos.announce`:

```json
{"sonos": {"enabled": true, "speaker_ip": "192.168.1.42",
           "announce": {"enabled": true, "base_url": "http://192.168.1.10:8081",
                        "model": "gpt-4o-mini-tts", "voice": "nova",
                        "phrases": {"play_spotify": "Okej, uruchamiam Spotify.",
                                    "pause": "", "not_understood": "Sorry, nie zrozumiałam."}}}}
```

- Frazy są syntetyzowane raz przez `audio/speech` (klucz `OPENAI_API_KEY`
  receivera, opcjonalnie `TTS_API_KEY`/`TTS_URL`), cache'owane w pamięci i w
  `_clips/<hash>.mp3` na SMB. Hash obejmuje tekst, model i głos, więc zmiana
  frazy generuje nowy plik.
- Sonos pobiera klip sam, przez HTTP. Receiver serwuje `/clips/` na porcie
  `OPEN_LEXA_CLIP_PORT` (8081); Service `open-lexa-clips` (ServiceLB) wystawia
  go na każdym nodzie. `base_url` to `http://<LAN IP dowolnego noda>:8081` —
  ten sam adres, którego używa ESP32.
- Przed klipem zapisywany jest snapshot (SoCo). Po klipie: narzędzia
  uruchamiające odtwarzanie (`play_*`) nie przywracają poprzedniego źródła;
  `pause`/`stop` przywracają źródło i pozycję bez wznawiania; pozostałe
  (głośność, następny/poprzedni, kolejka, „nie zrozumiałam”) przywracają
  wszystko. Źródeł, których snapshot nie umie wznowić (Spotify Connect,
  AirPlay, TV, line-in), komunikat nie przerywa — jest wtedy pomijany.
- Komunikat zatrzymuje muzykę na czas trwania frazy (~1–2 s).

## Dane i migracja

Panel zapisuje poprawione transkrypcje do `_dataset/transcripts.jsonl`. Nie
nadpisuje dawnego `_dataset/labels.jsonl` ani `_lexicon/lexicon.json`; nie są
one już używane przez receiver. Historyczne tabele i etykiety w istniejącej
bazie SQLite pozostają nienaruszone. Pliki na SMB można usunąć ręcznie po
wykonaniu kopii zapasowej i potwierdzeniu, że nie są potrzebne.

Porównanie modeli Whispera na ręcznie sprawdzonych transkrypcjach:

```sh
uv run python whisper-api/tools/compare_models.py \
  --db /path/to/labels.sqlite3 --url http://open-lexa-whisper:8080/v1
```
