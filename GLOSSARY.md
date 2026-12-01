# Glossary

Domain terms used in code, docs and reviews. Keep entries short; link the
module that owns the concept.

**Utterance**: one recording from the ESP32, from the first accepted UDP
packet to the archived result. Its STT transcript becomes at most one tool call.

**Tool**: an MCP tool (`MCPTool`): a name, a description and a JSON Schema for
its arguments. The LLM, or the fast path, picks at most one tool per utterance.
_Avoid_: intent, command (names from the removed regex NLU).

**Handler**: a local or remote MCP server (`MCPServer`) that exposes tools and
runs them. The Sonos handler (`handlers/sonos`) is the built-in one.
_Avoid_: plugin when you mean the running object.

**Dispatcher**: routes a chosen tool, with its arguments, to the handler that
exposes it (`handlers.Dispatcher`).

**Fast path**: fixed short commands ("stop", "głośność na 20") decided by phrase
match without calling the LLM (`fast_path.py`). Its decisions have `source=fast`.

**Confirmation**: the short spoken phrase played on the speaker around a tool
call ("Okej, włączam radio."). `not_understood` and `failed` are the two
confirmations not tied to a tool. Each tool declares its default phrase
(`MCPTool.confirmation`); the handler that owns the speaker (`speaks`, the
Sonos handler, `handlers/sonos/confirm.py`) plays every confirmation, also for
other handlers' tools. _Avoid_: announcement when you mean the phrase.

**Announcement order**: when a tool's confirmation plays relative to the tool:
`before`, `overlap` (the clip plays while the tool does its lookups, and
playback starts after the clip) or `after` (the action first, e.g. stop and volume).

**Park**: what stop/pause confirmations do to the previous playback: a local
queue is put back without playing, and a radio stream is remembered and
restarted only by a later voice "wznów".

**Clip**: a synthesised confirmation MP3, cached in memory and under `_clips/`
on SMB, served to Sonos over HTTP (`announce.ClipCache`, `start_clip_server`).
