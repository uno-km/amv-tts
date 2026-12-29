# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`amv-tts serve`: text in, WAV out, over HTTP. The address /v1/audio/speech works like the one of OpenAI."""

import logging
import math
import os
import tempfile
import threading

from ._serverkit import JsonHandler, ServerKit, ServerOptions, run_server
from .exceptions import AmevaTermuxError

logger = logging.getLogger("amv_tts.server")

ACTIONS = {
    ("GET", "/"): "open the page",
    ("POST", "/v1/audio/speech"): "make speech",
}
STATUS_POLLS = ("/health",)
MAX_TEXT = 5000
# "voice" and "model" are part of the OpenAI request; the voice here follows from the language and speaker_id.
KNOWN = {"input", "language", "speed", "speaker_id", "response_format", "voice", "model"}


class Speaker:
    """One engine at a time, kept while the language stays the same."""

    def __init__(self, **settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._engine, self._language = None, None

    def speak(self, text, language, speed, speaker_id):
        from .engine import load
        from .script_classifier import MultilingualTokenizer
        if language == "auto":
            found = list(MultilingualTokenizer.detect_languages(text))
            language = found[0] if len(found) == 1 else "ko" if "ko" in found else "auto"
        handle, path = tempfile.mkstemp(suffix=".wav", prefix="amv-tts-")
        os.close(handle)
        try:
            with self._lock:
                if self._engine is None or self._language != language:
                    self.close()
                    self._engine, self._language = load(language=language, **self.settings), language
                extra = {} if speaker_id is None else {"speaker_id": speaker_id}
                result = self._engine.synthesize(text, output=path, speed=speed, language=language, **extra)
            with open(path, "rb") as file:
                return file.read(), result
        finally:
            os.remove(path)

    def close(self):
        if self._engine is not None:
            self._engine.close()
            self._engine = None


class SpeechHandler(JsonHandler):
    speaker = None
    MAX_BODY = 256 * 1024

    def get(self, path):
        if path == "/":
            self.send(_PAGE.encode("utf-8"), content_type="text/html; charset=utf-8")
        elif path == "/health":
            self.send({"status": "ok", "service": "amv-tts"})
        else:
            self.error(404, "Not found. POST /v1/audio/speech makes speech")

    def post(self, path, data):
        if path != "/v1/audio/speech":
            return self.error(404, "Not found. POST /v1/audio/speech makes speech")
        text, speed, speaker_id = data.get("input"), data.get("speed", 1.0), data.get("speaker_id")
        language = data.get("language", "auto")
        unknown = set(data) - KNOWN
        if unknown:
            return self.error(400, "Unknown entries: %s. Known: %s" % (", ".join(sorted(unknown))[:200], ", ".join(sorted(KNOWN))))
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
            return self.error(400, "'input' must be a text of 1 to %d characters" % MAX_TEXT)
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not math.isfinite(speed) or not 0.5 <= speed <= 2.0:
            return self.error(400, "'speed' must be a number from 0.5 to 2")
        if speaker_id is not None and (isinstance(speaker_id, bool) or not isinstance(speaker_id, int) or not 0 <= speaker_id < 10000):
            return self.error(400, "'speaker_id' must be a whole number of 0 or more")
        if not isinstance(language, str) or not language.isalpha() or len(language) > 8:
            return self.error(400, "'language' must be a language code such as ko or en, or auto")
        if data.get("response_format", "wav") != "wav":
            return self.error(400, "'response_format' can only be wav")
        try:
            sound, result = self.speaker.speak(text, language.lower(), float(speed), speaker_id)
        except AmevaTermuxError as error:
            logger.warning("No speech: %s", error)
            return self.error(422, str(error).replace(os.path.expanduser("~"), "~"))
        except Exception as error:
            logger.exception("No speech")
            return self.error(500, "The engine failed: %s" % type(error).__name__)
        seconds = getattr(result, "duration_sec", 0.0) or 0.0
        self.send(sound, content_type="audio/wav", headers=[("X-Audio-Seconds", "%.2f" % seconds)])


def serve(host="127.0.0.1", port=8770, options=None, **settings):
    """Runs the server until Ctrl+C. ``settings`` go to amv_tts.load (engine, model, device, threads, preset)."""
    kit = ServerKit("amv-tts", options or ServerOptions(), ACTIONS, STATUS_POLLS, open_paths=("/health",))
    speaker = Speaker(**settings)
    try:
        run_server(kit, type("SpeechHandler", (SpeechHandler,), {"speaker": speaker}), options.host(host) if options else host, port, "amv-tts: POST /v1/audio/speech")
    finally:
        speaker.close()


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>amv-tts</title>
<style>:root{color-scheme:light dark}body{font:16px sans-serif;margin:2em auto;max-width:34em;padding:0 1em}textarea,select,button,audio{font:inherit;width:100%;
box-sizing:border-box;margin:.4em 0;padding:.6em}audio{padding:0}#state{min-height:1.5em}</style></head><body><h1>amv-tts</h1>
<label for="text">Text</label><textarea id="text" rows="5" maxlength="5000"></textarea>
<label for="language">Language</label><select id="language"><option value="auto">as in the text</option><option value="ko">Korean</option><option value="en">English</option></select>
<button id="go">Make speech</button><p id="state" role="status"></p><audio id="sound" controls hidden></audio>
<script>
const $ = id => document.getElementById(id);
$('go').onclick = async () => {
  $('go').disabled = true; $('state').textContent = 'Working...'; const start = Date.now();
  try {
    const r = await fetch('/v1/audio/speech', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({input: $('text').value, language: $('language').value})});
    if (!r.ok) throw new Error((await r.json()).error.message || r.status);
    $('sound').src = URL.createObjectURL(await r.blob()); $('sound').hidden = false;
    $('state').textContent = 'Ready after ' + ((Date.now() - start) / 1000).toFixed(1) + ' s';
  } catch (e) { $('state').textContent = 'Error: ' + e.message; }
  $('go').disabled = false;
};
</script></body></html>
"""
