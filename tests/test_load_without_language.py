# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""`load()` without a language uses an installed voice: Korean, else English; English text gets the English voice."""
import pytest

import amv_tts.engine as engine_module
from amv_tts.exceptions import TTSModelLoadError


def _install(monkeypatch, *voices):
    class FakeVoice:
        def __init__(self, language="ko", **kwargs):
            if language not in voices:
                raise TTSModelLoadError(f"no voice for {language}")
            self.language = language

        def synthesize(self, text, output=None, speed=1.0):
            return self.language

        def close(self):
            pass

    monkeypatch.setattr(engine_module, "SherpaNeuralEngine", FakeVoice)


@pytest.mark.parametrize("voices,text,used", [
    (("ko", "en"), "안녕하세요", "ko"),
    (("ko", "en"), "Hello", "en"),
    (("ko",), "Hello", "ko"),
    (("en",), "Hello", "en"),
])
def test_voice_follows_what_is_installed_and_the_text(monkeypatch, voices, text, used):
    _install(monkeypatch, *voices)
    with engine_module.load(device="cpu") as tts:
        assert tts.synthesize(text) == used


def test_a_set_language_is_kept(monkeypatch):
    _install(monkeypatch, "ko", "en")
    with engine_module.load(language="ko", device="cpu") as tts:
        assert tts.synthesize("Hello") == "ko"
