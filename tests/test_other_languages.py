# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Voices beside Korean and English: found after the installation, and read by the engine that was named."""
from unittest.mock import MagicMock

import numpy as np
import pytest

from amv_tts import engine, engine_multilingual, engine_sherpa, engine_sherpa_capi, installer
from amv_tts.audio import AudioBuffer
from amv_tts.engine_sherpa_capi import SherpaResidentManager, names_language
from amv_tts.exceptions import TTSInferenceError, TTSModelLoadError


@pytest.mark.parametrize("folder, language, same", [
    ("vits-piper-es_ES-davefx-medium", "es", True), ("vits-zh-aishell3", "zh", True), ("vits-melo-tts-zh_en", "en", False), ("kokoro-int8-en-v0_19", "en", False),
    ("vits-piper-es_ES-davefx-medium", "it", False), ("sherpa-onnx-supertonic-3-tts-int8", "on", False), ("vits-models", "de", False),
])
def test_a_folder_belongs_to_a_language_only_by_its_own_part(folder, language, same):
    assert names_language(folder, language) is same


def test_a_chinese_voice_without_espeak_data_is_found(tmp_path):
    voice = tmp_path / "vits-zh-aishell3"
    voice.mkdir()
    for name in ("vits-aishell3.int8.onnx", "vits-aishell3.onnx", "tokens.txt", "lexicon.txt", "number.fst", "date.fst"):
        (voice / name).write_bytes(b"x")
    assets = SherpaResidentManager.resolve_model_assets(MagicMock(), "zh", custom_dir=str(tmp_path))
    assert assets["model"] == str(voice / "vits-aishell3.onnx")
    assert assets["lexicon"] == str(voice / "lexicon.txt")
    assert assets["data_dir"] == ""
    assert assets["rule_fsts"] == f"{voice / 'date.fst'},{voice / 'number.fst'}"


@pytest.fixture
def engines(monkeypatch):
    """The names of the engines that are asked, instead of real ones."""
    asked = []

    def sherpa(*args, model_type="vits", language="ko", **kwargs):
        asked.append((model_type, language))
        fake = MagicMock(spec=["synthesize", "close"])
        fake.synthesize = lambda text, output=None, speed=1.0: MagicMock(audio_buffer=text)
        return fake

    monkeypatch.setattr(engine, "SherpaNeuralEngine", sherpa)
    monkeypatch.setattr(engine_sherpa, "SherpaNeuralEngine", sherpa)
    return asked


@pytest.mark.parametrize("name, language, text", [("supertonic", "ja", "こんにちは"), ("supertonic", "ko", "안녕 hello"), ("melo", "zh", "你好 hello")])
def test_the_named_engine_reads_the_text(engines, monkeypatch, name, language, text):
    monkeypatch.setattr(engine.TTSEngine, "_get_multilingual_engine", lambda self: pytest.fail("another engine was used"))
    with engine.TTSEngine(language=language, engine_type=name, device="cpu") as tts:
        assert tts.synthesize(text).audio_buffer == text
    assert engines == [(name, language)]


def test_japanese_is_read_by_supertonic(engines):
    mesh = engine_multilingual.MultilingualNeuralEngine()
    assert mesh._synthesize_chunk_audio("こんにちは", "ja") == "こんにちは"
    assert engines == [("supertonic", "ja")]


def test_without_a_japanese_voice_the_error_names_the_installation(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise TTSModelLoadError("no model")

    monkeypatch.setattr(engine_sherpa, "SherpaNeuralEngine", missing)
    monkeypatch.setattr("amv_tts.hardware.get_unified_model_search_dirs", lambda kind: [tmp_path])
    with pytest.raises(TTSModelLoadError, match="amv-tts install --models ja"):
        engine_multilingual.MultilingualNeuralEngine()._synthesize_chunk_audio("こんにちは", "ja")


def test_the_catalogue_names_only_voices_that_exist():
    # Checked against the release page on 2026-12-30: these two were in the list and never existed.
    names = {entry["name"] for entry in installer.OFFICIAL_NEURAL_MODELS.values()}
    assert not names & {"vits-piper-ja_JP-hina-medium", "vits-piper-hi_IN-swara-medium"}
    for entry in installer.OFFICIAL_NEURAL_MODELS.values():
        assert entry["url"].endswith(f"/{entry['name']}.tar.bz2")


@pytest.mark.parametrize("speed", [-1.0, 0, 5.0, float("nan"), float("inf")])
def test_an_impossible_speed_is_an_error(engines, speed):
    with engine.TTSEngine(language="ko", engine_type="supertonic", device="cpu") as tts:
        with pytest.raises(TTSInferenceError, match="speed"):
            tts.synthesize("안녕", speed=speed)


def test_the_device_name_is_the_real_one(monkeypatch):
    from amv_tts import hardware
    hardware.device_model_name.cache_clear()
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: MagicMock(returncode=0, stdout="SM-A536N\n"))
    assert hardware.device_model_name() == "SM-A536N"
    hardware.device_model_name.cache_clear()

    def no_android(*args, **kwargs):
        raise FileNotFoundError("getprop")

    monkeypatch.setattr(hardware.subprocess, "run", no_android)
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
    assert hardware.device_model_name() == "x86_64"
    hardware.device_model_name.cache_clear()


class Voice:
    """One second of a tone at the rate of the voice."""

    def __init__(self, rate):
        self.rate, self.asked = rate, []

    def synthesize(self, text, speed=1.0, **options):
        self.asked.append(options)
        tone = np.sin(2 * np.pi * 200 * np.arange(self.rate) / self.rate).astype(np.float32)
        return MagicMock(audio_buffer=AudioBuffer(tone, sample_rate=self.rate))


def _pitch(audio):
    spectrum = np.abs(np.fft.rfft(audio.samples))
    return np.argmax(spectrum) * audio.sample_rate / len(audio.samples)


@pytest.mark.parametrize("rate", [8000, 22050, 44100])
def test_a_voice_keeps_its_speed_and_pitch(rate):
    mesh = engine_multilingual.MultilingualNeuralEngine()
    mesh.register_engine("zh", Voice(rate))
    result = mesh.synthesize("你好", language="zh")
    assert result.sample_rate == result.audio_buffer.sample_rate == rate
    assert 0.95 < result.duration_sec < 1.5
    assert _pitch(result.audio_buffer) == pytest.approx(200, abs=3)


def test_voices_with_different_rates_are_joined_at_the_highest():
    mesh = engine_multilingual.MultilingualNeuralEngine()
    mesh.register_engine("zh", Voice(8000))
    mesh.register_engine("en", Voice(24000))
    result = mesh.synthesize("你好 hello", mode="stitch")
    assert result.sample_rate == 24000
    assert 1.9 < result.duration_sec < 3.0
    assert _pitch(result.audio_buffer) == pytest.approx(200, abs=3)


def test_speaker_number_and_profile_reach_the_voice(monkeypatch):
    voice = Voice(8000)
    with engine.TTSEngine(language="zh", engine_type="multilingual", device="cpu") as tts:
        mesh = tts._get_multilingual_engine()
        mesh.register_engine("zh", voice)
        monkeypatch.setattr(mesh, "_in_the_voice_of", lambda profile, audio: (voice.asked.append(profile), audio)[1])
        mesh.synthesize("你好", language="zh", speaker_id=7, speaker_profile="profile anna")
        assert voice.asked == [{"speaker_id": 7}, "profile anna"]
        tts.synthesize("你好", language="zh", speaker_id=9)
        assert voice.asked[-1] == {"speaker_id": 9}
