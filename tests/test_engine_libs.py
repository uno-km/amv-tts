# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The engine keeps its own libraries, whatever other packages put into $PREFIX/lib."""
import io
import os
import tarfile
import urllib.request

import pytest

from amv_tts import cli, engine_libs, engine_sherpa_capi, installer
from amv_tts.exceptions import TTSModelLoadError

ELF = b"\x7fELF" + b"\0" * 2000
PROGRAM = "sherpa-onnx-offline-tts"


@pytest.fixture
def prefix(monkeypatch, tmp_path):
    tmp_path = tmp_path.resolve()
    monkeypatch.setenv("PREFIX", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(engine_libs, "LIB_DIR", tmp_path / "own")
    (tmp_path / "lib").mkdir()
    (tmp_path / "bin").mkdir()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in ((f"bin/{PROGRAM}", ELF + os.urandom(2000) + b"release"), ("lib/libonnxruntime.so", ELF + b"ours"),
                           ("lib/libsherpa-onnx-c-api.so", ELF + b"api")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

    def answer(*args, **kwargs):
        response = io.BytesIO(buffer.getvalue())
        response.headers = {}
        return response

    monkeypatch.setattr(urllib.request, "urlopen", answer)
    return tmp_path


def test_a_library_of_another_package_stays_and_the_engine_uses_its_own(prefix):
    """amv-vision installs python-onnxruntime, which replaces $PREFIX/lib/libonnxruntime.so."""
    (prefix / "lib" / "libonnxruntime.so").write_bytes(ELF + b"python-onnxruntime")
    program = str(installer.install_engine_binary())
    assert (prefix / "lib" / "libonnxruntime.so").read_bytes().endswith(b"python-onnxruntime")
    assert (prefix / "own" / "libonnxruntime.so").read_bytes().endswith(b"ours")
    assert engine_libs.environment(program, {"LD_LIBRARY_PATH": "/x"})["LD_LIBRARY_PATH"] == f"{prefix / 'own'}:/x"
    assert engine_sherpa_capi.find_sherpa_capi_library() == str(prefix / "own" / "libsherpa-onnx-c-api.so")


def test_the_own_runtime_is_loaded_before_the_library_that_needs_it(prefix, monkeypatch):
    installer.install_engine_binary()
    loaded = []

    def load(path, mode=None):
        loaded.append(os.path.basename(path))
        if len(loaded) == 2:
            raise OSError("cannot locate symbol")

    monkeypatch.setattr(engine_sherpa_capi, "_CACHED_CDLL", None)
    monkeypatch.setattr(engine_sherpa_capi.ctypes, "CDLL", load)
    with pytest.raises(TTSModelLoadError, match="amv-tts install"):
        engine_sherpa_capi.get_sherpa_capi_cdll()
    assert loaded == ["libonnxruntime.so", "libsherpa-onnx-c-api.so"]


def test_an_installation_of_an_earlier_version_gets_its_libraries(prefix):
    program = installer.install_engine_binary()
    for path in (prefix / "own").iterdir():
        path.unlink()
    assert not engine_libs.is_stored(program)
    assert engine_libs.is_stored(installer.install_engine_binary())


def test_a_build_of_the_user_is_not_replaced_without_force(prefix, capsys):
    program = prefix / "bin" / PROGRAM
    program.write_bytes(ELF + b"built by the user")
    installer.install_engine_binary()
    assert program.read_bytes().endswith(b"built by the user") and "another build" in capsys.readouterr().out
    assert "LD_LIBRARY_PATH" not in engine_libs.environment(str(program), {})
    installer.install_engine_binary(force=True)
    assert program.read_bytes().endswith(b"release")


@pytest.mark.parametrize("broken", ["engine", "model", "self-test"])
def test_an_installation_that_failed_does_not_say_complete(monkeypatch, capsys, broken):
    def fail(*args, **kwargs):
        raise RuntimeError("no network")

    monkeypatch.setattr(installer, "install_engine_binary", fail if broken == "engine" else lambda **k: None)
    monkeypatch.setattr(installer, "provision_neural_model_archive", fail if broken == "model" else lambda *a, **k: None)
    monkeypatch.setattr("amv_tts.engine.load", fail)
    monkeypatch.setattr("sys.argv", ["amv-tts", "install", "--models", "en", "--no-play"])
    with pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 1
    seen = capsys.readouterr()
    assert "COMPLETE" not in seen.out and "[ERROR]" in seen.err


def test_repair_hint_only_for_link_errors():
    assert "amv-tts install" in engine_libs.repair_hint('CANNOT LINK EXECUTABLE "x": cannot locate symbol "OrtGetApiBase"')
    assert engine_libs.repair_hint("out of memory") == ""
