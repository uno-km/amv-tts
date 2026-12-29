"""amv-tts --version, and known errors as one message instead of a traceback."""

import pytest

from amv_tts import __version__, cli
from amv_tts.exceptions import TTSModelLoadError


@pytest.mark.parametrize("flag", ["-v", "--version"])
def test_version(monkeypatch, capsys, flag):
    monkeypatch.setattr("sys.argv", ["amv-tts", flag])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"amv-tts {__version__}"


def _failing_load(**_):
    raise TTSModelLoadError("cannot load. 'amv-tts install' repairs this.")


def test_known_error_is_one_message(monkeypatch, capsys):
    monkeypatch.delenv("AMV_TTS_TRACEBACK", raising=False)
    monkeypatch.setattr(cli, "load", _failing_load)
    monkeypatch.setattr("sys.argv", ["amv-tts", "synth", "hello", "-l", "en"])
    assert cli.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("[ERROR]") and "'amv-tts install' repairs this" in err and "Traceback" not in err


def test_traceback_on_request(monkeypatch):
    monkeypatch.setenv("AMV_TTS_TRACEBACK", "1")
    monkeypatch.setattr(cli, "load", _failing_load)
    monkeypatch.setattr("sys.argv", ["amv-tts", "synth", "hello", "-l", "en"])
    with pytest.raises(TTSModelLoadError):
        cli.main()
