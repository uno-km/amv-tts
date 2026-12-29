"""`amv-tts serve` with an engine that writes a small file."""

import http.client
import json
import threading
import types

import pytest

from amv_tts import server
from amv_tts._serverkit import KitHTTPServer
from amv_tts.exceptions import AmevaTermuxError


class Engine:
    made = []

    def __init__(self, **settings):
        self.settings, self.closed = settings, False
        Engine.made.append(self)

    def synthesize(self, text, output=None, **options):
        if text == "no model":
            raise AmevaTermuxError("No model. Run: amv-tts install")
        if text == "crash":
            raise RuntimeError("/secret/path")
        self.last = options
        with open(output, "wb") as file:
            file.write(b"RIFF" + text.encode("utf-8"))
        return types.SimpleNamespace(duration_sec=1.5)

    def close(self):
        self.closed = True


@pytest.fixture
def ask(monkeypatch):
    Engine.made = []
    monkeypatch.setattr("amv_tts.engine.load", lambda **settings: Engine(**settings))
    handler = type("H", (server.SpeechHandler,), {"speaker": server.Speaker(device="cpu")})
    httpd = KitHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def request(method, path, data=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=10)
        body = data if data is None or isinstance(data, bytes) else json.dumps(data).encode()
        connection.request(method, path, body, headers or {})
        answer = connection.getresponse()
        return answer.status, answer.read(), answer.headers

    yield request
    httpd.shutdown()
    httpd.server_close()


def test_speech(ask):
    status, body, headers = ask("POST", "/v1/audio/speech", {"input": "안녕하세요", "speed": 1.2, "voice": "alloy", "model": "tts-1"})
    assert (status, body, headers["Content-Type"]) == (200, b"RIFF" + "안녕하세요".encode(), "audio/wav")
    assert Engine.made[0].settings == {"language": "ko", "device": "cpu"}
    assert Engine.made[0].last == {"speed": 1.2, "language": "ko"}


def test_the_engine_stays_until_the_language_changes(ask):
    for text in ("hello", "again", "안녕"):
        assert ask("POST", "/v1/audio/speech", {"input": text})[0] == 200
    assert [(e.settings["language"], e.closed) for e in Engine.made] == [("en", True), ("ko", False)]


@pytest.mark.parametrize("data", [
    {}, {"input": ""}, {"input": 5}, {"input": "a" * 5001}, {"input": "a", "speed": 9}, {"input": "a", "speed": "fast"},
    {"input": "a", "speed": True}, {"input": "a", "speaker_id": -1}, {"input": "a", "language": "../x"},
    {"input": "a", "response_format": "mp3"}, {"input": "a", "output": "/etc/passwd"}, [1], b"{", b"\xff", b"[" * 100000,
    b'{"input": "a", "speed": NaN}',
])
def test_wrong_requests(ask, data):
    status, body, _ = ask("POST", "/v1/audio/speech", data)
    assert status == 400 and json.loads(body)["error"]["message"]
    assert Engine.made == []


def test_errors_of_the_engine(ask):
    status, body, _ = ask("POST", "/v1/audio/speech", {"input": "no model"})
    assert status == 422 and b"amv-tts install" in body
    status, body, _ = ask("POST", "/v1/audio/speech", {"input": "crash"})
    assert status == 500 and b"secret" not in body


def test_other_web_sites_and_sizes(ask):
    assert ask("POST", "/v1/audio/speech", {"input": "a"}, {"Origin": "http://evil.example"})[0] == 403
    assert ask("GET", "/", None, {"Host": "evil.example"})[0] == 403
    assert ask("POST", "/v1/audio/speech", b"a" * 300000)[0] == 413
    assert Engine.made == []


def test_other_addresses(ask):
    assert json.loads(ask("GET", "/health")[1])["status"] == "ok"
    assert b"<title>amv-tts" in ask("GET", "/")[1]
    assert ask("GET", "/etc/passwd")[0] == 404 and ask("POST", "/x", {})[0] == 404


def test_command_line(monkeypatch):
    from amv_tts import cli
    seen = {}
    monkeypatch.setattr(server, "serve", lambda host, port, options, **settings: seen.update(host=host, port=port, network=options.network, **settings))
    monkeypatch.setattr("sys.argv", ["amv-tts", "serve", "--port", "9000", "--network", "--no-settings", "--device", "cpu"])
    cli.main()
    assert seen == {"host": "127.0.0.1", "port": 9000, "network": "on", "engine": "auto", "model": None, "device": "cpu", "threads": 4}
