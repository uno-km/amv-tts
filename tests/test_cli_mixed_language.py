# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Text that mixes Korean and English is loaded with the Korean voice, not with language "auto"."""
import sys
from unittest.mock import MagicMock

import pytest

import amv_tts.cli as cli


def test_mixed_korean_english_text_loads_korean(monkeypatch):
    load = MagicMock(side_effect=KeyError("stop after load"))
    monkeypatch.setattr(cli, "load", load)
    monkeypatch.setattr(sys, "argv", ["amv-tts", "Hello 방가"])
    with pytest.raises(KeyError):
        cli.main()
    assert load.call_args.kwargs["language"] == "ko"
