# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""The component protocol must not report a worker that does not exist."""
import asyncio

import pytest

pytest.importorskip("ameva_component")
from ameva_component import OperationNotSupported  # noqa: E402


@pytest.fixture
def control(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    from amv_tts.control.component import TTSControl
    monkeypatch.setattr(TTSControl, "DEFAULT_PID_FILE", tmp_path / "amv-tts.pid")
    return TTSControl()


def test_starting_a_worker_is_refused_with_a_reason(control):
    with pytest.raises(OperationNotSupported) as info:
        asyncio.run(control.start_instance({"model_id": "m", "instance_id": "i"}))
    assert info.value.details["reason"]
    assert control.list_instances()["instances"] == []


def test_the_state_can_be_written(control):
    control._write_state(ready=False, last_error="test")
    assert control.doctor_lite()["errors"] == ["test"]


def test_a_model_can_be_deactivated(control):
    assert asyncio.run(control.deactivate_model({"model_id": "m"}))["deactivated"] is True
