# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Shared libraries of the installed engines, in a folder of this package.

Other packages put files of the same names, but of other versions, into $PREFIX/lib:
python-onnxruntime, which amv-vision installs, replaces libonnxruntime.so. An engine
that finds those does not start. So the engines that this package has installed look into
this folder first.
"""
import json
import os
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional

LIB_DIR = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "amv-tts" / "lib"


def _record_file() -> Path:
    return LIB_DIR / "programs.json"


def _identity(program: Path) -> List[int]:
    stat = program.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _record() -> Dict[str, List[int]]:
    try:
        data = json.loads(_record_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def store(libraries: Iterable[Path], programs: Iterable[Path]) -> None:
    """Keep the libraries of an engine and remember which program files they belong to."""
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    for library in libraries:
        part = LIB_DIR / f".{library.name}.part"
        shutil.copy2(library, part)
        part.chmod(0o755)
        os.replace(part, LIB_DIR / library.name)  # an engine that is running keeps the old file
    record = _record()
    record.update({str(program): _identity(program) for program in programs})
    part = LIB_DIR / ".programs.part"
    part.write_text(json.dumps(record, indent=1), encoding="utf-8")
    os.replace(part, _record_file())


def is_stored(program: Path) -> bool:
    """Whether this very program file was installed together with its libraries."""
    try:
        return _record().get(str(program)) == _identity(Path(program)) and any(LIB_DIR.glob("*.so*"))
    except OSError:
        return False


def repair_hint(stderr: str) -> str:
    """What to do when the engine did not start because of a library of another package; empty otherwise."""
    if "CANNOT LINK EXECUTABLE" not in stderr:
        return ""
    return "\nAnother package has replaced a library of this engine. Run 'amv-tts install' once: it repairs this."


def environment(program: str, env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The environment for an engine. A program from elsewhere, for example a build of the user, keeps its own."""
    env = dict(os.environ if env is None else env)
    path = shutil.which(program) or program
    if is_stored(Path(path)):
        rest = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part and part != str(LIB_DIR)]
        env["LD_LIBRARY_PATH"] = ":".join([str(LIB_DIR), *rest])
    return env
