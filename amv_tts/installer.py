# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""
Automated One-Click Native Installer & Model Provisioner for amv-tts.
Downloads pre-compiled ARM64 native Sherpa-ONNX CPU engine binaries and studio neural speech models.
Adheres strictly to AOSF-ENG-STD-2026 and Fail-Fast engineering standards.
"""
from __future__ import annotations

import os
import sys
import tarfile
import tempfile
import time
import urllib.request
import shutil
import subprocess
from pathlib import Path
from typing import Optional, List, Dict, Any

from . import engine_libs


def _resolve_package_version() -> Optional[str]:
    """Dynamically resolve current installed package version without static fallback."""
    try:
        from . import __version__
        if __version__:
            return __version__
    except Exception:
        pass
    try:
        import importlib.metadata
        return importlib.metadata.version("amv-tts")
    except Exception:
        return None


def get_candidate_binary_urls() -> List[str]:
    """Generate dynamic candidate endpoints for Sherpa-ONNX CPU native binary provisioner."""
    urls = []
    custom_tag = os.environ.get("TERMUX_TTS_RELEASE_TAG", "").strip()
    custom_base = os.environ.get("TERMUX_TTS_RELEASE_BASE", "").strip()

    # Tier 1: Explicit environment overrides
    if custom_base:
        urls.append(f"{custom_base.rstrip('/')}/sherpa-onnx-android-arm64.tar.gz")
    if custom_tag:
        tag = custom_tag if custom_tag.startswith("v") else f"v{custom_tag}"
        urls.append(f"https://github.com/uno-km/amv-tts/releases/download/{tag}/sherpa-onnx-android-arm64.tar.gz")

    # Tier 2: GitHub Releases latest canonical endpoint (Zero-Hardcoding SSOT)
    urls.append("https://github.com/uno-km/amv-tts/releases/latest/download/sherpa-onnx-android-arm64.tar.gz")

    # Tier 3: Current installed package dynamic version matching
    ver = _resolve_package_version()
    if ver:
        urls.append(f"https://github.com/uno-km/amv-tts/releases/download/v{ver}/sherpa-onnx-android-arm64.tar.gz")

    return urls


OFFICIAL_NEURAL_MODELS: Dict[str, Dict[str, str]] = {
    "ko": {
        "name": "vits-mimic3-ko_KO-kss_low",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-mimic3-ko_KO-kss_low.tar.bz2",
        "repo": "csukuangfj/vits-mimic3-ko_KO-kss_low",
        "language_name": "Korean",
        "description": "Korean VITS Mimic3 KSS Studio ONNX Model (~45MB)",
    },
    "en": {
        "name": "vits-piper-en_US-lessac-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-en_US-lessac-medium",
        "language_name": "English",
        "description": "English VITS Piper Lessac Medium ONNX Model (~55MB)",
    },
    "kokoro": {
        "name": "kokoro-int8-en-v0_19",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2",
        "repo": "csukuangfj/kokoro-int8-en-v0_19",
        "language_name": "Kokoro-82M Studio High Quality (INT8)",
        "description": "Kokoro-82M StyleTTS2 Multilingual Studio Grade Model (~103MB)",
    },
    "melo": {
        "name": "vits-melo-tts-zh_en",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2",
        "repo": "csukuangfj/vits-melo-tts-zh_en",
        "language_name": "MeloTTS Universal Bilingual",
        "description": "MeloTTS Universal VITS Bilingual Model (~150MB)",
    },
    "supertonic": {
        "name": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
        "repo": "csukuangfj/sherpa-onnx-supertonic-3-tts-int8",
        "language_name": "Supertonic 3 On-Device Multilingual (INT8)",
        "description": "Supertonic 3 Ultra-Fast 31-Language Model (~128MB)",
    },
    "ja": {
        # No single-language voice exists for Japanese; Supertonic reads it.
        "name": "sherpa-onnx-supertonic-3-tts-int8-2026-05-11",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/sherpa-onnx-supertonic-3-tts-int8-2026-05-11.tar.bz2",
        "repo": "csukuangfj/sherpa-onnx-supertonic-3-tts-int8",
        "language_name": "Japanese",
        "description": "Supertonic 3 multilingual model for Japanese (~128MB)",
    },
    "zh": {
        "name": "vits-zh-aishell3",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-zh-aishell3.tar.bz2",
        "repo": "csukuangfj/vits-zh-aishell3",
        "language_name": "Chinese (Mandarin)",
        "description": "Chinese VITS AISHELL-3 Multi-Speaker ONNX Model (~65MB)",
    },
    "hi": {
        "name": "vits-piper-hi_IN-priyamvada-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-hi_IN-priyamvada-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-hi_IN-priyamvada-medium",
        "language_name": "Hindi",
        "description": "Hindi VITS Piper Priyamvada Medium ONNX Model (~67MB)",
    },
    "ru": {
        "name": "vits-piper-ru_RU-dmitri-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-ru_RU-dmitri-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-ru_RU-dmitri-medium",
        "language_name": "Russian",
        "description": "Russian VITS Piper Dmitri Medium ONNX Model (~55MB)",
    },
    "es": {
        "name": "vits-piper-es_ES-davefx-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-es_ES-davefx-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-es_ES-davefx-medium",
        "language_name": "Spanish",
        "description": "Spanish VITS Piper Davefx Medium ONNX Model (~50MB)",
    },
    "fr": {
        "name": "vits-piper-fr_FR-siwis-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-fr_FR-siwis-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-fr_FR-siwis-medium",
        "language_name": "French",
        "description": "French VITS Piper Siwis Medium ONNX Model (~50MB)",
    },
    "de": {
        "name": "vits-piper-de_DE-thorsten-medium",
        "url": "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-de_DE-thorsten-medium.tar.bz2",
        "repo": "csukuangfj/vits-piper-de_DE-thorsten-medium",
        "language_name": "German",
        "description": "German VITS Piper Thorsten Medium ONNX Model (~50MB)",
    },
}


def get_install_paths():
    prefix = Path(os.environ.get("PREFIX", "/data/data/com.termux/files/usr")).resolve()
    bin_dir = (prefix / "bin").resolve()
    lib_dir = (prefix / "lib").resolve()
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).resolve()
    cache_dir = (xdg_cache / "amv-tts" / "models").resolve()
    bin_dir.mkdir(parents=True, exist_ok=True)
    lib_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return bin_dir, cache_dir


def download_with_progress(url: str, dest_path: Path, label: str):
    ver = _resolve_package_version() or "latest"

    print(f"  [DOWNLOADING] {label}...")
    req = urllib.request.Request(url, headers={"User-Agent": f"amv-tts-installer/{ver} (Android; ARM64)"})
    with urllib.request.urlopen(req) as resp, open(dest_path, "wb") as out_f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 64 * 1024
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out_f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = (downloaded / total) * 100
                sys.stdout.write(f"\r  [{label}] {pct:.1f}% ({downloaded / (1024*1024):.1f}MB / {total / (1024*1024):.1f}MB)")
                sys.stdout.flush()
    print()


def is_valid_elf(path: Path) -> bool:
    """Verifies that the target path is a valid ELF executable/library via magic bytes."""
    try:
        p = path.resolve() if path.is_symlink() else path
        if not p.is_file():
            return False
        with open(p, "rb") as f:
            return f.read(4) == b"\x7fELF"
    except (OSError, PermissionError):
        return False


def install_engine_binary(force: bool = False, dedicate: bool = False) -> Path:
    """Download and install native ARM64 Sherpa-ONNX CPU engine binary and shared libraries."""
    bin_dir, _ = get_install_paths()
    binary_path = bin_dir / "sherpa-onnx-offline-tts"
    lib_dir = Path(os.environ.get("PREFIX", "/data/data/com.termux/files/usr")) / "lib"

    if (dedicate or not force) and binary_path.is_symlink():
        if ".local/share/ameva" in str(binary_path.resolve()):
            print("  [OK] The engine belongs to amv-runtime and stays as it is.")
            return binary_path

    if is_valid_elf(binary_path) and engine_libs.is_stored(binary_path) and not force:
        print(f"  [OK] Native CPU engine binary already exists and verified: {binary_path}")
        return binary_path

    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).resolve()
    staging_dir = xdg_cache / "amv-tts" / ".staging-cpu"
    staging_dir.mkdir(parents=True, exist_ok=True)
    tar_path = staging_dir / "sherpa-cpu.tar.gz"
    candidate_urls = get_candidate_binary_urls()
    download_success = False

    for url in candidate_urls:
        try:
            download_with_progress(url, tar_path, f"ARM64 Sherpa CPU Binary ({url})")
            if tar_path.exists() and tar_path.stat().st_size > 1024:
                download_success = True
                break
        except Exception as dl_err:
            print(f"  [-] Candidate URL failed ({url}): {dl_err}")
            if tar_path.exists():
                tar_path.unlink(missing_ok=True)
            continue

    if not download_success:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError("Failed to download sherpa-onnx-offline-tts from any candidate endpoints.")

    print(f"  [EXTRACTING] Extracting CPU engine binary to staging isolation {staging_dir}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=staging_dir)

    tar_path.unlink(missing_ok=True)

    found_bin = None
    for p in staging_dir.rglob("sherpa-onnx-offline-tts"):
        if p.is_file() and is_valid_elf(p):
            found_bin = p
            break

    if not found_bin:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise RuntimeError("sherpa-onnx-offline-tts binary not found inside extracted archive.")

    # The libraries go into the folder of this package: $PREFIX/lib has files of the same names from other
    # packages, so it gets only what is missing there.
    libraries = [p for p in staging_dir.rglob("*.so*") if p.is_file()]
    if is_valid_elf(binary_path) and not force and binary_path.read_bytes() != found_bin.read_bytes():
        engine_libs.store(libraries, [])
        print(f"  [!] {binary_path} is another build and stays as it is ('amv-tts install --force' replaces it).")
    else:
        part = binary_path.with_name(f".{binary_path.name}.part")
        shutil.copy2(found_bin, part)
        part.chmod(0o755)
        os.replace(part, binary_path)
        engine_libs.store(libraries, [binary_path])
    lib_dir.mkdir(parents=True, exist_ok=True)
    for so_file in libraries:
        target_so = lib_dir / so_file.name
        if not is_valid_elf(target_so):
            shutil.copy2(so_file, target_so)
            target_so.chmod(0o755)

    shutil.rmtree(staging_dir, ignore_errors=True)
    print(f"  [SUCCESS] Native CPU engine installed: {binary_path}")
    return binary_path


# Backward compatibility alias
install_cpu_binary = install_engine_binary


def provision_neural_model_archive(language: str, force: bool = False) -> Path:
    """
    On-Demand Auto-Provisioner for official neural speech models.
    Downloads official pre-compiled model archives (.tar.bz2) and extracts directly into cache.
    """
    from .script_classifier import normalize_language_code
    lang = normalize_language_code(language)
    if lang not in OFFICIAL_NEURAL_MODELS:
        from .exceptions import TTSModelLoadError
        raise TTSModelLoadError(
            f"[FAIL-FAST] No official automated model package registered for identifier '{lang}'.\n"
            f"Available automated packages: {list(OFFICIAL_NEURAL_MODELS.keys())}"
        )

    cfg = OFFICIAL_NEURAL_MODELS[lang]
    _, cache_dir = get_install_paths()
    target_dir = cache_dir / cfg["name"]
    shared_model_dir = Path.home() / ".cache" / "termux-ai" / "models" / cfg["name"]
    unified_tts_dir = Path.home() / "models" / "tts"

    if not force:
        if shared_model_dir.is_dir() and list(shared_model_dir.glob("*.onnx")):
            return shared_model_dir
        if target_dir.is_dir():
            onnx_files = list(target_dir.glob("*.onnx"))
            if onnx_files:
                try:
                    unified_tts_dir.mkdir(parents=True, exist_ok=True)
                    link_dest = unified_tts_dir / cfg["name"]
                    if not link_dest.exists() and not link_dest.is_symlink():
                        link_dest.symlink_to(target_dir)
                except OSError:
                    pass
                return target_dir

    print(f"\n[amv-tts runtime] Auto-provisioning {cfg['description']}...")
    archive_path = cache_dir / f"{cfg['name']}.tar.bz2"

    candidate_urls = []
    custom_tag = os.environ.get("TERMUX_TTS_RELEASE_TAG", "").strip()
    custom_base = os.environ.get("TERMUX_TTS_RELEASE_BASE", "").strip()

    # Tier 1: Explicit environment overrides
    if custom_base:
        candidate_urls.append(f"{custom_base.rstrip('/')}/{cfg['name']}.tar.bz2")
    if custom_tag:
        tag = custom_tag if custom_tag.startswith("v") else f"v{custom_tag}"
        candidate_urls.append(f"https://github.com/uno-km/amv-tts/releases/download/{tag}/{cfg['name']}.tar.bz2")

    # Tier 2: GitHub Releases latest canonical endpoint
    candidate_urls.append(f"https://github.com/uno-km/amv-tts/releases/latest/download/{cfg['name']}.tar.bz2")

    # Tier 3: Current installed package dynamic version matching
    ver = _resolve_package_version()
    if ver:
        candidate_urls.append(f"https://github.com/uno-km/amv-tts/releases/download/v{ver}/{cfg['name']}.tar.bz2")

    # Tier 4: Upstream source
    candidate_urls.append(cfg["url"])

    download_success = False
    for url in candidate_urls:
        try:
            download_with_progress(url, archive_path, cfg["name"])
            if archive_path.exists() and archive_path.stat().st_size > 100 * 1024:
                download_success = True
                break
        except Exception as dl_err:
            if archive_path.exists():
                archive_path.unlink(missing_ok=True)
            continue

    if not download_success:
        from .exceptions import TTSModelLoadError
        raise TTSModelLoadError(f"[FAIL-FAST] Failed to download neural model archive for '{cfg['name']}' from all candidate endpoints.")

    try:
        print(f"  [EXTRACTING] Unpacking model archive into {cache_dir}...")
        with tarfile.open(archive_path, "r:bz2") as tar:
            tar.extractall(path=cache_dir)
        archive_path.unlink(missing_ok=True)

        try:
            unified_tts_dir.mkdir(parents=True, exist_ok=True)
            link_dest = unified_tts_dir / cfg["name"]
            if not link_dest.exists() and not link_dest.is_symlink():
                link_dest.symlink_to(target_dir)
        except OSError:
            pass

        print(f"  [SUCCESS] Model provisioned: {target_dir}")
        return target_dir
    except Exception as err:
        if archive_path.exists():
            archive_path.unlink(missing_ok=True)
        from .exceptions import TTSModelLoadError
        raise TTSModelLoadError(
            f"[FAIL-FAST] Failed to extract neural model '{cfg['name']}': {err}"
        ) from err


def run_installation(models: str = "default", force: bool = False, play: bool = True, dedicate: bool = False) -> bool:
    """
    Pure CPU Native Automated Provisioner for amv-tts.
    Installs pre-compiled ARM64 Sherpa-ONNX CPU engine and standard models (Korean + English + Kokoro-82M).
    Returns whether the engine, every requested model and the self-test succeeded.
    """
    print("=" * 70)
    print("   TERMUX-TTS NATIVE CPU AUTOMATED PROVISIONER")
    print("=" * 70)

    # 1. Install pre-compiled Sherpa-ONNX CPU native binary
    print("\n[STEP 1/3] Provisioning ARM64 Sherpa-ONNX Native CPU Engine...")
    try:
        install_engine_binary(force=force, dedicate=dedicate)
    except (RuntimeError, OSError) as err:
        print(f"\n[ERROR] The engine is not installed: {err}", file=sys.stderr)
        return False

    # 2. Provision Neural Speech Models
    # Default is Korean (ko) + English (en) + Kokoro-82M Studio Model (kokoro)
    raw_models = models.strip().lower() if models else "default"
    if raw_models in ("default", "base", "core"):
        langs_to_install = ["ko", "en", "kokoro"]
    elif raw_models == "all":
        langs_to_install = list(OFFICIAL_NEURAL_MODELS.keys())
    else:
        langs_to_install = [l.strip() for l in raw_models.split(",") if l.strip()]

    print(f"\n[STEP 2/3] Provisioning Neural Speech Models: {langs_to_install}...")
    failed = []
    for item in langs_to_install:
        try:
            provision_neural_model_archive(item, force=force)
        except Exception as e:
            failed.append(item)
            print(f"  [FAILED] Model '{item}': {e}")

    # 3. On-Device Verification, with a voice that was installed just now
    print("\n[STEP 3/3] Running On-Device Self-Test...")
    test_text = {"en": "Hello, speech synthesis is ready.", "ko": "안녕하세요. 음성 합성이 준비되었습니다."}
    language = next((item for item in ("en", "ko") if item in langs_to_install and item not in failed), None)
    tested = False
    if language is None:
        print("  [SKIPPED] The self-test needs the English or the Korean voice.")
    else:
        with tempfile.TemporaryDirectory() as folder:
            test_wav = Path(folder) / "test.wav"
            try:
                from .engine import load
                with load(language=language, device="cpu") as eng:
                    eng.synthesize(test_text[language], output=str(test_wav))
                tested = True
                print("  [VERIFIED] The engine has made speech from text.")
            except Exception as tts_err:
                failed.append("self-test")
                print(f"  [FAILED] Self-test: {tts_err}")
            player = shutil.which("termux-media-player") or shutil.which("play-audio")
            if tested and play and player:
                print("  [PLAYBACK] Playing the test through the speaker...")
                if shutil.which("termux-volume"):
                    subprocess.run(["termux-volume", "music", "10"], check=False)
                command = [player, "play", str(test_wav)] if player.endswith("termux-media-player") else [player, str(test_wav)]
                subprocess.run(command, check=False)
                if player.endswith("termux-media-player"):
                    time.sleep(4)  # it plays in the background and needs the file

    print("=" * 70)
    if failed:
        print(f"[ERROR] Not finished: {', '.join(failed)} failed.", file=sys.stderr)
        return False
    print("   INSTALLATION COMPLETE! YOU CAN NOW USE 'amv-tts' DIRECTLY.")
    print("=" * 70)
    return True


def main():
    import argparse
    parser = argparse.ArgumentParser(description="amv-tts native CPU automated provisioner")
    parser.add_argument("--force", "-f", action="store_true", help="Force clean re-installation")
    parser.add_argument("--dedicate", action="store_true", help="Smart inspection mode: preserve AMEVA runtime symlink")
    parser.add_argument("--models", type=str, default="default", help="Neural model languages to provision (default, all, or ko,en)")
    parser.add_argument("--no-play", action="store_true", help="Disable test sound playback")
    args = parser.parse_args()

    if not run_installation(models=args.models, force=args.force, play=not args.no_play, dedicate=args.dedicate):
        sys.exit(1)


if __name__ == "__main__":
    main()
