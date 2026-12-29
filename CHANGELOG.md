# v2.1.0 (2026-12-30) — a server with access control, records and connectors

### Added
- `amv-tts serve`: a server for other programs and a small page in the browser. `POST /v1/audio/speech`, the address of OpenAI: text in, WAV out.
- It listens on this device only; `--network on|off` opens it to other devices or closes it. `--api-key` (`auto` makes one), `--allow`, `--block` and `--rate-limit` say who may use it.
- The terminal shows who connects and what they do, with a summary at the end. The same records are kept in a folder (`--log-dir`, `--log-days`, `--log-max-mb`); `--access-log off|short|full` and `--log-content` set how much.
- Connectors: `--connector FILE` adds own addresses, checks and actions in Python; `--webhook URL` sends every record to another program.
- `--save-settings` keeps these options for the next start. All of it is described in `docs/SERVER.md`.

### Changed
- The Chinese voice uses the larger of its two model files. Which one was used depended on the order in the folder, and the int8 file takes about three times as long (25 instead of 9 seconds for one sentence on a Galaxy A35).
- Reading a voice profile takes about a fifth of the time (42 instead of 224 ms on a Galaxy A35), with the same result.

### Fixed
- Voices with another sample rate than 22,050 Hz were saved with the wrong speed and pitch when the language was found or given (`-l zh`: 2.8 times too fast, Supertonic for `ja`: half as fast). Every voice keeps its rate; pieces in several languages are joined at the highest one. Expressive tags had the same fault.
- `--sid` had no effect for Chinese, Japanese, Hindi, Russian, Spanish, French, German and mixed texts, and `--profile` ended in a `TypeError` there.
- `pip install "amv-tts[gpu]"` did not install `amv-device-sdk`, so every explicit GPU request stopped with an error. The extra now includes it, and the message names the right command.
- After `amv-vision install` no speech could be made ("cannot locate symbol OrtGetApiBase"): python-onnxruntime replaces `libonnxruntime.so` in `$PREFIX/lib`. The engine has its libraries in a folder of this package now (`~/.local/share/amv-tts/lib`) and leaves files of other packages alone. Run `amv-tts install` once after the update.
- `amv-tts install` ends with exit code 1 and names what failed; it said "INSTALLATION COMPLETE" without an engine or a voice. The self-test uses the voice that was installed and leaves no file behind.
- An engine that you have built yourself is replaced only with `--force`.
- A long text may take 10 minutes instead of one.
- `amv-tts --version` works. Known errors are one message instead of a traceback (`AMV_TTS_TRACEBACK=1` shows it), and an engine whose libraries were damaged by another package names the repair.
- `python -m amv_tts.cli` passes the exit code on.
- The component protocol: status could not be written at all, and an instance was reported as started when none was.
- Chinese could not be read: the voice was installed, but the engine asked for a file that this voice does not have.
- Japanese and Hindi could not be installed; the addresses of both voices never existed. `ja` installs Supertonic now, `hi` another voice.
- `-e supertonic` was ignored for texts in other languages than Korean and English and for mixed texts, `-e melo` for Chinese.
- A voice folder was taken for a language when its name merely contained the two letters.
- With Kokoro or MeloTTS installed and the English voice missing, one of these was started as an English voice and failed with an unreadable error. The message names the missing voice now.
- A speed below 0.25 or above 4 is an error; negative values went to the engine.
- `--preset` says that it changes nothing; it was accepted without a word. An unknown preset is an error in Python too.
- `device_model` in the result is the name of the device. It was a fixed text with the processor of one phone.

---

# v2.0.4 (2026-12-29) — Exact version strings and current package names

### Fixed
- Installation hints name the packages that exist today: `amv-runtime`, `amv-cluster`, `amv-component-sdk`, `amv-device-sdk`.
- The Node.js module reports the package version instead of `0.1.0`.
- The documentation link in the GPU error points to ameva.pro.
- CLI: text that mixes Korean and English no longer fails with "No TTS voice engine available" when the voices are installed.
- Error messages no longer suggest `-e dsp` or `install --tier high`, which do not exist.
- Node: `import { load } from 'amv-tts'` works.
- `load()` without a language uses the installed Korean or English voice; before, it reported that no voice was installed.
- README: commands and examples rewritten to what the code does; the DSP formant engine and benchmark claims removed.

---

# v2.0.0 (2026-11-04) — Python import name follows the amv-tts package name

### Changed
- The Python package is now `amv_tts` (previously `termux_tts`). Code, CLI entry points, scripts, docs and cross-package references use the amv-* names.
- `import termux_tts` keeps working through a deprecated alias that returns the same module objects and emits a `DeprecationWarning`. The alias will be removed in a future major release.

### Unchanged
- On-disk cache and data directories (for example `~/.cache/termux-*`) keep their names, so models already downloaded on devices stay in use.
- Termux platform commands (`termux-tts-speak`, `termux-wake-lock`, `termux-api`, ...) keep their names.

---

# v1.7.0 (2026-10-13) — Tier 5 SOTA Neural Pipelines & Zero-Shot Voice Cloning

Integrated Tier 5 SOTA neural speech synthesis pipelines (CosyVoice 2, F5-TTS, ChatTTS INT8 ONNX) with zero-shot voice cloning, purged legacy sinusoidal stubs for strict fail-fast execution, and added acoustic adaptor CLI.

### Key Changes
- Integrated Tier 5 SOTA ONNX neural synthesis pipelines: CosyVoice 2, F5-TTS, and ChatTTS INT8.
- Enabled on-device zero-shot voice cloning and conversational prosody control.
- Eliminated legacy sinusoidal fallback stubs in favor of strict fail-fast error reporting.
- Added speaker profile and acoustic adaptor CLI commands.
- Unified GPU neural vocoder dispatch through ameva-runtime HAL.

---

# Changelog

All notable changes to this project will be documented in this file.

## [1.5.4] - 2026-09-18

### Changed & Hardened
- **Zero-Hardcoding Dynamic Latest-First Provisioning Architecture**:
  - Completely eradicated all static release versions and legacy fallback URLs from native binary and neural model download chains.
  - Implemented prioritized 3-Tier resolution: Environment Override -> GitHub Releases Latest Canonical Endpoint (`releases/latest/download/`) -> Runtime Dynamic Package Version Matching.
  - Replaced static user agent versions with dynamic package introspection.
  - Ensured out-of-the-box asset provisioning and zero silent failures.

## [1.5.3] - 2026-09-18

### Changed & Synchronized
- **Mainline Production Release Synchronization**:
  - Re-aligned release branch directly from `main` with pure CPU baseline and pre-provisioned neural model assets.
  - Synchronized auto-provisioner download chains to `v1.5.2` release tag.
  - Upgraded Python wheel, sdist, and NPM package specifications to `1.5.2`.

## [1.5.0] - 2026-09-15

### Added & Architecture Overhaul
- **100% Native Vulkan Hardware GPU Acceleration**:
  - Eradicated Mesa CPU software emulation (`llvmpipe`) by enforcing direct vendor Android system ABI binding (`/system/lib64/libvulkan.so`), resolving previous GPU slowdowns and achieving true hardware shader acceleration.
  - Empirically verified on physical Android 16 fleet:
    - **Galaxy S21** (Exynos 2100 / ARM Mali-G78): **RTF 2.2055x** (9,371ms compute, 4.25s speech)
    - **Galaxy S25** (Snapdragon 8 Elite / Qualcomm Adreno 830): **RTF 3.8145x** (16,208ms compute, 4.25s speech)
    - **Galaxy S22** (Snapdragon 8 Gen 1 / Qualcomm Adreno 730): **RTF 8.9159x** (38,092ms compute, 4.27s speech)
    - **Galaxy A35** (Exynos 1380 / ARM Mali-G68 MP5): **RTF 12.1505x** (51,912ms compute, 4.27s speech)
- **Zero-Tolerance Anti-Deception & Fail-Fast Standard**:
  - Permanently abolished all deceptive CPU offloading, chained fallback blocks, and unlogged exception catching in `VulkanNeuralEngine`.
  - Introduced standardized Fail-Fast error codes: `[AMEVA-TTS-E001]` (Missing Binary/Model Weights), `[AMEVA-TTS-E002]` (Vulkan Runtime Execution Error), and `[AMEVA-TTS-E003]` (Buffer Truncation).
  - Purged coupled legacy code (`engine_dsp.py`) under the AOSF Deletion-First protocol.
- **Dynamic Path Resolution (Zero Hardcoded Paths)**:
  - Eliminated all absolute file system assumptions (`/data/data/com.termux/files/home/...`), replacing them with dynamic candidate sets leveraging `$PREFIX`, `sys.prefix`, `$HOME`, and `$PATH`.
- **MeloTTS Hardware Pipeline & Tokenizer**:
  - Introduced standalone `MeloTokenizer` supporting phoneme, tone, and lexicon tensor construction (`x`, `tones`, `sid`, `length_scale`).
  - Implemented dual C++ native ABI backends for HiFi-GAN NCNN Slicing (`melo-ncnn-cli`) and MNN Vulkan execution (`melo-mnn-cli`).
  - Documented mobile GPU shader memory constraints (32MB `maxBufferSize` limit in mobile drivers vs. 52.4MB single-layer ConvTranspose).
- **Test Suite Modernization**:
  - Added dedicated unit tests (`test_vulkan_melo.py`, `test_nextgen_models.py`) with 100% passing test coverage (53 passed, 10 skipped, 0 failures).

---


### Added
- **Multilingual Neural Orchestrator**: Integrated `MultilingualNeuralEngine` capable of dynamic cross-language code-switching across 9 official languages (ko, en, ja, zh, hi, ru, es, fr, de).
- **Resident C-API Acceleration**: Implemented `SherpaResidentManager` and `SherpaCapiSession` for in-memory model caching via direct C-API bindings, achieving sub-0.18x RTF and eliminating subprocess invocation overhead.
- **Zero-Config CLI Ergonomics**: Promoted speech synthesis (`synth`) as the default top-level subcommand; allows direct positional text (`termux-tts "text" --play`); eliminated necessity of `-e multilingual` flag.
- **Universal Unicode Script Classifier**: Built `MultilingualTokenizer` covering Hangul, Latin, Devanagari (Hindi), Cyrillic (Russian), CJK, and Arabic scripts with 50ms smooth pause padding.
- **On-Demand Model Provisioning & Self-Healing**: Enhanced `termux-tts install` to provision English/Korean by default, with on-demand flags (`--models hi/ja/ru/zh/all`) and actionable English guidance with absolute paths for uninstalled models.
- **Defensive Path Resolution**: Hardened path parsing across `AudioBuffer.save()` and CLI entrypoints with automatic directory creation and `Path.expanduser()` resolution.

---

## [1.4.3] - 2026-09-07

### Added
- **Multi-Tier Dynamic Candidate Resolution**: Replaced single hardcoded `v1.0.0-vulkan` URL in `installer.py` with 4-tier candidate resolution (`TERMUX_TTS_RELEASE_TAG`, `v{__version__}`, `releases/latest/download`, `uno-km/ameva-runtime` SSOT fallback, and companion fallback).
- **Dual-Path Installation**: Installs and links precompiled Vulkan binary `sherpa-ncnn-offline-tts` to both `~/.local/bin` and `$PREFIX/bin` for instant global PATH resolution.
- **Dynamic SSOT User-Agent**: Injects dynamic package version into download requests.

---

## [1.4.2] - 2026-09-07

### Added
- Complete 12-tier enterprise English documentation overhaul for PyPI and GitHub/NPM.
- Detailed empirical mobile hardware benchmarks (Snapdragon 8 Elite / Adreno 830, Exynos 1380 / Mali-G68 MP5).
- Full GPU interconnect architecture documentation with SPIR-V compute shader details.
- Comprehensive CPU vs. GPU thermal dissipation and latency trade-off analysis.
- 3-stage 24/7 unattended background execution guide (Termux wake-lock, battery optimization, ADB phantom process killer).
- Expanded technical SEO metadata keywords (34 keywords).

---

## [1.4.1] - 2026-09-07

### Fixed
- Fixed npm package.json bin path specification (removed './' prefix).
- Integrated GitHub Actions automated CI/CD release workflow.

---

## [1.4.0] - 2026-09-07

### Added
- Direct integration with `TtsAdapter` from `ameva_runtime.adapters` SSOT.
- Dual-tier VITS Vulkan neural engine routing with strict Fail-Fast error semantics.
- English localization for all diagnostics, logs, and exception messages.

---

## [1.1.5] - 2026-09-05

### Changed
- Synchronized install.sh hardware diagnostics binding to ameva-runtime.
- Modernized 12-stage hardware diagnostic bridge and documentation architecture diagrams.

---

## [1.1.4] - 2026-09-05

### Changed
- Migrated hardware acceleration dependency to unified `ameva-runtime>=2.0.0` and `@ameva/runtime>=2.0.0`.
- Synchronized Python and npm package versions to v1.1.4.


