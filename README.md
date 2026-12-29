# AMV-TTS

> **마이그레이션 안내**: 이 패키지는 `termux-tts`에서 `amv-tts`로 이름이 바뀌었습니다. 기존 `termux-tts` 배포본(PyPI/npm)은 호환을 위해 당분간 유지되나 deprecated 상태이며 더 이상 갱신되지 않습니다. `pip install amv-tts` / `npm install amv-tts`로 전환하십시오.
>
> Android **Termux 환경** 또는 **안드로이드 Linux 커널(루팅 없이 Linux 환경이 구동되는 모든 디바이스)** 에서 동작합니다 — Termux 전용이 아닙니다.

[![PyPI](https://img.shields.io/pypi/v/amv-tts.svg?style=flat-square&color=0369a1)](https://pypi.org/project/amv-tts/)
[![Python](https://img.shields.io/pypi/pyversions/amv-tts.svg?style=flat-square)](https://pypi.org/project/amv-tts/)
[![npm](https://img.shields.io/npm/v/amv-tts.svg?style=flat-square&color=b91c1c)](https://www.npmjs.com/package/amv-tts)
[![License](https://img.shields.io/badge/License-Apache_2.0-004499.svg?style=flat-square)](https://github.com/uno-km/amv-tts)

> On-device text-to-speech for Android Termux: neural voices run with sherpa-onnx on the CPU, or the Android system voice through Termux:API.

---

## Installation and quick start

```bash
pkg install python python-numpy
pip install amv-tts
amv-tts install --models ko,en        # sherpa-onnx engine (Android ARM64) and the Korean and English voices
amv-tts synth -l en -t "Hello from the phone." -o hello.wav
```

The last command writes `hello.wav` and prints:

```
[SUCCESS] Synthesized via SHERPA_VITS_ARM64 (en_US-lessac-medium) -> hello.wav
  Duration: ...s | Elapsed: ...ms | RTF: ...x
```

```bash
amv-tts "안녕하세요. 온디바이스 음성 합성입니다." -o annyeong.wav --play
amv-tts -l ko -t "Hello 방가방가" -o mixed.wav
amv-tts speak -l en -t "Spoken by the Android system voice."
amv-tts doctor
```

`synth` is the default command. The language of a single-language text is detected; text that mixes Korean and English is read with the Korean voice. `--play` needs `termux-media-player` (`pkg install termux-api`) or `play-audio`. `speak` needs `termux-api` and the Termux:API app, and needs no model.

`install --models` accepts `default` (ko, en, kokoro), `all`, or a comma separated list of `ko`, `en`, `kokoro`, `melo`, `supertonic`, `ja`, `zh`, `hi`, `ru`, `es`, `fr`, `de`. Kokoro is selected with `-e kokoro`, MeloTTS with `-e melo`. `ja` installs Supertonic, which reads Japanese; the other languages have a voice of their own and go through `libsherpa-onnx-c-api.so`. For 2.1.0, `es`, `zh`, `hi` and `ja` were run on a Galaxy A53; `ru`, `fr` and `de` were not.

## Python

```python
import amv_tts as tts

# Without a language, load() uses the installed Korean voice, else the English one,
# and reads English text with the English voice when it is installed.
with tts.load(language="en") as engine:
    result = engine.synthesize("Hello from Python.", output="hello.wav")
    print(result.duration_sec, result.elapsed_ms, result.rtf, result.backend)

with tts.load(language="ko") as engine:
    engine.synthesize("안녕하세요.", output="annyeong.wav")

# Android system voice (termux-api)
with tts.load(engine="native", language="en") as engine:
    engine.speak("Spoken by the system voice.")
```

`load()` takes `model`, `language`, `preset`, `device`, `threads`, `sample_rate`, `engine`, `tier`. `synthesize()` takes `text`, `output`, `speed`, `speaker_id`, `profile`, `ref_audio`, `ref_text`, `prompt`, `mode`.

## Node.js

The npm package runs the Python package, so install it and the voices as above.

```bash
npm install amv-tts
```

```javascript
const tts = require('amv-tts');   // `import { load } from 'amv-tts'` also works

async function main() {
  const engine = tts.load({ language: 'en' });
  const res = await engine.synthesize('Hello from Node.', { output: 'hello.wav' });
  console.log(res.outputPath, res.durationSec, res.elapsedMs, res.backend);
}

main();
```

Set `PYTHON_BIN` if `python3` (`py` on Windows) is not the interpreter that has `amv-tts`.

## Server

`amv-tts serve` turns text into speech for other programs and for a small page in the browser: `http://127.0.0.1:8770/`. It serves this device only. `--network --api-key auto` opens it to other devices with a key. The terminal and a folder record who connects and what they do, and `--connector my_file.py` or `--webhook URL` add your own functions. Requests and all options: `docs/SERVER.md` in the repository, or `amv-tts serve --help`.

## GPU, voice profiles and other engines

- `--device vulkan` (or `-e vulkan`) is an English-only engine. It needs `amv-runtime` (`pip install "amv-tts[gpu]"`, then `ameva install --modality tts`) and a Piper NCNN voice model, which `amv-tts install` does not download. Without them it stops with an error.
- `amv-tts profile create my_voice -f reference.wav` stores pitch and energy descriptors of a recording; `--profile my_voice` adjusts the waveform toward them. This is not voice cloning.
- `-e cosyvoice`, `f5tts` and `chattts` need model files that this package does not download.

## Options

| Command | Options [default] |
| :--- | :--- |
| `synth` | `text_pos`, `-t`, `--text`, `-o`, `--output` [output.wav], `-l`, `--lang` [auto], `-e`, `--engine` (auto/vulkan/ncnn/gpu/native/neural/onnx/expressive/multilingual/hybrid/kokoro/melo/supertonic/cosyvoice/cosyvoice2/f5/f5tts/chattts/sota) [auto], `-m`, `--model`, `-p`, `--preset` (fast/balanced/expressive/ultra/cinematic/sota) [balanced], `-d`, `--device` (auto/gpu/vulkan/opencl/cpu) [auto], `-b`, `--backend` (auto/gpu/vulkan/opencl/cpu), `--gpu`, `--cpu`, `--tier` (high/medium/balanced/fast/ultra), `-s`, `--speed` [1.0], `--mode` (unified/stitch) [unified], `--threads` [4], `--volume`, `--play`, `--rpc`, `-ts`, `--tensor-split`, `--cluster-rpc-servers`, `--cluster-split-mode`, `--cluster-tensor-split`, `--cluster-vram-budget`, `--ref-audio`, `--ref-text`, `--profile`, `--sid`, `--speaker-id`, `--prompt` |
| `speak` | `-t`, `--text` **required**, `-l`, `--lang` [ko], `-s`, `--stream` [MUSIC], `--volume` |
| `doctor` | - |
| `install` | `--models` [default], `--force`, `--no-play` |
| `profile create` | `name`, `-f`, `--file` **required** |
| `profile list` | - |
| `profile inspect` | `name` |
| `profile delete` | `name` |
| `profile compare` | `target1`, `target2` |

`amv-tts component`, `model` and `instance` are added when `amv-component-sdk` is installed. The `--rpc`, `--tensor-split` and `--cluster-*` values are for multi-device setups and were not verified.

---

## Official Documentation & Benchmarks
- [Official Architecture & API Reference](https://ameva.pro/lib/tts/)
- [Ecosystem Metrics & Registry Stats](https://ameva.pro/foundation/metrics)
- [AMEVA Open-Source Foundation Portal](https://ameva.pro/foundation/index.html)

---

## License
Licensed under the Apache-2.0 License. Copyright (c) 2026 Eunho Kim ([@uno-km](https://github.com/uno-km)).
