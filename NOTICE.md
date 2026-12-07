# Licences

Nutuq's own code is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The exceptions are below. A file
that is not Apache-2.0 says so in its first line (`SPDX-License-Identifier`).

## Code in this repository that is not Apache-2.0

| Files | Licence | Why |
|---|---|---|
| `voices/nabra/web/vendor/espeak/`, `voices/kareem/web/vendor/espeak/` (and their copies in `packages/nutuq/voices/`) | GPL-3.0-or-later ([LICENSES/GPL-3.0.txt](LICENSES/GPL-3.0.txt)) | WebAssembly builds of [espeak-ng](https://github.com/espeak-ng/espeak-ng). Source: espeak-ng at the commit named in each folder's `DATA_SHA256.txt`; build script and glue code: `voices/<voice>/espeak/`. |
| `voices/nabra/web/nabra-g2p.js` | GPL-3.0-or-later | A line-by-line port of the Python pipeline Nabra was trained with, which includes [phonemizer](https://github.com/bootphon/phonemizer) (GPL-3.0). |
| `voices/kareem/web/kareem-g2p.js` | GPL-3.0-or-later | A line-by-line port of [piper-tts](https://github.com/OHF-Voice/piper1-gpl) 1.8.0's Arabic front end (GPL-3.0). |
| `voices/nipponjo/frontend/*.js` | CC BY-NC 4.0 ([LICENSES/CC-BY-NC-4.0.txt](LICENSES/CC-BY-NC-4.0.txt)) | A port of [nipponjo/tts_arabic](https://github.com/nipponjo/tts_arabic)'s text front end (itself adapted from Nawar Halabi's Arabic-Phonetiser). Non-commercial use only. |
| `assets/nutuq-brand/source/fonts/` | SIL Open Font License 1.1 (`LICENSE-*.txt` next to the fonts) | Rakkas and Readex Pro, used to build the logo files. |
| `voices/nabra/export/arabic_g2p.py` | as published by its author | Copied unchanged from the Nabra demo Space on Hugging Face, as the reference the port is checked against. |

The espeak-ng modules are loaded as separate files (`vendor/espeak/espeak-ng.mjs` + `.wasm`); the Apache-2.0 code
calls them through their exported functions.

## Models (on Hugging Face, not in this repository)

| Voice | Upstream | Licence |
|---|---|---|
| Bayan | [anwar-dev/Bayan-Arabic-TTS-v1.0](https://huggingface.co/anwar-dev/Bayan-Arabic-TTS-v1.0) | NVIDIA Open Model License (from the base MagpieTTS model) |
| Nabra | [oddadmix/Nabra-82M-v0.1](https://huggingface.co/oddadmix/Nabra-82M-v0.1), based on [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache-2.0 |
| Kareem | [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices/tree/main/ar/ar_JO/kareem/medium) `ar_JO-kareem-medium`; diacritizer from [libtashkeel](https://github.com/mush42/libtashkeel) | voice MIT (training data licence not stated); libtashkeel MIT |
| nipponjo | [nipponjo/tts_arabic](https://github.com/nipponjo/tts_arabic) (`nipponjo/tts-arabic-onnx`) | CC BY-NC 4.0: non-commercial use only |

## Used but not included

- [onnxruntime-web](https://github.com/microsoft/onnxruntime) (MIT): loaded from a CDN by the `nutuq` package, or
  fetched into `vendor/ort/` by `tools/fetch-ort.sh` for the test pages and the demo.
