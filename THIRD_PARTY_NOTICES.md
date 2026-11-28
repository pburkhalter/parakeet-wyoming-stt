# Third-party notices

This repository's own code is MIT licensed ([LICENSE](LICENSE)). The image built from it contains the third-party
components below, each under its own licence. Licences were taken from the components' licence files, their wheels
and their repositories at the pinned versions (checked 2026-11-28). The full licence texts are in the image at the
paths given.

## Vendored source

| File | Origin | Licence |
|---|---|---|
| `voice_stt/whisper_features.py` | [pipecat-ai/pipecat](https://github.com/pipecat-ai/pipecat) commit `fed424ba855a51047036366603219edb461937e8`, `src/pipecat/audio/turn/smart_turn/_whisper_features.py`, unchanged apart from a provenance note. Copyright (c) 2024-2026, Daily | BSD-2-Clause; portions derived from [Hugging Face Transformers](https://github.com/huggingface/transformers) (Copyright 2022-2023 The HuggingFace Inc. team and the librosa & torchaudio authors), Apache-2.0. Both notices are kept in the file header |

## Native library

| Component | Version | Licence | In the image |
|---|---|---|---|
| [parakeet.cpp](https://github.com/mudler/parakeet.cpp) release library `libparakeet.so` (linux, Vulkan, x64), sha256 `52355c4a…` of the release tarball. Copyright (c) 2026 the parakeet.cpp authors | v0.6.1 | MIT | `/opt/voice-stt/lib/LICENSE`, `/opt/voice-stt/lib/VERSION` |
| [ggml](https://github.com/ggml-org/ggml), statically linked into `libparakeet.so` (submodule commit `e705c5fe` of parakeet.cpp v0.6.1), with its CPU and Vulkan backends | – | MIT | – |
| dr_wav from [dr_libs](https://github.com/mackron/dr_libs), compiled into `libparakeet.so` | – | Public domain (Unlicense) or MIT No Attribution, at your choice | – |

## Python packages

Installed from PyPI wheels pinned by sha256 in [requirements.txt](requirements.txt). Licence files are in
`/usr/local/lib/python3.12/site-packages/<package>-<version>.dist-info/` in the image.

| Package | Version | Licence (wheel metadata) | Bundled native code |
|---|---|---|---|
| [wyoming](https://github.com/OHF-Voice/wyoming) | 1.11.0 | MIT | – |
| [onnxruntime](https://github.com/microsoft/onnxruntime) | 1.31.1 | MIT | its own third-party notices: `onnxruntime/ThirdPartyNotices.txt` in site-packages |
| [numpy](https://numpy.org) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | OpenBLAS (BSD-3-Clause), LAPACK (BSD-3-Clause-Open-MPI), GCC runtime libgfortran (GPL-3.0-or-later WITH GCC-exception-3.1) in `numpy.libs/`; listed in `numpy-2.5.5.dist-info/licenses/LICENSE.txt` |
| [soundfile](https://github.com/bastibe/python-soundfile) | 0.14.0 | BSD-3-Clause | [libsndfile](https://github.com/libsndfile/libsndfile) 1.2.2 (LGPL-2.1, `_soundfile_data/COPYING`), statically linked with libFLAC, libogg, libvorbis, libopus (BSD-3-Clause), libmp3lame (LGPL-2+) and libmpg123 (LGPL-2.1); copyrights and source links in `licensing/license_notes.md` in site-packages. The LGPL libraries are an unmodified shared object (`_soundfile_data/libsndfile_x86_64.so`) that you may replace |
| cffi | 2.1.1 | MIT-0 | – |
| pycparser | 3.12 | BSD-3-Clause | – |
| flatbuffers | 25.12.19 | Apache-2.0 | – |
| protobuf | 7.36.2 | BSD-3-Clause | – |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause | – |
| typing-extensions | 4.16.0 | PSF-2.0 | – |

## Base image and Debian packages

The image is based on the official `python:3.12-slim-trixie` image (Python under the PSF License; Debian 13), pinned by
digest. On top of it the Dockerfile installs from a fixed snapshot of snapshot.debian.org: `libvulkan1` (Vulkan
loader), `mesa-vulkan-drivers` (only the RADV driver is kept), `libgomp1` and `libstdc++6`, with their dependencies.
Every Debian package's copyright and licence file is at `/usr/share/doc/<package>/copyright` in the image; the exact
package versions are listed in `/opt/voice-stt/dpkg-versions.txt`.

## Models (not included)

The image and this repository contain no model weights. The service is meant for these models, which you download
yourself under their own licences:

| Model | Licence |
|---|---|
| [Flurin17/parakeet-tdt-0.6b-v3-swiss-german](https://huggingface.co/Flurin17/parakeet-tdt-0.6b-v3-swiss-german) (converted to GGUF) | CC BY-NC 4.0 (non-commercial) |
| its base model [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0 |
| [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) (`smart-turn-v3.2-cpu.onnx`) | BSD-2-Clause |
| [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (`silero_vad.onnx`, v6.2) | MIT |

`tests/expected.json` holds the transcripts this service produces for the example clips published with the Swiss
German model (`examples/*.wav` in its repository); the clips themselves are not included.
