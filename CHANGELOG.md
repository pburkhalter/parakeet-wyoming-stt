# Changelog

All notable changes. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). Versions before 1.7.0 were never published.

## [1.7.1] - 2026-11-28

### Changed

- onnxruntime 1.32.0 (was 1.31.1), the CPU runtime of Silero VAD v6.2 and Smart Turn v3.2 (end of turn and the
  recording port's no-speech cap). No change in behaviour or configuration.

## [1.7.0] - 2026-11-28

First public release, as a signed image on `ghcr.io/pburkhalter/parakeet-wyoming-stt`.

### Added

- Wyoming server for Home Assistant (`STT_PORT`, default 10300) with parakeet.cpp v0.6.1 (ggml) through its C API,
  Vulkan on AMD GPUs and iGPUs (Mesa RADV) or the CPU (`STT_DEVICE`); the start fails unless the library reports
  `Vulkan0` with `STT_DEVICE=igpu`.
- Optional end of turn (`STT_END_OF_TURN` `off`/`speculate`/`cautious`/`fast`, default `off`) with Silero VAD v6.2
  and Smart Turn v3.2 on onnxruntime (CPU); models checked against a `SHA256SUMS` file; a seam for a semantic guard
  (`server.TurnGuard`, not set).
- Wyoming recording port (`STT_RECORD_PORT`, off by default): end of turn always off, every take stored as WAV and
  JSON sidecar like the HTTP recording path, a no-speech cap (`STT_RECORD_NO_SPEECH_SECONDS`, default 10 s) that
  ends a take without any speech frame.
- OpenAI-style HTTP API `POST /v1/audio/transcriptions` (`STT_HTTP_PORT`, default 10301): WAV, FLAC, Ogg, MP3 up to
  5 minutes, long recordings in pieces of at most 20 s cut at quiet moments, `json`/`text`/`verbose_json`/`srt`/
  `vtt`, Server-Sent Events with `stream=true`, and the recording path `POST /record/v1/audio/transcriptions`.
- One shared inference queue: short requests before the pieces of long ones; limits for pending and long HTTP
  requests; a watchdog for hung inferences.
- Docker healthcheck command `python -m voice_stt.health`; the image runs as user 568 with a read-only root file
  system.
- CI: unit tests, an image build with the unit tests inside, gitleaks; releases built from a tag, pushed by digest
  with SBOM and SLSA provenance and signed keyless with cosign.

[1.7.1]: https://github.com/pburkhalter/parakeet-wyoming-stt/releases/tag/v1.7.1
[1.7.0]: https://github.com/pburkhalter/parakeet-wyoming-stt/releases/tag/v1.7.0
