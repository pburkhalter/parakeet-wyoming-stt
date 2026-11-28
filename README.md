# parakeet-wyoming-stt

> **Unofficial.** Not affiliated with, endorsed by or supported by NVIDIA, the parakeet.cpp authors, the author of
> the Swiss German fine-tune, Pipecat (Daily), Silero, the Open Home Foundation or Home Assistant. "Home Assistant"
> is a trademark of the Open Home Foundation; "NVIDIA" and "Parakeet" belong to NVIDIA.

A speech-to-text server for **Swiss German** (any dialect in, Standard German text out) built on
[parakeet.cpp](https://github.com/mudler/parakeet.cpp) and the fine-tuned
[Parakeet TDT 0.6B v3 Swiss German](https://huggingface.co/Flurin17/parakeet-tdt-0.6b-v3-swiss-german) model. It
computes with **Vulkan** on an AMD GPU or iGPU (Mesa RADV) or on the CPU, and serves:

- **Wyoming** for Home Assistant's built-in *Wyoming Protocol* integration (`STT_PORT`, default 10300), with an
  optional **end of turn**: a Silero VAD finds pauses while the user speaks, the transcription can start at a pause
  (`speculate`), and in `cautious`/`fast` [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) decides
  whether the command is complete, so the text can arrive before Home Assistant's own VAD ends the turn;
- an optional **recording port** (`STT_RECORD_PORT`): the same recognition over Wyoming, end of turn always off,
  and every take stored as WAV plus a JSON sidecar (for building your own evaluation or training set);
- an **OpenAI-style HTTP API** `POST /v1/audio/transcriptions` (`STT_HTTP_PORT`, default 10301): WAV, FLAC, Ogg
  Vorbis/Opus and MP3 up to 5 minutes, long recordings in pieces at quiet moments, `json`/`text`/`verbose_json`/
  `srt`/`vtt`, and Server-Sent Events with `stream=true`.

One process, one model, one queue: short requests (every voice command) always go before the pieces of long
recordings. Configuration is environment variables only. The image contains no model: you mount the GGUF file
(and, for end of turn, the two ONNX files) read-only.

- Image: `ghcr.io/pburkhalter/parakeet-wyoming-stt:<version>`, linux/amd64, signed keyless with Sigstore cosign,
  with SLSA provenance and an SBOM attached (see [Verify the image](#verify-the-image)).
- Python 3.12 on Debian 13 (trixie), parakeet.cpp v0.6.1 (release library, by sha256), wyoming 1.11.0,
  onnxruntime 1.31.1 (CPU, only for end of turn), soundfile 0.14.0 (libsndfile 1.2.2). Everything is pinned:
  base image by digest, Debian packages by a snapshot.debian.org date, Python packages by sha256.
- Runs as a non-root user (568) with a read-only root file system; caches go to `/tmp`.
- Code is MIT licensed. **The model is not**: the Swiss German fine-tune is
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (non-commercial). See [Licences](#licences).

## Contents

- [Quick start](#quick-start)
- [Models](#models)
- [Home Assistant](#home-assistant)
- [End of turn](#end-of-turn)
- [Recording port](#recording-port)
- [HTTP API](#http-api)
- [Configuration](#configuration)
- [Logs](#logs)
- [Measured](#measured)
- [Security and hardening](#security-and-hardening)
- [Verify the image](#verify-the-image)
- [Development](#development)
- [Licences](#licences)

## Quick start

1. Put the model in a folder, e.g. `/srv/stt/gguf/model.gguf` (see [Models](#models)).
2. Run the container on an AMD GPU (Vulkan through `/dev/dri/renderD128`):

```sh
docker run -d --name parakeet-stt --restart unless-stopped \
  --user 568:568 --group-add "$(stat -c %g /dev/dri/renderD128)" --device /dev/dri/renderD128 \
  --read-only --tmpfs /tmp:size=64m --cap-drop ALL --security-opt no-new-privileges \
  -v /srv/stt/gguf:/model:ro -e STT_MODEL=/model/model.gguf \
  -p 192.0.2.10:10300:10300 \
  ghcr.io/pburkhalter/parakeet-wyoming-stt:1.7.0
```

Replace `192.0.2.10` with your server's LAN address: Wyoming has no authentication (see
[Security](#security-and-hardening)). Without a GPU, set `-e STT_DEVICE=cpu` and drop the `--device` and
`--group-add` lines. A compose file with every option is in [`examples/docker-compose.yaml`](examples/docker-compose.yaml).

The service is ready when the log says `Wyoming ready on 0.0.0.0:10300 (...)` (model load and warm-up take a few
seconds); the image's healthcheck command is `python -m voice_stt.health`. With `STT_DEVICE=igpu` (the default) the
log must contain `pk::Backend using device: Vulkan0`; if the library picks anything else, the service refuses to
start instead of silently computing on the CPU.

## Models

None of the models is in this repository or in the image. Download them yourself and check the checksums.

### Speech recognition: GGUF for parakeet.cpp

The service needs one GGUF file of
[`Flurin17/parakeet-tdt-0.6b-v3-swiss-german`](https://huggingface.co/Flurin17/parakeet-tdt-0.6b-v3-swiss-german)
(a fine-tune of [`nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), CC BY 4.0;
the fine-tune itself is **CC BY-NC 4.0**). Convert the `.nemo` checkpoint with the converter that ships with
parakeet.cpp:

1. Download revision `8f5757dbe9697086fecfe7d5b4e022d26671adde` of the model (the `.nemo` file, about 2.5 GB).
2. Get `scripts/convert_parakeet_to_gguf.py` from the parakeet.cpp source of the same release the image uses
   (`v0.6.1`), and install the NeMo toolkit (it needs NeMo to read the checkpoint; we used NeMo 2.7.3) plus the
   `gguf` Python package (0.19.0).
3. Convert, e.g. to 8-bit weights:

```sh
python convert_parakeet_to_gguf.py --model parakeet-tdt-0.6b-v3-swiss-german.nemo \
  --output parakeet-tdt-0.6b-v3-swiss-german-8f5757db-q8_0.gguf --dtype q8_0
```

With exactly these versions the conversion is reproducible bit for bit; the result has sha256
`403e950146a50ff1bd398bec7839c52e41b5608ba83ececaa7d415e6a8832319` (0.94 GB). `q8_0` is as accurate as `f16` (see
[Measured](#measured)) and needs about 0.5 GiB less graphics memory.

The service reports the model as `parakeet-tdt-0.6b-v3-swiss-german`, revision `8f5757db`, whatever file you mount.

### End of turn: Smart Turn v3.2 and Silero VAD v6.2

Only needed when `STT_END_OF_TURN` is not `off` (and for the recording port's no-speech cap). Both files go into one
folder with a `SHA256SUMS` file; the service refuses to start if a file is missing or does not match.

```sh
mkdir -p /srv/stt/turn && cd /srv/stt/turn
curl -fsSL -o smart-turn-v3.2-cpu.onnx \
  https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx
curl -fsSL -o silero_vad-v6.2.onnx \
  https://raw.githubusercontent.com/snakers4/silero-vad/5cd7945676eb32225748052e2e6a0580e4686a08/src/silero_vad/data/silero_vad.onnx
printf '%s  %s\n' 2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f smart-turn-v3.2-cpu.onnx \
  1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3 silero_vad-v6.2.onnx > SHA256SUMS
sha256sum -c SHA256SUMS
```

Mount the folder read-only at `/turn` (or point `STT_TURN_MODEL`/`STT_TURN_VAD_MODEL` elsewhere). Smart Turn v3.2
(Pipecat, BSD-2-Clause) is an int8 Whisper-Tiny encoder with a classifier, 8.7 MB, 23 languages. Silero VAD v6.2 (MIT,
model of 2025-11-06, tag v6.2.3) is 2.3 MB.

## Home Assistant

1. **Settings → Devices & services → Add integration → Wyoming Protocol**, host = your server, port `10300`. The
   service appears as **"Parakeet Schweizerdeutsch"** (entity `stt.parakeet_schweizerdeutsch`). The names shown in
   Home Assistant are German on purpose.
2. **Settings → Voice assistants →** your pipeline → *Speech-to-text*: "Parakeet Schweizerdeutsch", language
   **Deutsch (`de`)**.

Why `de` and not `de-CH`: the model writes Standard German, and Home Assistant's own sentences for `de-CH` are written
in Swiss German, so only the `de` sentences match the text. The service offers `de` only (`STT_LANGUAGES`); Home
Assistant still offers it to a `de-CH` pipeline. `gsw` is a different language for Home Assistant and no German
pipeline would pick it.

The service reports `requires_external_vad: true`: Home Assistant's VAD always runs and sends `audio-stop` at the
latest. With end of turn the transcript can come earlier; Home Assistant takes it, stops the upload and closes the
connection (checked with Home Assistant 2026.11). Keep the satellites' VAD sensitivity at *default* with `off` and
`speculate`: *relaxed* adds about 0.55 s there.

`tests/ha_client_check.py` runs the same exchange as Home Assistant's integration with the `wyoming` version Home
Assistant ships, to catch protocol differences before you upgrade.

## End of turn

While the audio streams in, a small VAD (Silero) looks for pauses. Depending on the mode the service already
transcribes at a pause and/or asks Smart Turn whether the sentence is complete. Home Assistant's own VAD always runs
and ends the turn at the latest. Exactly one `transcript` goes out per request; audio after it is ignored.

| `STT_END_OF_TURN` | What happens | Text after the last word (HA VAD default / relaxed) |
|---|---|---:|
| **`off`** (default) | plain Wyoming: transcription starts at `audio-stop`; no models loaded | 1.41 s / 1.93 s |
| `speculate` | VAD; after 0.2 s of silence the transcription starts already; Home Assistant's `audio-stop` ends the turn and the text is then ready | 1.17 s / 1.72 s |
| `cautious` | plus Smart Turn from 0.5 s of silence, every 0.1 s; at P ≥ 0.8 the text goes out at once | 0.59 s / 0.59 s |
| `fast` | the same from 0.3 s of silence | 0.47 s / 0.48 s |

**Caution with `cautious` and `fast`:** Smart Turn v3.2 almost always rates a *silent* thinking pause in the middle of
a sentence as the end of the turn. In 12 real recordings with such pauses (median 0.82 s, 0.22–1.09 s), P was 0.98 in
the median from the start of the pause: `fast` cut 11 of 12 sentences, `cautious` 10, Home Assistant's VAD *default* 8
and *relaxed* none. Only pauses filled with a hesitation sound ("äh") were safe. An early end therefore needs a
semantic guard that checks the partial text. The seam is there (`server.TurnGuard`, an async callable `text → bool`;
`False` vetoes the early end), but nothing sets it in this version. `speculate` never cuts and saves the recognition
time (about 0.22 s on the iGPU).

How it works (`voice_stt/turn.py`, everything in audio time, so it is deterministic and unit-tested with synthetic
audio): Silero VAD sees every 32 ms frame (speech from P 0.5, inside speech down to 0.35). After 0.25 s of speech a
pause counts: after 0.2 s of silence Parakeet transcribes the audio so far (same priority as a command); if the
user goes on, that result is dropped. In `cautious`/`fast` Smart Turn gets the turn from 0.5 s before the first
word (the last 8 s, zero-padded in front to 8 s, Whisper log-mel 80 × 800, as in Pipecat's `inference.py`); at
P ≥ 0.8 with no speech since, the text goes out. An empty text never ends early. Other sample rates than 16 kHz: no
end of turn, the request ends with `audio-stop`.

Measured on an AMD Radeon 740M iGPU with Home Assistant 2026.11.2 and its Wyoming integration, a satellite emulated
in real time (32 ms chunks): four short commands and one sentence with a silent pause of 0.4 s and 0.8 s, all
synthesized with macOS text-to-speech at 16 kHz with the noise of a quiet room (−66 dBFS), two runs each (±5 ms).
Times from the last word. Smart Turn costs 18–28 ms per check (2 threads), Silero 0.10–0.18 ms per frame; with end of
turn on, the process needs about 80 MiB more RAM (onnxruntime and the two models). With `off` onnxruntime is not even
imported.

## Recording port

A second Wyoming server in the same process (`STT_RECORD_PORT`, off by default) for recording sessions, e.g. to
collect read-aloud sentences with their reference text. Same events, model and queue as the main port, but:

- **End of turn is always off**, whatever `STT_END_OF_TURN` says: the text comes after `audio-stop`, a take is always
  complete. Smart Turn never sees this port's audio.
- **No-speech cap** (`STT_RECORD_NO_SPEECH_SECONDS`, default 10): while the VAD is loaded (`STT_END_OF_TURN` not
  `off`), Silero watches each take until the first speech frame. With none by then (audio time), the take ends as at
  `audio-stop` (stored with `note: "no_speech"`, recognised, answered; log `end=no_speech`); audio after that is
  dropped. Once someone spoke only `audio-stop` ends the take, so long sentences are never cut. Without the VAD or
  with `0` the cap is off (the start log says so). 16 kHz only.
- **Every take is stored** exactly like the HTTP recording path (below): `<STT_RECORD_DIR>/<YYYY-MM-DD, UTC>/<request
  id>.wav` and `.json` with `via: "wyoming"`. Home Assistant's PCM (16 kHz, 16 bit, mono) is stored as a WAV with a
  44-byte header, byte for byte the file an HTTP upload of the same audio gives. The take is on disk before the
  transcript goes out. Too short (below `STT_MIN_SECONDS`): stored with `note: "too_short"` and empty text. Failed
  recognition: stored with `transcript: null`, `error: "stt_failed"`, the client gets `stt-failed`. A client that
  disconnects before `audio-stop` stores nothing.
- Recording path off (`STT_RECORD_DIR` unset, missing or not writable; checked per request): every request gets the
  error `stt-record-off` at once. A take that cannot be written gets `stt-record-failed` instead of a text.
- Its own name in `info`: **"Parakeet Aufnahme (Wyoming)"** (entity `stt.parakeet_aufnahme_wyoming`), so Home
  Assistant shows it as a separate entry.

The sidecar holds UTC times (`received_utc` = `audio-stop` or end of upload, `done_utc` just before the text goes
out), the request id, durations, format, the transcript, the model and revision, and `via` (`http` or `wyoming`).
Files are written through a temporary file and a rename (WAV first, sidecar last), files 0640, folders 2750: the
service's user writes, the folder's group reads; create the folder owned by 568 with the group that should read it.
Day folders older than `STT_RECORD_KEEP_DAYS` (default 180) are deleted by the service; it only ever deletes files it
wrote. Never point test clients at this port: every request is stored.

## HTTP API

`POST /v1/audio/transcriptions` (also `/audio/transcriptions`), multipart form data as in the OpenAI API. No
authentication: keep the port on an internal network (it is not published in the examples).

```sh
curl -s http://127.0.0.1:10301/v1/audio/transcriptions \
  -F model=parakeet-swiss-german -F file=@voice-message.ogg
# {"text": "...", "usage": {"type": "duration", "seconds": 42}}
```

| Field | |
|---|---|
| `file` | WAV (also WAVE_FORMAT_EXTENSIBLE, RF64), FLAC, Ogg Vorbis/Opus, MP3; detected by content, not by name or content type. m4a/AAC and WebM are not supported (that would need ffmpeg); convert them to MP3 or Ogg first |
| `model` | accepted and ignored (one model) |
| `language` | empty, `de`, `gsw`, `de-CH` …; anything else → 400. The model hears Swiss German and writes Standard German |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, `vtt`; one segment or cue per piece |
| `stream` | `true` → Server-Sent Events: one `transcript.text.delta` per piece, then `transcript.text.done` with the whole text and usage; `response_format` does not apply |
| `prompt`, `temperature`, `timestamp_granularities[]` | accepted, no effect |

- **Length:** up to 5 minutes (`STT_HTTP_MAX_SECONDS`), at most 16 MiB (`STT_HTTP_MAX_BYTES`). Recordings longer than
  20 s (`STT_CHUNK_SECONDS`) are cut at the quietest moment between 14 and 20 s (energy in 10 ms steps, smoothed over
  200 ms), and every piece queues on its own. One pass is limited to 20 s because graphics memory grows with the
  longest piece and a voice command would otherwise wait behind a whole file.
- **Queue:** one inference at a time. Short recordings (one piece, every Wyoming command) go before the pieces of long
  ones, so a command waits at most for the piece being computed. At most 2 long recordings at once
  (`STT_HTTP_MAX_LONG`) and 12 HTTP requests in total (`STT_HTTP_MAX_PENDING`); more → 429.
- **Errors** in OpenAI's format (`{"error": {"message", "type", "param", "code"}}`): 400 (no file, no audio, too long,
  language, format), 413 (too large), 429 (busy), 500 (recognition failed). With `stream=true` an error before the
  first delta is a normal JSON answer, one after it ends the stream with `{"type": "error", ...}`.
- `GET /health` answers 200 once the model is loaded.
- **Recording path:** `POST /record/v1/audio/transcriptions` answers exactly like the plain path and also stores the
  upload with a sidecar (see [Recording port](#recording-port)), only while `STT_RECORD_DIR` names a writable folder;
  otherwise 404. A recording that cannot be stored answers 500 `record_failed`. The plain path never records.

## Configuration

Environment variables only.

| Variable | Default | Meaning |
|---|---|---|
| `STT_DEVICE` | `igpu` | `igpu` (Vulkan on the GPU) or `cpu`. With `igpu` the start fails unless the library reports `Vulkan0` while loading: no silent fallback to the CPU |
| `STT_MODEL` | `/model/model.gguf` | the GGUF file |
| `STT_HOST` | `0.0.0.0` | address the servers bind to inside the container |
| `STT_PORT` | `10300` | Wyoming; `0` = off |
| `STT_HTTP_PORT` | `10301` | HTTP; `0` = off |
| `STT_RECORD_PORT` | `0` (off) | Wyoming recording port; needs `STT_RECORD_DIR`, else it refuses every request. The three ports must differ |
| `STT_DEBUG` | `0` | `1` writes the recognised text to the log; otherwise only its length |
| `STT_LOG_DEBUG` | – | `1` = Python log level DEBUG |
| `STT_LANGUAGES` | `de` | languages offered to Home Assistant (comma-separated) |
| `STT_MAX_SECONDS` | `30` | Wyoming only: longer audio is cut (Home Assistant ends a command after 15 s anyway); with `cautious`/`fast` the request ends there at once |
| `STT_MIN_SECONDS` | `0.25` | shorter audio → empty text without inference |
| `STT_HANG_SECONDS` | `120` | if one inference hangs longer, the process exits (let Docker restart it) |
| `STT_IDLE_SECONDS` | `300` | idle connections are closed after this |
| `STT_HTTP_MAX_SECONDS` | `300` | longest HTTP recording, longer → 400 |
| `STT_CHUNK_SECONDS` | `20` | longest piece per inference (HTTP); also the longest a Wyoming command waits |
| `STT_HTTP_MAX_BYTES` | `16777216` | largest HTTP body (16 MiB), larger → 413 |
| `STT_HTTP_MAX_PENDING` | `12` | HTTP requests at once (decoding, waiting, computing), more → 429 |
| `STT_HTTP_MAX_LONG` | `2` | of those, long recordings (more than one piece), more → 429 |
| `STT_RECORD_DIR` | – | folder of the recording path and the recording port; unset, missing or not writable = recording off |
| `STT_RECORD_KEEP_DAYS` | `180` | days a recording is kept (1–3650); an invalid value switches recording off |
| `STT_RECORD_NO_SPEECH_SECONDS` | `10` | recording port only: end a take that has no speech frame by then (audio time); `0` = off (0–300). Needs the VAD (`STT_END_OF_TURN` not `off`) |
| `STT_END_OF_TURN` | `off` | Wyoming only: `off`, `speculate`, `cautious`, `fast` (see [End of turn](#end-of-turn)); `false`/`0` mean `off` |
| `STT_TURN_THRESHOLD` | `0.8` | Smart Turn's P(complete) for an early end |
| `STT_TURN_FIRST_CHECK_SECONDS` | `0.5` / `0.3` | silence before the first check (`cautious` / `fast`); overrides the mode |
| `STT_TURN_INTERVAL_SECONDS` | `0.1` | then one check per this many seconds while the silence lasts |
| `STT_TURN_SPECULATE_SECONDS` | `0.2` | transcribe ahead after this much silence; `off` = only once decided (not with `speculate`) |
| `STT_TURN_MAX_PAUSE_SECONDS` | `3` | this much silence after speech ends the turn even without Smart Turn (for clients without their own VAD) |
| `STT_TURN_NO_SPEECH_SECONDS` | `8` | without any speech by then the request ends (Parakeet decides what was said) |
| `STT_TURN_MIN_SPEECH_SECONDS` | `0.25` | this much speech before a pause counts (a click or the wake sound is not a sentence) |
| `STT_TURN_VAD_THRESHOLD` | `0.5` | Silero: speech from this probability, inside speech down to 0.15 below it |
| `STT_TURN_THREADS` | `2` | onnxruntime threads for Smart Turn |
| `STT_TURN_MODEL`, `STT_TURN_VAD_MODEL` | `/turn/smart-turn-v3.2-cpu.onnx`, `/turn/silero_vad-v6.2.onnx` | the end-of-turn models; each must be listed and match in `SHA256SUMS` next to it |

The image also sets `OPENBLAS_NUM_THREADS=1` (numpy's OpenBLAS threads would fight onnxruntime's) and points every
cache at `/tmp` (`HOME`, `XDG_CACHE_HOME`, `MESA_SHADER_CACHE_DIR`).

**CPU mode** (`STT_DEVICE=cpu`): same image and model, ggml's CPU backend. It works but is slow on small machines:
the library uses a fixed 8 compute threads and its C API has no setting for it; with 2 CPUs a command took 1.2 s in
the median instead of 0.24 s on the iGPU. The library is parakeet.cpp's own release build (`GGML_NATIVE=OFF`, ggml's
portable x86-64 defaults).

## Logs

One line per request, e.g.

```
stt id=12 peer=172.17.0.1 audio_s=4.72 fmt=16000/2/1 lang=de wait_s=0.00 infer_s=0.63 total_s=0.63 chars=23
```

and a `stats` line every 100 requests with process RAM and graphics memory. With end of turn there are also `end=`
(`stop` = Home Assistant's `audio-stop`, `turn` = Smart Turn, `pause`, `no_speech`, `limit`), `silence_s`, `p`,
`checks`, `check_ms` and `spec=hit|new` (speculative text used or recognised again). On the recording port the line
carries `record=<request id>` instead. HTTP lines have `via=http`, and for long recordings `pieces=` and
`max_wait_s=`. The text itself is only logged with `STT_DEBUG=1`.

## Measured

On an AMD Ryzen 5 8500G with Radeon 740M iGPU, parakeet.cpp v0.6.1 and the `q8_0` model, the container limited as in
the example (2 CPUs, 4 GiB, read-only).

**Accuracy, whole ASGDTS v1** (All Swiss German Dialects Test Set, FHNW i4Ds, 5,750 read sentences from Common
Voice, 12.7 h, 17 dialect regions; normalised as on the model card: NFC, lower case, ß → ss, no punctuation; two
requests at a time; `tests/asgdts_eval.py`):

| | WER | CER | Time for all clips | Graphics memory |
|---|---:|---:|---:|---:|
| parakeet.cpp `q8_0` | 22.03 % | 11.43 % | 1647 s | +0.97 GiB |
| parakeet.cpp `f16` | 21.99 % | 11.41 % | 1653 s | +1.44 GiB |
| ONNX Runtime 1.27 + WebGPU (an earlier engine) | 22.01 % | 11.42 % | 4616 s | +2.5 GiB |

The model card states 21.99 %. `q8_0` writes exactly the same text as the ONNX engine for 95.9 % of the clips (sign
test p = 0.63). Hardest regions: Valais 28.0 %, Fribourg 26.6 %, Solothurn 25.4 %; easiest Glarus 12.6 %, Schwyz
15.7 %.

**Latency** (HTTP directly at the container):

| | |
|---|---:|
| the model's 13 example clips (3.7–7.8 s) × 3, median (range) | 0.239 s (0.16–0.30) |
| 5-minute recording (295.8 s, 18 pieces) | 9.8 s |
| a short command every 2 s during that recording, median / max | 0.20 / 0.28 s |
| streaming, 60.6 s recording: first delta / whole text | 0.55 / 2.02 s |
| start until ready (model load + warm-up) | 0.6–1.1 s + 0.8 s |
| graphics memory (GTT) in operation | about 1.0 GiB |
| CPU mode (2 CPUs), the 13 clips, median (range) | 1.20 s (0.71–1.49) |

**Soak, 1 hour:** a random ASGDTS clip (FLAC, 44.1 kHz) every 2 s and a 5-minute recording every 5 minutes; 1800
short and 12 long requests, **0 errors**; short median 0.38 s, p95 0.56 s, max 1.05 s, the same in all four quarters
(no drift); graphics memory constant within 5 MiB over the hour.

## Security and hardening

- **Wyoming has no authentication and no encryption.** Publish ports 10300 and the recording port only on a LAN
  address you trust (`-p <lan-ip>:10300:10300`), never on the internet or an overlay network shared with others.
- The HTTP API has no authentication either: keep it on an internal Docker network (or put an authenticating proxy
  in front of it).
- The container runs as user 568, needs no capabilities (`--cap-drop ALL`, `no-new-privileges`) and works with a
  read-only root file system and a 64 MB `/tmp`. Pass only `/dev/dri/renderD128` with its group; `/dev/kfd` (ROCm)
  and `card0` are not needed. `mem_limit` limits process RAM only: graphics memory (GTT) belongs to the driver.
- The image contains only the AMD Vulkan driver (RADV), no software Vulkan (lavapipe): without a usable GPU,
  `igpu` fails loudly instead of computing on the CPU.
- Inputs are bounded: event sizes on Wyoming, body size, length, parts and field sizes on HTTP; a hung inference
  restarts the process (`STT_HANG_SECONDS`).

See [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## Verify the image

Releases are built from a tag by [`.github/workflows/release.yml`](.github/workflows/release.yml), pushed by digest,
signed keyless with [cosign](https://github.com/sigstore/cosign) (Sigstore, GitHub's OIDC identity of that
workflow), and carry an SBOM and SLSA provenance. Pin the digest from the release notes and verify it:

```sh
cosign verify \
  --certificate-identity https://github.com/pburkhalter/parakeet-wyoming-stt/.github/workflows/release.yml@refs/tags/v1.7.0 \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  ghcr.io/pburkhalter/parakeet-wyoming-stt@sha256:<digest>
```

Then use `ghcr.io/pburkhalter/parakeet-wyoming-stt:1.7.0@sha256:<digest>` in your compose file.

## Development

```sh
python3.12 -m venv .venv
.venv/bin/pip install --require-hashes --only-binary=:all: --no-deps -r requirements.txt   # Linux x86_64
.venv/bin/python -m unittest discover -s tests       # elsewhere: pip install numpy soundfile wyoming onnxruntime
docker build -t parakeet-wyoming-stt:dev .           # runs the unit tests again, against the real library
```

The unit tests need no model and no GPU (fake engine, fake VAD and fake Smart Turn); in the image they also load the
real `libparakeet.so`. `STT_TURN_TEST_MODELS=<folder with SHA256SUMS>` runs them against the real end-of-turn models
too. Against a running service (standard library only):

| | |
|---|---|
| `tests/e2e.py` | Wyoming like Home Assistant: the model's 13 example clips against `tests/expected.json`, latency; `--robust` (edge cases, garbage), `--concurrent N`, `--soak N` |
| `tests/http_e2e.py` | the same over HTTP, `--formats`, `--long 300` (5 minutes plus commands in between), `--stream 60`, `--wyoming host:port` to compare |
| `tests/turn_e2e.py` | end of turn: WAV files in real time like a satellite, time of the text after the last word, optional `--stop-after` like Home Assistant's VAD |
| `tests/ha_client_check.py` | Home Assistant's own `wyoming` version as the client |
| `tests/asgdts_eval.py` | WER/CER on ASGDTS v1 (download it from FHNW i4Ds) and comparison of runs |
| `tests/soak.py` | continuous load: short commands plus long recordings |

The example clips are `examples/*.wav` in the model's Hugging Face repository; `tests/expected.json` holds the
transcripts this service gives for them.

**Versions:** `VERSION` is the image tag; a release is a tag `v<VERSION>` (the workflow checks they match). Same tag
= same content: bump `VERSION` for every change to code, `Dockerfile` or `requirements.txt`. Dependabot proposes
updates of the actions, the Python packages and the base image; CI builds the image for each proposal. parakeet.cpp
(`PARAKEET_VERSION`/`PARAKEET_SHA256` in the `Dockerfile`) and the Debian snapshot (`DEBIAN_SNAPSHOT`) are updated by
hand; after a parakeet.cpp update run the ASGDTS regression set again.

## Licences

- This repository's code: [MIT](LICENSE).
- `voice_stt/whisper_features.py` is vendored from Pipecat (BSD-2-Clause, with portions derived from Hugging Face
  Transformers under Apache-2.0); its header keeps both notices.
- The image contains third-party software under its own licences (parakeet.cpp and ggml MIT, onnxruntime MIT,
  wyoming MIT, libsndfile LGPL-2.1, Mesa, the Vulkan loader, Python and Debian packages, ...): see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which is also in the image at `/opt/voice-stt/`.
- **Models are not included** and have their own licences: the Swiss German fine-tune is CC BY-NC 4.0 (non-commercial
  use only), its base model CC BY 4.0, Smart Turn v3 BSD-2-Clause, Silero VAD MIT. Check them before you use the
  service.
