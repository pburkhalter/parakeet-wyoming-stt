"""OpenAI-compatible HTTP endpoint POST /v1/audio/transcriptions, in the same process as the Wyoming server.

It shares the loaded model and the inference queue with Wyoming (State.transcribe): one inference at a time.
Recordings longer than STT_CHUNK_SECONDS are split at quiet moments (chunks.py) and every piece queues on its
own with priority LONG; a short recording (one piece, e.g. a voice command from Home Assistant) queues with
priority SHORT and therefore waits at most behind the piece being computed. Long recordings also have their
own limit (STT_HTTP_MAX_LONG), so they never take the places of short ones. Standard library only:
http.server in its own thread; reading, parsing, decoding and splitting happen there, only the inference is
handed to the asyncio loop.

Meant for an internal Docker network, e.g. behind an LLM gateway (no published port, no own authentication).

Recording path (1.5.0): POST /record/v1/audio/transcriptions answers exactly like /v1/audio/transcriptions and also
stores the upload with a JSON sidecar (record.py) - only while STT_RECORD_DIR names a writable folder, else 404. The
plain path never records. A recording that cannot be stored answers 500 (code record_failed).

Request (multipart/form-data, as the OpenAI API):
  file             audio file: WAV, FLAC, Ogg Vorbis/Opus or MP3, at most STT_HTTP_MAX_SECONDS long (else 400)
  model            accepted and ignored (one model)
  language         optional: de, gsw, de-CH ... (Swiss German in, Standard German out); others -> 400
  response_format  json (default), text, verbose_json, srt, vtt (segments/cues: one per piece)
  stream           true -> Server-Sent Events instead (text/event-stream, chunked): one
                   {"type": "transcript.text.delta", "delta"} per recognised piece as soon as it is ready (a
                   short recording has one), then {"type": "transcript.text.done", "text", "usage"};
                   response_format is then ignored. An error after the first delta ends the stream with
                   {"type": "error", "error": {...}}
  prompt, temperature, timestamp_granularities[]  accepted, no effect
Errors as OpenAI: {"error": {"message", "type", "param", "code"}}.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import sys
import threading
import time
from collections.abc import Callable
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .audio import TARGET_RATE, AudioFormatError
from .chunks import chunk_bounds
from .decode import TooLong, decode, sniff
from .record import RecordError

log = logging.getLogger("voice_stt")

PATHS = ("/v1/audio/transcriptions", "/audio/transcriptions")
RECORD_PATHS = ("/record/v1/audio/transcriptions", "/record/audio/transcriptions")  # 1.5.0, see record.py
RESPONSE_FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
LANGUAGES = ("de", "gsw")          # primary subtags this model accepts as input language
MAX_PARTS = 32
MAX_FIELD_BYTES = 4096
READ_BLOCK = 64 * 1024


class HttpError(Exception):
    def __init__(self, status: int, message: str, param: str | None = None, code: str | None = None,
                 kind: str = "invalid_request_error"):
        super().__init__(message)
        self.status, self.message, self.param, self.code, self.kind = status, message, param, code, kind

    def body(self) -> bytes:
        return json.dumps({"error": {"message": self.message, "type": self.kind, "param": self.param,
                                     "code": self.code}}).encode()


# ------------------------------------------------------------------------------------------- multipart


def _header_params(name: str, value: str) -> Message:
    m = Message()
    m[name] = value
    return m


def parse_multipart(body: bytes, content_type: str) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """multipart/form-data -> (fields, files). files: name -> (filename, content).

    Exact on bytes (the boundary is searched, nothing is decoded or normalised), so binary file parts with
    CR/LF inside stay unchanged.
    """
    m = _header_params("content-type", content_type or "")
    if m.get_content_type() != "multipart/form-data":
        raise HttpError(400, "Content-Type must be multipart/form-data")
    boundary = m.get_param("boundary")
    if not isinstance(boundary, str) or not 1 <= len(boundary) <= 200:
        raise HttpError(400, "multipart boundary missing or invalid")
    delim = b"--" + boundary.encode("latin-1")
    sep = b"\r\n" + delim
    if body.startswith(delim):
        pos = len(delim)
    else:
        i = body.find(sep)  # preamble before the first boundary is allowed
        if i < 0:
            raise HttpError(400, "multipart body without boundary")
        pos = i + len(sep)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    for _ in range(MAX_PARTS + 1):
        if body[pos:pos + 2] == b"--":
            return fields, files
        while body[pos:pos + 1] in (b" ", b"\t"):  # transport padding
            pos += 1
        if body[pos:pos + 2] != b"\r\n":
            raise HttpError(400, "malformed multipart body")
        pos += 2
        end = body.find(sep, pos)
        if end < 0:
            raise HttpError(400, "multipart body is not terminated")
        part = body[pos:end]
        pos = end + len(sep)
        head_end = part.find(b"\r\n\r\n")
        if head_end < 0:
            raise HttpError(400, "multipart part without headers")
        headers: dict[str, str] = {}
        for line in part[:head_end].decode("utf-8", "replace").split("\r\n"):
            key, colon, value = line.partition(":")
            if colon:
                headers[key.strip().lower()] = value.strip()
        content = part[head_end + 4:]
        disp = _header_params("content-disposition", headers.get("content-disposition", ""))
        name = disp.get_param("name", header="content-disposition")
        if not isinstance(name, str) or not name:
            raise HttpError(400, "multipart part without a name")
        filename = disp.get_filename()
        if filename is not None:
            files[name] = (filename, content)
        else:
            if len(content) > MAX_FIELD_BYTES:
                raise HttpError(400, "form field %s too long" % name, param=name)
            fields[name] = content.decode("utf-8", "replace")
    raise HttpError(400, "too many multipart parts")


# ------------------------------------------------------------------------------------------- responses


def _timestamp(seconds: float, sep: str) -> str:
    ms = int(round(seconds * 1000))
    h, rest = divmod(ms, 3600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return "%02d:%02d:%02d%s%03d" % (h, m, s, sep, ms)


def render(response_format: str, pieces: list[tuple[float, float, str]], duration: float) -> tuple[str, bytes]:
    """(content type, body) in the requested OpenAI response format. pieces: (start s, end s, text) per
    recognised piece, in order; empty texts are left out."""
    pieces = [(s, e, t) for s, e, t in pieces if t]
    text = " ".join(t for _, _, t in pieces)
    usage = {"type": "duration", "seconds": int(math.ceil(duration))}
    if response_format == "json":
        return "application/json", json.dumps({"text": text, "usage": usage}, ensure_ascii=False).encode()
    if response_format == "text":
        return "text/plain; charset=utf-8", text.encode()
    if response_format == "verbose_json":
        segments = [{"id": i, "seek": 0, "start": round(s, 3), "end": round(e, 3), "text": t, "tokens": [],
                     "temperature": 0.0, "avg_logprob": 0.0, "compression_ratio": 0.0, "no_speech_prob": 0.0}
                    for i, (s, e, t) in enumerate(pieces)]
        return "application/json", json.dumps(
            {"task": "transcribe", "language": "german", "duration": round(duration, 3), "text": text,
             "segments": segments, "usage": usage}, ensure_ascii=False).encode()
    if response_format == "srt":
        body = "".join("%d\n%s --> %s\n%s\n\n" % (i, _timestamp(s, ","), _timestamp(e, ","), t)
                       for i, (s, e, t) in enumerate(pieces, 1))
        return "text/plain; charset=utf-8", body.encode()
    if response_format == "vtt":
        body = "WEBVTT\n\n" + "".join("%s --> %s\n%s\n\n" % (_timestamp(s, "."), _timestamp(e, "."), t)
                                      for s, e, t in pieces)
        return "text/vtt; charset=utf-8", body.encode()
    raise HttpError(400, "response_format must be one of %s" % ", ".join(RESPONSE_FORMATS), param="response_format")


def sse(event: dict) -> bytes:
    """One Server-Sent Event in the OpenAI form: `data: <json>` and an empty line."""
    return b"data: " + json.dumps(event, ensure_ascii=False).encode() + b"\n\n"


def check_language(value: str | None, configured: list[str]) -> str | None:
    if value is None or not value.strip():
        return None
    primary = value.strip().replace("_", "-").split("-")[0].lower()
    allowed = set(LANGUAGES) | {c.split("-")[0].lower() for c in configured}
    if primary not in allowed:
        raise HttpError(400, "language %r not supported (Swiss German or German speech, output Standard German)"
                        % value[:20], param="language", code="unsupported_language")
    return value.strip()


# ------------------------------------------------------------------------------------------- logic


class TranscriptionApi:
    """Request logic without HTTP framing (testable): body + content type -> (status, content type, body)."""

    def __init__(self, state, loop: asyncio.AbstractEventLoop, max_pending: int, max_long: int = 2, recorder=None):
        self.state = state
        self.cfg = state.config
        self.loop = loop
        self.recorder = recorder  # record.Recorder of the recording path, None = no recording path
        self.slots = threading.BoundedSemaphore(max(1, int(max_pending)))
        self.long_slots = threading.BoundedSemaphore(max(1, int(max_long)))

    def recording_available(self) -> bool:
        return self.recorder is not None and self.recorder.available()

    def transcribe(self, body: bytes, content_type: str, peer: str,
                   emit: Callable[[bytes], None] | None = None, record: bool = False) -> tuple[int, str, bytes]:
        """-> (status, content type, body). With the form field stream=true the answer is Server-Sent Events:
        `emit` gets one transcript.text.delta event per recognised piece as soon as it is ready, the returned
        body is the final transcript.text.done event (content type text/event-stream). record=True (the
        recording path) also stores the decoded upload and the transcript, after a failed recognition with
        transcript null; a recording that cannot be stored raises 500."""
        from .server import LONG, SHORT

        fields, files = parse_multipart(body, content_type)
        if "file" not in files:
            raise HttpError(400, "form field 'file' missing", param="file")
        filename, data = files["file"]
        stream = (fields.get("stream") or "").strip().lower() in ("true", "1", "yes")
        response_format = (fields.get("response_format") or "json").strip().lower()
        if response_format not in RESPONSE_FORMATS:
            raise HttpError(400, "response_format must be one of %s" % ", ".join(RESPONSE_FORMATS),
                            param="response_format")
        language = check_language(fields.get("language"), self.cfg.languages)
        if not self.slots.acquire(blocking=False):
            raise HttpError(429, "speech recognition busy, try again", code="busy", kind="rate_limit_error")
        rid = self.state.next_id()
        received = time.time()
        t0 = time.perf_counter()
        try:
            try:
                samples, duration, desc = decode(data, self.cfg.http_max_seconds)
            except TooLong as e:
                log.info("stt id=%d peer=%s via=http rejected=too_long limit_s=%.0f", rid, peer, e.limit)
                raise HttpError(400, str(e), param="file", code="audio_too_long") from None
            except AudioFormatError as e:
                log.info("stt id=%d peer=%s via=http rejected=bad_audio bytes=%d (%s)", rid, peer, len(data), e)
                raise HttpError(400, str(e), param="file", code="unsupported_audio") from None
            decode_s = time.perf_counter() - t0
            audio_s = samples.size / TARGET_RATE
            pieces: list[tuple[float, float, str]] = []
            wait_s = infer_s = max_wait_s = 0.0
            note = ""
            bounds = chunk_bounds(samples, TARGET_RATE, self.cfg.chunk_seconds)
            long = len(bounds) > 1
            if long:
                note += " pieces=%d" % len(bounds)
                if not self.long_slots.acquire(blocking=False):
                    log.info("stt id=%d peer=%s via=http rejected=busy_long audio_s=%.1f", rid, peer, audio_s)
                    raise HttpError(429, "busy with other long recordings, try again", code="busy",
                                    kind="rate_limit_error")
            try:
                for a, b in bounds:
                    if (b - a) / TARGET_RATE < self.cfg.min_seconds:
                        if not long:
                            note += " skipped=too_short"
                        continue
                    # one piece = one turn in the queue: short requests get in between the pieces
                    future = asyncio.run_coroutine_threadsafe(
                        self.state.transcribe(samples[a:b], priority=LONG if long else SHORT), self.loop)
                    try:
                        text, w, i = future.result()
                    except Exception as e:  # noqa: BLE001 - report, the service keeps running
                        self.state.count(failed=True)
                        log.error("stt id=%d peer=%s via=http audio_s=%.2f recognition failed: %s: %s",
                                  rid, peer, audio_s, type(e).__name__, e)
                        if record:  # the failed case is the interesting one for measuring: keep it
                            self._record(rid, peer, received, data, samples, duration, desc, None, language,
                                         wait_s, infer_s, error="stt_failed")
                        raise HttpError(500, "recognition failed", code="stt_failed",
                                        kind="server_error") from None
                    wait_s, infer_s, max_wait_s = wait_s + w, infer_s + i, max(max_wait_s, w)
                    text = text.strip()
                    if stream and emit is not None and text:
                        sep = " " if any(t for _, _, t in pieces) else ""
                        emit(sse({"type": "transcript.text.delta", "delta": sep + text}))
                    pieces.append((a / TARGET_RATE, b / TARGET_RATE, text))
            finally:
                if long:
                    self.long_slots.release()
        finally:
            self.slots.release()
        if record:
            req = self._record(rid, peer, received, data, samples, duration, desc,
                               " ".join(t for _, _, t in pieces if t), language, wait_s, infer_s,
                               note="too_short" if "skipped=too_short" in note else "")
            note += " record=%s" % req
        self.state.count()
        total_s = time.perf_counter() - t0
        if stream:
            text = " ".join(t for _, _, t in pieces if t)
            ctype, out = "text/event-stream", sse({
                "type": "transcript.text.done", "text": text,
                "usage": {"type": "duration", "seconds": int(math.ceil(duration))}})
            note += " stream=1"
        else:
            ctype, out = render(response_format, pieces, duration)
        chars = sum(len(t) for _, _, t in pieces) + max(0, sum(1 for _, _, t in pieces if t) - 1)
        if len(bounds) > 1:
            note += " max_wait_s=%.2f" % max_wait_s
        msg = ("stt id=%d peer=%s via=http audio_s=%.2f fmt=%s lang=%s wait_s=%.2f infer_s=%.2f total_s=%.2f "
               "chars=%d decode_s=%.2f response_format=%s%s") % (
            rid, peer, audio_s, desc, language or "-", wait_s, infer_s, total_s, chars, decode_s,
            "events" if stream else response_format, note)
        if self.cfg.debug:
            msg += " text=%s" % json.dumps(" ".join(t for _, _, t in pieces if t), ensure_ascii=False)
        log.info(msg)
        return 200, ctype, out

    def _record(self, rid: int, peer: str, received: float, data: bytes, samples, duration: float, desc: str,
                transcript: str | None, language: str | None, wait_s: float, infer_s: float, error: str | None = None,
                note: str = "") -> str:
        try:
            return self.recorder.save(rid, received, data, sniff(data), samples, TARGET_RATE, duration, desc,
                                      transcript, error=error, language=language, wait_s=wait_s, infer_s=infer_s,
                                      note=note)
        except RecordError as e:
            log.error("stt id=%d peer=%s via=http recording not stored: %s", rid, peer, e)
            raise HttpError(500, "recording could not be stored", code="record_failed",
                            kind="server_error") from None


# ------------------------------------------------------------------------------------------- HTTP framing


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "voice-stt"
    sys_version = ""
    timeout = 60  # idle keep-alive connections are closed after this

    def log_message(self, format, *args):  # noqa: A002 - one own line per request instead
        pass

    def _send(self, status: int, ctype: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, e: HttpError) -> None:
        self._send(e.status, "application/json", e.body())

    def _stream_start(self, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        if data:
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

    def _stream_end(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _read_body(self, limit: int) -> bytes:
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            return self._read_chunked(limit)
        length = self.headers.get("Content-Length")
        if length is None:
            self.close_connection = True
            raise HttpError(411, "Content-Length or chunked transfer encoding required")
        try:
            n = int(length)
        except ValueError:
            self.close_connection = True
            raise HttpError(400, "invalid Content-Length") from None
        if n < 0 or n > limit:
            self.close_connection = True
            if 0 < n <= 4 * limit:  # read and drop it, so that the client sees the 413 instead of a reset
                left = n
                while left > 0:
                    got = self.rfile.read(min(READ_BLOCK, left))
                    if not got:
                        break
                    left -= len(got)
            raise HttpError(413, "request too large (max %d bytes)" % limit)
        data = self.rfile.read(n)
        if len(data) != n:
            self.close_connection = True
            raise HttpError(400, "request body incomplete")
        return data

    def _read_chunked(self, limit: int) -> bytes:
        out = bytearray()
        while True:
            line = self.rfile.readline(1024)
            try:
                size = int(line.split(b";")[0].strip(), 16)
            except ValueError:
                self.close_connection = True
                raise HttpError(400, "invalid chunk size") from None
            if size == 0:
                while self.rfile.readline(1024) not in (b"\r\n", b"\n", b""):
                    pass  # trailers
                return bytes(out)
            if len(out) + size > limit:
                self.close_connection = True
                raise HttpError(413, "request too large (max %d bytes)" % limit)
            out += self.rfile.read(size)
            self.rfile.readline(3)

    def do_GET(self):  # noqa: N802
        if urlsplit(self.path).path == "/health":
            return self._send(200, "application/json", b'{"status": "ok"}')
        self._error(HttpError(404, "not found"))

    def do_POST(self):  # noqa: N802
        api: TranscriptionApi = self.server.api
        path = urlsplit(self.path).path
        peer = self.client_address[0] if self.client_address else "?"
        started = False

        def emit(event: bytes) -> None:  # stream=true: the 200 goes out with the first delta
            nonlocal started
            if not started:
                self._stream_start("text/event-stream")
                started = True
            self._chunk(event)

        try:
            record = path in RECORD_PATHS
            if (not record and path not in PATHS) or (record and not api.recording_available()):
                self.close_connection = True  # body not read
                raise HttpError(404, "not found")
            body = self._read_body(self.server.max_bytes)
            status, ctype, out = api.transcribe(body, self.headers.get("Content-Type", ""), peer, emit=emit,
                                                record=record)
        except ConnectionError:  # the client went away while the stream was open
            log.info("peer=%s client went away during the stream", peer)
            self.close_connection = True
            return
        except Exception as e:  # noqa: BLE001 - one request must never end the server
            if not isinstance(e, HttpError):
                log.exception("peer=%s HTTP request failed", peer)
                self.close_connection = True
                e = HttpError(500, "internal error", kind="server_error")
            if started:  # the stream is already open: end it with an error event
                self._chunk(sse({"type": "error", "error": json.loads(e.body())["error"]}))
                return self._stream_end()
            return self._error(e)
        if ctype == "text/event-stream":
            if not started:
                self._stream_start(ctype)
            self._chunk(out)
            return self._stream_end()
        self._send(status, ctype, out)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return  # client went away or idled out: normal for keep-alive connections
        log.exception("HTTP connection from %s failed", client_address[0] if client_address else "?")


def start(state, loop: asyncio.AbstractEventLoop, host: str, port: int, max_bytes: int,
          max_pending: int, max_long: int = 2, recorder=None) -> ThreadingHTTPServer:
    """Start the HTTP server in a daemon thread; returns it (server_address has the bound port). recorder: the
    record.Recorder of the recording path (None = /record/... answers 404)."""
    server = _Server((host, port), _Handler)
    server.api = TranscriptionApi(state, loop, max_pending, max_long, recorder)
    server.max_bytes = int(max_bytes)
    threading.Thread(target=server.serve_forever, name="http", daemon=True).start()
    log.info("HTTP ready on %s:%d (POST /v1/audio/transcriptions, max %d bytes, %d at a time, %d of them long)",
             host, server.server_address[1], max_bytes, max_pending, max_long)
    return server
