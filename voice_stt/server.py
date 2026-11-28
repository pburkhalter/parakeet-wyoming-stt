"""Speech recognition service (Parakeet Swiss German): OpenAI-compatible HTTP endpoint and Wyoming server.

The HTTP endpoint (http_api.py, POST /v1/audio/transcriptions) serves OpenAI-style clients. Since 1.5.0
POST /record/v1/audio/transcriptions answers the same and also stores the upload (record.py), only while
STT_RECORD_DIR names a writable folder. The Wyoming server (STT_PORT, 0 = off) is Home Assistant's way in:
  describe                           -> info
  transcribe, audio-start,
  audio-chunk..., audio-stop         -> transcript (or error)

Recording port (since 1.7.0, STT_RECORD_PORT, 0 = off): a second Wyoming server for recording sessions (collecting
takes for evaluation or training). Same events and the same recognition, but end of turn is always off (the transcript follows audio-stop:
a take must be complete) and every request also stores its audio exactly like the HTTP recording path (record.py,
via "wyoming"); the take is stored before the transcript goes out. While the recording path is off (STT_RECORD_DIR
unset, missing or not writable) every request gets the error stt-record-off and nothing is stored; a take that cannot
be stored gets stt-record-failed instead of a transcript (HTTP: 404 and 500 record_failed). It has its own program
name in `info` ("Parakeet Aufnahme (Wyoming)"), so Home Assistant shows it as its own entry and entity.
No-speech cap (since 1.7.0): while the end-of-turn VAD is loaded (STT_END_OF_TURN not off), Silero
watches each take until the first speech frame; with none by STT_RECORD_NO_SPEECH_SECONDS (10, 0 = off) of audio the
take ends right there as at audio-stop (stored, recognised, answered; later audio ignored as after an early end; log
end=no_speech). An empty text stays empty: HA ends the run without text, the conversation agent never sees it,
and a recording session can simply ask for the same sentence again. Once someone spoke, only audio-stop ends the take.

End of turn (since 1.6.0, STT_END_OF_TURN, turn.py; default off = plain, the transcript follows audio-stop):
while the audio streams in, a VAD finds the pauses; at a pause the server may already start transcribing
(speculation, modes speculate/cautious/fast), so the transcript is ready when the turn ends; speech after the
pause makes that result stale. In cautious/fast Smart Turn decides whether the command is complete; then the
transcript goes out before audio-stop, Home Assistant takes it and closes the connection (its own VAD stays the
upper bound: requires_external_vad). Exactly one transcript per request; audio after it is ignored until the
next transcribe/audio-start.

Both run in the same process and use the same model. All requests are computed one after the other (one
inference at a time, one compute thread). Short requests (a voice command: Wyoming, or an HTTP recording that
fits into one piece) go before waiting pieces of long HTTP recordings, so a command waits at most behind the
piece that is being computed. The waiting time is in the log (wait_s).

Configuration only through environment variables, see Config.from_env() and TurnConfig.from_env().
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import heapq
import itertools
import json
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from typing import Awaitable, Callable

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.ping import Ping, Pong
from wyoming.server import AsyncEventHandler, AsyncServer

from . import __version__
from .audio import TARGET_RATE, AudioBuffer, AudioFormatError, LiveAudio
from .record import RecordError, Recorder, parse_keep_days, pcm_desc, pcm_wav
from .turn import MODE_NAMES, Action, SpeechWatch, TurnConfig, TurnDetector

log = logging.getLogger("voice_stt")

MAX_DATA_LENGTH = 64 * 1024        # extra data per event
MAX_PAYLOAD_LENGTH = 4 * 1024 * 1024  # payload per event (HA sends a few KB)

MODEL_NAME = "parakeet-tdt-0.6b-v3-swiss-german"
MODEL_URL = "https://huggingface.co/Flurin17/parakeet-tdt-0.6b-v3-swiss-german"
MODEL_REVISION = "8f5757db"

# queue priorities, lower goes first: SHORT = a whole short recording (Wyoming, or HTTP in one piece),
# LONG = one piece of a long HTTP recording
SHORT, LONG = 0, 1


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() in ("1", "true", "yes", "on", "ja")


@dataclass
class Config:
    device: str = "igpu"
    model: str = "/model/model.gguf"
    host: str = "0.0.0.0"
    port: int = 10300
    # Only "de": the output is Standard German. HA's "de-CH" intents are written in Swiss German
    # ("Zuend s Liecht a") and would not match it.
    languages: list[str] = field(default_factory=lambda: ["de"])
    max_seconds: float = 30.0  # HA cuts commands after 15 s (VoiceCommandSegmenter)
    min_seconds: float = 0.25
    debug: bool = False
    hang_seconds: float = 120.0
    idle_seconds: float = 300.0
    http_port: int = 10301     # 0 = no HTTP endpoint
    http_max_bytes: int = 16 * 1024 * 1024
    http_max_pending: int = 12  # HTTP requests decoding, waiting or computing at once; more -> 429
    http_max_long: int = 2      # of those, long recordings (more than one piece); more -> 429, short ones go on
    http_max_seconds: float = 300.0  # longest HTTP upload (longer -> 400); split into pieces
    chunk_seconds: float = 20.0      # longest piece per inference (HTTP); a command waits at most behind one
    record_dir: str = ""             # 1.5.0: folder of the recording path (/record/v1/...); empty = path answers 404
    record_keep_days: int | None = 180  # retention of the recordings; None (invalid value) = recording path off
    record_port: int = 0             # 1.7.0: Wyoming recording port (stores every take, end of turn off); 0 = off
    record_no_speech: float = 10.0   # 1.7.0: recording port ends a take with no speech frame by then; 0 = off
    turn: TurnConfig = field(default_factory=TurnConfig)  # 1.6.0: end of turn for Wyoming (default off)

    @classmethod
    def from_env(cls) -> "Config":
        e = os.environ
        return cls(
            device=e.get("STT_DEVICE", "igpu").strip().lower(),
            model=e.get("STT_MODEL", "/model/model.gguf"),
            host=e.get("STT_HOST", "0.0.0.0"),
            port=int(e.get("STT_PORT", "10300")),
            languages=[x.strip() for x in e.get("STT_LANGUAGES", "de").split(",") if x.strip()],
            max_seconds=float(e.get("STT_MAX_SECONDS", "30")),
            min_seconds=float(e.get("STT_MIN_SECONDS", "0.25")),
            debug=_env_bool("STT_DEBUG"),
            hang_seconds=float(e.get("STT_HANG_SECONDS", "120")),
            idle_seconds=float(e.get("STT_IDLE_SECONDS", "300")),
            http_port=int(e.get("STT_HTTP_PORT", "10301")),
            http_max_bytes=int(e.get("STT_HTTP_MAX_BYTES", str(16 * 1024 * 1024))),
            http_max_pending=int(e.get("STT_HTTP_MAX_PENDING", "12")),
            http_max_long=int(e.get("STT_HTTP_MAX_LONG", "2")),
            http_max_seconds=float(e.get("STT_HTTP_MAX_SECONDS", "300")),
            chunk_seconds=float(e.get("STT_CHUNK_SECONDS", "20")),
            record_dir=e.get("STT_RECORD_DIR", "").strip(),
            record_keep_days=parse_keep_days(e.get("STT_RECORD_KEEP_DAYS")),
            record_port=int(e.get("STT_RECORD_PORT", "0") or 0),
            record_no_speech=float(e.get("STT_RECORD_NO_SPEECH_SECONDS", "10") or 0),
            turn=TurnConfig.from_env(e),
        )

    def check(self) -> None:
        """Raise ValueError for a configuration that cannot serve."""
        ports = [p for p in (self.port, self.http_port, self.record_port) if p]
        if not ports:
            raise ValueError("STT_PORT, STT_HTTP_PORT and STT_RECORD_PORT are all 0: nothing to serve")
        if len(set(ports)) != len(ports):
            raise ValueError("STT_PORT, STT_HTTP_PORT and STT_RECORD_PORT must differ: %s" % ports)
        if not 0 <= self.record_no_speech <= 300:
            raise ValueError("STT_RECORD_NO_SPEECH_SECONDS must be 0 (off) to 300: %r" % self.record_no_speech)

    def no_speech_cap(self, vad_loaded: bool) -> str:
        """The recording port's no-speech cap for the start log; "" when it is on."""
        if not self.record_no_speech:
            return "off (STT_RECORD_NO_SPEECH_SECONDS=0)"
        if not vad_loaded:
            return "off (no VAD loaded: STT_END_OF_TURN=off)"
        return ""


class ProtocolError(ValueError):
    """Input is not a valid Wyoming event."""


async def read_event(reader: asyncio.StreamReader) -> Event | None:
    """Like wyoming.event.async_read_event, but with limits and type checks.

    The original allocates any announced payload_length blindly and raises KeyError without "type". Here
    everything unexpected becomes ProtocolError; None means the peer closed the connection.
    """
    line = await reader.readline()  # >64 KiB without newline -> ValueError
    if not line:
        return None
    try:
        header = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ProtocolError("header line is not JSON") from e
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise ProtocolError("header line without type")
    data = header.get("data") or {}
    if not isinstance(data, dict):
        raise ProtocolError("data is not an object")
    lengths = []
    for key, limit in (("data_length", MAX_DATA_LENGTH), ("payload_length", MAX_PAYLOAD_LENGTH)):
        n = header.get(key) or 0
        if isinstance(n, bool) or not isinstance(n, int) or n < 0 or n > limit:
            raise ProtocolError("%s=%r not allowed (max %d)" % (key, n, limit))
        lengths.append(n)
    if lengths[0]:
        try:
            extra = json.loads(await reader.readexactly(lengths[0]))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise ProtocolError("extra data is not JSON") from e
        if not isinstance(extra, dict):
            raise ProtocolError("extra data is not an object")
        data.update(extra)
    payload = await reader.readexactly(lengths[1]) if lengths[1] else None
    return Event(type=header["type"], data=data, payload=payload)


class InferenceQueue:
    """One holder at a time. Waiters are served by priority (SHORT before LONG), FIFO within a priority.
    Only used from the event loop thread."""

    def __init__(self):
        self._busy = False
        self._waiters: list[tuple[int, int, asyncio.Future]] = []
        self._seq = itertools.count()

    def waiting(self) -> int:
        return sum(1 for _, _, f in self._waiters if not f.done())

    async def acquire(self, priority: int) -> None:
        if not self._busy and not self.waiting():
            self._busy = True
            return
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (priority, next(self._seq), fut))
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                self.release()  # granted just before the cancellation: pass it on
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, fut = heapq.heappop(self._waiters)
            if not fut.done():
                fut.set_result(None)  # stays busy, handed over
                return
        self._busy = False


# Seam for a later "semantic guard" (not used in 1.6.0): before an early transcript goes out, an async callable
# gets the text and may veto the early end (False: keep listening; HA's VAD or a later check ends the turn).
# Example: ask a language model whether the sentence is complete.
TurnGuard = Callable[[str], Awaitable[bool]]


class State:
    """Shared by all connections (Wyoming and HTTP): model, queue, counters, end-of-turn models."""

    def __init__(self, engine, config: Config, turn_models=None):
        self.engine = engine
        self.config = config
        self.queue = InferenceQueue()
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        self.busy_since: float | None = None
        self.ids = itertools.count(1)
        self._counter_lock = threading.Lock()
        self.requests = 0
        self.failures = 0
        self.early = 0                  # Wyoming requests ended by the end-of-turn decision
        # turn.TurnModels (or a fake with vad_stream() and predict()), None = end of turn off
        self.turn_models = turn_models if config.turn.enabled else None
        self.turn_executor = (concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="turn")
                              if self.turn_models is not None and config.turn.early else None)
        self.turn_guard: TurnGuard | None = None
        self.info_event = build_info(config, getattr(engine, "device", "?")).event()
        self.record_info_event = build_info(config, getattr(engine, "device", "?"), record=True).event()

    def next_id(self) -> int:
        with self._counter_lock:
            return next(self.ids)

    def count(self, failed: bool = False) -> None:
        with self._counter_lock:
            if failed:
                self.failures += 1
                return
            self.requests += 1
            due = self.requests % 100 == 0
        if due:
            log_stats(self)

    async def transcribe(self, samples, priority: int = SHORT):
        """Queue the request and compute it in the compute thread.
        Returns (text, waiting time, compute time).

        Cancelling is safe at any time (1.6.0, the end-of-turn speculation cancels results that went stale):
        while waiting, the place in the queue is given up; while computing, the thread finishes and keeps the
        queue until then, so the next inference never starts early."""
        t_queued = time.perf_counter()
        await self.queue.acquire(priority)
        t_start = time.perf_counter()
        self.busy_since = time.monotonic()
        try:
            fut = asyncio.get_running_loop().run_in_executor(self.executor, self.engine.transcribe, samples)
        except BaseException:
            self.busy_since = None
            self.queue.release()
            raise
        fut.add_done_callback(self._computed)
        text = await asyncio.shield(fut)
        return text, t_start - t_queued, time.perf_counter() - t_start

    def _computed(self, fut) -> None:
        """The compute thread is done (also if the caller gave up meanwhile): free the queue."""
        self.busy_since = None
        self.queue.release()
        if not fut.cancelled():
            fut.exception()  # mark as retrieved; a caller still waiting gets it through shield


# Program name of the recording port (1.7.0): Home Assistant names the config entry and the entity after it
# (stt.parakeet_aufnahme_wyoming), apart from the plain port's "Parakeet Schweizerdeutsch".
RECORD_PROGRAM_NAME = "Parakeet Aufnahme (Wyoming)"


def build_info(config: Config, device: str, record: bool = False) -> Info:
    """The `info` answer to describe; record=True for the recording port (end of turn always off there)."""
    # Names and descriptions are shown in Home Assistant and stay German.
    attribution = Attribution(name="Flurin17 (Feintuning von NVIDIA Parakeet TDT 0.6B v3)", url=MODEL_URL)
    model = AsrModel(
        name=MODEL_NAME,
        description="Schweizerdeutsch -> Standarddeutsch, parakeet.cpp (%s)" % device,
        attribution=attribution,
        installed=True,
        version=MODEL_REVISION,
        languages=list(config.languages),
    )
    if record:
        name = RECORD_PROGRAM_NAME
        description = ("Aufnahme-Sitzungen: erkennt wie Parakeet Schweizerdeutsch und speichert jede Aufnahme "
                       "(voice-stt %s, %s, Satzende aus)" % (__version__, device))
    else:
        name = "Parakeet Schweizerdeutsch"
        description = "Wyoming-STT auf dem NAS (voice-stt %s, %s, Satzende %s)" % (
            __version__, device, MODE_NAMES.get(config.turn.mode, config.turn.mode))
    program = AsrProgram(
        name=name,
        description=description,
        attribution=attribution,
        installed=True,
        version=__version__,
        models=[model],
        supports_transcript_streaming=False,
        # Always True: HA's own VAD runs and sends audio-stop at the latest (the upper bound). With end of turn
        # on, the transcript usually comes earlier and HA takes it and closes the connection.
        requires_external_vad=True,
    )
    return Info(asr=[program])


class Request:
    """One Wyoming request on a connection: transcribe/audio-start, audio-chunk ..., then exactly one transcript.

    With end of turn on (and 16 kHz audio) the audio is also kept live (LiveAudio) and the TurnDetector looks at
    every 32 ms frame; speculative transcriptions and Smart Turn checks run as tasks of this request. turn=False
    (the recording port) has no end of turn; there `watch` (SpeechWatch, only with the VAD loaded and
    STT_RECORD_NO_SPEECH_SECONDS > 0) only asks whether anyone spoke yet."""

    def __init__(self, state: State, language: str | None, turn: bool = True):
        cfg = state.config
        self.language = language
        self.buffer = AudioBuffer(cfg.max_seconds)
        self.live: LiveAudio | None = None
        self.detector: TurnDetector | None = None
        self.watch: SpeechWatch | None = None
        if turn and state.turn_models is not None:
            self.live = LiveAudio(cfg.max_seconds)
            self.detector = TurnDetector(cfg.turn, state.turn_models.vad_stream())
        elif not turn and state.turn_models is not None and cfg.record_no_speech > 0:
            self.live = LiveAudio(cfg.max_seconds)
            self.watch = SpeechWatch(state.turn_models.vad_stream(), cfg.turn.vad_threshold, cfg.record_no_speech)
        self.spec: dict[int, tuple[int, asyncio.Task]] = {}  # pause -> (end sample, speculative transcription)
        self.check_task: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.vetoed: set[int] = set()   # pauses in which an early end was refused (empty text or the guard)
        self.checks = 0
        self.skipped_checks = 0
        self.p: float | None = None     # last Smart Turn probability
        self.check_ms = 0.0             # slowest check
        self.done = False

    @property
    def turn(self) -> bool:
        """End of turn active for this request (on, and all audio so far at 16 kHz)."""
        return self.detector is not None and self.live is not None and self.live.ok

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if not task.cancelled():
            task.exception()  # retrieved: errors are logged where they happen

    def cancel(self) -> None:
        me = asyncio.current_task()
        for task in list(self.tasks):
            if task is not me:
                task.cancel()


class SttHandler(AsyncEventHandler):
    """One client connection. Several requests one after the other are allowed. With a recorder it is a connection
    of the recording port (1.7.0): end of turn off, every request stored (_finish_record)."""

    def __init__(self, reader, writer, state: State, recorder: Recorder | None = None):
        super().__init__(reader, writer)
        self.state = state
        self.cfg = state.config
        self.recorder = recorder
        peer = writer.get_extra_info("peername")
        self.peer = peer[0] if isinstance(peer, tuple) else str(peer or "?")
        self.req: Request | None = None
        self.open: set[Request] = set()
        # an early transcript went out: audio of that request that still arrives is ignored until audio-stop or
        # the next transcribe/audio-start (HA closes the connection right away)
        self.after_early = False

    async def run(self) -> None:
        try:
            while True:
                try:
                    event = await asyncio.wait_for(read_event(self.reader), timeout=self.cfg.idle_seconds)
                except asyncio.TimeoutError:
                    log.info("peer=%s no data for %.0f s, connection closed", self.peer, self.cfg.idle_seconds)
                    break
                except asyncio.IncompleteReadError:
                    break  # peer gone in the middle of an event
                except (ProtocolError, ValueError) as e:
                    log.warning("peer=%s protocol error: %s - connection closed", self.peer, e)
                    break
                if event is None:
                    break
                if not await self.handle_event(event):
                    break
        except (ConnectionError, OSError):
            pass
        except Exception:  # noqa: BLE001 - one connection must not end the service
            log.exception("peer=%s unexpected error", self.peer)
        finally:
            for req in list(self.open):  # peer gone mid-stream: drop what this connection still had running
                if not req.done:
                    log.info("peer=%s closed during a request (audio_s=%.2f), nothing sent", self.peer,
                             req.live.n / TARGET_RATE if req.turn else req.buffer.seconds)
                req.cancel()
            self.open.clear()
            await self.disconnect()
            self.writer.close()

    async def handle_event(self, event: Event) -> bool:
        try:
            return await self._handle(event)
        except (ConnectionError, OSError):
            return False
        except Exception as e:  # noqa: BLE001
            log.exception("peer=%s error in %s", self.peer, event.type)
            await self._error("internal error: %s" % type(e).__name__, "stt-internal")
            return False

    def _start(self, language: str | None) -> Request:
        if self.req is not None:  # a request that never got audio-stop is replaced
            self.req.cancel()
            self.open.discard(self.req)
        self.req = Request(self.state, language, turn=self.recorder is None)
        self.open.add(self.req)
        self.after_early = False
        return self.req

    def _detach(self, req: Request, early: bool) -> None:
        if self.req is req:
            self.req = None
            self.after_early = early

    async def _recording_ready(self) -> bool:
        """Recording port: a request starts only while the recording path can store it (HTTP: 404 otherwise)."""
        if self.recorder is None or self.recorder.available():
            return True
        log.warning("peer=%s recording port: request refused, recording path off: %s", self.peer,
                    self.recorder.reason)
        await self._error("recording path off", "stt-record-off")
        return False

    async def _handle(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            log.debug("peer=%s describe", self.peer)
            await self.write_event(self.state.record_info_event if self.recorder is not None
                                   else self.state.info_event)
            return True
        if Ping.is_type(event.type):
            await self.write_event(Pong(text=Ping.from_event(event).text).event())
            return True
        if Transcribe.is_type(event.type):
            if not await self._recording_ready():
                return False
            self._start(Transcribe.from_event(event).language)
            return True
        if AudioStart.is_type(event.type):
            if self.req is None and not await self._recording_ready():
                return False
            try:
                start = AudioStart.from_event(event)
                req = self.req or self._start(None)
                self.after_early = False
                req.buffer.set_format(start.rate, start.width, start.channels)
            except (AudioFormatError, KeyError, TypeError) as e:
                return await self._reject(e)
            return True
        if AudioChunk.is_type(event.type):
            if self.req is None and self.after_early:
                return True
            if self.req is None and not await self._recording_ready():
                return False
            try:
                chunk = AudioChunk.from_event(event)
                req = self.req or self._start(None)  # client without transcribe/audio-start
                req.buffer.add(chunk.audio, chunk.rate, chunk.width, chunk.channels)
                if req.turn:
                    req.live.add(chunk.audio, chunk.rate, chunk.width, chunk.channels)
                    if not req.live.ok:
                        log.info("peer=%s audio at %s Hz: this request ends with audio-stop (no end of turn)",
                                 self.peer, chunk.rate)
                elif req.watch is not None:
                    req.live.add(chunk.audio, chunk.rate, chunk.width, chunk.channels)
                    if not req.live.ok:
                        log.info("peer=%s recording port: audio at %s Hz, no no-speech cap for this take",
                                 self.peer, chunk.rate)
                        req.watch, req.live = None, None
            except (AudioFormatError, KeyError, TypeError) as e:
                return await self._reject(e)
            if req.watch is not None:
                if req.watch.feed(req.live.data, req.live.n):
                    await self._finish(req, "no_speech")  # nobody spoke: end like audio-stop, the rest is ignored
                elif req.watch.heard:
                    req.watch, req.live = None, None  # someone spoke: only HA's audio-stop ends the take
            if req.turn:
                for action in req.detector.feed(req.live.data, req.live.n):
                    await self._act(req, action, time.perf_counter())
                    if req.done:
                        break
                if not req.done and req.live.full and self.cfg.turn.early:
                    await self._finish(req, "limit")  # speculate: like off, audio-stop ends a truncated request
            return True
        if AudioStop.is_type(event.type):
            req = self.req
            if req is None:
                if self.after_early:  # the transcript already went out early
                    self.after_early = False
                    return True
                if not await self._recording_ready():
                    return False
                req = self._start(None)  # bare audio-stop: empty transcript, as before
            await self._finish(req, "stop")
            return True
        log.debug("peer=%s event %s ignored", self.peer, event.type)
        return True

    async def _reject(self, e: Exception) -> bool:
        log.warning("peer=%s audio format rejected: %s", self.peer, e)
        if self.req is not None:
            self.req.cancel()
            self.open.discard(self.req)
        self.req = None
        await self._error("audio format not supported: %s" % e, "stt-bad-audio")
        return False

    async def _error(self, text: str, code: str) -> None:
        try:
            await self.write_event(Error(text=text, code=code).event())
        except (ConnectionError, OSError):
            pass

    # ------------------------------------------------------------------------------------------ end of turn

    async def _act(self, req: Request, a: Action, t_action: float) -> None:
        if a.kind == "speculate":
            if a.pause not in req.spec:
                req.spec[a.pause] = (a.end, req.spawn(self.state.transcribe(req.live.data[:a.end], priority=SHORT)))
        elif a.kind == "check":
            if a.pause in req.vetoed:
                return
            if req.check_task is not None and not req.check_task.done():
                req.skipped_checks += 1  # the previous check is still running; the next interval asks again
                return
            req.check_task = req.spawn(self._check(req, a, t_action))
        elif a.kind == "resume":
            spec = req.spec.pop(a.pause, None)
            if spec is not None and not spec[1].done():
                spec[1].cancel()  # stale: gives up its place in the queue (a running one finishes on its own)
        elif a.kind == "end":
            await self._finish(req, a.reason, t_action)

    async def _check(self, req: Request, a: Action, t_action: float) -> None:
        """Ask Smart Turn about audio[:a.end]; if complete and still valid, send the transcript now."""
        turn_cfg = self.cfg.turn
        segment = req.detector.segment(a.end, req.live.data)
        t0 = time.perf_counter()
        try:
            p = await asyncio.get_running_loop().run_in_executor(
                self.state.turn_executor, self.state.turn_models.predict, segment)
        except Exception as e:  # noqa: BLE001 - a failed check never ends the request; audio-stop still does
            log.warning("peer=%s end-of-turn check failed: %s: %s", self.peer, type(e).__name__, e)
            return
        req.check_ms = max(req.check_ms, (time.perf_counter() - t0) * 1000)
        req.checks += 1
        req.p = p
        log.debug("peer=%s pause=%d silence_s=%.2f p=%.3f", self.peer, a.pause, req.detector.silence_at(a.end), p)
        if req.done or not req.detector.valid(a.pause) or p < turn_cfg.threshold:
            return
        got = await self._turn_text(req, a.pause)
        if got is None or req.done or not req.detector.valid(a.pause):
            return  # failed, already answered, or the speaker went on meanwhile
        text = got[0]
        if not text:  # an early empty text would end the command with nothing: let audio-stop decide
            req.vetoed.add(a.pause)
            return
        guard = self.state.turn_guard
        if guard is not None:
            try:
                allowed = await guard(text)
            except Exception as e:  # noqa: BLE001 - a broken guard means no early end, never a lost command
                log.warning("peer=%s end-of-turn guard failed: %s: %s", self.peer, type(e).__name__, e)
                allowed = False
            if not allowed:
                req.vetoed.add(a.pause)
                return
            if req.done or not req.detector.valid(a.pause):
                return
        await self._send(req, "turn", got, t_action, silence=req.detector.silence_at(a.end))

    async def _speculated(self, req: Request, pause: int):
        """The speculative transcription of this pause, or None (none, stale, failed)."""
        spec = req.spec.get(pause)
        if spec is None:
            return None
        task = spec[1]
        try:
            text, wait_s, infer_s = await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                return None
            raise
        except Exception as e:  # noqa: BLE001 - fall back to a new transcription
            log.warning("peer=%s speculative transcription failed: %s: %s", self.peer, type(e).__name__, e)
            return None
        return text, wait_s, infer_s, "hit"

    async def _turn_text(self, req: Request, pause: int):
        got = await self._speculated(req, pause)
        if got is not None:
            return got
        try:
            text, wait_s, infer_s = await self.state.transcribe(req.live.samples, priority=SHORT)
        except Exception as e:  # noqa: BLE001
            log.warning("peer=%s transcription for the end of turn failed: %s: %s", self.peer, type(e).__name__, e)
            return None
        return text, wait_s, infer_s, "new"

    # ---------------------------------------------------------------------------------------------- finish

    async def _finish(self, req: Request, reason: str, t_start: float | None = None) -> None:
        """End the request now: audio-stop ("stop"), or the detector's "pause", "no_speech", or "limit"."""
        if req.done:
            return
        self._detach(req, early=reason != "stop")
        t0 = t_start or time.perf_counter()
        if self.recorder is not None:
            await self._finish_record(req, t0, reason)
            return
        note, got, silence = "", None, None
        if req.turn:
            samples = req.live.samples
            d = req.detector
            silence = d.silence_at(req.live.n) if d.heard_speech else None
            if d.in_pause:
                got = await self._speculated(req, d.pause)
                if req.done:  # the end-of-turn check answered meanwhile
                    return
        else:
            samples = req.buffer.finish()
            if req.buffer.truncated:
                note = " truncated_s=%.1f" % req.buffer.dropped_seconds
        convert_s = time.perf_counter() - t0
        if got is None:
            if samples.size / TARGET_RATE < self.cfg.min_seconds:
                got, note = ("", 0.0, 0.0, "-"), note + " skipped=too_short"
            else:
                try:
                    text, wait_s, infer_s = await self.state.transcribe(samples, priority=SHORT)
                except Exception as e:  # noqa: BLE001 - report the error, the service keeps running
                    if req.done:
                        return
                    req.done = True
                    req.cancel()
                    self.open.discard(req)
                    self.state.count(failed=True)
                    log.error("stt id=%d peer=%s audio_s=%.2f recognition failed: %s: %s", self.state.next_id(),
                              self.peer, samples.size / TARGET_RATE, type(e).__name__, e)
                    await self._error("recognition failed", "stt-failed")
                    return
                if req.done:
                    return
                got = (text, wait_s, infer_s, "new" if req.turn else "-")
        if convert_s > 0.05:
            note += " convert_s=%.2f" % convert_s
        await self._send(req, reason, got, t0, silence=silence, note=note)

    async def _finish_record(self, req: Request, t0: float, reason: str = "stop") -> None:
        """Recording port (1.7.0): recognise the whole take after audio-stop (reason "stop") or after
        STT_RECORD_NO_SPEECH_SECONDS of audio without a speech frame ("no_speech"), store it like the HTTP recording
        path (same folder, names, sidecar, permissions; via "wyoming"), then answer. The text stays what Parakeet
        heard, empty included: HA then ends the run without text, the agent never sees it. A
        failed recognition is stored with transcript null and answered with stt-failed; a take that cannot be
        stored is answered with stt-record-failed, never with a transcript."""
        received = time.time()  # all audio is in, as at the end of an HTTP upload
        buf = req.buffer
        original = buf.original()  # before finish() empties the buffer
        formats = [fmt for fmt, pcm in buf.segments if pcm]
        samples = buf.finish()
        rid = self.state.next_id()
        audio_s = samples.size / TARGET_RATE
        note, side_notes = "", []
        if reason != "stop":
            note += " end=%s" % reason
            side_notes.append(reason)
        if buf.truncated:
            note += " truncated_s=%.1f" % buf.dropped_seconds
            side_notes.append("truncated_s=%.1f" % buf.dropped_seconds)
        text, wait_s, infer_s, error = "", 0.0, 0.0, None
        if audio_s < self.cfg.min_seconds:
            note += " skipped=too_short"
            side_notes.append("too_short")
        else:
            try:
                text, wait_s, infer_s = await self.state.transcribe(samples, priority=SHORT)
            except Exception as e:  # noqa: BLE001 - stored and reported, the service keeps running
                error = "stt_failed"
                self.state.count(failed=True)
                log.error("stt id=%d peer=%s port=record audio_s=%.2f recognition failed: %s: %s", rid, self.peer,
                          audio_s, type(e).__name__, e)
        if buf.first_format is None:
            note += " record=none"  # a bare audio-stop: no audio, nothing to store
        else:
            if original is not None:
                fmt, pcm = original
                data, container, desc = pcm_wav(pcm, *fmt), "WAV", pcm_desc(*fmt)
            else:  # PCM in several formats (never from Home Assistant): the decoded 16 kHz audio
                data, container, desc = b"", None, "PCM " + "+".join("%d/%d/%d" % fmt for fmt in formats)
            try:
                take = await asyncio.get_running_loop().run_in_executor(None, partial(
                    self.recorder.save, rid, received, data, container, samples, TARGET_RATE, buf.seconds, desc,
                    None if error else text, error=error, language=req.language, wait_s=wait_s, infer_s=infer_s,
                    note=" ".join(side_notes), via="wyoming"))
            except RecordError as e:
                self._drop(req)
                log.error("stt id=%d peer=%s port=record recording not stored: %s", rid, self.peer, e)
                await self._error("recording could not be stored", "stt-record-failed")
                return
            note += " record=%s" % take
        if error:
            self._drop(req)
            await self._error("recognition failed", "stt-failed")
            return
        await self._send(req, reason, (text, wait_s, infer_s, "-"), t0, note=note, rid=rid)

    def _drop(self, req: Request) -> None:
        """The request ends without a transcript (an error goes out instead)."""
        req.done = True
        req.cancel()
        self.open.discard(req)

    async def _send(self, req: Request, end: str, got, t0: float, silence: float | None = None,
                    note: str = "", rid: int | None = None) -> None:
        if req.done:
            return
        req.done = True
        req.cancel()
        self.open.discard(req)
        if end == "turn":
            self._detach(req, early=True)
            self.state.early += 1
        text, wait_s, infer_s, spec = got
        rid = self.state.next_id() if rid is None else rid
        buf = req.buffer
        fmt = "%d/%d/%d" % buf.first_format if buf.first_format else "-"
        audio_s = req.live.n / TARGET_RATE if req.turn else buf.seconds
        msg = "stt id=%d peer=%s audio_s=%.2f fmt=%s lang=%s wait_s=%.2f infer_s=%.2f total_s=%.2f chars=%d%s" % (
            rid, self.peer, audio_s, fmt, req.language or "-", wait_s, infer_s, time.perf_counter() - t0,
            len(text), note)
        if req.detector is not None:
            msg += " end=%s" % (end if req.turn else end + " turn=off(rate)")
            if silence is not None:
                msg += " silence_s=%.2f" % silence
            if req.checks:
                msg += " p=%.2f checks=%d check_ms=%.0f" % (req.p, req.checks, req.check_ms)
            if req.skipped_checks:
                msg += " skipped_checks=%d" % req.skipped_checks
            msg += " spec=%s" % spec
        if self.cfg.debug:
            msg += " text=%s" % json.dumps(text, ensure_ascii=False)
        log.info(msg)
        self.state.count()
        await self.write_event(Transcript(text=text, language=self.cfg.languages[0] if self.cfg.languages else None).event())


def recorder_for(cfg: Config) -> Recorder:
    """The recorder of the recording path (1.5.0 HTTP, 1.7.0 also the Wyoming recording port); the path is off
    (HTTP 404, Wyoming stt-record-off) unless STT_RECORD_DIR is a writable folder."""
    model = {"name": MODEL_NAME, "revision": MODEL_REVISION, "file": os.path.basename(cfg.model)}
    return Recorder(cfg.record_dir, cfg.record_keep_days, model, "voice-stt %s" % __version__)


def log_stats(state: State) -> None:
    from .engine import gpu_mem_bytes, rss_bytes

    rss, gpu = rss_bytes(), gpu_mem_bytes()
    log.info("stats requests=%d failures=%d early=%d rss_mib=%s gpu_mem_mib=%s", state.requests, state.failures,
             state.early, "-" if rss is None else rss // 2**20, "-" if gpu is None else gpu // 2**20)


def start_watchdog(state: State) -> None:
    """End the process if an inference hangs (e.g. GPU driver). Docker then restarts the container
    (restart: unless-stopped)."""
    limit = state.config.hang_seconds
    interval = max(0.25, min(5.0, limit / 4))

    def watch():
        while True:
            time.sleep(interval)
            since = state.busy_since
            if since is not None and time.monotonic() - since > limit:
                log.critical("inference running for %.0f s (limit %.0f s) - ending the process",
                             time.monotonic() - since, limit)
                logging.shutdown()
                os._exit(70)

    threading.Thread(target=watch, name="watchdog", daemon=True).start()


async def serve(state: State) -> None:
    cfg = state.config
    recorder = None
    if cfg.http_port or cfg.record_port:
        recorder = recorder_for(cfg)
        recorder.start(", ".join(w for w, on in (("POST /record/v1/audio/transcriptions", cfg.http_port),
                                                 ("Wyoming :%d" % cfg.record_port, cfg.record_port)) if on))
    if cfg.http_port:
        from . import http_api

        http_api.start(state, asyncio.get_running_loop(), cfg.host, cfg.http_port, cfg.http_max_bytes,
                       cfg.http_max_pending, cfg.http_max_long, recorder=recorder)
    servers = []  # (server, handler factory); the first one runs in the foreground and ends on SIGTERM
    if cfg.port:
        servers.append((AsyncServer.from_uri("tcp://%s:%d" % (cfg.host, cfg.port)), partial(SttHandler, state=state)))
        log.info("Wyoming ready on %s:%d (languages %s, max %.0f s audio, end of turn %s)", cfg.host, cfg.port,
                 ",".join(cfg.languages), cfg.max_seconds, cfg.turn.describe() if state.turn_models else "off")
    if cfg.record_port:
        servers.append((AsyncServer.from_uri("tcp://%s:%d" % (cfg.host, cfg.record_port)),
                        partial(SttHandler, state=state, recorder=recorder)))
        cap = cfg.no_speech_cap(state.turn_models is not None)
        log.info("Wyoming recording port ready on %s:%d (end of turn off, every take stored: %s, no-speech cap %s)",
                 cfg.host, cfg.record_port, "yes" if recorder.available() else "no, " + recorder.reason,
                 cap or "%.0f s" % cfg.record_no_speech)
    if not servers:
        log.info("Wyoming off (STT_PORT=0, STT_RECORD_PORT=0), only HTTP")
        await asyncio.Event().wait()  # the HTTP thread serves; run until the process ends
        return
    # Only the foreground server registers wyoming's SIGTERM handler (a second run() would replace it and leave the
    # first serving); the others start without blocking and stop with it.
    for server, factory in servers[1:]:
        await server.start(factory)
    try:
        await servers[0][0].run(servers[0][1])
    finally:
        for server, _ in servers[1:]:
            await server.stop()


def main() -> int:
    logging.basicConfig(level=logging.DEBUG if _env_bool("STT_LOG_DEBUG") else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
    try:
        cfg = Config.from_env()
        cfg.check()
    except ValueError as e:
        log.critical("invalid configuration: %s", e)
        return 2
    from .engine import Engine, EngineError, gpu_mem_bytes

    log.info("voice-stt %s starting: STT_DEVICE=%s, model %s", __version__, cfg.device, cfg.model)
    try:
        engine = Engine(cfg.model, cfg.device)
    except EngineError as e:
        log.critical("start aborted: %s", e)
        return 1
    try:
        warm = engine.warm_up()
    except Exception as e:  # noqa: BLE001
        log.critical("warm-up failed, start aborted: %s: %s", type(e).__name__, e)
        return 1
    gpu = gpu_mem_bytes()
    log.info("warm-up %s s; parakeet.cpp on %s; graphics memory system-wide %s -> %s MiB",
             "/".join("%.2f" % t for t in warm), engine.backend,
             "-" if engine.gpu_before is None else engine.gpu_before // 2**20, "-" if gpu is None else gpu // 2**20)
    turn_models = None
    if cfg.turn.enabled:
        # the VAD also serves the recording port's no-speech cap (1.7.0)
        if not cfg.port and not (cfg.record_port and cfg.record_no_speech):
            log.warning("STT_END_OF_TURN=%s has no effect: Wyoming is off (STT_PORT=0)", cfg.turn.mode)
        else:
            from .turn import TurnError, TurnModels

            try:
                turn_models = TurnModels(cfg.turn)
                st_s, vad_s = turn_models.warm_up()
            except TurnError as e:
                log.critical("start aborted: %s (STT_END_OF_TURN=off starts without end of turn)", e)
                return 1
            if cfg.turn.early:
                log.info("end of turn: Smart Turn %s (sha256 %s, %d threads) %.1f ms per check",
                         os.path.basename(cfg.turn.model), turn_models.sha[cfg.turn.model][:12], cfg.turn.threads,
                         st_s * 1000)
            log.info("end of turn: %s; Silero VAD %s (sha256 %s) %.2f ms per frame", cfg.turn.describe(),
                     os.path.basename(cfg.turn.vad_model), turn_models.sha[cfg.turn.vad_model][:12], vad_s * 1000)
    state = State(engine, cfg, turn_models)
    log_stats(state)
    start_watchdog(state)
    asyncio.run(serve(state))
    log.info("stopped")
    return 0
