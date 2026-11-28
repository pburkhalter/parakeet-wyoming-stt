"""Wyoming recording port (1.7.0): every take is stored exactly like the HTTP recording path, end of turn never
ends a take early. Fakes only (no Parakeet, no ONNX models).

python -m unittest discover -s tests      (needs numpy, soundfile and wyoming)
"""
import asyncio
import contextlib
import hashlib
import http.client
import io
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wyoming.asr import Transcribe, Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.error import Error  # noqa: E402
from wyoming.event import async_read_event, async_write_event  # noqa: E402
from wyoming.info import Describe, Info  # noqa: E402

from test_http import BOUNDARY, multipart  # noqa: E402
from test_wyoming_turn import FakeTurn, quiet, tone  # noqa: E402

from voice_stt import health, http_api  # noqa: E402
from voice_stt.audio import AudioBuffer  # noqa: E402
from voice_stt.record import Recorder, pcm_desc, pcm_wav  # noqa: E402
from voice_stt.server import RECORD_PROGRAM_NAME, Config, State, SttHandler, serve  # noqa: E402
from voice_stt.turn import TurnConfig  # noqa: E402

SR = 16000
MODEL = {"name": "parakeet-test", "revision": "8f5757db", "file": "model-q8_0.gguf"}


class Engine:
    """Answers "n=<samples>" (so a test sees how much audio was recognised); fail=True raises."""

    device = "test"

    def __init__(self):
        self.fail = False
        self.text = None  # a fixed answer instead of "n=..."
        self.calls = []
        self.active = self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, samples):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append(samples.size)
            if self.fail:
                raise RuntimeError("broken")
            return self.text if self.text is not None else "n=%d" % samples.size
        finally:
            with self._lock:
                self.active -= 1


def files(root):
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file())


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RecordPortTest(unittest.IsolatedAsyncioTestCase):
    """The recording port, the plain Wyoming port and the HTTP recording path on one State and one Recorder, as in
    the service."""

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "record")
        os.mkdir(self.dir, 0o755)
        self.servers = []
        self.http = None
        await self.start()

    async def start(self, turn=None, max_seconds=30.0, mode="cautious", no_speech=10.0):
        await self.stop()
        self.engine = Engine()
        tc = TurnConfig(mode=mode, first_check=0.5, interval=0.1, speculate=0.2, max_pause=3.0,
                        no_speech=8.0) if turn is not None else TurnConfig()
        self.cfg = Config(device="test", max_seconds=max_seconds, min_seconds=0.25, idle_seconds=30,
                          http_max_seconds=30, chunk_seconds=20, turn=tc, record_no_speech=no_speech)
        self.turn = turn
        self.state = State(self.engine, self.cfg, turn)
        self.recorder = Recorder(self.dir, 180, MODEL, "voice-stt test")
        self.record_port = await self._serve(lambda r, w: SttHandler(r, w, self.state, recorder=self.recorder).run())
        self.plain_port = await self._serve(lambda r, w: SttHandler(r, w, self.state).run())
        self.http = http_api.start(self.state, asyncio.get_running_loop(), "127.0.0.1", 0, max_bytes=4 * 2**20,
                                   max_pending=4, recorder=self.recorder)

    async def _serve(self, cb):
        server = await asyncio.start_server(cb, host="127.0.0.1", port=0)
        self.servers.append(server)
        return server.sockets[0].getsockname()[1]

    async def stop(self):
        for server in self.servers:
            server.close()
            await server.wait_closed()
        self.servers = []
        if self.http is not None:
            await asyncio.to_thread(self.http.shutdown)
            self.http.server_close()
            self.http = None
            self.state.executor.shutdown(wait=True)
            if self.state.turn_executor is not None:
                self.state.turn_executor.shutdown(wait=True)

    async def asyncTearDown(self):
        await self.stop()
        self.tmp.cleanup()

    # -------------------------------------------------------------------------------------------- helpers

    async def open(self, port=None):
        return await asyncio.open_connection("127.0.0.1", port or self.record_port)

    async def take(self, pcm, port=None, rate=SR, width=2, channels=1, chunk=320, stop=True, language="de"):
        """One request as Home Assistant sends it (transcribe, audio-start, 10 ms chunks, audio-stop) -> the event."""
        reader, writer = await self.open(port)
        await async_write_event(Transcribe(language=language).event(), writer)
        await async_write_event(AudioStart(rate=rate, width=width, channels=channels).event(), writer)
        step = chunk * width * channels
        for i in range(0, len(pcm), step):
            await async_write_event(AudioChunk(rate=rate, width=width, channels=channels,
                                               audio=pcm[i:i + step]).event(), writer)
        if stop:
            await async_write_event(AudioStop().event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), 10)
        writer.close()
        return event

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.http.server_address[1], timeout=10)
        c.request("POST", "/record/v1/audio/transcriptions", body=body,
                  headers={"Content-Type": "multipart/form-data; boundary=%s" % BOUNDARY})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def sidecars(self):
        return [json.loads(Path(self.dir, f).read_text()) for f in files(self.dir) if f.endswith(".json")]

    def stored(self, side):
        return Path(self.dir, side["received_utc"][:10], side["wav"]).read_bytes()

    # -------------------------------------------------------------------------------------------- tests

    async def test_describe_names_the_recording_port(self):
        progs = {}
        for port in (self.record_port, self.plain_port):
            reader, writer = await self.open(port)
            await async_write_event(Describe().event(), writer)
            progs[port] = Info.from_event(await asyncio.wait_for(async_read_event(reader), 5)).asr[0]
            writer.close()
        rec, plain = progs[self.record_port], progs[self.plain_port]
        self.assertEqual((rec.name, plain.name), (RECORD_PROGRAM_NAME, "Parakeet Schweizerdeutsch"))
        self.assertTrue(rec.installed and rec.requires_external_vad)
        self.assertIn("Satzende aus", rec.description)
        self.assertEqual(rec.models[0].languages, ["de"])
        self.assertEqual(files(self.dir), [])

    async def test_take_is_stored_like_the_http_path(self):
        pcm = tone(1.5)
        ref = pcm_wav(pcm, SR, 2, 1)  # what an HTTP client uploads for the same audio: a plain 44-byte header
        old = os.umask(0o022)
        try:
            event = await self.take(pcm)
            status, body = await asyncio.to_thread(self.post, multipart({"model": "x", "language": "de"}, ref))
        finally:
            os.umask(old)
        self.assertTrue(Transcript.is_type(event.type))
        self.assertEqual(Transcript.from_event(event).text, "n=%d" % (1.5 * SR))
        self.assertEqual((status, json.loads(body)["text"]), (200, "n=%d" % (1.5 * SR)))
        by_via = {s["via"]: s for s in self.sidecars()}
        self.assertEqual(set(by_via), {"wyoming", "http"})
        wy, ht = by_via["wyoming"], by_via["http"]
        self.assertEqual(set(wy), set(ht))
        same = ("duration_s", "audio_s", "format", "stored", "wav_bytes", "wav_sha256", "transcript", "error",
                "language", "model", "service")
        self.assertEqual({k: wy[k] for k in same}, {k: ht[k] for k in same})
        self.assertEqual((wy["format"], wy["stored"], wy["duration_s"]), ("WAV/PCM_16 16000/1", "original", 1.5))
        self.assertEqual(self.stored(wy), ref)  # byte for byte what the HTTP path stores for that upload
        self.assertEqual(hashlib.sha256(self.stored(wy)).hexdigest(), wy["wav_sha256"])
        self.assertEqual(wy["wav"], wy["request_id"] + ".wav")
        self.assertNotEqual(wy["request_id"], ht["request_id"])
        self.assertLessEqual(wy["received_utc"], wy["done_utc"])
        self.assertNotIn("note", wy)
        for name in files(self.dir):
            self.assertEqual(mode(Path(self.dir, name)), 0o640, name)
            self.assertEqual(mode(Path(self.dir, name).parent), 0o2750, name)
        self.assertFalse([n for n in files(self.dir) if n.endswith(".tmp")])

    async def test_never_ends_early_even_with_end_of_turn_on(self):
        await self.start(turn=FakeTurn(p=0.99))
        audio = quiet(0.3) + tone(1.0) + quiet(1.5)
        # the plain port on the same State ends early (sanity) and stores nothing
        reader, writer = await self.open(self.plain_port)
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
        for i in range(0, len(audio), 640):
            await async_write_event(AudioChunk(rate=SR, width=2, channels=1, audio=audio[i:i + 640]).event(), writer)
        early = await asyncio.wait_for(async_read_event(reader), 5)
        self.assertLess(int(Transcript.from_event(early).text.split("=")[1]), len(audio) // 2)
        writer.close()
        self.assertEqual(files(self.dir), [])
        vad, predicts = self.turn.vad_calls, len(self.turn.predicts)
        # the recording port: nothing before audio-stop, then the whole take
        reader, writer = await self.open()
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
        for i in range(0, len(audio), 640):
            await async_write_event(AudioChunk(rate=SR, width=2, channels=1, audio=audio[i:i + 640]).event(), writer)
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(async_read_event(reader), 0.6)
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text
        writer.close()
        self.assertEqual(text, "n=%d" % (len(audio) // 2))
        self.assertEqual(len(self.turn.predicts), predicts)  # Smart Turn never asked
        self.assertLessEqual(self.turn.vad_calls - vad, 11)  # the VAD only until the first speech frame (0.3 s)
        (side,) = self.sidecars()
        self.assertEqual((side["audio_s"], side["transcript"]), (2.8, text))
        self.assertEqual(self.state.early, 1)

    async def test_two_takes_on_one_connection(self):
        reader, writer = await self.open()
        texts = []
        for seconds in (1.0, 2.0):
            await async_write_event(Transcribe(language="de").event(), writer)
            await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
            await async_write_event(AudioChunk(rate=SR, width=2, channels=1, audio=tone(seconds)).event(), writer)
            await async_write_event(AudioStop().event(), writer)
            texts.append(Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text)
        writer.close()
        self.assertEqual(texts, ["n=16000", "n=32000"])
        sides = sorted(self.sidecars(), key=lambda s: s["audio_s"])
        self.assertEqual([s["audio_s"] for s in sides], [1.0, 2.0])
        self.assertEqual(len({s["request_id"] for s in sides}), 2)

    async def test_too_short_and_empty_takes_are_kept(self):
        self.assertEqual(Transcript.from_event(await self.take(tone(0.1))).text, "")
        self.assertEqual(Transcript.from_event(await self.take(b"")).text, "")
        sides = sorted(self.sidecars(), key=lambda s: s["audio_s"])
        self.assertEqual([(s["audio_s"], s["transcript"], s.get("note")) for s in sides],
                         [(0.0, "", "too_short"), (0.1, "", "too_short")])
        self.assertEqual(sides[0]["wav_bytes"], 44)
        self.assertEqual(self.engine.calls, [])

    async def test_bare_audio_stop_stores_nothing(self):
        reader, writer = await self.open()
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text, "")
        writer.close()
        self.assertEqual(files(self.dir), [])

    async def test_failed_recognition_is_kept_and_reported(self):
        self.engine.fail = True
        event = await self.take(tone(1.0))
        self.assertTrue(Error.is_type(event.type))
        self.assertEqual(Error.from_event(event).code, "stt-failed")
        (side,) = self.sidecars()
        self.assertEqual((side["transcript"], side["error"]), (None, "stt_failed"))
        self.engine.fail = False
        self.assertTrue(Transcript.is_type((await self.take(tone(1.0))).type))  # the service lives on

    async def test_store_failure_fails_the_take(self):
        def broken(*a, **k):
            raise OSError(28, "No space left on device")
        self.recorder._write = broken
        event = await self.take(tone(1.0))
        self.assertTrue(Error.is_type(event.type))
        self.assertEqual(Error.from_event(event).code, "stt-record-failed")
        self.assertTrue(Transcript.is_type((await self.take(tone(1.0), port=self.plain_port)).type))

    async def test_recording_off_refuses_and_stores_nothing(self):
        os.rmdir(self.dir)
        event = await self.take(tone(1.0))
        self.assertTrue(Error.is_type(event.type))
        self.assertEqual(Error.from_event(event).code, "stt-record-off")
        self.assertEqual(self.engine.calls, [])
        self.assertFalse(os.path.exists(self.dir))
        self.assertTrue(Transcript.is_type((await self.take(tone(1.0), port=self.plain_port)).type))
        os.mkdir(self.dir, 0o750)  # checked on every request: back without a restart
        self.assertTrue(Transcript.is_type((await self.take(tone(1.0))).type))
        self.assertEqual(len(self.sidecars()), 1)

    async def test_disconnect_mid_take_stores_nothing(self):
        reader, writer = await self.open()
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
        await async_write_event(AudioChunk(rate=SR, width=2, channels=1, audio=tone(1.0)).event(), writer)
        writer.close()
        await asyncio.sleep(0.3)
        self.assertEqual(files(self.dir), [])
        self.assertEqual(self.engine.calls, [])

    async def test_other_format_stored_as_received(self):
        t = np.arange(int(1.5 * 44100)) / 44100
        x = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
        pcm = np.repeat(x, 2).tobytes()
        event = await self.take(pcm, rate=44100, channels=2, chunk=441)
        self.assertEqual(Transcript.from_event(event).text, "n=24000")
        (side,) = self.sidecars()
        self.assertEqual((side["format"], side["stored"], side["duration_s"], side["audio_s"]),
                         ("WAV/PCM_16 44100/2", "original", 1.5, 1.5))
        data, rate = sf.read(io.BytesIO(self.stored(side)), dtype="int16")
        self.assertEqual((rate, data.shape), (44100, (len(x), 2)))

    async def test_mixed_formats_stored_decoded(self):
        reader, writer = await self.open()
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
        await async_write_event(AudioChunk(rate=SR, width=2, channels=1, audio=tone(1.0)).event(), writer)
        t = np.arange(48000) / 48000
        other = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2").tobytes()
        await async_write_event(AudioChunk(rate=48000, width=2, channels=1, audio=other).event(), writer)
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text, "n=32000")
        writer.close()
        (side,) = self.sidecars()
        self.assertEqual((side["stored"], side["format"]), ("decoded_16k", "PCM 16000/2/1+48000/2/1"))
        data, rate = sf.read(io.BytesIO(self.stored(side)), dtype="int16")
        self.assertEqual((rate, data.shape), (16000, (32000,)))

    async def test_truncated_take_is_noted(self):
        await self.start(max_seconds=2.0)
        n = int(Transcript.from_event(await self.take(tone(3.0))).text.split("=")[1])
        self.assertAlmostEqual(n, 32000, delta=2)  # the buffer cuts at 2 s (float seconds, one sample either way)
        (side,) = self.sidecars()
        self.assertEqual((side["duration_s"], side["note"]), (2.0, "truncated_s=1.0"))

    # ------------------------------------------------------------------------------------- no-speech cap (1.7.0)

    async def open_take(self, rate=SR):
        reader, writer = await self.open()
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=rate, width=2, channels=1).event(), writer)
        return reader, writer

    async def send(self, writer, pcm, rate=SR):
        step = rate // 100 * 2  # 10 ms chunks, as HA sends them
        for i in range(0, len(pcm), step):
            await async_write_event(AudioChunk(rate=rate, width=2, channels=1, audio=pcm[i:i + step]).event(), writer)

    async def silent(self, reader, seconds=0.5):
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(async_read_event(reader), seconds)

    async def test_no_speech_ends_the_take_at_10_s_and_stores_it(self):
        await self.start(turn=FakeTurn(), mode="speculate")
        self.engine.text = ""  # Parakeet hears nothing in silence: the text stays empty, no placeholder
        reader, writer = await self.open_take()
        await self.send(writer, quiet(12.0))  # no audio-stop: the cap ends the take
        event = await asyncio.wait_for(async_read_event(reader), 5)
        self.assertTrue(Transcript.is_type(event.type))
        self.assertEqual(Transcript.from_event(event).text, "")
        # what still arrives is ignored, audio-stop gives no second transcript, nothing more is stored
        await self.send(writer, tone(1.0))
        await async_write_event(AudioStop().event(), writer)
        await self.silent(reader)
        (side,) = self.sidecars()
        self.assertEqual((side["transcript"], side["note"], side["via"]), ("", "no_speech", "wyoming"))
        self.assertGreaterEqual(side["audio_s"], 10.0)
        self.assertLess(side["audio_s"], 10.1)
        self.assertEqual(len(self.engine.calls), 1)  # recognised like a take ended by audio-stop
        # the same connection takes the next take
        self.engine.text = None
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=SR, width=2, channels=1).event(), writer)
        await self.send(writer, tone(1.0))
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text, "n=16000")
        writer.close()
        self.assertEqual(len(self.sidecars()), 2)

    async def test_speech_at_2_s_is_never_cut(self):
        await self.start(turn=FakeTurn(), mode="speculate")
        reader, writer = await self.open_take()
        await self.send(writer, quiet(2.0) + tone(1.0) + quiet(9.0))  # 12 s, speech at 2 s, 9 s quiet after
        await self.silent(reader)
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text
        writer.close()
        self.assertEqual(text, "n=%d" % (12 * SR))
        (side,) = self.sidecars()
        self.assertNotIn("note", side)
        self.assertLessEqual(self.turn.vad_calls, 2 * SR // 512 + 2)  # the VAD stops at the first speech frame

    async def test_cap_off(self):
        for kw in ({"turn": FakeTurn(), "mode": "speculate", "no_speech": 0.0},  # STT_RECORD_NO_SPEECH_SECONDS=0
                   {"turn": None}):                                                # no VAD (STT_END_OF_TURN=off)
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                await self.start(**kw)
                reader, writer = await self.open_take()
                await self.send(writer, quiet(12.0))
                await self.silent(reader)
                await async_write_event(AudioStop().event(), writer)
                text = Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text
                writer.close()
                self.assertEqual(text, "n=%d" % (12 * SR))
                if kw.get("turn") is not None:
                    self.assertEqual(kw["turn"].vad_calls, 0)
                for name in files(self.dir):
                    os.unlink(Path(self.dir, name))

    async def test_cap_needs_16_khz(self):
        await self.start(turn=FakeTurn(), mode="speculate")
        reader, writer = await self.open_take(rate=48000)
        await self.send(writer, b"\0\0" * (12 * 48000), rate=48000)
        await self.silent(reader)
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await asyncio.wait_for(async_read_event(reader), 5)).text,
                         "n=%d" % (12 * SR))
        writer.close()

    async def test_healthcheck_asks_the_recording_port(self):
        old = dict(os.environ)
        try:
            os.environ.update({"STT_PORT": "0", "STT_HTTP_PORT": "0", "STT_RECORD_PORT": str(self.record_port)})
            self.assertEqual(await asyncio.to_thread(health.main), 0)
            os.environ["STT_RECORD_PORT"] = str(free_port())
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(await asyncio.to_thread(health.main), 1)
            self.assertIn("not reachable", out.getvalue())
        finally:
            os.environ.clear()
            os.environ.update(old)
        self.assertEqual(files(self.dir), [])


class ServeTest(unittest.IsolatedAsyncioTestCase):
    async def test_serve_opens_both_wyoming_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config(device="test", host="127.0.0.1", port=free_port(), http_port=0, record_port=free_port(),
                         record_dir=tmp)
            state = State(Engine(), cfg)
            with self.assertLogs("voice_stt", "INFO") as logs:
                task = asyncio.create_task(serve(state))
                await asyncio.sleep(0.2)
            self.assertTrue([m for m in logs.output if "recording port ready" in m
                             and "no-speech cap off (no VAD loaded: STT_END_OF_TURN=off)" in m], logs.output)
            try:
                names = {}
                for port in (cfg.port, cfg.record_port):
                    for _ in range(50):
                        try:
                            reader, writer = await asyncio.open_connection("127.0.0.1", port)
                            break
                        except OSError:
                            await asyncio.sleep(0.05)
                    await async_write_event(Describe().event(), writer)
                    names[port] = Info.from_event(await asyncio.wait_for(async_read_event(reader), 5)).asr[0].name
                    writer.close()
                self.assertEqual(names, {cfg.port: "Parakeet Schweizerdeutsch", cfg.record_port: RECORD_PROGRAM_NAME})
            finally:
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                state.executor.shutdown(wait=True)
            with self.assertRaises(OSError):  # the recording port closed with the foreground server
                await asyncio.open_connection("127.0.0.1", cfg.record_port)


class ConfigTest(unittest.TestCase):
    def test_env_and_checks(self):
        old = dict(os.environ)
        try:
            os.environ.pop("STT_RECORD_PORT", None)
            os.environ.pop("STT_RECORD_NO_SPEECH_SECONDS", None)
            self.assertEqual((Config.from_env().record_port, Config.from_env().record_no_speech), (0, 10.0))
            os.environ.update({"STT_RECORD_PORT": "10302", "STT_RECORD_NO_SPEECH_SECONDS": "0"})
            cfg = Config.from_env()
            self.assertEqual((cfg.record_port, cfg.record_no_speech), (10302, 0.0))
            cfg.check()
            os.environ["STT_RECORD_NO_SPEECH_SECONDS"] = "zehn"
            with self.assertRaises(ValueError):
                Config.from_env()
        finally:
            os.environ.clear()
            os.environ.update(old)
        Config(port=0, http_port=0, record_port=10302).check()
        for bad in (Config(port=0, http_port=0), Config(record_port=10300), Config(record_port=10301),
                    Config(record_port=10302, record_no_speech=-1)):
            with self.assertRaises(ValueError):
                bad.check()
        self.assertEqual(Config().no_speech_cap(True), "")
        self.assertIn("STT_END_OF_TURN=off", Config().no_speech_cap(False))
        self.assertIn("=0", Config(record_no_speech=0).no_speech_cap(True))


class PcmTest(unittest.TestCase):
    def test_pcm_wav_and_desc(self):
        for width, subtype in ((1, "PCM_U8"), (2, "PCM_16"), (3, "PCM_24"), (4, "PCM_32")):
            pcm = bytes(range(256)) * (2 * width) + b"\x01"  # a partial frame at the end is dropped
            data = pcm_wav(pcm, 22050, width, 2)
            with wave.open(io.BytesIO(data)) as w:
                self.assertEqual((w.getframerate(), w.getsampwidth(), w.getnchannels(), w.getnframes()),
                                 (22050, width, 2, 256))
            self.assertEqual(sf.info(io.BytesIO(data)).subtype, subtype)
            self.assertEqual(pcm_desc(22050, width, 2), "WAV/%s 22050/2" % subtype)

    def test_original(self):
        b = AudioBuffer(30)
        self.assertIsNone(b.original())
        b.set_format(16000, 2, 1)
        self.assertEqual(b.original(), ((16000, 2, 1), b""))
        b.add(b"\1\0" * 10, 16000, 2, 1)
        b.add(b"\2\0" * 10, 16000, 2, 1)
        self.assertEqual(b.original(), ((16000, 2, 1), b"\1\0" * 10 + b"\2\0" * 10))
        b.add(b"\3\0" * 10, 48000, 2, 1)
        self.assertIsNone(b.original())
        c = AudioBuffer(30)
        c.set_format(16000, 2, 1)  # audio-start in one format, all audio in another
        c.add(b"\1\0\1\0" * 10, 44100, 2, 2)
        self.assertEqual(c.original(), ((44100, 2, 2), b"\1\0\1\0" * 10))


if __name__ == "__main__":
    unittest.main()
