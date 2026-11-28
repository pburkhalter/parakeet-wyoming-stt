"""Unit tests of the Wyoming protocol with a fake model (without ONNX).

python -m unittest discover -s tests
"""
import asyncio
import json
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wyoming.asr import Transcribe, Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.error import Error  # noqa: E402
from wyoming.event import async_read_event, async_write_event  # noqa: E402
from wyoming.info import Describe, Info  # noqa: E402
from wyoming.ping import Ping, Pong  # noqa: E402

from voice_stt.server import Config, SttHandler, State  # noqa: E402


class FakeEngine:
    """Remembers the inputs and checks that two inferences never run in parallel."""

    device = "test"

    def __init__(self, delay=0.0, fail=False):
        self.delay = delay
        self.fail = fail
        self.calls = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, samples):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append(samples)
            if self.delay:
                time.sleep(self.delay)
            if self.fail:
                raise RuntimeError("kaputt")
            return "hallo welt"
        finally:
            with self._lock:
                self.active -= 1


def pcm16(seconds, rate=16000, channels=1, freq=440.0):
    t = np.arange(int(seconds * rate)) / rate
    x = (0.3 * np.sin(2 * np.pi * freq * t) * 32767).astype("<i2")
    return np.repeat(x, channels).tobytes()


class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = FakeEngine()
        await self.start(self.engine)

    async def start(self, engine, **cfg):
        self.cfg = Config(device="test", max_seconds=cfg.get("max_seconds", 60), min_seconds=0.25,
                          idle_seconds=cfg.get("idle_seconds", 30))
        self.state = State(engine, self.cfg)
        self.server = await asyncio.start_server(
            lambda r, w: SttHandler(r, w, self.state).run(), host="127.0.0.1", port=0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        self.state.executor.shutdown(wait=True)

    async def connect(self):
        return await asyncio.open_connection("127.0.0.1", self.port)

    async def request(self, audio, rate=16000, width=2, channels=1, chunk=2048, transcribe=True, start=True):
        reader, writer = await self.connect()
        if transcribe:
            await async_write_event(Transcribe(language="de").event(), writer)
        if start:
            await async_write_event(AudioStart(rate=rate, width=width, channels=channels).event(), writer)
        for i in range(0, len(audio), chunk):
            await async_write_event(AudioChunk(rate=rate, width=width, channels=channels,
                                               audio=audio[i:i + chunk]).event(), writer)
        await async_write_event(AudioStop().event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), 10)
        writer.close()
        return event

    async def test_describe(self):
        reader, writer = await self.connect()
        await async_write_event(Describe().event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), 5)
        info = Info.from_event(event)
        self.assertEqual(len(info.asr), 1)
        prog = info.asr[0]
        self.assertTrue(prog.installed)
        self.assertTrue(prog.requires_external_vad)
        self.assertEqual(prog.models[0].languages, ["de"])
        self.assertTrue(prog.models[0].installed)
        writer.close()

    async def test_ping(self):
        reader, writer = await self.connect()
        await async_write_event(Ping(text="x").event(), writer)
        event = await asyncio.wait_for(async_read_event(reader), 5)
        self.assertTrue(Pong.is_type(event.type))
        self.assertEqual(Pong.from_event(event).text, "x")
        writer.close()

    async def test_transcribe_ha_format(self):
        event = await self.request(pcm16(2.0))
        self.assertTrue(Transcript.is_type(event.type))
        t = Transcript.from_event(event)
        self.assertEqual(t.text, "hallo welt")
        self.assertEqual(t.language, "de")
        self.assertEqual(self.engine.calls[0].size, 32000)
        self.assertEqual(self.engine.calls[0].dtype, np.float32)

    async def test_other_format_converted(self):
        event = await self.request(pcm16(1.5, rate=44100, channels=2), rate=44100, channels=2, chunk=4410)
        self.assertTrue(Transcript.is_type(event.type))
        self.assertEqual(self.engine.calls[0].size, 24000)

    async def test_without_transcribe_and_start(self):
        event = await self.request(pcm16(1.0), transcribe=False, start=False)
        self.assertEqual(Transcript.from_event(event).text, "hallo welt")

    async def test_empty_and_short_audio(self):
        for audio in (b"", pcm16(0.05)):
            event = await self.request(audio)
            self.assertTrue(Transcript.is_type(event.type))
            self.assertEqual(Transcript.from_event(event).text, "")
        self.assertEqual(self.engine.calls, [])

    async def test_long_audio_truncated(self):
        await self.asyncTearDown()
        self.engine = FakeEngine()
        await self.start(self.engine, max_seconds=5)
        event = await self.request(pcm16(8.0), chunk=32000)
        self.assertTrue(Transcript.is_type(event.type))
        self.assertEqual(self.engine.calls[0].size, 5 * 16000)

    async def test_two_requests_one_connection(self):
        reader, writer = await self.connect()
        for _ in range(2):
            await async_write_event(Transcribe().event(), writer)
            await async_write_event(AudioStart(rate=16000, width=2, channels=1).event(), writer)
            await async_write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm16(1)).event(), writer)
            await async_write_event(AudioStop().event(), writer)
            event = await asyncio.wait_for(async_read_event(reader), 5)
            self.assertTrue(Transcript.is_type(event.type))
        writer.close()
        self.assertEqual(len(self.engine.calls), 2)

    async def test_bad_format_gives_error(self):
        event = await self.request(b"\0" * 100, width=7)
        self.assertTrue(Error.is_type(event.type))
        self.assertEqual(Error.from_event(event).code, "stt-bad-audio")
        self.assertEqual(self.engine.calls, [])

    async def test_engine_failure_gives_error_and_server_lives(self):
        self.engine.fail = True
        event = await self.request(pcm16(1.0))
        self.assertTrue(Error.is_type(event.type))
        self.assertEqual(Error.from_event(event).code, "stt-failed")
        self.engine.fail = False
        event = await self.request(pcm16(1.0))
        self.assertTrue(Transcript.is_type(event.type))

    async def assert_closed_then_alive(self, raw: bytes):
        reader, writer = await self.connect()
        try:
            writer.write(raw)
            await writer.drain()
            data = await asyncio.wait_for(reader.read(), 5)  # the server closes
        except ConnectionResetError:
            data = b""  # Linux: closing with unread data = RST
        self.assertEqual(data, b"")
        writer.close()
        event = await self.request(pcm16(1.0))
        self.assertTrue(Transcript.is_type(event.type))

    async def test_garbage_not_json(self):
        await self.assert_closed_then_alive(b"das ist kein json\n")

    async def test_garbage_binary(self):
        await self.assert_closed_then_alive(bytes(range(256)) * 10 + b"\n")

    async def test_garbage_json_without_type(self):
        await self.assert_closed_then_alive(b'{"data": {}}\n')
        await self.assert_closed_then_alive(b"[1, 2, 3]\n")

    async def test_huge_payload_announced(self):
        await self.assert_closed_then_alive(b'{"type": "audio-chunk", "payload_length": 10000000000}\n')

    async def test_overlong_line(self):
        await self.assert_closed_then_alive(b"x" * 200000 + b"\n")

    async def test_bad_chunk_fields(self):
        header = {"type": "audio-chunk", "data": {"rate": "schnell", "width": 2, "channels": 1}, "payload_length": 4}
        reader, writer = await self.connect()
        writer.write(json.dumps(header).encode() + b"\n\0\0\0\0")
        await writer.drain()
        event = await asyncio.wait_for(async_read_event(reader), 5)
        self.assertTrue(Error.is_type(event.type))
        writer.close()

    async def test_client_disconnects_mid_event(self):
        reader, writer = await self.connect()
        writer.write(b'{"type": "audio-chunk", "data": {"rate": 16000, "width": 2, "channels": 1}, "payload_length": 1000}\n')
        writer.write(b"\0" * 10)
        await writer.drain()
        writer.close()
        await asyncio.sleep(0.1)
        event = await self.request(pcm16(1.0))
        self.assertTrue(Transcript.is_type(event.type))

    async def test_idle_connection_closed(self):
        await self.asyncTearDown()
        self.engine = FakeEngine()
        await self.start(self.engine, idle_seconds=0.3)
        reader, writer = await self.connect()
        data = await asyncio.wait_for(reader.read(), 5)
        self.assertEqual(data, b"")
        writer.close()

    async def test_concurrent_requests_are_serialised(self):
        self.engine.delay = 0.3
        results = await asyncio.gather(*(self.request(pcm16(1.0)) for _ in range(3)))
        self.assertTrue(all(Transcript.is_type(e.type) for e in results))
        self.assertEqual(len(self.engine.calls), 3)
        self.assertEqual(self.engine.max_active, 1)


class ConfigTest(unittest.TestCase):
    def test_env(self):
        import os
        old = dict(os.environ)
        try:
            os.environ.update({"STT_DEVICE": "CPU", "STT_LANGUAGES": "de, gsw", "STT_DEBUG": "1",
                               "STT_MODEL": "/model/x-q8_0.gguf"})
            cfg = Config.from_env()
            self.assertEqual(cfg.device, "cpu")
            self.assertEqual(cfg.languages, ["de", "gsw"])
            self.assertTrue(cfg.debug)
            self.assertEqual(cfg.model, "/model/x-q8_0.gguf")
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_defaults(self):
        cfg = Config()
        self.assertEqual((cfg.device, cfg.port, cfg.languages, cfg.max_seconds), ("igpu", 10300, ["de"], 30.0))


class EngineDeviceTest(unittest.TestCase):
    def test_unknown_device_rejected(self):
        from voice_stt.engine import Engine, EngineError
        with self.assertRaises(EngineError):
            Engine("/nirgends", "gpu", 2)

    def test_missing_model_rejected(self):
        from voice_stt.engine import Engine, EngineError
        with self.assertRaises(EngineError):
            Engine("/nirgends", "cpu", 2)


if __name__ == "__main__":
    unittest.main()
