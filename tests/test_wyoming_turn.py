"""Wyoming with end of turn (1.6.0): protocol, early transcript, speculation and the shared queue, with fakes
(no Parakeet, no ONNX models).

python -m unittest discover -s tests
"""
import asyncio
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wyoming.asr import Transcribe, Transcript  # noqa: E402
from wyoming.audio import AudioChunk, AudioStart, AudioStop  # noqa: E402
from wyoming.event import async_read_event, async_write_event  # noqa: E402
from wyoming.info import Describe, Info  # noqa: E402

from voice_stt.server import LONG, SHORT, Config, SttHandler, State  # noqa: E402
from voice_stt.turn import TurnConfig  # noqa: E402

SR = 16000


class FakeEngine:
    """Answers with the number of samples it got ("n=..."), or a fixed text; never two at once."""

    device = "test"

    def __init__(self, delay=0.0, text=None):
        self.delay = delay
        self.text = text
        self.calls = []
        self.order = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def transcribe(self, samples):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.calls.append(samples.size)
            if self.delay:
                time.sleep(self.delay)
            return self.text if self.text is not None else "n=%d" % samples.size
        finally:
            with self._lock:
                self.active -= 1


class FakeTurn:
    """Energy VAD and a Smart Turn whose answer the test sets (p, or a function of the audio)."""

    def __init__(self, p=0.95):
        self.p = p
        self.predicts = []
        self.vad_calls = 0

    def vad_stream(self):
        def prob(frame):
            self.vad_calls += 1
            return 1.0 if float(np.sqrt(np.mean(np.square(frame)))) > 0.01 else 0.0
        return prob

    def predict(self, audio):
        self.predicts.append(audio.size)
        return self.p(audio) if callable(self.p) else self.p


def tone(seconds, amp=0.3):
    t = np.arange(int(round(seconds * SR))) / SR
    return (amp * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes()


def quiet(seconds):
    return b"\0\0" * int(round(seconds * SR))


class TurnProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = None
        await self.start()

    async def start(self, engine=None, turn=None, mode="cautious", max_seconds=30.0, **tc):
        if self.server is not None:
            await self.asyncTearDown()
        self.engine = engine or FakeEngine()
        self.turn = turn or FakeTurn()
        kw = dict(mode=mode, first_check=0.5, interval=0.1, speculate=0.2, max_pause=3.0, no_speech=8.0)
        kw.update(tc)
        self.cfg = Config(device="test", max_seconds=max_seconds, min_seconds=0.25, idle_seconds=30,
                          turn=TurnConfig(**kw))
        self.state = State(self.engine, self.cfg, self.turn)
        self.server = await asyncio.start_server(
            lambda r, w: SttHandler(r, w, self.state).run(), host="127.0.0.1", port=0)
        self.port = self.server.sockets[0].getsockname()[1]

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        self.state.executor.shutdown(wait=True)
        if self.state.turn_executor is not None:
            self.state.turn_executor.shutdown(wait=True)
        self.server = None

    async def open(self, transcribe=True):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        if transcribe:
            await async_write_event(Transcribe(language="de").event(), writer)
            await async_write_event(AudioStart(rate=16000, width=2, channels=1).event(), writer)
        return reader, writer

    async def send(self, writer, audio, chunk=320, rate=16000, realtime=False):
        """HA sends 10 ms chunks; realtime paces them like a microphone."""
        t0 = time.perf_counter()
        for k, i in enumerate(range(0, len(audio), chunk)):
            await async_write_event(AudioChunk(rate=rate, width=2, channels=1, audio=audio[i:i + chunk]).event(),
                                    writer)
            if realtime:
                await asyncio.sleep(max(0.0, t0 + (i + chunk) / (2 * rate) - time.perf_counter()))

    async def read(self, reader, timeout=5.0):
        return await asyncio.wait_for(async_read_event(reader), timeout)

    async def assert_silent(self, reader, seconds=0.4):
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(async_read_event(reader), seconds)

    # ------------------------------------------------------------------------------------------------ tests

    async def test_info(self):
        reader, writer = await self.open(transcribe=False)
        await async_write_event(Describe().event(), writer)
        info = Info.from_event(await self.read(reader))
        prog = info.asr[0]
        self.assertTrue(prog.requires_external_vad)
        self.assertIn("Satzende vorsichtig", prog.description)
        self.assertEqual(prog.models[0].languages, ["de"])
        writer.close()

    async def test_early_transcript_before_audio_stop(self):
        reader, writer = await self.open()
        await self.send(writer, quiet(0.3) + tone(1.0) + quiet(1.2))
        event = await self.read(reader)  # no audio-stop sent
        self.assertTrue(Transcript.is_type(event.type))
        text = Transcript.from_event(event).text
        n = int(text.split("=")[1])
        self.assertAlmostEqual(n / SR, 0.3 + 1.0 + 0.2, delta=0.07)  # the speculation at 0.2 s of silence
        self.assertGreaterEqual(len(self.turn.predicts), 1)
        # what still comes (the satellite keeps sending until HA closes) gives no second transcript
        await self.send(writer, quiet(0.5) + tone(0.5))
        await async_write_event(AudioStop().event(), writer)
        await self.assert_silent(reader)
        # the same connection takes a new request
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=16000, width=2, channels=1).event(), writer)
        await self.send(writer, tone(0.8))
        await async_write_event(AudioStop().event(), writer)
        self.assertTrue(Transcript.is_type((await self.read(reader)).type))
        writer.close()
        self.assertEqual(self.state.early, 1)
        self.assertEqual(self.engine.max_active, 1)

    async def test_incomplete_finalizes_on_audio_stop_with_speculation(self):
        await self.start(turn=FakeTurn(p=0.2))
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(1.0), realtime=True)
        await self.assert_silent(reader, 0.2)
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertAlmostEqual(int(text.split("=")[1]) / SR, 1.2, delta=0.07)  # speculative result reused
        self.assertEqual(len(self.engine.calls), 1)
        self.assertGreaterEqual(len(self.turn.predicts), 4)  # 0.5, 0.6, ... while silent (in real time)
        writer.close()

    async def test_off_is_plain(self):
        await self.start(mode="off")
        self.assertIsNone(self.state.turn_models)
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(1.5))
        await self.assert_silent(reader)
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertEqual(text, "n=%d" % (2.5 * SR))
        self.assertEqual(self.turn.vad_calls, 0)
        writer.close()

    async def test_speculate_mode_waits_for_audio_stop_and_reuses(self):
        await self.start(mode="speculate", max_pause=1.0, no_speech=1.0)
        self.assertIsNone(self.state.turn_executor)
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(2.0))
        await self.assert_silent(reader, 0.6)  # never an early end, however long the silence
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertAlmostEqual(int(text.split("=")[1]) / SR, 1.2, delta=0.07)  # the speculative result
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(self.turn.predicts, [])
        writer.close()
        # speech after the pause: the stale speculation is not used
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(0.4) + tone(0.5))
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertEqual(text, "n=%d" % (1.9 * SR))
        writer.close()
        self.assertEqual(self.state.early, 0)

    async def test_speech_after_short_pause_is_kept(self):
        # cautious: the 0.4 s pause is never checked; the turn ends after the second part
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(0.4) + tone(0.8) + quiet(1.0))
        text = Transcript.from_event(await self.read(reader)).text
        self.assertAlmostEqual(int(text.split("=")[1]) / SR, 1.0 + 0.4 + 0.8 + 0.2, delta=0.07)
        writer.close()

    async def test_resume_mid_check_discards(self):
        # Smart Turn says complete, but the transcription is slow and the speaker goes on meanwhile: no early end
        await self.start(engine=FakeEngine(delay=0.4))
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(0.6), realtime=True)
        await self.send(writer, tone(0.6), realtime=True)
        await self.send(writer, quiet(1.0), realtime=True)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertGreater(int(text.split("=")[1]) / SR, 2.2)  # includes the second part
        writer.close()

    async def test_close_mid_stream(self):
        await self.start(engine=FakeEngine(delay=0.3), turn=FakeTurn(p=0.1))
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(0.3))  # speculation running
        writer.close()
        await asyncio.sleep(0.6)
        reader, writer = await self.open()
        await self.send(writer, tone(0.6))
        await async_write_event(AudioStop().event(), writer)
        self.assertTrue(Transcript.is_type((await self.read(reader)).type))
        writer.close()
        self.assertEqual(self.engine.max_active, 1)

    async def test_empty_audio(self):
        reader, writer = await self.open()
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await self.read(reader)).text, "")
        writer.close()
        reader, writer = await self.open(transcribe=False)
        await async_write_event(AudioStop().event(), writer)  # bare audio-stop, as before
        self.assertEqual(Transcript.from_event(await self.read(reader)).text, "")
        writer.close()
        self.assertEqual(self.engine.calls, [])

    async def test_no_speech_ends_by_itself(self):
        await self.start(no_speech=1.0)
        reader, writer = await self.open()
        await self.send(writer, quiet(1.5))
        event = await self.read(reader)
        self.assertTrue(Transcript.is_type(event.type))
        writer.close()
        self.assertEqual(self.turn.predicts, [])

    async def test_max_pause_ends_without_smart_turn(self):
        await self.start(turn=FakeTurn(p=0.0), max_pause=1.0)
        reader, writer = await self.open()
        await self.send(writer, tone(0.8) + quiet(1.3))
        self.assertTrue(Transcript.is_type((await self.read(reader)).type))
        writer.close()

    async def test_limit(self):
        await self.start(max_seconds=2.0)
        reader, writer = await self.open()
        await self.send(writer, tone(3.0))
        text = Transcript.from_event(await self.read(reader)).text
        self.assertEqual(text, "n=%d" % (2 * SR))
        writer.close()

    async def test_empty_early_text_waits_for_audio_stop(self):
        await self.start(engine=FakeEngine(text=""))
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(1.0))
        await self.assert_silent(reader)
        await async_write_event(AudioStop().event(), writer)
        self.assertEqual(Transcript.from_event(await self.read(reader)).text, "")
        writer.close()

    async def test_guard_veto_and_allow(self):
        seen = []

        async def veto(text):
            seen.append(text)
            return False

        self.state.turn_guard = veto
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(1.0))
        await self.assert_silent(reader)
        self.assertEqual(len(seen), 1)  # asked once per pause
        await async_write_event(AudioStop().event(), writer)
        self.assertTrue(Transcript.is_type((await self.read(reader)).type))
        writer.close()

        async def allow(text):
            return True

        self.state.turn_guard = allow
        reader, writer = await self.open()
        await self.send(writer, tone(1.0) + quiet(1.0))
        self.assertTrue(Transcript.is_type((await self.read(reader)).type))
        writer.close()

    async def test_other_rate_ends_on_audio_stop(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        await async_write_event(Transcribe(language="de").event(), writer)
        await async_write_event(AudioStart(rate=22050, width=2, channels=1).event(), writer)
        t = np.arange(int(1.0 * 22050)) / 22050
        audio = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2").tobytes() + b"\0\0" * 22050
        await self.send(writer, audio, chunk=441, rate=22050)
        await self.assert_silent(reader)
        await async_write_event(AudioStop().event(), writer)
        text = Transcript.from_event(await self.read(reader)).text
        self.assertEqual(text, "n=%d" % (2 * SR))
        writer.close()
        self.assertEqual(self.turn.predicts, [])


class QueueTest(unittest.IsolatedAsyncioTestCase):
    """The Wyoming command (SHORT) and pieces of long HTTP recordings (LONG) share the one queue."""

    async def test_short_overtakes_waiting_long_pieces(self):
        engine = FakeEngine(delay=0.15)
        state = State(engine, Config(device="test"))
        samples = {k: np.zeros(n, np.float32) for k, n in (("a", 100), ("b", 200), ("c", 300))}
        a = asyncio.ensure_future(state.transcribe(samples["a"], LONG))
        await asyncio.sleep(0.02)  # a is computing
        b = asyncio.ensure_future(state.transcribe(samples["b"], LONG))
        await asyncio.sleep(0.01)
        c = asyncio.ensure_future(state.transcribe(samples["c"], SHORT))
        await asyncio.gather(a, b, c)
        self.assertEqual(engine.calls, [100, 300, 200])
        state.executor.shutdown(wait=True)

    async def test_cancel_while_computing_keeps_the_queue(self):
        engine = FakeEngine(delay=0.3)
        state = State(engine, Config(device="test"))
        a = asyncio.ensure_future(state.transcribe(np.zeros(100, np.float32)))
        await asyncio.sleep(0.05)
        b = asyncio.ensure_future(state.transcribe(np.zeros(200, np.float32)))
        await asyncio.sleep(0.01)
        a.cancel()  # a stale speculation: its thread goes on, b must still wait for it
        with self.assertRaises(asyncio.CancelledError):
            await a
        self.assertEqual(engine.calls, [100])
        await b
        self.assertEqual(engine.calls, [100, 200])
        self.assertEqual(engine.max_active, 1)
        self.assertIsNone(state.busy_since)
        self.assertFalse(state.queue._busy)
        state.executor.shutdown(wait=True)

    async def test_cancel_while_waiting_gives_up_the_place(self):
        engine = FakeEngine(delay=0.2)
        state = State(engine, Config(device="test"))
        a = asyncio.ensure_future(state.transcribe(np.zeros(100, np.float32)))
        await asyncio.sleep(0.02)
        b = asyncio.ensure_future(state.transcribe(np.zeros(200, np.float32)))
        await asyncio.sleep(0.01)
        b.cancel()
        await a
        with self.assertRaises(asyncio.CancelledError):
            await b
        await asyncio.sleep(0.05)
        self.assertEqual(engine.calls, [100])
        self.assertFalse(state.queue._busy)
        state.executor.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
