"""Unit tests for the OpenAI-compatible HTTP endpoint and the shared queue, with a fake model (no ONNX).

python -m unittest discover -s tests      (needs numpy, soundfile and wyoming)
"""
import asyncio
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_server import FakeEngine  # noqa: E402

from voice_stt import http_api  # noqa: E402
from voice_stt.http_api import HttpError, parse_multipart, render  # noqa: E402
from voice_stt.server import LONG, SHORT, Config, InferenceQueue, State  # noqa: E402

BOUNDARY = "----test-boundary-7MA4YWxk"


def wav(seconds=1.0, rate=16000, channels=1):
    t = np.arange(int(seconds * rate)) / rate
    x = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    buf = io.BytesIO()
    sf.write(buf, np.repeat(x[:, None], channels, axis=1), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def speechlike(seconds, rate=16000):
    """WAV with 1.8 s tone bursts and 0.5 s pauses (places to cut)."""
    t = np.arange(int(seconds * rate)) / rate
    x = 0.3 * np.sin(2 * np.pi * 440 * t) * ((t % 2.3) < 1.8)
    buf = io.BytesIO()
    sf.write(buf, (x * 32767).astype("<i2"), rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def multipart(fields=None, file=None, filename="clip.wav", boundary=BOUNDARY):
    out = io.BytesIO()
    for name, value in (fields or {}).items():
        out.write(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, name, value)).encode())
    if file is not None:
        out.write(("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
                   "Content-Type: application/octet-stream\r\n\r\n" % (boundary, filename)).encode())
        out.write(file + b"\r\n")
    out.write(("--%s--\r\n" % boundary).encode())
    return out.getvalue()


class ConfigTest(unittest.TestCase):
    def test_wyoming_can_be_off(self):
        old = dict(os.environ)
        try:
            os.environ.update({"STT_PORT": "0", "STT_HTTP_MAX_LONG": "3"})
            cfg = Config.from_env()
            self.assertEqual((cfg.port, cfg.http_port, cfg.http_max_long, cfg.http_max_pending), (0, 10301, 3, 12))
        finally:
            os.environ.clear()
            os.environ.update(old)


class MultipartTest(unittest.TestCase):
    def test_binary_part_unchanged(self):
        blob = bytes(range(256)) * 50 + b"\r\n\r\n--almost-a-boundary\r\n" + b"\n\r" * 100
        fields, files = parse_multipart(multipart({"model": "x", "language": "de"}, blob),
                                        "multipart/form-data; boundary=%s" % BOUNDARY)
        self.assertEqual(fields, {"model": "x", "language": "de"})
        self.assertEqual(files["file"], ("clip.wav", blob))

    def test_quoted_boundary_and_preamble(self):
        body = b"preamble\r\n" + multipart({"a": "1"}, b"abc", boundary="b q")
        fields, files = parse_multipart(body, 'multipart/form-data; boundary="b q"')
        self.assertEqual((fields, files["file"][1]), ({"a": "1"}, b"abc"))

    def test_malformed(self):
        ct = "multipart/form-data; boundary=%s" % BOUNDARY
        good = multipart({"a": "1"}, b"abc")
        for body, ctype in ((good, "application/json"), (good, "multipart/form-data"),
                            (good[:-10], ct), (b"no boundary here", ct),
                            (("--%s\r\nX: y\r\n\r\nv\r\n--%s--" % (BOUNDARY, BOUNDARY)).encode(), ct),
                            (good.replace(b"\r\n\r\n", b"\r\n", 1), ct)):
            with self.subTest(body=body[:40], ctype=ctype):
                with self.assertRaises(HttpError) as cm:
                    parse_multipart(body, ctype)
                self.assertEqual(cm.exception.status, 400)

    def test_too_many_parts(self):
        body = multipart({"f%d" % i: "v" for i in range(40)})
        with self.assertRaises(HttpError):
            parse_multipart(body, "multipart/form-data; boundary=%s" % BOUNDARY)


class RenderTest(unittest.TestCase):
    def test_formats(self):
        ctype, body = render("json", [(0, 4.72, "Hallo Welt")], 4.72)
        self.assertEqual(json.loads(body), {"text": "Hallo Welt", "usage": {"type": "duration", "seconds": 5}})
        self.assertEqual(render("text", [(0, 1, "Hallo")], 1.0), ("text/plain; charset=utf-8", "Hallo".encode()))
        v = json.loads(render("verbose_json", [(0, 2.5, "Grüezi")], 2.5)[1])
        self.assertEqual((v["text"], v["duration"], v["segments"][0]["end"], v["language"]),
                         ("Grüezi", 2.5, 2.5, "german"))
        self.assertEqual(render("srt", [(0, 61.5, "Hallo")], 61.5)[1].decode(),
                         "1\n00:00:00,000 --> 00:01:01,500\nHallo\n\n")
        self.assertEqual(render("vtt", [(0, 1, "Hallo")], 1.0)[1].decode(),
                         "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nHallo\n\n")
        self.assertEqual(render("srt", [(0, 1, "")], 1.0)[1], b"")
        self.assertEqual(json.loads(render("verbose_json", [], 1.0)[1])["segments"], [])

    def test_pieces(self):
        pieces = [(0, 18.2, "Erster Teil."), (18.2, 30.0, ""), (30.0, 41.5, "Dritter Teil.")]
        self.assertEqual(json.loads(render("json", pieces, 41.5)[1])["text"], "Erster Teil. Dritter Teil.")
        v = json.loads(render("verbose_json", pieces, 41.5)[1])
        self.assertEqual([(s["id"], s["start"], s["end"]) for s in v["segments"]], [(0, 0, 18.2), (1, 30.0, 41.5)])
        self.assertEqual(render("srt", pieces, 41.5)[1].decode(),
                         "1\n00:00:00,000 --> 00:00:18,200\nErster Teil.\n\n"
                         "2\n00:00:30,000 --> 00:00:41,500\nDritter Teil.\n\n")


class QueueTest(unittest.IsolatedAsyncioTestCase):
    async def test_short_before_waiting_long(self):
        q = InferenceQueue()
        order = []

        async def job(name, prio, hold=0.05):
            await q.acquire(prio)
            order.append(name)
            await asyncio.sleep(hold)
            q.release()

        first = asyncio.create_task(job("first", LONG, 0.2))
        await asyncio.sleep(0.02)
        tasks = [asyncio.create_task(job("long1", LONG))]
        await asyncio.sleep(0.01)
        tasks.append(asyncio.create_task(job("long2", LONG)))
        await asyncio.sleep(0.01)
        tasks.append(asyncio.create_task(job("short", SHORT)))
        await asyncio.gather(first, *tasks)
        self.assertEqual(order, ["first", "short", "long1", "long2"])

    async def test_cancelled_waiter_does_not_block(self):
        q = InferenceQueue()
        await q.acquire(SHORT)
        waiter = asyncio.create_task(q.acquire(LONG))
        await asyncio.sleep(0.01)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        q.release()
        await asyncio.wait_for(q.acquire(LONG), 1)  # free again
        q.release()
        self.assertEqual(q.waiting(), 0)


class HttpTest(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.cfg = Config(device="test", max_seconds=5, min_seconds=0.25, http_max_seconds=5, chunk_seconds=2.5)
        self.loop = asyncio.new_event_loop()
        self.loop_thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.state = State(self.engine, self.cfg)
        self.server = http_api.start(self.state, self.loop, "127.0.0.1", 0, max_bytes=2 * 1024 * 1024,
                                     max_pending=2)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.loop_thread.join(5)
        self.state.executor.shutdown(wait=True)

    def post(self, body, ctype="multipart/form-data; boundary=%s" % BOUNDARY, path="/v1/audio/transcriptions",
             conn=None, headers=None):
        c = conn or http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", path, body=body, headers={"Content-Type": ctype, **(headers or {})})
        r = c.getresponse()
        data = r.read()
        if conn is None:
            c.close()
        return r.status, r.getheader("Content-Type"), data

    def test_json_default(self):
        status, ctype, body = self.post(multipart({"model": "whatever"}, wav(1.0)))
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/json")
        self.assertEqual(json.loads(body)["text"], "hallo welt")
        self.assertEqual(self.engine.calls[0].size, 16000)

    def test_response_formats(self):
        for fmt, expect in (("text", b"hallo welt"), ("srt", b"1\n00:00:00,000 --> 00:00:01,000\nhallo welt\n\n")):
            status, _, body = self.post(multipart({"response_format": fmt}, wav(1.0)))
            self.assertEqual((status, body), (200, expect))
        status, _, body = self.post(multipart({"response_format": "verbose_json", "language": "de"}, wav(1.0)))
        self.assertEqual(json.loads(body)["duration"], 1.0)

    def test_same_samples_as_wyoming(self):
        clip = wav(1.3, 44100, 2)
        self.post(multipart({}, clip))
        from voice_stt.audio import AudioBuffer
        buf = AudioBuffer(30)
        data, rate = sf.read(io.BytesIO(clip), dtype="int16")
        buf.add(data.tobytes(), rate, 2, 2)
        np.testing.assert_array_equal(self.engine.calls[0], buf.finish())

    def test_long_audio_in_pieces(self):
        clip = speechlike(5.0)
        status, _, body = self.post(multipart({"response_format": "verbose_json"}, clip))
        self.assertEqual(status, 200)
        sizes = [c.size for c in self.engine.calls]
        self.assertGreater(len(sizes), 1)
        self.assertTrue(all(s <= 2.5 * 16000 for s in sizes))
        self.assertEqual(sum(sizes), 5 * 16000)
        v = json.loads(body)
        self.assertEqual(v["text"], " ".join(["hallo welt"] * len(sizes)))
        self.assertEqual(len(v["segments"]), len(sizes))
        self.assertEqual(v["segments"][-1]["end"], 5.0)

    def test_wyoming_goes_between_pieces(self):
        self.engine.delay = 0.3
        clip = speechlike(5.0)
        t = threading.Thread(target=lambda: self.post(multipart({}, clip)))
        t.start()
        time.sleep(0.15)  # first piece is computing
        marker = np.zeros(8000, dtype=np.float32)
        fut = asyncio.run_coroutine_threadsafe(self.state.transcribe(marker, priority=SHORT), self.loop)
        fut.result(10)
        t.join(10)
        sizes = [c.size for c in self.engine.calls]
        self.assertEqual(sizes[1], 8000, sizes)   # right after the current piece, not after the whole file
        self.assertGreater(len(sizes), 3)

    def stream(self, body):
        """POST with stream=true; returns (status, content type, [(seconds after the request, event)])."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        t0 = time.perf_counter()
        c.request("POST", "/v1/audio/transcriptions", body=body,
                  headers={"Content-Type": "multipart/form-data; boundary=%s" % BOUNDARY})
        r = c.getresponse()
        events = []
        if r.getheader("Content-Type") == "text/event-stream":
            while True:
                line = r.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    events.append((time.perf_counter() - t0, json.loads(line[6:])))
        else:
            events = [(0, json.loads(r.read()))]
        c.close()
        return r.status, r.getheader("Content-Type"), events

    def test_stream_short(self):
        status, ctype, events = self.stream(multipart({"stream": "true", "response_format": "text"}, wav()))
        self.assertEqual((status, ctype), (200, "text/event-stream"))
        self.assertEqual([e["type"] for _, e in events], ["transcript.text.delta", "transcript.text.done"])
        self.assertEqual((events[0][1]["delta"], events[1][1]["text"]), ("hallo welt", "hallo welt"))
        self.assertEqual(events[1][1]["usage"], {"type": "duration", "seconds": 1})

    def test_stream_long_deltas_as_pieces_finish(self):
        self.engine.delay = 0.3
        status, _, events = self.stream(multipart({"stream": "true"}, speechlike(5.0)))
        deltas = [(t, e) for t, e in events if e["type"] == "transcript.text.delta"]
        self.assertEqual(status, 200)
        self.assertEqual(len(deltas), len(self.engine.calls))
        self.assertGreater(len(deltas), 1)
        self.assertEqual("".join(e["delta"] for _, e in deltas), events[-1][1]["text"])
        # the first delta came before the end: at least half of the remaining pieces' time earlier
        self.assertLess(deltas[0][0], events[-1][0] - 0.5 * self.engine.delay * (len(deltas) - 1))

    def test_stream_errors(self):
        status, ctype, events = self.stream(multipart({"stream": "true"}, b"not audio"))
        self.assertEqual((status, ctype), (400, "application/json"))  # before the stream: a normal error

        class FailSecond(FakeEngine):
            def transcribe(self, samples):
                if self.calls:
                    raise RuntimeError("broken")
                return super().transcribe(samples)

        self.state.engine = FailSecond()
        status, _, events = self.stream(multipart({"stream": "true"}, speechlike(5.0)))
        self.assertEqual(status, 200)
        self.assertEqual([e["type"] for _, e in events], ["transcript.text.delta", "error"])
        self.assertEqual(events[-1][1]["error"]["code"], "stt_failed")
        self.state.engine = self.engine
        self.assertEqual(self.post(multipart({}, wav()))[0], 200)  # the server lives on

    def test_short_http_goes_between_pieces(self):
        # a voice command over HTTP (one piece) waits only for the piece being computed, not for the long file
        self.engine.delay = 0.3
        long_t = threading.Thread(target=lambda: self.post(multipart({}, speechlike(5.0))))
        long_t.start()
        time.sleep(0.15)
        status, _, body = self.post(multipart({}, wav(0.5)))
        long_t.join(10)
        sizes = [c.size for c in self.engine.calls]
        self.assertEqual(status, 200)
        self.assertEqual(sizes[1], 8000, sizes)
        self.assertGreater(len(sizes), 3)

    def test_long_limit_leaves_room_for_short(self):
        self.server.api.long_slots = threading.BoundedSemaphore(1)
        self.engine.delay = 0.2
        results = {}

        def call(name, data):
            results[name] = self.post(multipart({}, data))[0]

        t1 = threading.Thread(target=call, args=("long1", speechlike(5.0)))
        t1.start()
        time.sleep(0.1)
        t2 = threading.Thread(target=call, args=("long2", speechlike(5.0)))
        t2.start()
        t2.join(10)
        call("short", wav(0.5))
        t1.join(10)
        self.assertEqual(results, {"long1": 200, "long2": 429, "short": 200})

    def test_short_audio_no_inference(self):
        status, _, body = self.post(multipart({}, wav(0.1)))
        self.assertEqual((status, json.loads(body)["text"]), (200, ""))
        self.assertEqual(self.engine.calls, [])

    def test_errors(self):
        cases = [
            (multipart({"model": "x"}), 400, "file"),
            (multipart({"response_format": "mp3"}, wav()), 400, "response_format"),
            (multipart({"language": "en"}, wav()), 400, "language"),
            (multipart({}, b"definitely not audio"), 400, "file"),
            (multipart({}, wav(6.0)), 400, "file"),
        ]
        for body, status, param in cases:
            with self.subTest(param=param, status=status):
                st, ctype, out = self.post(body)
                self.assertEqual(st, status)
                self.assertEqual(ctype, "application/json")
                self.assertEqual(json.loads(out)["error"]["param"], param)
        self.assertEqual(self.post(multipart({}, wav()), path="/v1/chat/completions")[0], 404)
        self.assertEqual(self.post(b"{}", ctype="application/json")[0], 400)
        self.assertEqual(self.engine.calls, [])

    def test_language_variants_accepted(self):
        for lang in ("de", "DE", "gsw", "de-CH", "de_ch", ""):
            self.assertEqual(self.post(multipart({"language": lang}, wav()))[0], 200)

    def test_too_large_413(self):
        big = multipart({}, b"\0" * (2 * 1024 * 1024 + 10))
        self.assertEqual(self.post(big)[0], 413)

    def test_keep_alive_and_chunked(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        for _ in range(2):
            self.assertEqual(self.post(multipart({}, wav()), conn=c)[0], 200)
        body = multipart({"response_format": "text"}, wav())
        c.request("POST", "/v1/audio/transcriptions", body=iter([body[:1000], body[1000:]]),
                  headers={"Content-Type": "multipart/form-data; boundary=%s" % BOUNDARY},
                  encode_chunked=True)
        r = c.getresponse()
        self.assertEqual((r.status, r.read()), (200, b"hallo welt"))
        c.close()

    def test_health(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        self.assertEqual((r.status, json.loads(r.read())), (200, {"status": "ok"}))

    def test_busy_429_and_serialised(self):
        self.engine.delay = 0.4
        results = []

        def one():
            results.append(self.post(multipart({}, wav()))[0])

        threads = [threading.Thread(target=one) for _ in range(4)]
        for t in threads:
            t.start()
            time.sleep(0.02)
        for t in threads:
            t.join(10)
        self.assertEqual(sorted(results), [200, 200, 429, 429])
        self.assertEqual(self.engine.max_active, 1)

    def test_engine_failure_500_then_ok(self):
        self.engine.fail = True
        self.assertEqual(self.post(multipart({}, wav()))[0], 500)
        self.engine.fail = False
        self.assertEqual(self.post(multipart({}, wav()))[0], 200)
        self.assertEqual(self.state.failures, 1)

    def test_garbage_request_server_lives(self):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"\x16\x03\x01garbage that is not http\r\n\r\n")
            s.recv(1000)
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(b"POST /v1/audio/transcriptions HTTP/1.1\r\nHost: x\r\nContent-Length: 100000\r\n\r\nshort")
            s.shutdown(socket.SHUT_WR)
            s.recv(1000)
        self.assertEqual(self.post(multipart({}, wav()))[0], 200)


if __name__ == "__main__":
    unittest.main()
