"""Unit tests for the recording path POST /record/v1/audio/transcriptions (1.5.0) with a fake model.

python -m unittest discover -s tests      (needs numpy, soundfile and wyoming)
"""
import asyncio
import http.client
import io
import json
import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_http import BOUNDARY, multipart, speechlike, wav  # noqa: E402
from test_server import FakeEngine  # noqa: E402

from voice_stt import http_api  # noqa: E402
from voice_stt.record import (DEFAULT_KEEP_DAYS, Recorder, parse_keep_days, request_id,  # noqa: E402
                              utc_iso)
from voice_stt.server import Config, State, recorder_for  # noqa: E402

RECORD = "/record/v1/audio/transcriptions"
PLAIN = "/v1/audio/transcriptions"
MODEL = {"name": "parakeet-test", "revision": "8f5757db", "file": "model-q8_0.gguf"}


def files(root):
    return sorted(str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file())


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class Server:
    """An HTTP server with the fake model and a recorder on `folder` (None = no recorder)."""

    def __init__(self, folder, keep_days=DEFAULT_KEEP_DAYS, engine=None):
        self.engine = engine or FakeEngine()
        self.cfg = Config(device="test", min_seconds=0.25, http_max_seconds=30, chunk_seconds=2.5)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.state = State(self.engine, self.cfg)
        self.recorder = Recorder(folder, keep_days, MODEL, "voice-stt test") if folder is not None else None
        self.http = http_api.start(self.state, self.loop, "127.0.0.1", 0, max_bytes=4 * 1024 * 1024, max_pending=4,
                                   recorder=self.recorder)
        self.port = self.http.server_address[1]

    def post(self, path, body, ctype="multipart/form-data; boundary=%s" % BOUNDARY):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", path, body=body, headers={"Content-Type": ctype})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)
        self.state.executor.shutdown(wait=True)


class RecordPathTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "record")
        os.mkdir(self.dir, 0o755)
        self.srv = Server(self.dir)

    def tearDown(self):
        self.srv.close()
        self.tmp.cleanup()

    def sidecars(self):
        return [json.loads(Path(self.dir, f).read_text()) for f in files(self.dir) if f.endswith(".json")]

    def test_records_on_the_record_path_only(self):
        clip = wav(1.0)
        status, body = self.srv.post(PLAIN, multipart({"model": "x"}, clip))
        self.assertEqual((status, json.loads(body)["text"]), (200, "hallo welt"))
        self.assertEqual(files(self.dir), [], "the plain path must never record")
        status, body = self.srv.post(RECORD, multipart({"model": "x", "language": "de"}, clip))
        self.assertEqual((status, json.loads(body)["text"]), (200, "hallo welt"))  # same answer as the plain path
        names = files(self.dir)
        self.assertEqual(len(names), 2)
        wav_name = next(n for n in names if n.endswith(".wav"))
        self.assertEqual(Path(self.dir, wav_name).read_bytes(), clip)  # a WAV upload is kept as received
        self.assertEqual(self.srv.post(PLAIN, multipart({}, clip))[0], 200)
        self.assertEqual(len(files(self.dir)), 2)

    def test_sidecar(self):
        before = time.time()
        self.srv.post(RECORD, multipart({"language": "de-CH"}, wav(1.5)))
        (side,) = self.sidecars()
        self.assertEqual(side["transcript"], "hallo welt")
        self.assertIsNone(side["error"])
        self.assertEqual((side["duration_s"], side["audio_s"], side["stored"]), (1.5, 1.5, "original"))
        self.assertEqual(side["model"], MODEL)
        self.assertEqual((side["language"], side["service"]), ("de-CH", "voice-stt test"))
        self.assertEqual(side["wav"], side["request_id"] + ".wav")
        received = datetime.strptime(side["received_utc"], "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)
        self.assertLess(abs(received.timestamp() - before), 5)
        self.assertLessEqual(side["received_utc"], side["done_utc"])
        day = received.strftime("%Y-%m-%d")
        self.assertTrue(Path(self.dir, day, side["wav"]).is_file())
        import hashlib
        self.assertEqual(hashlib.sha256(Path(self.dir, day, side["wav"]).read_bytes()).hexdigest(),
                         side["wav_sha256"])

    def test_permissions(self):
        self.srv.recorder.start()  # tightens the folder that belongs to the service's user
        old = os.umask(0o022)
        try:
            self.srv.post(RECORD, multipart({}, wav()))
        finally:
            os.umask(old)
        self.assertEqual(mode(self.dir), 0o2750)
        for name in files(self.dir):
            self.assertEqual(mode(Path(self.dir, name)), 0o640, name)
            self.assertEqual(mode(Path(self.dir, name).parent), 0o2750, name)
        self.assertFalse([n for n in files(self.dir) if n.endswith(".tmp")])

    def test_non_wav_is_stored_as_16k_wav(self):
        buf = io.BytesIO()
        t = np.arange(44100) / 44100
        sf.write(buf, (0.3 * np.sin(2 * np.pi * 440 * t)).astype("float32"), 44100, format="FLAC")
        self.assertEqual(self.srv.post(RECORD, multipart({}, buf.getvalue()))[0], 200)
        (side,) = self.sidecars()
        self.assertEqual(side["stored"], "decoded_16k")
        day = side["received_utc"][:10]
        data, rate = sf.read(str(Path(self.dir, day, side["wav"])), dtype="int16")
        self.assertEqual((rate, data.ndim, data.shape[0]), (16000, 1, 16000))

    def test_failed_recognition_is_kept(self):
        self.srv.engine.fail = True
        status, body = self.srv.post(RECORD, multipart({}, wav()))
        self.assertEqual((status, json.loads(body)["error"]["code"]), (500, "stt_failed"))
        (side,) = self.sidecars()
        self.assertEqual((side["transcript"], side["error"]), (None, "stt_failed"))

    def test_too_short_is_kept_with_empty_text(self):
        status, body = self.srv.post(RECORD, multipart({}, wav(0.1)))
        self.assertEqual((status, json.loads(body)["text"]), (200, ""))
        (side,) = self.sidecars()
        self.assertEqual((side["transcript"], side.get("note")), ("", "too_short"))

    def test_long_upload_one_recording(self):
        status, body = self.srv.post(RECORD, multipart({}, speechlike(5.0)))
        self.assertEqual(status, 200)
        (side,) = self.sidecars()
        self.assertEqual(side["transcript"], json.loads(body)["text"])
        self.assertGreater(len(self.srv.engine.calls), 1)

    def test_bad_audio_and_busy_store_nothing(self):
        self.assertEqual(self.srv.post(RECORD, multipart({}, b"definitely not audio"))[0], 400)
        self.assertEqual(self.srv.post(RECORD, multipart({"model": "x"}))[0], 400)
        self.assertEqual(files(self.dir), [])

    def test_folder_gone_404(self):
        self.srv.post(RECORD, multipart({}, wav()))
        for name in files(self.dir):
            os.unlink(Path(self.dir, name))
        for d in os.listdir(self.dir):
            os.rmdir(Path(self.dir, d))
        os.rmdir(self.dir)
        self.assertEqual(self.srv.post(RECORD, multipart({}, wav()))[0], 404)
        self.assertEqual(self.srv.post(PLAIN, multipart({}, wav()))[0], 200)
        self.assertFalse(os.path.exists(self.dir))

    def test_store_failure_fails_the_request(self):
        def broken(*a, **k):
            raise OSError(28, "No space left on device")
        self.srv.recorder._write = broken
        status, body = self.srv.post(RECORD, multipart({}, wav()))
        self.assertEqual((status, json.loads(body)["error"]["code"]), (500, "record_failed"))
        self.assertEqual(self.srv.post(PLAIN, multipart({}, wav()))[0], 200)

    def test_stream_on_the_record_path(self):
        c = http.client.HTTPConnection("127.0.0.1", self.srv.port, timeout=10)
        c.request("POST", RECORD, body=multipart({"stream": "true"}, wav()),
                  headers={"Content-Type": "multipart/form-data; boundary=%s" % BOUNDARY})
        r = c.getresponse()
        events = [json.loads(line[6:]) for line in r.read().split(b"\n") if line.startswith(b"data: ")]
        c.close()
        self.assertEqual(events[-1]["text"], "hallo welt")
        self.assertEqual(self.sidecars()[0]["transcript"], "hallo welt")


class NoRecorderTest(unittest.TestCase):
    def test_404_without_env(self):
        srv = Server(None)
        try:
            self.assertEqual(srv.post(RECORD, multipart({}, wav()))[0], 404)
            self.assertEqual(srv.post(PLAIN, multipart({}, wav()))[0], 200)
        finally:
            srv.close()

    def test_404_with_empty_or_missing_folder_or_bad_keep_days(self):
        with tempfile.TemporaryDirectory() as tmp:
            for folder, keep in (("", 180), (os.path.join(tmp, "missing"), 180), (tmp, None)):
                srv = Server(folder, keep)
                try:
                    with self.subTest(folder=folder, keep=keep):
                        self.assertEqual(srv.post(RECORD, multipart({}, wav()))[0], 404)
                        self.assertFalse(srv.recorder.start())
                finally:
                    srv.close()
            self.assertEqual(os.listdir(tmp), [])

    def test_config_from_env(self):
        old = dict(os.environ)
        try:
            for key in ("STT_RECORD_DIR", "STT_RECORD_KEEP_DAYS"):
                os.environ.pop(key, None)
            cfg = Config.from_env()
            self.assertEqual((cfg.record_dir, cfg.record_keep_days), ("", 180))
            self.assertFalse(recorder_for(cfg).available())
            os.environ.update({"STT_RECORD_DIR": " /record ", "STT_RECORD_KEEP_DAYS": "30"})
            cfg = Config.from_env()
            self.assertEqual((cfg.record_dir, cfg.record_keep_days), ("/record", 30))
            self.assertEqual(recorder_for(cfg).model["revision"], "8f5757db")
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_keep_days(self):
        self.assertEqual([parse_keep_days(v) for v in (None, "", "1", "180", "3650", "0", "-5", "3651", "x")],
                         [180, 180, 1, 180, 3650, None, None, None, None])


class RetentionTest(unittest.TestCase):
    def test_prune_old_days_only_own_files(self):
        now = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc).timestamp()
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(tmp, 30, MODEL, "t", clock=lambda: now)
            rec._last_prune = now  # pruned just now: the saves below do not prune by themselves
            old_t = datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc).timestamp()
            new_t = datetime(2026, 11, 20, 8, 0, tzinfo=timezone.utc).timestamp()
            samples = np.zeros(16000, dtype=np.float32)
            old = rec.save(1, old_t, wav(), "WAV", samples, 16000, 1.0, "WAV", "alt")
            new = rec.save(2, new_t, wav(), "WAV", samples, 16000, 1.0, "WAV", "neu")
            Path(tmp, "2026-10-02").mkdir()
            Path(tmp, "2026-10-02", "notes.txt").write_text("not ours")
            Path(tmp, "keep-me").mkdir()
            self.assertEqual(rec.prune(), 2)
            self.assertEqual(sorted(os.listdir(tmp)), ["2026-10-02", "2026-11-20", "keep-me"])
            self.assertEqual(os.listdir(Path(tmp, "2026-10-02")), ["notes.txt"])
            self.assertTrue(Path(tmp, "2026-11-20", new + ".json").is_file())
            self.assertFalse(old.startswith("2026-11"))

    def test_prune_runs_after_a_save_at_most_hourly(self):
        t = [datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc).timestamp()]
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(tmp, 1, MODEL, "t", clock=lambda: t[0])
            samples = np.zeros(16000, dtype=np.float32)
            rec.save(1, t[0], wav(), "WAV", samples, 16000, 1.0, "WAV", "a")  # prunes (first time)
            t[0] += 3 * 86400
            rec.save(2, t[0], wav(), "WAV", samples, 16000, 1.0, "WAV", "b")  # 3 days later: the first day goes
            self.assertEqual(len(os.listdir(tmp)), 1)

    def test_ids(self):
        t = datetime(2026, 11, 26, 19, 30, 12, 345000, tzinfo=timezone.utc).timestamp()
        self.assertEqual(request_id(t, 17), "20261126T193012.345Z-17")
        self.assertEqual(utc_iso(t), "2026-11-26T19:30:12.345Z")


if __name__ == "__main__":
    unittest.main()
