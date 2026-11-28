"""Unit tests of the end-of-turn parts (1.6.0) without the real models: configuration, detector on synthetic audio
with a fake VAD, live audio buffer, model files check, Whisper features. A test with the real ONNX files runs only
when STT_TURN_TEST_MODELS names a folder with them and SHA256SUMS (it is skipped in the image build).

python -m unittest discover -s tests
"""
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_stt.audio import AudioBuffer, AudioFormatError, LiveAudio  # noqa: E402
from voice_stt.turn import (FRAME, RATE, TurnConfig, TurnDetector, TurnError, verify)  # noqa: E402

SR = RATE


def energy_vad(frame):
    """Fake VAD: speech where the frame is loud."""
    return 1.0 if float(np.sqrt(np.mean(np.square(frame)))) > 0.01 else 0.0


def tone(seconds, amp=0.3, freq=220.0):
    t = np.arange(int(round(seconds * SR))) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds):
    return np.zeros(int(round(seconds * SR)), dtype=np.float32)


def run(cfg, audio, step=None):
    """Feed the audio (all at once or in pieces of `step` samples) -> list of (kind, pause, seconds, reason)."""
    d = TurnDetector(cfg, energy_vad)
    out = []
    n = audio.size
    edges = range(step, n + step, step) if step else [n]
    for e in edges:
        for a in d.feed(audio, min(e, n)):
            out.append((a.kind, a.pause, round(a.end / SR, 3), a.reason))
    return d, out


class ConfigTest(unittest.TestCase):
    def test_default_off(self):
        cfg = TurnConfig.from_env({})
        self.assertEqual(cfg.mode, "off")
        self.assertFalse(cfg.enabled)
        for raw in ("off", "OFF", "false", "0", "no", ""):  # YAML 1.1 turns a bare off into false
            self.assertEqual(TurnConfig.from_env({"STT_END_OF_TURN": raw}).mode, "off", raw)

    def test_modes(self):
        c = TurnConfig.from_env({"STT_END_OF_TURN": "Cautious"})
        self.assertEqual((c.mode, c.first_check, c.interval, c.threshold, c.speculate), ("cautious", 0.5, 0.1, 0.8, 0.2))
        f = TurnConfig.from_env({"STT_END_OF_TURN": "fast"})
        self.assertEqual((f.mode, f.first_check), ("fast", 0.3))
        self.assertTrue(f.enabled and f.early)
        s = TurnConfig.from_env({"STT_END_OF_TURN": "speculate"})
        self.assertTrue(s.enabled)
        self.assertFalse(s.early)
        self.assertFalse(TurnConfig.from_env({}).early)
        with self.assertRaises(ValueError):
            TurnConfig.from_env({"STT_END_OF_TURN": "speculate", "STT_TURN_SPECULATE_SECONDS": "off"})

    def test_overrides(self):
        c = TurnConfig.from_env({"STT_END_OF_TURN": "fast", "STT_TURN_FIRST_CHECK_SECONDS": "0.4",
                                 "STT_TURN_THRESHOLD": "0.9", "STT_TURN_INTERVAL_SECONDS": "0.2",
                                 "STT_TURN_SPECULATE_SECONDS": "off", "STT_TURN_THREADS": "1",
                                 "STT_TURN_MODEL": "/x/st.onnx", "STT_TURN_VAD_MODEL": "/x/vad.onnx"})
        self.assertEqual((c.first_check, c.threshold, c.interval, c.speculate, c.threads, c.model, c.vad_model),
                         (0.4, 0.9, 0.2, None, 1, "/x/st.onnx", "/x/vad.onnx"))

    def test_invalid(self):
        for env in ({"STT_END_OF_TURN": "sometimes"}, {"STT_TURN_THRESHOLD": "1.5"},
                    {"STT_TURN_INTERVAL_SECONDS": "schnell"}, {"STT_TURN_FIRST_CHECK_SECONDS": "0"},
                    {"STT_END_OF_TURN": "cautious", "STT_TURN_MAX_PAUSE_SECONDS": "0.3"}):
            with self.assertRaises(ValueError, msg=env):
                TurnConfig.from_env(env)

    def test_server_config_reads_it(self):
        from voice_stt.server import Config
        old = dict(os.environ)
        try:
            os.environ["STT_END_OF_TURN"] = "fast"
            self.assertEqual(Config.from_env().turn.mode, "fast")
        finally:
            os.environ.clear()
            os.environ.update(old)


class DetectorTest(unittest.TestCase):
    cfg = TurnConfig(mode="cautious", first_check=0.5, interval=0.1, speculate=0.2, max_pause=1.5,
                     no_speech=3.0, min_speech=0.25)

    def test_finished_sentence(self):
        audio = np.concatenate([silence(0.3), tone(1.0), silence(2.0)])
        d, acts = run(self.cfg, audio)
        kinds = [a[0] for a in acts]
        self.assertEqual(kinds[0], "speculate")
        self.assertEqual(kinds[-1], "end")
        self.assertEqual(acts[-1][3], "pause")
        speech_end = d.last_speech_end / SR
        self.assertAlmostEqual(speech_end, 1.312, delta=0.04)  # 1.3 s rounded up to the frame
        self.assertGreaterEqual(acts[0][2] - speech_end, 0.2)
        self.assertLess(acts[0][2] - speech_end, 0.2 + FRAME / SR)
        checks = [a[2] - speech_end for a in acts if a[0] == "check"]
        self.assertGreaterEqual(checks[0], 0.5)
        self.assertLess(checks[0], 0.5 + FRAME / SR)
        gaps = np.diff(checks)
        self.assertTrue(np.all(gaps >= 0.09) and np.all(gaps <= 0.1 + FRAME / SR), gaps)
        self.assertGreaterEqual(acts[-1][2] - speech_end, 1.5)
        self.assertTrue(all(a[1] == 1 for a in acts))  # all in pause 1
        self.assertTrue(d.ended)

    def test_fast_checks_earlier(self):
        cfg = TurnConfig(mode="fast", first_check=0.3, interval=0.1, speculate=0.2, max_pause=3.0)
        audio = np.concatenate([tone(1.0), silence(0.6)])
        d, acts = run(cfg, audio)
        first = [a[2] for a in acts if a[0] == "check"][0] - d.last_speech_end / SR
        self.assertGreaterEqual(first, 0.3)
        self.assertLess(first, 0.3 + FRAME / SR)

    def test_short_pause_never_checked(self):
        # cautious: a 0.4 s pause in the middle gets a speculation but no check; the resume marks it stale
        audio = np.concatenate([tone(1.0), silence(0.4), tone(0.8), silence(0.3)])
        d, acts = run(self.cfg, audio)
        self.assertEqual([a[0] for a in acts], ["speculate", "resume", "speculate"])
        self.assertEqual([a[1] for a in acts], [1, 1, 2])
        self.assertTrue(d.valid(2))
        self.assertFalse(d.valid(1))

    def test_pause_without_action_has_no_resume(self):
        audio = np.concatenate([tone(1.0), silence(0.1), tone(0.5)])
        _, acts = run(self.cfg, audio)
        self.assertEqual(acts, [])

    def test_speculate_mode_never_ends(self):
        cfg = TurnConfig(mode="speculate", speculate=0.2, max_pause=1.0, no_speech=1.0)
        audio = np.concatenate([silence(2.0), tone(1.0), silence(0.3), tone(0.5), silence(4.0)])
        d, acts = run(cfg, audio)
        self.assertEqual([a[0] for a in acts], ["speculate", "resume", "speculate"])
        self.assertFalse(d.ended)
        self.assertTrue(d.valid(2))

    def test_speculation_off(self):
        cfg = TurnConfig(mode="cautious", first_check=0.5, interval=0.1, speculate=None, max_pause=3.0)
        _, acts = run(cfg, np.concatenate([tone(1.0), silence(0.7)]))
        self.assertEqual(sorted(set(a[0] for a in acts)), ["check"])

    def test_blip_is_not_speech(self):
        # 0.1 s click (< min_speech 0.25 s), then silence: no checks, end after no_speech
        audio = np.concatenate([silence(0.5), tone(0.1), silence(3.0)])
        d, acts = run(self.cfg, audio)
        self.assertEqual([a[0] for a in acts], ["end"])
        self.assertEqual(acts[0][3], "no_speech")
        self.assertAlmostEqual(acts[0][2], 3.0, delta=FRAME / SR)
        self.assertFalse(d.heard_speech)

    def test_pieces_give_same_actions(self):
        audio = np.concatenate([silence(0.2), tone(0.7), silence(0.35), tone(0.6), silence(1.6)])
        _, whole = run(self.cfg, audio)
        for step in (160, 333, 512, 4000):
            _, parts = run(self.cfg, audio, step)
            self.assertEqual(parts, whole, step)

    def test_nothing_after_end(self):
        audio = np.concatenate([tone(1.0), silence(2.0), tone(1.0), silence(2.0)])
        d, acts = run(self.cfg, audio)
        self.assertEqual(sum(1 for a in acts if a[0] == "end"), 1)

    def test_segment_window(self):
        d = TurnDetector(self.cfg, energy_vad)
        audio = np.concatenate([silence(2.0), tone(10.0), silence(1.0)])
        d.feed(audio, audio.size)
        seg = d.segment(audio.size, audio)
        self.assertEqual(seg.size, 8 * SR)  # the last 8 s
        d2 = TurnDetector(self.cfg, energy_vad)
        short = np.concatenate([silence(2.0), tone(1.0), silence(0.6)])
        d2.feed(short, short.size)
        seg2 = d2.segment(short.size, short)
        self.assertAlmostEqual(seg2.size / SR, 0.5 + 1.0 + 0.6, delta=FRAME / SR)  # 0.5 s before the first speech

    def test_hysteresis(self):
        probs = iter([0.9, 0.9, 0.4, 0.4, 0.3, 0.9] + [0.0] * 40)
        d = TurnDetector(TurnConfig(mode="cautious", min_speech=0.05, speculate=0.1), lambda f: next(probs))
        acts = d.feed(np.zeros(46 * FRAME, np.float32), 46 * FRAME)
        # 0.4 stays speech inside speech (threshold 0.5 - 0.15); 0.3 is a one-frame dip -> pause 1 without action
        self.assertEqual(d.speech_frames, 5)
        self.assertEqual([a.pause for a in acts if a.kind == "speculate"], [2])


class LiveAudioTest(unittest.TestCase):
    def pcm(self, seconds, rate=16000, width=2, channels=1, seed=1):
        rng = np.random.default_rng(seed)
        n = int(seconds * rate) * channels
        if width == 2:
            return (rng.standard_normal(n) * 3000).astype("<i2").tobytes()
        if width == 3:
            v = (rng.standard_normal(n) * 300000).astype(np.int32)
            b = v.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]
            return b.tobytes()
        raise ValueError(width)

    def same_as_buffer(self, data, rate, width, channels, step):
        live, buf = LiveAudio(30), AudioBuffer(30)
        for i in range(0, len(data), step):
            live.add(data[i:i + step], rate, width, channels)
            buf.add(data[i:i + step], rate, width, channels)
        ref = buf.finish()
        self.assertTrue(live.ok)
        self.assertEqual(live.n, ref.size)
        np.testing.assert_array_equal(live.samples, ref)

    def test_equal_to_audiobuffer(self):
        self.same_as_buffer(self.pcm(1.3), 16000, 2, 1, 320)
        self.same_as_buffer(self.pcm(1.3), 16000, 2, 1, 333)       # odd chunk sizes: partial samples carried over
        self.same_as_buffer(self.pcm(0.7, channels=2), 16000, 2, 2, 1001)
        self.same_as_buffer(self.pcm(0.7, width=3), 16000, 3, 1, 1000)

    def test_other_rate_not_live(self):
        live = LiveAudio(30)
        live.add(self.pcm(0.2), 16000, 2, 1)
        self.assertEqual(live.add(self.pcm(0.2, rate=44100), 44100, 2, 1), 0)
        self.assertFalse(live.ok)
        with self.assertRaises(AudioFormatError):
            live.add(b"\0\0", 16000, 7, 1)

    def test_full(self):
        live = LiveAudio(1.0)
        live.add(self.pcm(1.5), 16000, 2, 1)
        self.assertTrue(live.full)
        self.assertEqual(live.n, 16000)
        self.assertEqual(live.add(self.pcm(0.1), 16000, 2, 1), 0)


class VerifyTest(unittest.TestCase):
    def test_sha256sums(self):
        with tempfile.TemporaryDirectory() as d:
            m = Path(d, "m.onnx")
            m.write_bytes(b"model bytes")
            with self.assertRaises(TurnError):
                verify(str(m))  # no SHA256SUMS
            Path(d, "SHA256SUMS").write_text("%s  other.onnx\n" % ("0" * 64))
            with self.assertRaises(TurnError):
                verify(str(m))  # not listed
            Path(d, "SHA256SUMS").write_text("%s  m.onnx\n" % ("0" * 64))
            with self.assertRaises(TurnError):
                verify(str(m))  # wrong
            good = hashlib.sha256(b"model bytes").hexdigest()
            Path(d, "SHA256SUMS").write_text("%s  m.onnx\n" % good)
            self.assertEqual(verify(str(m)), good)
            with self.assertRaises(TurnError):
                verify(str(Path(d, "missing.onnx")))


class FeaturesTest(unittest.TestCase):
    def test_shape_and_values(self):
        from voice_stt.whisper_features import compute_whisper_log_mel_features
        t = np.arange(8 * SR) / SR
        x = (0.2 * np.sin(2 * np.pi * 440 * t) * (t > 4)).astype(np.float32)
        f = compute_whisper_log_mel_features(x, do_normalize=True)
        self.assertEqual((f.shape, f.dtype), ((80, 800), np.float32))
        self.assertAlmostEqual(float(f.max() - f.min()), 2.0, places=5)  # clamped at max - 8 (log10), / 4
        # the tone lives in the second half and in the mel band around 440 Hz; the silent half sits at the floor
        self.assertAlmostEqual(float(f[:, :350].max()), float(f.min()), places=6)
        self.assertEqual(int(np.argmax(f[:, 400:].mean(axis=1))), 11)
        # golden values of the vendored file (checked against transformers on 2026-11-28): catches accidental edits
        self.assertAlmostEqual(float(f.mean()), -0.2114663, places=4)
        self.assertAlmostEqual(float(f[10, 600]), 1.6497668, places=4)


MODELS = os.environ.get("STT_TURN_TEST_MODELS", "")


@unittest.skipUnless(MODELS and Path(MODELS, "SHA256SUMS").is_file(), "STT_TURN_TEST_MODELS not set")
class RealModelsTest(unittest.TestCase):
    def test_load_and_predict(self):
        from voice_stt.turn import SMART_TURN_FILE, VAD_FILE, TurnModels
        cfg = TurnConfig(mode="cautious", model=str(Path(MODELS, SMART_TURN_FILE)),
                         vad_model=str(Path(MODELS, VAD_FILE)), threads=1)
        m = TurnModels(cfg)
        st_s, vad_s = m.warm_up()
        self.assertLess(st_s, 1.0)
        p = m.predict(np.zeros(SR, np.float32))
        self.assertTrue(0.0 <= p <= 1.0)
        v = m.vad_stream()
        self.assertLess(v(np.zeros(FRAME, np.float32)), 0.2)


if __name__ == "__main__":
    unittest.main()
