"""Unit tests of the audio conversion (without a model): python -m unittest discover -s tests"""
import struct
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_stt.audio import (  # noqa: E402
    AudioBuffer, AudioFormatError, check_format, convert, pcm_to_float, resample, to_mono,
)


def sine(freq, rate, seconds, amp=0.5):
    t = np.arange(int(rate * seconds)) / rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def peak_freq(x, rate):
    spec = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    return np.fft.rfftfreq(x.size, 1 / rate)[int(spec.argmax())]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def int16_bytes(x):
    return (np.clip(x, -1, 1 - 1 / 32768) * 32768).astype("<i2").tobytes()


class FormatTest(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(check_format(16000, 2, 1), (16000, 2, 1))
        self.assertEqual(check_format(48000, 4, 2), (48000, 4, 2))

    def test_invalid(self):
        for args in [(0, 2, 1), (16000, 5, 1), (16000, 0, 1), (16000, 2, 0), (16000, 2, 99),
                     (1_000_000, 2, 1), ("16000", 2, 1), (16000.0, 2, 1), (None, 2, 1), (True, 2, 1)]:
            with self.assertRaises(AudioFormatError, msg=str(args)):
                check_format(*args)


class PcmTest(unittest.TestCase):
    def test_int16(self):
        data = struct.pack("<4h", 0, 16384, -32768, 32767)
        x = pcm_to_float(data, 2, 1)[:, 0]
        np.testing.assert_allclose(x, [0, 0.5, -1, 32767 / 32768], atol=1e-7)

    def test_uint8(self):
        x = pcm_to_float(bytes([128, 0, 255, 192]), 1, 1)[:, 0]
        np.testing.assert_allclose(x, [0, -1, 127 / 128, 0.5], atol=1e-7)

    def test_int24(self):
        def s24(v):
            return (v & 0xFFFFFF).to_bytes(3, "little")
        data = s24(0) + s24(-1) + s24(0x7FFFFF) + s24(-0x800000) + s24(0x400000)
        x = pcm_to_float(data, 3, 1)[:, 0]
        np.testing.assert_allclose(x, [0, -1 / 2**23, (2**23 - 1) / 2**23, -1, 0.5], atol=1e-7)

    def test_int32(self):
        data = struct.pack("<3i", 0, -2**31, 2**30)
        x = pcm_to_float(data, 4, 1)[:, 0]
        np.testing.assert_allclose(x, [0, -1, 0.5], atol=1e-7)

    def test_partial_frame_dropped(self):
        data = struct.pack("<3h", 1000, 2000, 3000)  # 1.5 stereo frames
        self.assertEqual(pcm_to_float(data, 2, 2).shape, (1, 2))
        self.assertEqual(pcm_to_float(b"\x01", 2, 1).shape, (0, 1))

    def test_stereo_to_mono(self):
        data = struct.pack("<4h", 32767, -32768, 16384, 16384)
        m = to_mono(pcm_to_float(data, 2, 2))
        np.testing.assert_allclose(m, [-0.5 / 32768, 0.5], atol=1e-6)


class ResampleTest(unittest.TestCase):
    def check_tone(self, src, freq=1000.0):
        x = sine(freq, src, 1.0)
        y = resample(x, src, 16000)
        self.assertEqual(y.size, 16000)
        self.assertEqual(y.dtype, np.float32)
        mid = y[1000:-1000]  # edges excluded
        self.assertAlmostEqual(peak_freq(mid, 16000), freq, delta=3)
        self.assertAlmostEqual(rms(mid), 0.5 / np.sqrt(2), delta=0.01)

    def test_common_rates(self):
        for src in (8000, 11025, 22050, 24000, 32000, 44100, 48000, 96000):
            with self.subTest(src=src):
                self.check_tone(src)

    def test_identity(self):
        x = sine(440, 16000, 0.5)
        np.testing.assert_array_equal(resample(x, 16000, 16000), x)

    def test_no_alias(self):
        # 12 kHz at 48 kHz lies above the new Nyquist limit (8 kHz) and must
        # disappear instead of coming back as a 4 kHz tone.
        y = resample(sine(12000, 48000, 1.0), 48000, 16000)
        self.assertLess(rms(y[1000:-1000]), 0.005)

    def test_lengths(self):
        self.assertEqual(resample(np.zeros(44100, np.float32), 44100).size, 16000)
        self.assertEqual(resample(np.zeros(3, np.float32), 48000).size, 1)
        self.assertEqual(resample(np.zeros(2, np.float32), 48000).size, 0)
        self.assertEqual(resample(np.zeros(0, np.float32), 8000).size, 0)

    def test_long_input_fast_enough(self):
        import time
        x = np.random.default_rng(0).standard_normal(48000 * 60).astype(np.float32) * 0.1
        t0 = time.perf_counter()
        y = resample(x, 48000)
        self.assertEqual(y.size, 16000 * 60)
        self.assertLess(time.perf_counter() - t0, 10.0)


class ConvertTest(unittest.TestCase):
    def test_ha_format_is_scaling_only(self):
        x = sine(300, 16000, 0.5)
        y = convert(int16_bytes(x), 16000, 2, 1)
        np.testing.assert_allclose(y, x, atol=1 / 32768 + 1e-6)

    def test_stereo_44k_24bit(self):
        x = sine(1000, 44100, 1.0)
        v = np.round(x * (2**23 - 1)).astype(np.int32)
        b = np.stack([v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8)
        stereo = np.repeat(b[:, None, :], 2, axis=1).tobytes()  # L = R
        y = convert(stereo, 44100, 3, 2)
        self.assertEqual(y.size, 16000)
        self.assertAlmostEqual(peak_freq(y[1000:-1000], 16000), 1000, delta=3)


class BufferTest(unittest.TestCase):
    def test_collect_and_finish(self):
        buf = AudioBuffer(max_seconds=60)
        buf.set_format(16000, 2, 1)
        data = int16_bytes(sine(500, 16000, 1.0))
        for i in range(0, len(data), 2048):
            buf.add(data[i:i + 2048], 16000, 2, 1)
        self.assertAlmostEqual(buf.seconds, 1.0)
        self.assertFalse(buf.truncated)
        self.assertEqual(buf.finish().size, 16000)

    def test_truncate(self):
        buf = AudioBuffer(max_seconds=2)
        chunk = bytes(32000)  # 1 s at 16 kHz/16 bit
        for _ in range(5):
            buf.add(chunk, 16000, 2, 1)
        self.assertTrue(buf.truncated)
        self.assertAlmostEqual(buf.dropped_seconds, 3.0)
        self.assertEqual(buf.finish().size, 32000)

    def test_format_change_mid_stream(self):
        buf = AudioBuffer(max_seconds=60)
        buf.add(int16_bytes(sine(500, 16000, 0.5)), 16000, 2, 1)
        buf.add(int16_bytes(np.repeat(sine(500, 48000, 0.5), 2)), 48000, 2, 2)
        self.assertEqual(buf.first_format, (16000, 2, 1))
        self.assertEqual(buf.finish().size, 16000)

    def test_empty(self):
        self.assertEqual(AudioBuffer(60).finish().size, 0)

    def test_bad_format(self):
        with self.assertRaises(AudioFormatError):
            AudioBuffer(60).add(b"\0\0", 16000, 7, 1)


if __name__ == "__main__":
    unittest.main()
