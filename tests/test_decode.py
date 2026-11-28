"""Unit tests for decoding uploaded audio files (voice_stt.decode), without the model.

python -m unittest discover -s tests      (needs numpy and soundfile)
"""
import io
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_stt.audio import AudioFormatError, convert  # noqa: E402
from voice_stt.decode import TooLong, decode, sniff  # noqa: E402


def tone(seconds, rate=16000, channels=1, freq=440.0):
    t = np.arange(int(seconds * rate)) / rate
    x = 0.3 * np.sin(2 * np.pi * freq * t)
    return np.repeat(x[:, None], channels, axis=1).astype(np.float32)


def encode(data, rate, fmt, subtype=None):
    buf = io.BytesIO()
    sf.write(buf, data, rate, format=fmt, subtype=subtype)
    return buf.getvalue()


class DecodeTest(unittest.TestCase):
    def test_wav16_same_samples_as_wyoming_path(self):
        x = tone(1.0)
        pcm = (x[:, 0] * 32767).astype("<i2")
        wav = encode(pcm, 16000, "WAV", "PCM_16")
        samples, duration, desc = decode(wav, 30)
        expected = convert(pcm.tobytes(), 16000, 2, 1)  # what the Wyoming path computes
        np.testing.assert_array_equal(samples, expected)
        self.assertEqual(samples.dtype, np.float32)
        self.assertAlmostEqual(duration, 1.0)
        self.assertEqual(desc, "WAV/PCM_16 16000/1")

    def test_other_wav_variants(self):
        for subtype, rate, channels in (("PCM_24", 48000, 2), ("FLOAT", 44100, 1), ("PCM_U8", 8000, 1),
                                        ("PCM_32", 22050, 2)):
            with self.subTest(subtype=subtype):
                wav = encode(tone(1.5, rate, channels), rate, "WAV", subtype)
                samples, duration, _ = decode(wav, 30)
                self.assertEqual(samples.size, 24000)
                self.assertAlmostEqual(duration, 1.5, places=3)

    def test_wavex_rf64(self):
        for fmt in ("WAVEX", "RF64"):
            with self.subTest(fmt=fmt):
                samples, _, desc = decode(encode(tone(1.0, 16000, 2), 16000, fmt, "PCM_16"), 30)
                self.assertEqual(samples.size, 16000)

    def test_compressed_formats(self):
        x = tone(2.0, 48000)
        cases = [("FLAC", "PCM_16", "FLAC"), ("OGG", "VORBIS", "OGG"), ("OGG", "OPUS", "OGG"),
                 ("MP3", "MPEG_LAYER_III", "MP3")]
        for fmt, subtype, kind in cases:
            with self.subTest(fmt=fmt, subtype=subtype):
                data = encode(x, 48000, fmt, subtype)
                self.assertEqual(sniff(data), kind)
                samples, duration, desc = decode(data, 30)
                self.assertTrue(desc.startswith(kind))
                self.assertAlmostEqual(samples.size / 16000, 2.0, delta=0.1)  # codecs add padding
                # the tone survives: correlation with the original (resampled to 16 kHz) is high
                ref = convert((x[:, 0] * 32767).astype("<i2").tobytes(), 48000, 2, 1)
                n = min(ref.size, samples.size) - 4000
                lag = max(range(0, 2000, 1), key=lambda k: float(np.dot(ref[2000:2000 + n - k],
                                                                     samples[2000 + k:2000 + n])))
                c = np.corrcoef(ref[2000:2000 + n - lag], samples[2000 + lag:2000 + n])[0, 1]
                self.assertGreater(c, 0.9)

    def test_too_long_rejected(self):
        with self.assertRaises(TooLong):
            decode(encode(tone(3.0), 16000, "WAV", "PCM_16"), 2.5)
        with self.assertRaises(TooLong):
            decode(encode(tone(3.0, 48000), 48000, "MP3", "MPEG_LAYER_III"), 2.0)
        samples, _, _ = decode(encode(tone(2.5), 16000, "WAV", "PCM_16"), 2.5)  # exactly the limit is fine
        self.assertEqual(samples.size, 40000)

    def test_rejected_inputs(self):
        wav = encode(tone(1.0), 16000, "WAV", "PCM_16")
        for data in (b"", b"hello world, not audio", wav[:30], b"RIFF\0\0\0\0WAVEjunkjunkjunk",
                     encode(tone(1.0), 16000, "AIFF", "PCM_16"), encode(tone(1.0), 16000, "AU", "PCM_16"),
                     b"fLaC" + bytes(100), b"OggS" + bytes(100)):
            with self.subTest(head=data[:12]):
                with self.assertRaises(AudioFormatError):
                    decode(data, 30)

    def test_sniff(self):
        self.assertIsNone(sniff(b"\xff\x00"))       # sync without layer
        self.assertEqual(sniff(b"\xff\xfb\x90\x00"), "MP3")
        self.assertEqual(sniff(b"ID3\x04"), "MP3")
        self.assertIsNone(sniff(b"FORM\0\0\0\0AIFF"))


if __name__ == "__main__":
    unittest.main()
