"""Decode an uploaded audio file to 16 kHz mono float32 (for the HTTP endpoint).

Accepted containers: WAV (also WAVE_FORMAT_EXTENSIBLE, RF64), FLAC, Ogg (Vorbis, Opus) and MP3. The
container is recognised from the first bytes, never from the file name or the content type, and only these
four are handed to libsndfile (soundfile 0.14.0 bundles libsndfile 1.2.2) - its many other parsers stay
out of reach of uploaded data.

Decoding stops after max_seconds: a small compressed file cannot expand into minutes of samples in memory.
Integer PCM is scaled exactly like the Wyoming path (audio.pcm_to_float: 16 bit / 32768), and the same
resampler is used, so the same WAV gives the same samples either way.
"""
from __future__ import annotations

import io

import numpy as np

from .audio import MAX_CHANNELS, MAX_RATE, MIN_RATE, TARGET_RATE, AudioFormatError, resample, to_mono

# sniffed container -> libsndfile formats allowed for it
FORMATS = {"WAV": ("WAV", "WAVEX", "RF64"), "FLAC": ("FLAC",), "OGG": ("OGG",), "MP3": ("MP3",)}
# libsndfile reports this frame count when it cannot tell the length (e.g. some MP3 streams)
UNKNOWN_FRAMES = 2**63 - 1


class TooLong(AudioFormatError):
    """The recording is longer than max_seconds."""

    def __init__(self, seconds: float | None, limit: float):
        self.seconds = seconds
        self.limit = limit
        what = "%.1f s" % seconds if seconds is not None else "more than %.0f s" % limit
        super().__init__("audio is %s long, at most %.0f s allowed" % (what, limit))


def sniff(data: bytes) -> str | None:
    """Container from the first bytes: WAV, FLAC, OGG, MP3 or None."""
    head = data[:12]
    if len(head) >= 12 and head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        return "WAV"
    if head[:4] == b"fLaC":
        return "FLAC"
    if head[:4] == b"OggS":
        return "OGG"
    if head[:3] == b"ID3":
        return "MP3"
    if len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE6) in (0xE2, 0xE4, 0xE6):
        # MPEG audio frame sync (11 bits) with layer I/II/III; libsndfile decides the rest
        return "MP3"
    return None


def decode(data: bytes, max_seconds: float) -> tuple[np.ndarray, float, str]:
    """Audio file -> (16 kHz mono float32, duration in seconds, "WAV/PCM_16 44100/2" for the log).

    Raises AudioFormatError (unknown or damaged file, unusable rate or channel count) or TooLong.
    """
    import soundfile as sf

    if not data:
        raise AudioFormatError("empty file")
    kind = sniff(data)
    if kind is None:
        raise AudioFormatError("unsupported audio format (accepted: WAV, FLAC, OGG Vorbis/Opus, MP3)")
    try:
        f = sf.SoundFile(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001 - libsndfile raises LibsndfileError, RuntimeError, TypeError ...
        raise AudioFormatError("%s file could not be read (damaged?)" % kind) from e
    with f:
        if f.format not in FORMATS[kind]:
            raise AudioFormatError("unsupported audio format %s" % f.format)
        rate, channels = int(f.samplerate), int(f.channels)
        if not MIN_RATE <= rate <= MAX_RATE:
            raise AudioFormatError("sample rate %d outside %d..%d" % (rate, MIN_RATE, MAX_RATE))
        if not 1 <= channels <= MAX_CHANNELS:
            raise AudioFormatError("%d channels, at most %d" % (channels, MAX_CHANNELS))
        limit = int(max_seconds * rate)
        known = 0 < f.frames < UNKNOWN_FRAMES
        if known and f.frames > limit:
            raise TooLong(f.frames / rate, max_seconds)
        desc = "%s/%s %d/%d" % (f.format, f.subtype, rate, channels)
        try:
            frames = f.read(frames=limit + 1, dtype="float32", always_2d=True)
        except Exception as e:  # noqa: BLE001
            raise AudioFormatError("%s file could not be decoded (damaged?)" % kind) from e
    if frames.shape[0] > limit:
        raise TooLong(None, max_seconds)
    duration = frames.shape[0] / rate
    samples = resample(to_mono(frames), rate, TARGET_RATE)
    return np.ascontiguousarray(samples, dtype=np.float32), duration, desc
