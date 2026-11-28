"""Audio conversion: any PCM (rate, width, channels) -> 16 kHz mono float32.

Home Assistant always sends 16 kHz, 16 bit, mono; then it is only scaled.
Everything else (other satellites, test clients) is converted here without
extra libraries: channels averaged, sample rate converted by windowed sinc
interpolation (Kaiser window, band-limited).
"""
from __future__ import annotations

import math

import numpy as np

TARGET_RATE = 16000
MIN_RATE = 4000
MAX_RATE = 192000
MAX_CHANNELS = 16
WIDTHS = (1, 2, 3, 4)


class AudioFormatError(ValueError):
    """A format the service does not accept."""


def check_format(rate, width, channels) -> tuple[int, int, int]:
    """Checks a Wyoming audio format and returns it as a tuple of ints."""
    for name, value in (("rate", rate), ("width", width), ("channels", channels)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise AudioFormatError("%s ist keine ganze Zahl: %r" % (name, value))
    if not MIN_RATE <= rate <= MAX_RATE:
        raise AudioFormatError("rate %d ausserhalb %d..%d" % (rate, MIN_RATE, MAX_RATE))
    if width not in WIDTHS:
        raise AudioFormatError("width %d nicht in %s" % (width, WIDTHS))
    if not 1 <= channels <= MAX_CHANNELS:
        raise AudioFormatError("channels %d ausserhalb 1..%d" % (channels, MAX_CHANNELS))
    return rate, width, channels


def pcm_to_float(data: bytes, width: int, channels: int) -> np.ndarray:
    """Raw PCM (little endian) -> float32 matrix (frames, channels) in [-1, 1).

    width 1 is unsigned (as in WAV), 2/3/4 are signed.
    A partial frame at the end is dropped.
    """
    frame = width * channels
    usable = len(data) - len(data) % frame
    buf = memoryview(data)[:usable]
    if usable == 0:
        return np.zeros((0, channels), dtype=np.float32)
    if width == 1:
        x = (np.frombuffer(buf, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        x = v.astype(np.float32) / float(1 << 23)
    elif width == 4:
        x = (np.frombuffer(buf, dtype="<i4").astype(np.float64) / float(1 << 31)).astype(np.float32)
    else:
        raise AudioFormatError("width %d nicht unterstuetzt" % width)
    return x.reshape(-1, channels)


def to_mono(frames: np.ndarray) -> np.ndarray:
    """(frames, channels) -> (frames,) as the mean of the channels."""
    if frames.ndim == 1:
        return frames.astype(np.float32, copy=False)
    if frames.shape[1] == 1:
        return frames[:, 0].astype(np.float32, copy=True)
    return frames.mean(axis=1, dtype=np.float64).astype(np.float32)


PHASES = 1024  # resolution of the kernel table (fraction of an input sample)


def _kernel_table(cutoff: float, half: int, beta: float) -> np.ndarray:
    """Kaiser-windowed sinc kernels for PHASES+1 fractional shifts.

    Row p is for an output position p/PHASES after an input sample;
    column j for the neighbour at a distance of (j - half) samples.
    """
    taps = np.arange(-half, half + 1, dtype=np.float64)
    frac = np.arange(PHASES + 1, dtype=np.float64)[:, None] / PHASES
    d = taps[None, :] - frac
    u = np.clip(d / (half + 1), -1.0, 1.0)
    window = np.i0(beta * np.sqrt(1.0 - u * u)) / np.i0(beta)
    return (cutoff * np.sinc(cutoff * d) * window).astype(np.float32)


def resample(x: np.ndarray, src_rate: int, dst_rate: int = TARGET_RATE,
             zero_crossings: int = 16, rolloff: float = 0.945, beta: float = 8.0,
             block: int = 16384) -> np.ndarray:
    """Band-limited sample rate conversion of a mono signal.

    Every output value is a Kaiser-windowed sinc sum over the neighbours in
    the input. When downsampling, the cutoff lies just below the new Nyquist
    frequency (no aliasing). The kernels come from a table with 1024 phases;
    the work is done in blocks, so 60 s of audio does not need hundreds of MB
    of intermediate memory.
    """
    x = np.asarray(x, dtype=np.float32)
    if src_rate == dst_rate or x.size == 0:
        return x.copy()
    n_out = int(math.floor(x.size * dst_rate / src_rate))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    cutoff = min(1.0, dst_rate / src_rate) * rolloff
    half = int(math.ceil(zero_crossings / cutoff))  # half width in input samples
    table = _kernel_table(cutoff, half, beta)
    taps = np.arange(-half, half + 1)
    padded = np.concatenate([np.zeros(half, np.float32), x, np.zeros(half + 2, np.float32)])
    out = np.empty(n_out, dtype=np.float32)
    for start in range(0, n_out, block):
        k = np.arange(start, min(start + block, n_out), dtype=np.int64)
        num = k * src_rate                     # exact position in the input: num / dst_rate
        base = num // dst_rate
        phase = ((num - base * dst_rate) * PHASES + dst_rate // 2) // dst_rate
        vals = padded[base[:, None] + taps[None, :] + half]
        out[start:start + k.size] = np.einsum("ij,ij->i", vals, table[phase])
    return out


def convert(data: bytes, rate: int, width: int, channels: int) -> np.ndarray:
    """One PCM block in one format -> 16 kHz mono float32."""
    rate, width, channels = check_format(rate, width, channels)
    return resample(to_mono(pcm_to_float(data, width, channels)), rate, TARGET_RATE)


class AudioBuffer:
    """Collects the audio chunks of one request.

    Raw bytes are collected per format and converted only at the end
    (resampling block by block would leave edges at every chunk boundary). If
    the format changes in the middle of the stream, a new segment starts. More
    than max_seconds of audio is cut off, not buffered.
    """

    def __init__(self, max_seconds: float):
        self.max_seconds = float(max_seconds)
        self.segments: list[tuple[tuple[int, int, int], bytearray]] = []
        self.seconds = 0.0          # accepted duration
        self.dropped_seconds = 0.0  # dropped because of max_seconds
        self.chunks = 0
        self.first_format: tuple[int, int, int] | None = None

    def set_format(self, rate, width, channels) -> None:
        fmt = check_format(rate, width, channels)
        if self.first_format is None:
            self.first_format = fmt
        if not self.segments or self.segments[-1][0] != fmt:
            self.segments.append((fmt, bytearray()))

    def add(self, data: bytes, rate, width, channels) -> None:
        fmt = check_format(rate, width, channels)
        if not self.segments or self.segments[-1][0] != fmt:
            self.set_format(*fmt)
        self.chunks += 1
        bytes_per_second = fmt[0] * fmt[1] * fmt[2]
        room = self.max_seconds - self.seconds
        if room <= 0:
            self.dropped_seconds += len(data) / bytes_per_second
            return
        frame = fmt[1] * fmt[2]
        keep = min(len(data), int(room * bytes_per_second) // frame * frame)
        if keep < len(data):
            self.dropped_seconds += (len(data) - keep) / bytes_per_second
        self.segments[-1][1].extend(data[:keep])
        self.seconds += keep / bytes_per_second

    @property
    def truncated(self) -> bool:
        return self.dropped_seconds > 0

    def original(self) -> tuple[tuple[int, int, int], bytes] | None:
        """The accepted PCM as received, when it all has one format: (format, bytes); (first format, b"") when no
        audio came; None for PCM in several formats or no format at all. For the recording port (1.7.0); call it
        before finish(), which empties the buffer."""
        filled = [(fmt, bytes(buf)) for fmt, buf in self.segments if buf]
        if len(filled) == 1:
            return filled[0]
        if not filled and self.first_format is not None:
            return self.first_format, b""
        return None

    def finish(self) -> np.ndarray:
        """All segments -> one 16 kHz mono signal (float32)."""
        parts = [convert(bytes(buf), *fmt) for fmt, buf in self.segments if buf]
        self.segments = []
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32, copy=False)


class LiveAudio:
    """The audio of one Wyoming request as 16 kHz mono float32 while it arrives (end-of-turn detection, 1.6.0).

    Only for 16 kHz input (what Home Assistant always sends): width and channels convert sample by sample, so
    chunk-wise conversion gives exactly what AudioBuffer.finish() gives at the end (a partial frame is carried
    over to the next chunk). Another rate would need resampling across chunk edges; then `ok` turns False and
    the request ends the old way (audio-stop, AudioBuffer). Stops taking audio after max_seconds (`full`).
    The array only grows: data[:n] never changes later, so views of it can be handed to other threads.
    """

    def __init__(self, max_seconds: float):
        self.data = np.zeros(max(1, int(max_seconds * TARGET_RATE)), dtype=np.float32)
        self.n = 0
        self.ok = True
        self._rest = b""
        self._fmt: tuple[int, int, int] | None = None

    @property
    def full(self) -> bool:
        return self.n >= self.data.size

    @property
    def samples(self) -> np.ndarray:
        return self.data[:self.n]

    def add(self, data: bytes, rate, width, channels) -> int:
        """Append one chunk; returns the number of new samples (0 once full or not live any more)."""
        fmt = check_format(rate, width, channels)
        if not self.ok:
            return 0
        if fmt[0] != TARGET_RATE:
            self.ok = False
            return 0
        if fmt != self._fmt:
            self._fmt, self._rest = fmt, b""
        buf = self._rest + bytes(data)
        frame = fmt[1] * fmt[2]
        usable = len(buf) - len(buf) % frame
        self._rest = buf[usable:]
        x = to_mono(pcm_to_float(buf[:usable], fmt[1], fmt[2]))
        k = min(x.size, self.data.size - self.n)
        if k > 0:
            self.data[self.n:self.n + k] = x[:k]
            self.n += k
        return max(k, 0)
