"""End of turn for the Wyoming server (since 1.6.0): decide while the person speaks whether the command is finished.

A light VAD (Silero VAD v6.2, ONNX, MIT) marks speech in frames of 32 ms. Once the speaker has said at least
`min_speech` and then been silent for `first_check` seconds, Smart Turn v3.2 (Pipecat, ONNX, BSD-2-Clause) looks at
the turn so far and gives the probability that it is complete; while the silence lasts it looks again every
`interval`. At P >= `threshold` the server sends the transcript at once instead of waiting for Home Assistant's own
VAD (audio-stop), which stays the upper bound. Measured on real recordings (2026-11-28): a finished command
reaches P >= 0.8 within 0.2-0.3 s of silence, but Smart Turn also rates a silent thinking pause in the middle of a
sentence as finished (P median 0.98 in 12 real takes with such pauses): "cautious" (first check 0.5 s) cut 10 of 12,
"fast" (0.3 s) 11 of 12, HA's own VAD "relaxed" (1.25 s) none. Only pauses filled with "äh" are protected.
Therefore the default is "off", and an early end needs a later semantic guard (server.TurnGuard) to be safe.

Modes (STT_END_OF_TURN):
  off        plain Wyoming: the transcript follows HA's audio-stop; no models loaded
  speculate  VAD only: at a pause the transcription starts already; HA's audio-stop still ends the turn, the
             transcript is then ready at once if nobody spoke since (saves the Parakeet time, never cuts)
  cautious   speculate + Smart Turn: early end after 0.5 s of silence at P >= threshold
  fast       the same with the first check after 0.3 s

Everything in TurnDetector works in audio time (sample indices), never with a clock: deterministic and testable
with synthetic audio and a fake VAD. The models are loaded only when STT_END_OF_TURN is not "off".
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

log = logging.getLogger("voice_stt.turn")

RATE = 16000
FRAME = 512                 # Silero VAD at 16 kHz: 512 samples = 32 ms per call
CONTEXT = 64                # Silero v5/v6: the last 64 samples of the previous frame go in front
WINDOW = 8 * RATE           # Smart Turn sees the last 8 s of the turn
NEG_OFFSET = 0.15           # hysteresis like Silero's VADIterator: inside speech, silence only below threshold - 0.15

# mode -> seconds of silence before the first check (None: no Smart Turn, never an early end)
MODES = {"off": None, "speculate": None, "cautious": 0.5, "fast": 0.3}
MODE_NAMES = {"off": "aus", "speculate": "von HA, vorausgerechnet", "cautious": "vorsichtig",
              "fast": "schnell"}  # shown in HA (German)

SMART_TURN_FILE = "smart-turn-v3.2-cpu.onnx"
VAD_FILE = "silero_vad-v6.2.onnx"


class TurnError(RuntimeError):
    """The end-of-turn models are not usable - the service does not start (STT_END_OF_TURN=off is the way back)."""


def _float(env, name: str, default: float, lo: float, hi: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as e:
        raise ValueError("%s=%r is not a number" % (name, raw)) from e
    if not lo <= value <= hi:
        raise ValueError("%s=%s outside %g..%g" % (name, raw, lo, hi))
    return value


@dataclass
class TurnConfig:
    mode: str = "off"
    threshold: float = 0.8        # P(complete) needed for an early end
    first_check: float = 0.5      # seconds of silence before the first check (from the mode)
    interval: float = 0.1         # then again every this many seconds while the silence lasts
    speculate: float | None = 0.2  # start transcribing after this much silence (None = only once the turn is complete)
    max_pause: float = 3.0        # silence after speech that ends the turn anyway (for clients without their own VAD)
    no_speech: float = 8.0        # no speech at all by then -> end (Parakeet decides what was said)
    min_speech: float = 0.25      # speech needed before any check (a click or the listening tone is not a turn)
    vad_threshold: float = 0.5
    pre_speech: float = 0.5       # Smart Turn gets the turn from this long before the first speech (as Pipecat)
    threads: int = 2              # onnxruntime threads for Smart Turn (2 CPUs in the container)
    model: str = "/turn/" + SMART_TURN_FILE
    vad_model: str = "/turn/" + VAD_FILE

    @property
    def enabled(self) -> bool:
        """VAD and live audio on (every mode but off)."""
        return self.mode != "off"

    @property
    def early(self) -> bool:
        """Smart Turn may end the turn before audio-stop (cautious, fast)."""
        return MODES.get(self.mode) is not None

    @classmethod
    def from_env(cls, env=None) -> "TurnConfig":
        env = os.environ if env is None else env
        mode = (env.get("STT_END_OF_TURN") or "off").strip().lower()
        if mode in ("false", "0", "no", "none"):  # a bare `off` in YAML 1.1 arrives as false
            mode = "off"
        if mode not in MODES:
            raise ValueError("STT_END_OF_TURN=%r unknown, allowed: %s" % (mode, ", ".join(MODES)))
        first = MODES[mode] if MODES[mode] is not None else 0.5
        spec_raw = (env.get("STT_TURN_SPECULATE_SECONDS") or "").strip().lower()
        cfg = cls(
            mode=mode,
            threshold=_float(env, "STT_TURN_THRESHOLD", 0.8, 0.01, 1.0),
            first_check=_float(env, "STT_TURN_FIRST_CHECK_SECONDS", first, 0.05, 5.0),
            interval=_float(env, "STT_TURN_INTERVAL_SECONDS", 0.1, 0.03, 5.0),
            speculate=None if spec_raw in ("off", "none", "-1") else
            _float(env, "STT_TURN_SPECULATE_SECONDS", 0.2, 0.0, 5.0),
            max_pause=_float(env, "STT_TURN_MAX_PAUSE_SECONDS", 3.0, 0.1, 30.0),
            no_speech=_float(env, "STT_TURN_NO_SPEECH_SECONDS", 8.0, 0.5, 60.0),
            min_speech=_float(env, "STT_TURN_MIN_SPEECH_SECONDS", 0.25, 0.0, 5.0),
            vad_threshold=_float(env, "STT_TURN_VAD_THRESHOLD", 0.5, 0.05, 0.95),
            threads=int(_float(env, "STT_TURN_THREADS", 2, 1, 16)),
            model=(env.get("STT_TURN_MODEL") or "/turn/" + SMART_TURN_FILE).strip(),
            vad_model=(env.get("STT_TURN_VAD_MODEL") or "/turn/" + VAD_FILE).strip(),
        )
        if cfg.mode == "speculate" and cfg.speculate is None:
            raise ValueError("STT_END_OF_TURN=speculate needs STT_TURN_SPECULATE_SECONDS")
        if cfg.early and cfg.max_pause < cfg.first_check:
            raise ValueError("STT_TURN_MAX_PAUSE_SECONDS (%g) is shorter than the first check (%g)" % (
                cfg.max_pause, cfg.first_check))
        return cfg

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        if not self.early:
            return "%s (VAD only, speculate %.2f s, audio-stop ends the turn)" % (self.mode, self.speculate)
        return "%s (first check %.2f s, every %.2f s, threshold %.2f, speculate %s, max pause %.1f s)" % (
            self.mode, self.first_check, self.interval, self.threshold,
            "off" if self.speculate is None else "%.2f s" % self.speculate, self.max_pause)


# --------------------------------------------------------------------------------------------------- detector


@dataclass
class Action:
    """What the detector wants the server to do. `end` is a sample index: the audio up to there."""
    kind: str          # "speculate" | "check" | "resume" | "end"
    pause: int         # number of the pause it belongs to (resume: the pause that just ended)
    end: int
    reason: str = ""   # for "end": "pause" | "no_speech"


class TurnDetector:
    """Speech and pauses of one request, frame by frame, in audio time.

    feed() takes the whole audio so far (a growing float32 array) and returns the actions for the new frames:
      speculate  silence reached `speculate`: transcribing now saves time if the turn turns out complete
      check      silence reached `first_check`, then every `interval`: ask Smart Turn about audio[:end]
      resume     speech again after a pause in which something was started: those results are stale
      end        `max_pause` of silence after speech, or no speech within `no_speech`
    check and end come only in the modes with an early end (cautious, fast).
    A result for pause k is still valid only while valid(k) is true (no speech since).
    """

    def __init__(self, cfg: TurnConfig, vad: Callable[[np.ndarray], float]):
        self.cfg = cfg
        self.vad = vad
        self.pos = 0                    # next unprocessed sample (multiple of FRAME)
        self.in_speech = False
        self.speech_frames = 0
        self.first_speech: int | None = None
        self.last_speech_end = 0
        self.pause = 0                  # number of the current/last pause
        self.in_pause = False
        self.ended = False
        self._spec_done = False
        self._acted = False
        self._next_check = 0
        self._min_speech_frames = int(np.ceil(cfg.min_speech * RATE / FRAME))

    @property
    def heard_speech(self) -> bool:
        return self.speech_frames >= max(1, self._min_speech_frames)

    def valid(self, pause: int) -> bool:
        return self.in_pause and self.pause == pause

    def silence_at(self, end: int) -> float:
        """Seconds of silence between the last speech frame and sample `end`."""
        return max(0, end - self.last_speech_end) / RATE

    def segment(self, end: int, audio: np.ndarray) -> np.ndarray:
        """The audio Smart Turn sees for a check up to `end`: from pre_speech before the first speech, last 8 s."""
        start = 0 if self.first_speech is None else max(0, self.first_speech - int(self.cfg.pre_speech * RATE))
        start = max(start, end - WINDOW)
        return audio[start:end]

    def feed(self, audio: np.ndarray, n: int) -> list[Action]:
        cfg = self.cfg
        out: list[Action] = []
        while not self.ended and self.pos + FRAME <= n:
            i = self.pos
            p = self.vad(audio[i:i + FRAME])
            self.pos = i + FRAME
            speech = p >= (cfg.vad_threshold - NEG_OFFSET if self.in_speech else cfg.vad_threshold)
            if speech:
                if self.in_pause and self._acted:
                    out.append(Action("resume", self.pause, i))
                self.in_speech = True
                self.in_pause = False
                self.speech_frames += 1
                self.last_speech_end = self.pos
                if self.first_speech is None:
                    self.first_speech = i
                continue
            self.in_speech = False
            if not self.heard_speech:
                if cfg.early and self.pos >= cfg.no_speech * RATE:
                    out.append(Action("end", self.pause, self.pos, "no_speech"))
                    self.ended = True
                continue
            if not self.in_pause:
                self.in_pause = True
                self.pause += 1
                self._spec_done = False
                self._acted = False
                self._next_check = self.last_speech_end + int(round(cfg.first_check * RATE))
            silence = self.pos - self.last_speech_end
            if cfg.speculate is not None and not self._spec_done and silence >= cfg.speculate * RATE:
                self._spec_done = self._acted = True
                out.append(Action("speculate", self.pause, self.pos))
            if not cfg.early:
                continue
            if self.pos >= self._next_check:
                self._acted = True
                out.append(Action("check", self.pause, self.pos))
                step = max(1, int(round(cfg.interval * RATE)))
                while self._next_check <= self.pos:
                    self._next_check += step
            if silence >= cfg.max_pause * RATE:
                out.append(Action("end", self.pause, self.pos, "pause"))
                self.ended = True
        return out


class SpeechWatch:
    """Recording port (1.7.0): has anyone spoken yet? Silero sees the take frame by frame in audio time until the
    first speech frame (one frame at or above the threshold is enough: a take with any speech is never cut); after
    that it does nothing. feed() answers True once `limit_s` seconds of audio passed without a speech frame."""

    def __init__(self, vad: Callable[[np.ndarray], float], threshold: float, limit_s: float):
        self.vad = vad
        self.threshold = threshold
        self.limit = int(round(limit_s * RATE))
        self.pos = 0          # next unprocessed sample (multiple of FRAME)
        self.heard = False

    def feed(self, audio: np.ndarray, n: int) -> bool:
        while not self.heard and self.pos + FRAME <= n:
            p = self.vad(audio[self.pos:self.pos + FRAME])
            self.pos += FRAME
            if p >= self.threshold:
                self.heard = True
            elif self.pos >= self.limit:
                return True
        return False


# ----------------------------------------------------------------------------------------------------- models


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: str) -> str:
    """The file must be listed with its sha256 in SHA256SUMS next to it (a half download never loads)."""
    p = Path(path)
    if not p.is_file():
        raise TurnError("no model at %s" % p)
    sums = p.parent / "SHA256SUMS"
    try:
        lines = sums.read_text().splitlines()
    except OSError as e:
        raise TurnError("%s not readable (%s): every model needs its sha256 there" % (sums, e)) from e
    want = None
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == p.name:
            want = parts[0].lower()
    if want is None:
        raise TurnError("%s is not listed in %s" % (p.name, sums))
    have = _sha256(p)
    if have != want:
        raise TurnError("sha256 of %s is %s, SHA256SUMS says %s" % (p, have[:12], want[:12]))
    return have


class SileroStream:
    """Silero VAD state for one request (the ONNX session is shared, the state is not)."""

    def __init__(self, session):
        self.session = session
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, CONTEXT), dtype=np.float32)
        self.sr = np.array(RATE, dtype=np.int64)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self.context, np.asarray(frame, dtype=np.float32).reshape(1, FRAME)], axis=1)
        out, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": self.sr})
        self.context = x[:, -CONTEXT:]
        return float(out[0, 0])


class TurnModels:
    """Smart Turn and Silero VAD on onnxruntime (CPU). One instance for the whole process."""

    def __init__(self, cfg: TurnConfig):
        try:
            import onnxruntime as ort
        except ImportError as e:  # pragma: no cover - the image has it
            raise TurnError("onnxruntime not installed: %s" % e) from e
        from .whisper_features import compute_whisper_log_mel_features

        self._features = compute_whisper_log_mel_features
        self.cfg = cfg
        self.sha = {cfg.vad_model: verify(cfg.vad_model)}
        self.smart_turn = None  # only for the modes with an early end
        if cfg.early:
            self.sha[cfg.model] = verify(cfg.model)
        try:
            if cfg.early:
                so = ort.SessionOptions()
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.inter_op_num_threads = 1
                so.intra_op_num_threads = cfg.threads
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.smart_turn = ort.InferenceSession(cfg.model, sess_options=so,
                                                       providers=["CPUExecutionProvider"])
            vo = ort.SessionOptions()
            vo.inter_op_num_threads = 1
            vo.intra_op_num_threads = 1
            self.vad = ort.InferenceSession(cfg.vad_model, sess_options=vo, providers=["CPUExecutionProvider"])
        except Exception as e:  # noqa: BLE001 - onnxruntime raises its own types
            raise TurnError("loading the end-of-turn models failed: %s: %s" % (type(e).__name__, e)) from e
        names = [i.name for i in self.smart_turn.get_inputs()] if self.smart_turn else ["input_features"]
        if names != ["input_features"]:
            raise TurnError("%s is not Smart Turn v3 (inputs %s)" % (cfg.model, names))
        if [i.name for i in self.vad.get_inputs()] != ["input", "state", "sr"]:
            raise TurnError("%s is not Silero VAD v5/v6" % cfg.vad_model)

    def vad_stream(self) -> SileroStream:
        return SileroStream(self.vad)

    def predict(self, audio: np.ndarray) -> float:
        """P(turn complete) for 16 kHz mono float32 (the turn so far): last 8 s, zeros in front to 8 s, Whisper
        log-mel 80 x 800 normalised over the 8 s buffer (pipecat-ai/smart-turn inference.py)."""
        a = np.asarray(audio, dtype=np.float32)
        if a.size > WINDOW:
            a = a[-WINDOW:]
        elif a.size < WINDOW:
            a = np.pad(a, (WINDOW - a.size, 0))
        feats = self._features(a, do_normalize=True)[None]
        return float(self.smart_turn.run(None, {"input_features": feats})[0][0, 0])

    def warm_up(self) -> tuple[float, float]:
        """First runs allocate; returns (Smart Turn seconds or 0, VAD seconds per frame) of a warm second run."""
        rng = np.random.default_rng(7)
        x = (0.05 * rng.standard_normal(3 * RATE)).astype(np.float32)
        t0 = t1 = time.perf_counter()
        if self.smart_turn is not None:
            self.predict(x)
            t0 = time.perf_counter()
            self.predict(x)
            t1 = time.perf_counter()
        v = self.vad_stream()
        for k in range(0, 20 * FRAME, FRAME):
            v(x[k:k + FRAME])
        t2 = time.perf_counter()
        return t1 - t0, (t2 - t1) / 20
