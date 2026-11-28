"""Recordings of the recording path (since 1.5.0): HTTP POST /record/v1/audio/transcriptions and, since 1.7.0, the
Wyoming recording port (STT_RECORD_PORT, server.py).

Only these record; /v1/audio/transcriptions and the plain Wyoming port never do. The recording path exists only while
STT_RECORD_DIR names a writable directory: unset, missing or not writable -> HTTP answers 404 and the recording port
refuses every request (error stt-record-off), nothing is stored anywhere else. Both answer exactly like their plain
counterpart and also store the audio:

  <STT_RECORD_DIR>/<YYYY-MM-DD, UTC>/<request id>.wav    the audio as received: an uploaded WAV byte for byte, Wyoming's
                                                         PCM in a WAV of its own format; else (other containers, PCM in
                                                         several formats) the decoded 16 kHz mono audio as 16-bit WAV
  <STT_RECORD_DIR>/<YYYY-MM-DD, UTC>/<request id>.json   sidecar: times (UTC), request id, duration, transcript (null
                                                         after a failed recognition), model revision, via (http or
                                                         wyoming, 1.7.0), ...

Home Assistant's PCM (16 kHz, 16 bit, mono) gives the same WAV either way: an HTTP client that uploads it in a plain
44-byte WAV header and the recording port, which writes the same header with the standard library.

Files are 0640 and folders 2750 (setgid): the service's user writes, the folder's group reads (for example an
admin group: create the folder with that group, the setgid bit keeps it on new day folders); the WAV is written first, the sidecar last
(a WAV without a sidecar is an interrupted write), both through a temporary file and a rename. A recording that
cannot be stored fails the request (HTTP 500 record_failed, Wyoming error stt-record-failed) instead of answering
without it.

Retention: day folders older than STT_RECORD_KEEP_DAYS days (default 180, 1 to 3650; an invalid value switches the
recording path off) are deleted at the start and then at most once an hour after a recording. Only files this module
writes are deleted, a folder only once it is empty.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import threading
import time
import wave
from datetime import datetime, timedelta, timezone

import numpy as np

log = logging.getLogger("voice_stt")

DEFAULT_KEEP_DAYS = 180
MAX_KEEP_DAYS = 3650
PRUNE_EVERY_S = 3600.0
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
OWN_FILE_RE = re.compile(r"^\d{8}T\d{6}\.\d{3}Z-\d+\.(wav|json)(\.tmp)?$")


def utc_iso(t: float) -> str:
    """Unix time -> 2026-11-26T19:30:12.345Z"""
    d = datetime.fromtimestamp(t, tz=timezone.utc)
    return d.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (d.microsecond // 1000)


def request_id(t: float, rid: int) -> str:
    """Unix time of the request and the service's counter -> 20261126T193012.345Z-17 (unique: the counter starts
    again after a restart, the millisecond time does not repeat)."""
    d = datetime.fromtimestamp(t, tz=timezone.utc)
    return d.strftime("%Y%m%dT%H%M%S.") + "%03dZ-%d" % (d.microsecond // 1000, rid)


def parse_keep_days(raw: str | None) -> int | None:
    """STT_RECORD_KEEP_DAYS -> days, None when invalid (empty = the default)."""
    if raw is None or not str(raw).strip():
        return DEFAULT_KEEP_DAYS
    try:
        days = int(str(raw).strip())
    except ValueError:
        return None
    return days if 1 <= days <= MAX_KEEP_DAYS else None


def pcm_wav(pcm: bytes, rate: int, width: int, channels: int) -> bytes:
    """Raw little-endian PCM (Wyoming's audio-chunk payload) -> WAV of exactly that format (standard library writer;
    8 bit is unsigned in both). A partial frame at the end is dropped, as the recognition drops it."""
    frame = width * channels
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm[:len(pcm) - len(pcm) % frame])
    return buf.getvalue()


PCM_SUBTYPES = {1: "PCM_U8", 2: "PCM_16", 3: "PCM_24", 4: "PCM_32"}


def pcm_desc(rate: int, width: int, channels: int) -> str:
    """The sidecar's format of a WAV from pcm_wav, in the notation of the HTTP path (decode.py, libsndfile):
    16 kHz 16-bit mono -> "WAV/PCM_16 16000/1"."""
    return "WAV/%s %d/%d" % (PCM_SUBTYPES.get(width, "PCM_%d" % (8 * width)), rate, channels)


def wav16(samples: np.ndarray, rate: int) -> bytes:
    """float32 mono -> 16-bit PCM WAV (standard library writer)."""
    pcm = (np.clip(samples, -1.0, 32767 / 32768) * 32768).astype("<i2")
    return pcm_wav(pcm.tobytes(), rate, 2, 1)


class RecordError(Exception):
    """The recording could not be stored."""


class Recorder:
    def __init__(self, folder: str, keep_days: int | None, model: dict, service: str, clock=time.time):
        self.folder = folder
        self.keep_days = keep_days
        self.model = dict(model)
        self.service = service
        self.clock = clock
        self._lock = threading.Lock()
        self._last_prune = 0.0
        self.reason = ""  # why the path is off, for the start log

    def available(self) -> bool:
        """True while the recording path may answer: a folder is set, the retention is valid and the folder is a
        writable directory. Checked on every request (the folder can appear or vanish while the service runs)."""
        if not self.folder:
            self.reason = "STT_RECORD_DIR is not set"
            return False
        if self.keep_days is None:
            self.reason = "STT_RECORD_KEEP_DAYS is not a number of days from 1 to %d" % MAX_KEEP_DAYS
            return False
        if not os.path.isdir(self.folder):
            self.reason = "%s is not a directory" % self.folder
            return False
        if not os.access(self.folder, os.W_OK | os.X_OK):
            self.reason = "%s is not writable" % self.folder
            return False
        self.reason = ""
        return True

    def start(self, ways: str = "POST /record/v1/audio/transcriptions") -> bool:
        """At the service's start: set the folder to 2750 when it is ours, prune, log the state once. ways: what
        records, for the log line."""
        if not self.available():
            log.info("recording path off: %s", self.reason)
            return False
        try:
            if os.stat(self.folder).st_uid == os.getuid():
                os.chmod(self.folder, 0o2750)
        except OSError as e:
            log.warning("recording folder %s: mode not changed: %s", self.folder, e)
        mode = os.stat(self.folder).st_mode & 0o777
        if mode & 0o007:
            log.warning("recording folder %s is %03o, other users can read it (want 2750)", self.folder, mode)
        removed = self.prune()
        log.info("recording path on: %s -> %s, kept %d days (%d old files removed)", ways, self.folder,
                 self.keep_days, removed)
        return True

    # ------------------------------------------------------------------------------------------- writing

    def _write(self, path: str, data: bytes) -> None:
        tmp = path + ".tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
        try:
            os.fchmod(fd, 0o640)  # independent of the umask
            with os.fdopen(fd, "wb") as f:
                fd = -1
                f.write(data)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, path)

    def save(self, rid: int, received: float, data: bytes, container: str | None, samples: np.ndarray, rate: int,
             duration: float, desc: str, transcript: str | None, error: str | None = None, language: str | None = None,
             wait_s: float = 0.0, infer_s: float = 0.0, note: str = "", via: str = "http") -> str:
        """Store one request; returns its request id. Raises RecordError. container "WAV": `data` is stored as it is
        (an uploaded WAV, or pcm_wav of Wyoming's PCM); else the 16 kHz samples. via: "http" or "wyoming"."""
        done = self.clock()
        req = request_id(received, rid)
        day = datetime.fromtimestamp(received, tz=timezone.utc).strftime("%Y-%m-%d")
        if container == "WAV":
            audio, stored = data, "original"
        else:
            audio, stored = wav16(samples, rate), "decoded_16k"
        side = {
            "request_id": req,
            "received_utc": utc_iso(received),
            "done_utc": utc_iso(done),
            "duration_s": round(float(duration), 3),
            "audio_s": round(samples.size / rate, 3),
            "format": desc,
            "via": via,
            "stored": stored,
            "wav": req + ".wav",
            "wav_bytes": len(audio),
            "wav_sha256": hashlib.sha256(audio).hexdigest(),
            "transcript": transcript,
            "error": error,
            "language": language,
            "wait_s": round(wait_s, 3),
            "infer_s": round(infer_s, 3),
            "model": self.model,
            "service": self.service,
        }
        if note:
            side["note"] = note
        try:
            folder = os.path.join(self.folder, day)
            os.makedirs(folder, mode=0o2750, exist_ok=True)
            os.chmod(folder, 0o2750)
            self._write(os.path.join(folder, req + ".wav"), audio)
            self._write(os.path.join(folder, req + ".json"),
                        (json.dumps(side, ensure_ascii=False, indent=1) + "\n").encode())
        except OSError as e:
            raise RecordError("%s: %s" % (type(e).__name__, e)) from e
        if done - self._last_prune >= PRUNE_EVERY_S:
            self.prune(done)
        return req

    # ------------------------------------------------------------------------------------------- retention

    def prune(self, now: float | None = None) -> int:
        """Delete day folders older than keep_days (by the folder's UTC date). Returns the number of files removed."""
        if not self.keep_days or not self.folder:
            return 0
        with self._lock:
            now = self.clock() if now is None else now
            self._last_prune = now
            oldest = (datetime.fromtimestamp(now, tz=timezone.utc) - timedelta(days=self.keep_days)).strftime("%Y-%m-%d")
            removed = 0
            try:
                days = sorted(os.listdir(self.folder))
            except OSError as e:
                log.warning("recordings not pruned: %s", e)
                return 0
            for day in days:
                path = os.path.join(self.folder, day)
                if not DAY_RE.match(day) or day >= oldest or not os.path.isdir(path):
                    continue
                for name in os.listdir(path):
                    if OWN_FILE_RE.match(name):
                        try:
                            os.unlink(os.path.join(path, name))
                            removed += 1
                        except OSError as e:
                            log.warning("recording %s/%s not deleted: %s", day, name, e)
                try:
                    os.rmdir(path)
                except OSError:
                    log.warning("recording folder %s kept: not empty (files not written by voice-stt?)", day)
            if removed:
                log.info("recordings pruned: %d files older than %d days", removed, self.keep_days)
            return removed
