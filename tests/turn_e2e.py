#!/usr/bin/env python3
"""End of turn against a running Wyoming server, like a satellite: streams WAV files in real time (10 ms chunks,
as Home Assistant forwards them) and measures when the transcript arrives relative to the last spoken sample.
Standard library only; WAV 16 kHz mono 16 bit.

  python3 tests/turn_e2e.py --host 127.0.0.1 --port 10300 a.wav b.wav --runs 3
  python3 tests/turn_e2e.py ... --stop-after 1.13   # also send audio-stop 1.13 s after the last word (HA's VAD
                                                    # "default" ended 1.13 s after the last voiced sample)

Per run one line: when the transcript came (s after the last word, negative = before), whether it came before
audio-stop (early), and the text. --json writes all runs.
"""
import argparse
import json
import math
import socket
import struct
import sys
import time
import wave


def write_event(sock, etype, data=None, payload=b""):
    header = {"type": etype, "version": "1.11.0"}
    body = json.dumps(data or {}).encode()
    header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    sock.sendall(json.dumps(header).encode() + b"\n" + body + payload)


class Reader:
    def __init__(self, sock):
        self.sock, self.buf = sock, b""

    def _fill(self):
        chunk = self.sock.recv(65536)
        if not chunk:
            raise EOFError
        self.buf += chunk

    def event(self):
        """One event or None if nothing arrived (non-blocking use with a short timeout)."""
        try:
            while b"\n" not in self.buf:
                self._fill()
        except (socket.timeout, BlockingIOError):
            return None
        line, self.buf = self.buf.split(b"\n", 1)
        header = json.loads(line)
        n = (header.get("data_length") or 0) + (header.get("payload_length") or 0)
        self.sock.settimeout(5)
        while len(self.buf) < n:
            self._fill()
        data = dict(header.get("data") or {})
        if header.get("data_length"):
            data.update(json.loads(self.buf[:header["data_length"]]))
        self.buf = self.buf[n:]
        return header["type"], data


def last_speech(pcm: bytes, rate=16000) -> tuple[float, float]:
    """(first, last) speech in seconds by energy in 10 ms frames: above max(peak - 35 dB, floor + 15 dB)."""
    n = len(pcm) // 2
    x = struct.unpack("<%dh" % n, pcm[:2 * n])
    hop = rate // 100
    db = []
    for i in range(0, n - hop + 1, hop):
        f = x[i:i + hop]
        db.append(10 * math.log10(sum(v * v for v in f) / hop + 1e-9))
    floor, peak = sorted(db)[len(db) // 5], max(db)
    thr = max(peak - 35, floor + 15)
    on = [i for i, v in enumerate(db) if v > thr]
    return (on[0] * hop / rate, (on[-1] + 1) * hop / rate) if on else (0.0, 0.0)


def run_once(host, port, path, stop_after, chunk_ms):
    with wave.open(path) as w:
        assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (16000, 2, 1), path
        pcm = w.readframes(w.getnframes())
    first, last = last_speech(pcm)
    sock = socket.create_connection((host, port), timeout=5)
    reader = Reader(sock)
    write_event(sock, "transcribe", {"language": "de"})
    write_event(sock, "audio-start", {"rate": 16000, "width": 2, "channels": 1})
    step = 32 * chunk_ms
    got, stop_at = None, None
    t0 = time.perf_counter()
    for off in range(0, len(pcm), step):
        delay = t0 + off / 32000 - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        try:
            write_event(sock, "audio-chunk", {"rate": 16000, "width": 2, "channels": 1}, pcm[off:off + step])
        except (BrokenPipeError, ConnectionResetError):
            break
        audio_t = (off + step) / 32000
        if stop_after is not None and stop_at is None and audio_t >= last + stop_after:
            write_event(sock, "audio-stop")
            stop_at = time.perf_counter() - t0
        sock.settimeout(0.0005)
        ev = reader.event()
        if ev is not None and ev[0] in ("transcript", "error"):
            got = (time.perf_counter() - t0, ev)
            break
        if stop_at is not None:
            break
    if got is None:
        if stop_at is None:
            write_event(sock, "audio-stop")
            stop_at = time.perf_counter() - t0
        sock.settimeout(30)
        while True:
            ev = reader.event()
            if ev is not None and ev[0] in ("transcript", "error"):
                got = (time.perf_counter() - t0, ev)
                break
    sock.close()
    t, (etype, data) = got
    return {"file": path, "first_speech_s": round(first, 3), "last_speech_s": round(last, 3),
            "transcript_s": round(t, 3), "after_last_word_s": round(t - last, 3),
            "early": stop_at is None or t < stop_at, "audio_stop_s": None if stop_at is None else round(stop_at, 3),
            "type": etype, "text": data.get("text")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10300)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--stop-after", type=float, default=None, help="audio-stop this long after the last word")
    ap.add_argument("--chunk-ms", type=int, default=10)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    rows = []
    for path in args.wav:
        for i in range(args.runs):
            r = run_once(args.host, args.port, path, args.stop_after, args.chunk_ms)
            r["run"] = i
            rows.append(r)
            print("%-28s #%d last_word=%.2f transcript=%.2f (%+.2f s) %s %s" % (
                path.rsplit("/", 1)[-1], i, r["last_speech_s"], r["transcript_s"], r["after_last_word_s"],
                "early" if r["early"] else "after-stop", json.dumps(r["text"], ensure_ascii=False)), flush=True)
            time.sleep(0.5)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
