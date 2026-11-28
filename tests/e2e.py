#!/usr/bin/env python3
"""End-to-end test against the running service over Wyoming. Standard library only, so it runs on any host
with Python 3 and no extra packages.

  e2e.py --host 127.0.0.1 --audio-dir <folder with the model's example WAVs>
      the 13 example clips of the model, transcripts against tests/expected.json, latency

  e2e.py ... --robust        silence, short, long, noise and garbage input,
                             other formats (48 kHz stereo 24 bit, 8 kHz 8 bit)
  e2e.py ... --concurrent 2  two "satellites" at the same time
  e2e.py ... --soak 300      300 requests with changing clips
  e2e.py ... --soak 700 --pause 4   even load over an hour
  e2e.py ... --json out.json every single value as JSON

Latency = time from audio-stop to transcript (what the user waits for after
speaking). Exit code 1 if a transcript differs or anything fails.
Never point it at the recording port (STT_RECORD_PORT): every request there is stored.
"""
import argparse
import json
import random
import socket
import statistics
import struct
import sys
import threading
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent


# --- minimal Wyoming client -------------------------------------------------

def send_event(sock, etype, data=None, payload=b""):
    header = {"type": etype, "version": "1.11.0"}
    body = b""
    if data:
        body = json.dumps(data, ensure_ascii=False).encode()
        header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    sock.sendall(json.dumps(header).encode() + b"\n" + body + payload)


def read_event(f):
    line = f.readline()
    if not line:
        return None
    header = json.loads(line)
    data = header.get("data") or {}
    if header.get("data_length"):
        data.update(json.loads(f.read(header["data_length"])))
    if header.get("payload_length"):
        f.read(header["payload_length"])
    return header["type"], data


def transcribe(host, port, pcm, rate=16000, width=2, channels=1, chunk_bytes=2048, timeout=120):
    """One run like Home Assistant. Returns (event type, data, latency_s, total_s)."""
    t0 = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.settimeout(timeout)
        f = s.makefile("rb")
        fmt = {"rate": rate, "width": width, "channels": channels}
        send_event(s, "transcribe", {"language": "de"})
        send_event(s, "audio-start", fmt)
        frame = width * channels
        step = max(frame, chunk_bytes // frame * frame)
        for i in range(0, len(pcm), step):
            send_event(s, "audio-chunk", fmt, pcm[i:i + step])
        t_stop = time.perf_counter()
        send_event(s, "audio-stop")
        ev = read_event(f)
        t_end = time.perf_counter()
    if ev is None:
        return None, {}, t_end - t_stop, t_end - t0
    return ev[0], ev[1], t_end - t_stop, t_end - t0


def describe(host, port):
    with socket.create_connection((host, port), timeout=10) as s:
        send_event(s, "describe")
        return read_event(s.makefile("rb"))


# --- audio helpers (without numpy) -----------------------------------------

def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return w.readframes(w.getnframes()), w.getframerate(), w.getsampwidth(), w.getnchannels()


def samples16(pcm):
    return struct.unpack("<%dh" % (len(pcm) // 2), pcm[:len(pcm) // 2 * 2])


def to_48k_stereo_24bit(pcm16):
    """16 kHz mono 16 bit -> 48 kHz stereo 24 bit (linear interpolation)."""
    s = samples16(pcm16)
    out = bytearray()
    for i in range(len(s)):
        a, b = s[i], s[i + 1] if i + 1 < len(s) else s[i]
        for k in range(3):
            v = int((a + (b - a) * k / 3) * 256)
            sample = (v & 0xFFFFFF).to_bytes(3, "little")
            out += sample + sample
    return bytes(out)


def to_8k_8bit(pcm16):
    """16 kHz 16 bit -> 8 kHz 8 bit unsigned (mean of pairs, telephone quality)."""
    s = samples16(pcm16)
    return bytes(max(0, min(255, int((s[i] + s[i + 1]) / 2 / 256) + 128)) for i in range(0, len(s) - 1, 2))


def silence(seconds, rate=16000):
    return bytes(int(seconds * rate) * 2)


def noise(seconds, amp=3000, seed=1):
    rnd = random.Random(seed)
    return struct.pack("<%dh" % int(seconds * 16000), *(int(rnd.gauss(0, amp)) for _ in range(int(seconds * 16000))))


# --- test cases -------------------------------------------------------------

def norm(text):
    return " ".join(text.split())


def run_clips(args, clips, expected, rounds=1, shuffle=False, label="clips", limit=None, pause=0.0):
    order = [c for _ in range(rounds) for c in clips]
    if shuffle:
        random.Random(args.seed).shuffle(order)
    if limit:
        order = order[:limit]
    results, bad = [], 0
    t_all = time.perf_counter()
    for i, (name, pcm, fmt) in enumerate(order, 1):
        etype, data, lat, total = transcribe(args.host, args.port, pcm, *fmt)
        text = data.get("text") if etype == "transcript" else None
        ok = etype == "transcript" and (name not in expected or norm(text) == norm(expected[name]))
        audio_s = len(pcm) / (fmt[0] * fmt[1] * fmt[2])
        results.append({"case": label, "file": name, "audio_s": round(audio_s, 2), "latency_s": round(lat, 3),
                        "total_s": round(total, 3), "ok": ok, "event": etype, "text": text})
        if not ok:
            bad += 1
            print("MISMATCH %s: %r (expected %r, event %s %s)" % (name, text, expected.get(name), etype, data))
        if args.verbose or (rounds == 1 and not shuffle):
            print("%-22s %5.2f s audio  latency %.3f s  %s  %s" % (name, audio_s, lat, "ok " if ok else "FAILED", text))
        elif i % 50 == 0:
            print("  %d/%d requests, %d failed, %.0f s" % (i, len(order), bad, time.perf_counter() - t_all), flush=True)
        if pause and i < len(order):
            time.sleep(pause)
    lat = [r["latency_s"] for r in results]
    print("%s: %d requests, %d failed | latency median %.3f s, p95 %.3f s, max %.3f s, min %.3f s | %.0f s total" % (
        label, len(results), bad, statistics.median(lat), percentile(lat, 95), max(lat), min(lat), time.perf_counter() - t_all))
    return results, bad


def percentile(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))]


def run_robust(args, clips, expected):
    """Edge cases. Each must get an answer (transcript or error),
    and a normal request afterwards must be right again."""
    name, pcm, fmt = clips[0]
    long35 = b"".join(c[1] + silence(0.5) for c in clips)[: 35 * 32000]
    long90 = (long35 * 3)[: 90 * 32000]
    cases = [
        ("silence-5s", silence(5), (16000, 2, 1), "transcript"),
        ("short-0.05s", pcm[:1600], (16000, 2, 1), "transcript"),
        ("short-0.3s", pcm[:9600], (16000, 2, 1), "transcript"),
        ("short-1s", pcm[:32000], (16000, 2, 1), "transcript"),
        ("noise-5s", noise(5), (16000, 2, 1), "transcript"),
        ("long-35s", long35, (16000, 2, 1), "transcript"),
        ("long-90s-cut", long90, (16000, 2, 1), "transcript"),
        ("empty", b"", (16000, 2, 1), "transcript"),
        ("48k-stereo-24bit", to_48k_stereo_24bit(pcm), (48000, 3, 2), "transcript"),
        ("8k-8bit", to_8k_8bit(pcm), (8000, 1, 1), "transcript"),
        ("format-invalid", b"\0" * 64, (16000, 7, 1), "error"),
    ]
    results, bad = [], 0
    for label, data, f, want in cases:
        try:
            etype, ev, lat, total = transcribe(args.host, args.port, data, *f)
        except OSError as e:
            etype, ev, lat, total = "connection-error:%s" % e, {}, 0, 0
        text = ev.get("text")
        ok = etype == want
        if label in ("48k-stereo-24bit",):
            ok = ok and norm(text or "") == norm(expected.get(name, text or ""))
        bad += not ok
        audio_s = len(data) / (f[0] * max(1, f[1]) * f[2]) if f[1] in (1, 2, 3, 4) else 0
        print("%-24s %5.1f s  -> %-10s %.3f s  %s  %s" % (label, audio_s, etype, lat, "ok " if ok else "FAILED",
                                                        json.dumps(text if text is not None else ev, ensure_ascii=False)[:110]))
        results.append({"case": "robust", "file": label, "audio_s": round(audio_s, 2), "latency_s": round(lat, 3),
                        "ok": ok, "event": etype, "text": text})
    # garbage on the protocol level: the server must close the connection and live on.
    for label, raw in [("garbage-text", b"hello server\n"), ("garbage-binary", bytes(range(256)) * 64 + b"\n"),
                       ("huge-payload", b'{"type":"audio-chunk","payload_length":99999999999}\n'),
                       ("line-without-end", b"x" * 300000), ("abort-midway", b'{"type":"audio-chunk","data":{"rate":16000,"width":2,"channels":1},"payload_length":5000}\n' + b"\0" * 100)]:
        closed = False
        try:
            with socket.create_connection((args.host, args.port), timeout=10) as s:
                s.settimeout(10)
                s.sendall(raw)
                if label == "abort-midway":
                    closed = True  # we abort ourselves
                else:
                    closed = s.recv(100) == b""
        except (ConnectionResetError, BrokenPipeError):
            closed = True
        except socket.timeout:
            closed = False
        etype, ev, lat, _ = transcribe(args.host, args.port, pcm, *fmt)
        ok = closed and etype == "transcript" and norm(ev.get("text", "")) == norm(expected.get(name, ""))
        bad += not ok
        print("%-24s connection closed: %-5s then normal: %s  %s" % (label, closed, etype, "ok " if ok else "FAILED"))
        results.append({"case": "robust", "file": label, "ok": ok, "event": etype})
    print("robust: %d cases, %d failed" % (len(results), bad))
    return results, bad


def run_concurrent(args, clips, expected, n):
    """n clients send at the same time; the service computes one after the other."""
    results, bad = [], 0
    for rnd in range(3):
        out = [None] * n
        barrier = threading.Barrier(n)

        def worker(i):
            name, pcm, fmt = clips[(rnd + i) % len(clips)]
            barrier.wait()
            out[i] = (name,) + transcribe(args.host, args.port, pcm, *fmt)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        lats = []
        for name, etype, data, lat, total in out:
            ok = etype == "transcript" and norm(data.get("text", "")) == norm(expected.get(name, ""))
            bad += not ok
            lats.append(lat)
            results.append({"case": "concurrent-%d" % n, "file": name, "latency_s": round(lat, 3), "ok": ok, "event": etype})
        print("concurrent %d, round %d: latencies %s s" % (n, rnd + 1, " / ".join("%.2f" % x for x in sorted(lats))))
    print("concurrent: %d requests, %d failed" % (len(results), bad))
    return results, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10300)
    ap.add_argument("--audio-dir", required=True, help="folder with WAV files (the model's examples/*.wav)")
    ap.add_argument("--expected", default=str(HERE / "expected.json"))
    ap.add_argument("--robust", action="store_true")
    ap.add_argument("--concurrent", type=int, default=0)
    ap.add_argument("--soak", type=int, default=0, help="number of requests of the soak run")
    ap.add_argument("--no-clips", action="store_true", help="skip the base run over the clips")
    ap.add_argument("--seed", type=int, default=42, help="order of the soak run")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds between the requests of the soak run")
    ap.add_argument("--json")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    files = sorted(p for p in Path(args.audio_dir).glob("*.wav") if not p.name.startswith("."))
    if not files:
        sys.exit("no WAV files in %s" % args.audio_dir)
    clips = []
    for p in files:
        pcm, rate, width, channels = read_wav(p)
        clips.append((p.name, pcm, (rate, width, channels)))

    ev = describe(args.host, args.port)
    asr = (ev[1].get("asr") or [{}])[0] if ev else {}
    print("service %s:%d: %s %s, languages %s" % (args.host, args.port, asr.get("name"), asr.get("version"),
                                                 [m.get("languages") for m in asr.get("models", [])]))

    all_results, bad = [], 0
    if not args.no_clips:
        r, b = run_clips(args, clips, expected)
        all_results += r
        bad += b
    if args.robust:
        r, b = run_robust(args, clips, expected)
        all_results += r
        bad += b
    if args.concurrent:
        r, b = run_concurrent(args, clips, expected, args.concurrent)
        all_results += r
        bad += b
    if args.soak:
        rounds = -(-args.soak // len(clips))
        r, b = run_clips(args, clips, expected, rounds=rounds, shuffle=True, label="soak", limit=args.soak, pause=args.pause)
        all_results += r
        bad += b
    if args.json:
        Path(args.json).write_text(json.dumps(all_results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("TOTAL: %d requests, %d failed" % (len(all_results), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
