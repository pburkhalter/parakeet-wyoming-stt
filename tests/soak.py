#!/usr/bin/env python3
"""Continuous load on the HTTP endpoint: short commands one after the other (a random clip of a folder every
`--short-every` seconds) and every `--long-every` seconds one long recording (`--long-seconds`, the clips of
`--long-from` in a row) in parallel - like Home Assistant's commands while a voice message is transcribed.
Standard library only.

  soak.py --url http://127.0.0.1:10301/v1/audio/transcriptions --clips <folder> --long-from <folder> \
          --seconds 3600 --out soak.json

Result: every request (time, kind, status, latency, characters) and a summary per kind, also per quarter of
the run (to see a drift). Exit code 1 if a request failed.
"""
import argparse
import io
import json
import random
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path


def post(url, data, name, timeout=600):
    b = "----soak" + uuid.uuid4().hex
    body = b"".join(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (b, k, v)).encode()
                    for k, v in (("model", "stt"), ("language", "de"), ("response_format", "json")))
    body += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n\r\n" % (b, name)).encode()
    body += data + ("\r\n--%s--\r\n" % b).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()).get("text") or "", time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200].decode("utf-8", "replace"), time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001
        return 0, repr(e)[:200], time.perf_counter() - t0


def long_wav(folder, seconds, pause_s=0.6):
    """WAV clips of `folder` (16 kHz mono 16 bit) in a row with pauses, up to `seconds`."""
    clips = sorted(Path(folder).glob("*.wav"))
    pcm = bytearray()
    gap = bytes(int(pause_s * 16000) * 2)
    while len(pcm) < seconds * 32000:
        for p in clips:
            with wave.open(str(p)) as w:
                assert (w.getframerate(), w.getsampwidth(), w.getnchannels()) == (16000, 2, 1), p
                pcm += w.readframes(w.getnframes()) + gap
            if len(pcm) >= seconds * 32000:
                break
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(pcm[: int(seconds * 32000)]))
    return buf.getvalue()


def summary(rows):
    out = {}
    for kind in sorted({r["kind"] for r in rows}):
        sel = [r for r in rows if r["kind"] == kind]
        lat = sorted(r["latency_s"] for r in sel if r["status"] == 200)
        out[kind] = {"requests": len(sel), "failed": sum(1 for r in sel if r["status"] != 200),
                     "median_s": round(statistics.median(lat), 3) if lat else None,
                     "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 3) if lat else None,
                     "max_s": round(lat[-1], 3) if lat else None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--clips", required=True, help="folder with short clips (any format the service takes)")
    ap.add_argument("--long-from", required=True, help="folder with 16 kHz mono WAV clips for the long recording")
    ap.add_argument("--seconds", type=float, default=3600)
    ap.add_argument("--short-every", type=float, default=2.0)
    ap.add_argument("--long-every", type=float, default=300)
    ap.add_argument("--long-seconds", type=float, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    clips = sorted(p for p in Path(args.clips).iterdir() if p.is_file())
    long_data = long_wav(args.long_from, args.long_seconds)
    rng = random.Random(20261118)
    rows, lock = [], threading.Lock()
    t_start = time.time()
    end = t_start + args.seconds

    def record(kind, status, text, dt, t0):
        with lock:
            rows.append({"t": round(t0 - t_start, 1), "kind": kind, "status": status, "latency_s": round(dt, 3),
                         "chars": len(text) if status == 200 else None,
                         "error": None if status == 200 else text})

    def long_job():
        t0 = time.time()
        status, text, dt = post(args.url, long_data, "long.wav")
        record("long", status, text, dt, t0)

    longs, next_long = [], t_start + 5
    while time.time() < end:
        now = time.time()
        if now >= next_long:
            th = threading.Thread(target=long_job)
            th.start()
            longs.append(th)
            next_long += args.long_every
        p = rng.choice(clips)
        t0 = time.time()
        status, text, dt = post(args.url, p.read_bytes(), p.name, timeout=60)
        record("short", status, text, dt, t0)
        time.sleep(max(0.0, args.short_every - (time.time() - t0)))
    for th in longs:
        th.join()
    rows.sort(key=lambda r: r["t"])
    q = args.seconds / 4
    result = {"seconds": args.seconds, "long_seconds": args.long_seconds, "summary": summary(rows),
              "quarters": [summary([r for r in rows if i * q <= r["t"] < (i + 1) * q]) for i in range(4)],
              "requests": rows}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps({"summary": result["summary"], "quarters": result["quarters"]}, indent=1))
    return 1 if any(r["status"] != 200 for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
