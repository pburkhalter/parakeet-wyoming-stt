#!/usr/bin/env python3
"""End-to-end test of POST /v1/audio/transcriptions against the running service. Standard library only (run it where
the HTTP port is reachable, e.g. on the Docker host against the container's address).

  http_e2e.py --url http://127.0.0.1:10301/v1/audio/transcriptions --audio-dir <13 clips>

  --wyoming 127.0.0.1:10300       the same clip also over Wyoming, transcripts must be identical
  --runs 5                        repeat (latency statistics; the first round counts too)
  --formats                       also text, verbose_json, srt, vtt and the error cases
  --long 300                      also one 5-minute recording (the clips in a row); meanwhile a short
                                  command every 2 s, over Wyoming with --wyoming, else over HTTP (waits at
                                  most behind one piece)
  --stream 60                     only stream=true (Server-Sent Events): a short clip and a 60-s recording,
                                  time to the first transcript.text.delta
  --json out.json                 every single value

Latency = whole HTTP request including the upload (what an HTTP client waits). The Wyoming value is
audio-stop -> transcript as in e2e.py. Exit code 1 if a transcript differs or a request fails.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import e2e  # noqa: E402  (Wyoming client in miniature, same directory)


def multipart(fields: dict, file_bytes: bytes | None, filename: str) -> tuple[bytes, str]:
    boundary = "----voice-stt-" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += ("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (boundary, name, value)).encode()
    if file_bytes is not None:
        out += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
                "Content-Type: audio/wav\r\n\r\n" % (boundary, filename)).encode()
        out += file_bytes + b"\r\n"
    out += ("--%s--\r\n" % boundary).encode()
    return bytes(out), "multipart/form-data; boundary=%s" % boundary


def post(url: str, fields: dict, file_bytes: bytes | None, filename="clip.wav", timeout=60):
    body, ctype = multipart(fields, file_bytes, filename)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = r.read()
            return r.status, r.headers.get("Content-Type", ""), data, time.perf_counter() - t0, dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read(), time.perf_counter() - t0, dict(e.headers)


def post_stream(url, fields, file_bytes, filename="clip.wav", timeout=600):
    """POST with stream=true -> (status, content type, [(seconds after the request, event)], total seconds)."""
    body, ctype = multipart({**fields, "stream": "true"}, file_bytes, filename)
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST")
    t0 = time.perf_counter()
    events = []
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), [(0.0, {"body": e.read()[:300].decode("utf-8", "replace")})], \
            time.perf_counter() - t0
    with r:
        ctype = r.headers.get("Content-Type", "")
        if not ctype.startswith("text/event-stream"):
            return r.status, ctype, [(0.0, {"body": r.read()[:300].decode("utf-8", "replace")})], time.perf_counter() - t0
        for line in r:
            if line.startswith(b"data: "):
                events.append((time.perf_counter() - t0, json.loads(line[6:])))
    return r.status, ctype, events, time.perf_counter() - t0


def run_stream(args, clips, expected, results):
    """stream=true: a short clip (one delta, same text as without stream) and one long recording of
    args.stream seconds (one delta per piece; the first comes long before the end)."""
    bad = 0
    p = clips[0]
    data, ref, seconds = long_wav(clips, args.stream)
    for label, audio, name, want in (("short", p.read_bytes(), p.name, expected[p.name]),
                                     ("long", data, "long.wav", " ".join(expected[n] for n in ref))):
        status, ctype, events, total = post_stream(args.url, {"model": args.model, "language": "de"}, audio, name)
        deltas = [(t, e) for t, e in events if e.get("type") == "transcript.text.delta"]
        done = [e for _, e in events if e.get("type") == "transcript.text.done"]
        ok = status == 200 and ctype.startswith("text/event-stream") and len(done) == 1 and bool(deltas)
        text = done[0]["text"] if done else None
        joined = "".join(e["delta"] for _, e in deltas)
        ok = ok and joined == text
        err = wer(want, text)
        if label == "short":
            ok = ok and norm(text) == norm(want) and len(deltas) == 1
        bad += not ok
        first = deltas[0][0] if deltas else None
        print("stream %-5s %.1f s audio: %s %d, %d deltas, first after %s s, total %.2f s, WER %.3f" % (
            label, len(audio) / 32000, "ok" if ok else "FAIL", status, len(deltas),
            "%.2f" % first if first is not None else "-", total, err))
        if not ok:
            print("   events: %r" % [e for _, e in events][:4])
        results.append({"stream": label, "audio_s": round(len(audio) / 32000, 1), "status": status,
                        "content_type": ctype, "deltas": len(deltas), "first_delta_s": first and round(first, 3),
                        "delta_times_s": [round(t, 3) for t, _ in deltas], "total_s": round(total, 3),
                        "wer": round(err, 4), "ok": ok, "text": text})
    return bad


def norm(text):
    return " ".join((text or "").split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="parakeet-swiss-german")
    ap.add_argument("--audio-dir", required=True)
    ap.add_argument("--wyoming", help="host:port of the Wyoming service, for the transcript comparison")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--formats", action="store_true")
    ap.add_argument("--long", type=float, help="also one recording of this many seconds (the clips in a row)")
    ap.add_argument("--stream", type=float, help="only stream=true: a short clip and a recording of this many s")
    ap.add_argument("--json")
    args = ap.parse_args()
    expected = json.loads((HERE / "expected.json").read_text())
    clips = sorted(p for p in Path(args.audio_dir).iterdir() if p.suffix == ".wav")
    results, bad = [], 0
    if args.stream:
        bad = run_stream(args, clips, expected, results)
        if args.json:
            Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
        return 1 if bad else 0

    wy = {}
    if args.wyoming:
        host, port = args.wyoming.rsplit(":", 1)
        for p in clips:
            pcm, rate, width, ch = e2e.read_wav(p)
            et, data, lat, _ = e2e.transcribe(host, int(port), pcm, rate, width, ch)
            wy[p.name] = (data.get("text") if et == "transcript" else None, lat)

    for run in range(1, args.runs + 1):
        for p in clips:
            status, ctype, body, dt, headers = post(args.url, {"model": args.model, "language": "de"},
                                                   p.read_bytes(), p.name)
            text = None
            if status == 200:
                try:
                    text = json.loads(body).get("text")
                except ValueError:
                    pass
            ok = status == 200 and norm(text) == norm(expected.get(p.name, text))
            same = None
            if p.name in wy:
                same = text == wy[p.name][0]
                ok = ok and same
            bad += not ok
            row = {"run": run, "file": p.name, "status": status, "latency_s": round(dt, 4), "ok": ok, "text": text,
                   "same_as_wyoming": same, "wyoming_latency_s": round(wy[p.name][1], 4) if p.name in wy else None}
            results.append(row)
            if run == 1 or not ok:
                print("%-22s %d %.3f s %s%s %s" % (p.name, status, dt, "ok" if ok else "FAIL",
                                                  "" if same is None else (" same_as_wyoming" if same else " DIFFERS_FROM_WYOMING"),
                                                  json.dumps(text, ensure_ascii=False) if status == 200 else body[:200]))
    lat = [r["latency_s"] for r in results if r["status"] == 200]
    if lat:
        print("HTTP: %d requests, %d failed | latency median %.3f s, min %.3f s, max %.3f s" % (
            len(results), bad, statistics.median(lat), min(lat), max(lat)))
    if wy:
        wl = [v[1] for v in wy.values()]
        print("Wyoming (audio-stop -> transcript): median %.3f s; transcripts identical: %d/%d" % (
            statistics.median(wl), sum(1 for r in results if r["same_as_wyoming"]), len(results)))

    if args.formats:
        sample = clips[0]
        checks = []
        for fmt, test in (("text", lambda c, b: b.decode() == expected[sample.name]),
                          ("verbose_json", lambda c, b: json.loads(b)["duration"] > 0 and json.loads(b)["text"]),
                          ("srt", lambda c, b: b.decode().startswith("1\n00:00:00,000 --> ")),
                          ("vtt", lambda c, b: b.decode().startswith("WEBVTT"))):
            status, ctype, body, dt, _ = post(args.url, {"model": args.model, "response_format": fmt},
                                              sample.read_bytes(), sample.name)
            try:
                ok = status == 200 and bool(test(ctype, body))
            except (ValueError, KeyError, UnicodeDecodeError):
                ok = False
            checks.append(("format " + fmt, ok, status, ctype, body[:120]))
        for label, fields, data, want in (
                ("no file", {"model": args.model}, None, 400),
                ("not audio", {"model": args.model}, b"hello, this is not audio", 400),
                ("language en", {"model": args.model, "language": "en"}, sample.read_bytes(), 400),
                ("format mp3", {"model": args.model, "response_format": "mp3"}, sample.read_bytes(), 400)):
            status, ctype, body, dt, _ = post(args.url, fields, data)
            checks.append((label, status == want, status, ctype, body[:160]))
        for label, ok, status, ctype, body in checks:
            bad += not ok
            print("%-16s %s %d %s %s" % (label, "ok" if ok else "FAIL", status, ctype, body))
            results.append({"check": label, "ok": ok, "status": status, "content_type": ctype,
                            "body": body.decode("utf-8", "replace")})
    if args.long:
        bad += run_long(args, clips, expected, results)
    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    return 1 if bad else 0


def words(text):
    return "".join(c if c.isalnum() else " " for c in (text or "").lower()).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def long_wav(clips, seconds, pause_s=0.6):
    """The clips one after the other (16 kHz mono 16 bit) with pauses, repeated up to `seconds`."""
    import io
    import wave
    pcm, ref = bytearray(), []
    gap = bytes(int(pause_s * 16000) * 2)
    order = [p for _ in range(1000) for p in clips]
    for p in order:
        data, rate, width, ch = e2e.read_wav(p)
        assert (rate, width, ch) == (16000, 2, 1), p
        if len(pcm) + len(data) > seconds * 32000:
            break
        pcm += data + gap
        ref.append(p.name)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(pcm))
    return buf.getvalue(), ref, len(pcm) / 32000


def run_long(args, clips, expected, results):
    """One long recording over HTTP; meanwhile (with --wyoming) a short Wyoming request every 2 s, whose
    waiting time shows that Wyoming never waits behind the whole file."""
    import threading
    data, ref, seconds = long_wav(clips, args.long)
    reference = " ".join(expected[n] for n in ref)
    out = {}

    def http_job():
        out["status"], _, body, out["latency_s"], _ = post(args.url, {"model": args.model,
                                                                      "response_format": "verbose_json"},
                                                           data, "long.wav", timeout=600)
        out["body"] = body

    t = threading.Thread(target=http_job)
    t0 = time.perf_counter()
    t.start()
    wy = []
    time.sleep(1.0)
    probe_kind = "Wyoming" if args.wyoming else "HTTP"
    pcm, rate, width, ch = e2e.read_wav(clips[0])
    while t.is_alive():
        if args.wyoming:  # a short command over Wyoming
            host, port = args.wyoming.rsplit(":", 1)
            et, d, lat, _ = e2e.transcribe(host, int(port), pcm, rate, width, ch)
            ok = et == "transcript" and norm(d.get("text")) == norm(expected[clips[0].name])
        else:  # a short command over HTTP
            status, _, body, lat, _ = post(args.url, {"model": args.model, "language": "de"},
                                           clips[0].read_bytes(), clips[0].name)
            ok = status == 200 and norm(json.loads(body).get("text")) == norm(expected[clips[0].name])
        wy.append(round(lat, 3))
        if not ok:
            wy.append("FAIL")
        time.sleep(2.0)
    t.join()
    bad = 0
    if out.get("status") != 200:
        print("long %.0f s: HTTP %s %r" % (seconds, out.get("status"), out.get("body", b"")[:300]))
        return 1
    v = json.loads(out["body"])
    err = wer(reference, v.get("text"))
    print("long %.1f s (%d clips, %.1f MB WAV): HTTP %.2f s, %d pieces, WER against the single clips %.3f" % (
        seconds, len(ref), len(data) / 1e6, out["latency_s"], len(v.get("segments") or []), err))
    if wy:
        num = [x for x in wy if isinstance(x, float)]
        print("%s command during it: %d requests, latency median %.3f s, max %.3f s, failures %d" % (
            probe_kind, len(num), statistics.median(num), max(num), wy.count("FAIL")))
        bad += wy.count("FAIL")
    results.append({"long_s": round(seconds, 1), "clips": len(ref), "bytes": len(data),
                    "latency_s": round(out["latency_s"], 3), "pieces": [(s["start"], s["end"]) for s in v["segments"]],
                    "wer": round(err, 4), "text": v.get("text"), "wyoming_during_s": wy})
    return bad


if __name__ == "__main__":
    sys.exit(main())
