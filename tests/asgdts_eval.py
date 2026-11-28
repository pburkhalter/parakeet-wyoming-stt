#!/usr/bin/env python3
"""Word and character error rate of the running service on the All Swiss German Dialects Test Set (ASGDTS v1,
FHNW i4Ds, MIT, 5,750 clips, 12.7 h; https://www.cs.technik.fhnw.ch/i4ds-datasets). Standard library only.

  asgdts_eval.py run --url http://127.0.0.1:10301/v1/audio/transcriptions --set <Clickworker_Test_Set> --out a.json
      every clip of all.tsv through POST /v1/audio/transcriptions (FLAC as it is, the service decodes and
      resamples); --workers 2 keeps one request ready while the other computes; --limit N for a quick look;
      an existing --out is continued (clips already done are skipped)
  asgdts_eval.py score a.json [b.json.gz ...]
      WER/CER per file, per dialect, and for two or more files: identical transcripts, clips better/worse

Normalisation as on the model card: Unicode NFC, lower case, ß -> ss, punctuation removed, whitespace
collapsed; numbers are not expanded.
"""
import argparse
import csv
import gzip
import json
import os
import re
import statistics
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def norm(text):
    t = unicodedata.normalize("NFC", text or "").lower().replace("ß", "ss")
    t = "".join(c if (c.isalnum() or c.isspace()) else " " for c in t)
    return " ".join(t.split())


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(hyp)]


def post(url, path, timeout=120):
    b = "----asgdts" + uuid.uuid4().hex
    body = b"".join(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n" % (b, k, v)).encode()
                    for k, v in (("model", "stt"), ("language", "de"), ("response_format", "json")))
    body += ("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
             "Content-Type: audio/flac\r\n\r\n" % (b, path.name)).encode() + path.read_bytes() + ("\r\n--%s--\r\n" % b).encode()
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "multipart/form-data; boundary=" + b})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read()).get("text"), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:200].decode("utf-8", "replace"), time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - recorded per clip
        return 0, repr(e)[:200], time.perf_counter() - t0


def load_set(folder):
    with open(Path(folder) / "all.tsv", newline="", encoding="utf-8") as f:
        return [{"path": r["path"], "ref": r["sentence"], "accent": r["accent"], "speaker": r["client_id"]}
                for r in csv.DictReader(f, delimiter="\t")]


def run(args):
    rows = load_set(args.set)[: args.limit or None]
    out = Path(args.out)
    done = {}
    if out.exists():
        done = {r["path"]: r for r in json.loads(out.read_text())["clips"] if r["status"] == 200}
    todo = [r for r in rows if r["path"] not in done]
    print("%d clips, %d already done, %d to go" % (len(rows), len(done), len(todo)), flush=True)
    results = dict(done)
    lock = threading.Lock()
    it = iter(todo)
    t_start = time.time()

    def worker():
        while True:
            with lock:
                r = next(it, None)
            if r is None:
                return
            status, text, dt = post(args.url, Path(args.set) / "clips" / r["path"])
            with lock:
                results[r["path"]] = {**r, "status": status, "hyp": text if status == 200 else None,
                                      "error": None if status == 200 else text, "latency_s": round(dt, 4)}
                n = len(results)
                if n % 250 == 0:
                    print("%d/%d %.0f s" % (n, len(rows), time.time() - t_start), flush=True)
                    save()

    def save():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"url": args.url, "label": args.label, "clips": list(results.values())},
                                  ensure_ascii=False))
        os.replace(tmp, out)

    threads = [threading.Thread(target=worker) for _ in range(max(1, args.workers))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    save()
    failed = sum(1 for r in results.values() if r["status"] != 200)
    print("done: %d clips, %d failed, %.0f s" % (len(results), failed, time.time() - t_start), flush=True)
    return 1 if failed else 0


def score_one(clips):
    we = wn = ce = cn = 0
    for r in clips:
        ref, hyp = norm(r["ref"]), norm(r.get("hyp") or "")
        we += edits(ref.split(), hyp.split())
        wn += len(ref.split())
        ce += edits(ref, hyp)
        cn += len(ref)
    return we / max(1, wn), ce / max(1, cn)


def score(args):
    data = []
    for f in args.files:
        d = json.loads(gzip.decompress(Path(f).read_bytes()) if f.endswith(".gz") else Path(f).read_text())
        clips = {r["path"]: r for r in d["clips"]}
        data.append((d.get("label") or Path(f).name.split(".")[0], clips))
    common = sorted(set.intersection(*(set(c) for _, c in data)))
    print("clips in all files: %d" % len(common))
    report = {"clips": len(common), "files": {}}
    for label, clips in data:
        sel = [clips[p] for p in common]
        failed = sum(1 for r in sel if r["status"] != 200)
        wer, cer = score_one(sel)
        lat = [r["latency_s"] for r in sel if r["status"] == 200]
        by_accent = {}
        for acc in sorted({r["accent"] for r in sel}):
            by_accent[acc] = round(score_one([r for r in sel if r["accent"] == acc])[0] * 100, 2)
        report["files"][label] = {"wer": round(wer * 100, 2), "cer": round(cer * 100, 2), "failed": failed,
                                  "latency_median_s": round(statistics.median(lat), 3) if lat else None,
                                  "wer_by_accent": by_accent}
        print("%-12s WER %.2f %%  CER %.2f %%  failed %d  latency median %s s" % (
            label, wer * 100, cer * 100, failed, report["files"][label]["latency_median_s"]))
        print("             by dialect: %s" % ", ".join("%s %.1f" % kv for kv in by_accent.items()))
    if len(data) > 1:
        base_label, base = data[0]
        for label, clips in data[1:]:
            same = better = worse = 0
            for p in common:
                a, b = norm(base[p].get("hyp") or ""), norm(clips[p].get("hyp") or "")
                if a == b:
                    same += 1
                    continue
                ref = norm(base[p]["ref"]).split()
                ea, eb = edits(ref, a.split()), edits(ref, b.split())
                better += eb < ea
                worse += eb > ea
            print("%s vs %s: identical %d (%.1f %%), %s better on %d clips, worse on %d" % (
                label, base_label, same, 100.0 * same / len(common), label, better, worse))
            report.setdefault("pairs", {})["%s_vs_%s" % (label, base_label)] = {
                "identical": same, "better": better, "worse": worse}
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--set", required=True, help="folder Clickworker_Test_Set with all.tsv and clips/")
    r.add_argument("--out", required=True)
    r.add_argument("--label", default="")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--limit", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--json")
    args = ap.parse_args()
    return run(args) if args.cmd == "run" else score(args)


if __name__ == "__main__":
    sys.exit(main())
