"""Docker healthcheck: GET /health of the HTTP endpoint and Wyoming describe -> info on each Wyoming port that is on
(STT_PORT and, since 1.7.0, the recording port STT_RECORD_PORT). Exit code 0/1.

Does not use the inference queue (describe is answered without the model) and does not show up in the log.
The ports open only after the model is loaded and warmed up.
"""
import http.client
import json
import os
import socket
import sys


def _port(name: str, default: str) -> int:
    return int(os.environ.get(name, default) or 0)


def main() -> int:
    wyoming = [p for p in (_port("STT_PORT", "10300"), _port("STT_RECORD_PORT", "0")) if p]
    http_port = _port("STT_HTTP_PORT", "10301")
    try:
        for port in wyoming:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
                s.settimeout(5)
                s.sendall(b'{"type": "describe"}\n')
                line = s.makefile("rb").readline(65536)
            header = json.loads(line)
            if header.get("type") != "info":
                print("unexpected Wyoming answer on %d: %r" % (port, header.get("type")))
                return 1
        if http_port:
            c = http.client.HTTPConnection("127.0.0.1", http_port, timeout=5)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status != 200:
                print("HTTP /health answered %d" % r.status)
                return 1
        return 0 if (wyoming or http_port) else 1
    except (OSError, ValueError, http.client.HTTPException) as e:
        print("not reachable: %s" % e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
