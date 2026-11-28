#!/usr/bin/env python3
"""Checks the service with the wyoming version that Home Assistant ships.

Does the same as homeassistant/components/wyoming (stt.py): read info,
collect the languages of the installed models, then transcribe, audio-start,
audio-chunk..., audio-stop and wait for transcript/error. This shows when a
newer wyoming version in the service sends fields that HA's version does not
understand. HA itself is not touched.

  docker exec homeassistant python3 -c "import importlib.metadata as m; print(m.version('wyoming'))"
  python3 -m venv /tmp/ha-wy && /tmp/ha-wy/bin/pip install wyoming==<version from above>
  /tmp/ha-wy/bin/python -I tests/ha_client_check.py 127.0.0.1 10300 <clip.wav>

Checked 2026-11-16 with wyoming 1.10.2 (HA 2026.11.1): ok.
"""
import asyncio
import importlib.metadata as md
import sys
import wave

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info


async def main(host: str, port: int, wav: str) -> int:
    print("wyoming (client):", md.version("wyoming"))
    async with AsyncTcpClient(host, port) as client:
        await client.write_event(Describe().event())
        event = await client.read_event()
    info = Info.from_event(event)
    asr = info.asr[0]
    languages = sorted({lang for m in asr.models if m.installed for lang in m.languages})
    print("asr: %s | installed %s | languages %s | external VAD %s" % (
        asr.name, asr.installed, languages, asr.requires_external_vad))

    with wave.open(wav, "rb") as w:
        pcm = w.readframes(w.getnframes())
    async with AsyncTcpClient(host, port) as client:
        await client.write_event(Transcribe(language="de").event())
        await client.write_event(AudioStart(rate=16000, width=2, channels=1).event())
        for i in range(0, len(pcm), 2048):
            await client.write_event(AudioChunk(rate=16000, width=2, channels=1, audio=pcm[i:i + 2048]).event())
        await client.write_event(AudioStop().event())
        while True:
            event = await client.read_event()
            if event is None:
                print("connection lost")
                return 1
            if Error.is_type(event.type):
                print("error:", Error.from_event(event))
                return 1
            if Transcript.is_type(event.type):
                t = Transcript.from_event(event)
                print("text: %r (language %s)" % (t.text, t.language))
                return 0 if t.text else 1


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(asyncio.run(main(sys.argv[1], int(sys.argv[2]), sys.argv[3])))
