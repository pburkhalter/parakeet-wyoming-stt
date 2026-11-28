"""voice-stt: Wyoming speech recognition (Parakeet Swiss German) for Home Assistant."""
import os
from pathlib import Path


def _version() -> str:
    for candidate in (os.environ.get("VOICE_STT_VERSION_FILE", ""), Path(__file__).resolve().parent.parent / "VERSION"):
        try:
            if candidate:
                return Path(candidate).read_text().strip()
        except OSError:
            pass
    return "0+unbekannt"


__version__ = _version()
