"""Speech recognition with parakeet.cpp (ggml) through its C API, libparakeet.so, in this process.

STT_DEVICE chooses where it computes:
  igpu  Vulkan (Mesa RADV) on the Radeon iGPU. If the library does not report the Vulkan device when the
        model loads, the service does not start - no silent switch to the CPU.
  cpu   ggml's CPU backend of the same library (PARAKEET_DEVICE=cpu), same model file.
The model is one GGUF file converted from the NeMo checkpoint (README: "Models").
"""
from __future__ import annotations

import ctypes
import glob
import logging
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("voice_stt.engine")

DEVICES = ("igpu", "cpu")
GPU_DEVICE = "Vulkan0"          # ggml's name of the first Vulkan device (the iGPU, the only GPU)
RENDER_NODE = "/dev/dri/renderD128"
LIBRARY = "/opt/voice-stt/lib/libparakeet.so"
MIN_ABI = 10                    # parakeet_capi_abi_version() of v0.6.1
SAMPLE_RATE = 16000


class EngineError(RuntimeError):
    """Model, library or device not usable - the service does not start."""


class RecognitionError(RuntimeError):
    """One transcription failed; the service goes on."""


def gpu_mem_bytes() -> int | None:
    """Graphics memory in use system-wide (GTT + VRAM) according to amdgpu, else None."""
    total, seen = 0, False
    for name in ("mem_info_gtt_used", "mem_info_vram_used"):
        for path in glob.glob("/sys/class/drm/card*/device/" + name):
            try:
                total += int(Path(path).read_text())
                seen = True
            except (OSError, ValueError):
                pass
    return total if seen else None


def rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _bind(lib: ctypes.CDLL) -> None:
    """Signatures of the few C API functions used. Strings the library allocates come back as void*, so
    that they can be handed back to parakeet_capi_free_string."""
    lib.parakeet_capi_abi_version.restype = ctypes.c_int
    lib.parakeet_capi_abi_version.argtypes = []
    lib.parakeet_capi_load.restype = ctypes.c_void_p
    lib.parakeet_capi_load.argtypes = [ctypes.c_char_p]
    lib.parakeet_capi_load_error.restype = ctypes.c_char_p
    lib.parakeet_capi_load_error.argtypes = []
    lib.parakeet_capi_free.restype = None
    lib.parakeet_capi_free.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_transcribe_pcm.restype = ctypes.c_void_p
    lib.parakeet_capi_transcribe_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                                                 ctypes.c_int, ctypes.c_int]
    lib.parakeet_capi_free_string.restype = None
    lib.parakeet_capi_free_string.argtypes = [ctypes.c_void_p]
    lib.parakeet_capi_last_error.restype = ctypes.c_char_p
    lib.parakeet_capi_last_error.argtypes = [ctypes.c_void_p]


def _with_stderr_captured(fn):
    """Run fn() while the process's stderr (fd 2) goes to a temporary file -> (result, captured text).
    The library reports its device choice only there ("pk::Backend using device: Vulkan0"). The text is
    written to the real stderr afterwards, so it stays in the log."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            result = fn()
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", "replace")
    if text:
        sys.stderr.write(text)
        sys.stderr.flush()
    return result, text


class Engine:
    """Loads the model once and keeps it warm. The server calls transcribe() from one thread only, one
    call after the other (the library would queue concurrent calls itself, but our queue decides the
    order)."""

    def __init__(self, model_path: str, device: str, library: str = LIBRARY):
        if device not in DEVICES:
            raise EngineError("STT_DEVICE=%r unknown, allowed: %s" % (device, ", ".join(DEVICES)))
        self.device = device
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise EngineError("no model at %s" % self.model_path)
        if device == "igpu":
            try:
                fd = os.open(RENDER_NODE, os.O_RDWR)
                os.close(fd)
            except OSError as e:
                raise EngineError("%s not usable (%s) - device and group passed in?" % (RENDER_NODE, e)) from e
        # Read by the library when it creates its backend: the named device, or the CPU.
        os.environ["PARAKEET_DEVICE"] = GPU_DEVICE if device == "igpu" else "cpu"
        try:
            self.lib = ctypes.CDLL(library)
            _bind(self.lib)
        except (OSError, AttributeError) as e:
            raise EngineError("library %s not usable: %s" % (library, e)) from e
        self.abi = self.lib.parakeet_capi_abi_version()
        if self.abi < MIN_ABI:
            raise EngineError("library ABI %d, at least %d needed" % (self.abi, MIN_ABI))

        self.gpu_before = gpu_mem_bytes()
        t0 = time.perf_counter()
        self.ctx, text = _with_stderr_captured(lambda: self.lib.parakeet_capi_load(str(self.model_path).encode()))
        if not self.ctx:
            raise EngineError("loading the model failed: %s" % self.lib.parakeet_capi_load_error().decode(
                "utf-8", "replace"))
        self.load_seconds = time.perf_counter() - t0
        found = re.findall(r"using device: (\S+)", text)
        if not found:  # the backend may only be created by the first computation
            _, more = _with_stderr_captured(lambda: self.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32)))
            text += more
            found = re.findall(r"using device: (\S+)", text)
        self.backend = found[-1] if found else "cpu"
        if device == "igpu" and self.backend != GPU_DEVICE:
            self.close()
            raise EngineError("Vulkan not active, the library computes on %r: %s" % (
                self.backend, " | ".join(line for line in text.splitlines() if line.strip())[:500]))
        self.gpu_loaded = gpu_mem_bytes()
        log.info("model %s loaded in %.1f s, device %s (%s), C API ABI %d", self.model_path.name, self.load_seconds,
                 device, self.backend, self.abi)

    def transcribe(self, samples: np.ndarray) -> str:
        """16 kHz mono float32 -> text (Standard German). Raises RecognitionError if the library fails."""
        x = np.ascontiguousarray(samples, dtype=np.float32)
        if x.size == 0:
            return ""
        ptr = self.lib.parakeet_capi_transcribe_pcm(self.ctx, x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                                    int(x.size), SAMPLE_RATE, 0)
        if not ptr:
            raise RecognitionError((self.lib.parakeet_capi_last_error(self.ctx) or b"no reason given").decode(
                "utf-8", "replace"))
        try:
            return ctypes.string_at(ptr).decode("utf-8", "replace").strip()
        finally:
            self.lib.parakeet_capi_free_string(ptr)

    def warm_up(self) -> list[float]:
        """Two runs with an artificial signal, so the first real request does not pay for building the
        Vulkan pipelines and the memory allocation."""
        rng = np.random.default_rng(1234)
        times = []
        for seconds in (2.0, 6.0):
            n = int(SAMPLE_RATE * seconds)
            t = np.arange(n) / float(SAMPLE_RATE)
            sig = 0.05 * np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.01 * rng.standard_normal(n)
            t0 = time.perf_counter()
            self.transcribe(sig.astype(np.float32))
            times.append(time.perf_counter() - t0)
        return times

    def close(self) -> None:
        if getattr(self, "ctx", None):
            self.lib.parakeet_capi_free(self.ctx)
            self.ctx = None
