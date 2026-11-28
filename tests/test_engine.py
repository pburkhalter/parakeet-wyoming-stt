"""Unit tests for voice_stt.engine without a model. With the real library (in the image: /opt/voice-stt/lib)
the C API is loaded and its ABI checked; elsewhere those tests are skipped.

python -m unittest discover -s tests
"""
import ctypes
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice_stt import engine  # noqa: E402

HAVE_LIB = Path(engine.LIBRARY).is_file()


class CaptureTest(unittest.TestCase):
    def test_fd2_is_captured_and_restored(self):
        def native_like():
            os.write(2, b"[parakeet] pk::Backend using device: Vulkan0\n")  # below Python, like the library
            return 42

        result, text = engine._with_stderr_captured(native_like)
        self.assertEqual(result, 42)
        self.assertIn("using device: Vulkan0", text)
        os.fstat(2)  # fd 2 is open again

    def test_exception_restores_fd2(self):
        before = os.fstat(2).st_ino

        def boom():
            raise ValueError("x")

        with self.assertRaises(ValueError):
            engine._with_stderr_captured(boom)
        self.assertEqual(os.fstat(2).st_ino, before)


class EngineArgsTest(unittest.TestCase):
    def test_unknown_device(self):
        with self.assertRaises(engine.EngineError):
            engine.Engine("/nonexistent.gguf", "gpu")

    def test_missing_model(self):
        with self.assertRaises(engine.EngineError):
            engine.Engine("/nonexistent.gguf", "cpu")

    def test_missing_library(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            with self.assertRaises(engine.EngineError):
                engine.Engine(f.name, "cpu", library="/nonexistent/libparakeet.so")


@unittest.skipUnless(HAVE_LIB, "libparakeet.so only in the image")
class LibraryTest(unittest.TestCase):
    def test_abi_and_symbols(self):
        lib = ctypes.CDLL(engine.LIBRARY)
        engine._bind(lib)
        self.assertGreaterEqual(lib.parakeet_capi_abi_version(), engine.MIN_ABI)

    def test_bad_model_file_is_engine_error(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(b"not a gguf file")
            f.flush()
            with self.assertRaises(engine.EngineError) as cm:
                engine.Engine(f.name, "cpu")
            self.assertIn("loading the model failed", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
