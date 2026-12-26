"""Lightweight tests. Run with python -m unittest discover -s tests."""
import importlib.util
import os
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


def import_webui():
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False,
                                       OutOfMemoryError=type("OutOfMemoryError", (Exception,), {}))
    funasr = types.ModuleType("funasr")
    funasr.AutoModel = Mock()
    post = types.ModuleType("funasr.utils.postprocess_utils")
    post.rich_transcription_postprocess = lambda text: text
    modules = {
        "torch": torch, "gradio": types.ModuleType("gradio"), "funasr": funasr,
        "funasr.utils": types.ModuleType("funasr.utils"),
        "funasr.utils.postprocess_utils": post,
    }
    spec = importlib.util.spec_from_file_location(
        "webui_under_test", Path(__file__).resolve().parents[1] / "webui.py"
    )
    module = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    try:
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
    return module


webui = import_webui()


class WebuiTests(unittest.TestCase):
    def setUp(self):
        webui._loaded.update(key=None, model=None)
        self.key = next(iter(webui.MODEL_CHOICES))

    def test_model_reloads_when_options_change(self):
        with patch.object(webui, "AutoModel", return_value=object()) as factory:
            webui.load_model(self.key, True, False)
            webui.load_model(self.key, True, False)
            self.assertEqual(factory.call_count, 1)
            webui.load_model(self.key, False, True)
            self.assertEqual(factory.call_count, 2)
            self.assertNotIn("vad_model", factory.call_args.kwargs)
            self.assertIn("spk_model", factory.call_args.kwargs)
            webui.unload_model()

    def test_srt_uses_input_for_duration(self):
        with patch.object(webui, "_audio_duration_ms", return_value=1234) as duration:
            result = webui.build_srt([{"text": "hello", "key": "identifier"}],
                                     self.key, "input.wav")
        duration.assert_called_once_with("input.wav")
        self.assertIn("00:00:01,234", result)

    def test_cache_respects_environment(self):
        with tempfile.TemporaryDirectory() as root:
            snapshot = Path(root) / "models" / "iic--example" / "snapshots" / "revision"
            snapshot.mkdir(parents=True)
            with patch.dict(os.environ, {"MODELSCOPE_CACHE": root}):
                self.assertEqual(webui._ms_cache("iic/example"), str(snapshot))

    def test_unload_waits_for_inference(self):
        entered = threading.Event()
        release = threading.Event()
        unloading = threading.Event()
        unloaded = threading.Event()
        errors = []

        def generate(**kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test timed out")
            return [{"text": "hello"}]

        def infer():
            try:
                webui._run_inference("input.wav", self.key, True, False)
            except Exception as exc:
                errors.append(exc)

        def unload():
            unloading.set()
            webui.unload_model()
            unloaded.set()

        with patch.object(webui, "AutoModel", return_value=Mock(generate=generate)):
            worker = threading.Thread(target=infer)
            worker.start()
            self.assertTrue(entered.wait(5))
            other = threading.Thread(target=unload)
            other.start()
            try:
                self.assertTrue(unloading.wait(5))
                self.assertFalse(unloaded.wait(0.05))
            finally:
                release.set()
                worker.join(5)
                other.join(5)
            self.assertFalse(worker.is_alive())
            self.assertFalse(other.is_alive())
            self.assertTrue(unloaded.is_set())
            self.assertEqual(errors, [])

    def test_status_reports_loaded_configuration(self):
        with patch.object(webui, "AutoModel", return_value=object()):
            webui.load_model(self.key, True, False)
            self.assertIn("VAD: True", webui.loaded_model_status())
            webui.unload_model()
            self.assertIn("未加载", webui.loaded_model_status())


if __name__ == "__main__":
    unittest.main()
