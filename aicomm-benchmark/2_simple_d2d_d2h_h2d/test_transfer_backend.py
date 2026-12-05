import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

spec = importlib.util.spec_from_file_location('transfer', Path(__file__).with_name('transfer_expanded.py'))
assert spec is not None and spec.loader is not None
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


def runtime(cuda, xpu):
    return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                           xpu=SimpleNamespace(is_available=lambda: xpu))


class BackendTests(unittest.TestCase):
    def test_auto_selects_tara_cuda(self):
        selector = getattr(transfer, 'select_backend', None)
        self.assertIsNotNone(selector, 'backend selection is missing')
        assert selector is not None
        self.assertEqual(selector(runtime(True, False), 'auto'), 'cuda')


    def test_backend_dispatch_has_no_fixed_xpu_calls(self):
        source = Path(__file__).with_name('transfer_expanded.py').read_text()
        self.assertNotIn('torch.xpu.', source)
        self.assertIn("'--device'", source)

    def test_auto_selects_sunspot(self):
        self.assertEqual(transfer.select_backend(runtime(False, True)), 'xpu')

    def test_unavailable_and_ambiguous_fail(self):
        for torch, requested in [(runtime(False, False), 'auto'),
                                 (runtime(True, True), 'auto'),
                                 (runtime(True, False), 'xpu')]:
            with self.assertRaises(ValueError):
                transfer.select_backend(torch, requested)

    def test_explicit_selection(self):
        self.assertEqual(transfer.select_backend(runtime(True, True), 'xpu'), 'xpu')

if __name__ == '__main__':
    unittest.main()
