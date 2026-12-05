import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('summary', Path(__file__).with_name('summarize_results.py'))
assert spec is not None and spec.loader is not None
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


class SummaryTests(unittest.TestCase):
    def test_pipeline_is_headline_not_network_stage(self):
        fn = getattr(summary, 'headline_rows', None)
        self.assertIsNotNone(fn, 'headline table generation missing')
        assert fn is not None
        rows = [dict(case='network_d2d_staged_unidirectional', host_memory=m,
                     metric=k, median_ms=t, per_direction_GBps=2,
                     bytes_per_direction=1073741824, verified=True)
                for m in ['pinned', 'pageable']
                for k, t in [('h2h_s', 4), ('destination_pipeline_s', 8)]]
        result = fn(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['pinned_median_ms'], 8)
        self.assertEqual(result[0]['pageable_median_ms'], 8)


if __name__ == '__main__':
    unittest.main()
