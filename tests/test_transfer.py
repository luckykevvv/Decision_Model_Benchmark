import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

from decision_benchmark.cli import main
from decision_benchmark.transfer import balanced_splits, refit
from systematic.analyze import select_threshold


class TransferTests(unittest.TestCase):
    def test_refit_matches_grid_search_including_endpoint_ties(self):
        rng = np.random.default_rng(148)
        covered = rng.integers(0, 21, size=(20, 80)) / 20
        missing = rng.integers(0, 21, size=(20, 80)) / 20
        covered[:2] = 0
        covered[:2, :4] = 1
        covered[1, 4] = 1
        missing[:2] = 1
        expected = [select_threshold(p, a) for p, a in zip(covered, missing)]
        np.testing.assert_array_equal(refit(covered, missing), expected)
        self.assertEqual(expected[:2], [0, 1])

    def test_two_local_fits_use_disjoint_balanced_pairs(self):
        labels = np.repeat(np.arange(77), 5)
        a, b = balanced_splits(labels, 'banking77', 30)
        for left, right in zip(a, b):
            self.assertEqual(len(set(left) | set(right)), 160)
            for indices in (left, right):
                self.assertEqual(len(indices), 80)
                self.assertEqual(len(set(labels[indices])), 77)

    def test_recorded_transfers_and_shortlists(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'scores'
            main(['transfer', '--output-dir', str(output)])

            def read(model, table):
                with (output / f'{model}-{table}.csv').open(encoding='utf-8') as f:
                    return list(csv.DictReader(f))

            for model, delta, change, correct in [('laya', .07763734, -.10722222, 2083),
                                                 ('jev', .01884251, -.06111111, 3832)]:
                self.assertEqual(len(read(model, 'directions')), 48)
                panels = {r['scope']: r for r in read(model, 'panels') if r['condition'] == 'uniform'}
                self.assertAlmostEqual(float(panels['all']['F_delta']), delta)
                self.assertGreater(float(panels['all']['F_joint_lo']), 0)
                self.assertLess(float(panels['omit_yahoo']['F_joint_lo']), 0)
                self.assertGreater(float(panels['omit_yahoo']['F_joint_hi']), 0)
                context = {r['metric']: r for r in read(model, 'context_change')}
                self.assertAlmostEqual(float(context['F']['body_minus_title']), change)
                counts = {(r['readout'], r['policy']): r for r in read(model, 'routing')
                          if r['condition'] == 'k10'}
                self.assertEqual(int(counts['native', 'native']['correct']), correct)
                if model == 'laya':
                    self.assertEqual(int(counts['shipped_r4', 'local']['oos_rejected']), 0)
                    self.assertEqual(int(counts['shipped_logodds', 'local']['oos_rejected']), 590)
