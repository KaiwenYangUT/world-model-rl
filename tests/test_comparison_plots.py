"""Comparison figures must regenerate without private models; numerical prose follows data."""

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from plots.compare_reward_size12m import narrative_metrics
from plots.compare_scratch_resume import interpretation

ROOT = Path(__file__).resolve().parents[1]


class TestComparisonPlots(unittest.TestCase):
    def test_prose_changes_when_success_auc_or_crossing_changes(self):
        pooled = [dict(run=run, split=split, success_rate=value)
                  for run, train, heldout in [('sparse', .8, .7), ('standard_historical', .6, .5)]
                  for split, value in [('train', train), ('heldout', heldout)]]
        seeds = [dict(run='sparse', split='heldout', seed=seed, success_rate=value)
                 for seed, value in enumerate((.6, .7, .8))]
        learning = [dict(run=run, seed=0, split=split, auc_success=.4,
                         first_checkpoint_at_50pct=10000)
                    for run in ('sparse', 'standard_fresh') for split in ('train', 'heldout')]
        before = narrative_metrics(pooled, seeds, learning)
        self.assertIn('70.0% held-out', before['final'])
        pooled[1]['success_rate'] = .11
        learning[0]['auc_success'] = .1234
        learning[1]['first_checkpoint_at_50pct'] = None
        after = narrative_metrics(pooled, seeds, learning)
        self.assertIn('11.0% held-out', after['final'])
        self.assertIn('12.34%', after['auc'])
        self.assertIn('not reached', after['thresholds'])
        self.assertNotEqual(before, after)

        rows = [dict(run=run, split=split, success_rate=.7, ci_lo=.6, ci_hi=.8,
                     success_at_500k=.75, mean_return=2.5)
                for run in ('fresh', 'historical') for split in ('train', 'heldout')]
        self.assertIn('+0.0 pp train', interpretation(rows)[0])
        rows[0]['success_rate'] = .55
        rows[0]['mean_return'] = 1.23
        text = interpretation(rows)
        self.assertIn('-15.0 pp train', text[0])
        self.assertIn('1.23', text[1])

    def test_both_figures_regenerate_from_shared_files_without_models(self):
        with tempfile.TemporaryDirectory(prefix='plot-checkout-') as temporary:
            checkout = Path(temporary)
            # This is the shareable dependency set; no runs/, notebooks or third_party tree.
            folders = [
                'configs', 'rlproj', 'plots',
                'results/ablation_sparse_size12m_cuda_500k',
                'results/standard_size12m_scratch_cuda_500k',
                'results/haozhe_stage1/dreamerv3_size12m_r128_crafter_250k/seed0',
                'results/haozhe_stage2/dreamerv3_size12m_r128_crafter_500k',
            ]
            for folder in folders:
                shutil.copytree(ROOT / folder, checkout / folder,
                                ignore=shutil.ignore_patterns('__pycache__'))
            random = Path('results/stage0/random_episodes.csv')
            (checkout / random).parent.mkdir(parents=True)
            shutil.copy2(ROOT / random, checkout / random)
            self.assertFalse((checkout / 'runs').exists())
            env = dict(os.environ, MPLCONFIGDIR=str(checkout / 'mpl-cache'))
            for script in ('compare_scratch_resume.py', 'compare_reward_size12m.py'):
                result = subprocess.run([sys.executable, str(checkout / 'plots' / script)],
                                        cwd=checkout, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            for exp, filename in (
                ('standard_size12m_scratch_cuda_500k', 'comparison_seed0.csv'),
                ('ablation_sparse_size12m_cuda_500k', 'reward_comparison.csv'),
                ('ablation_sparse_size12m_cuda_500k', 'learning_efficiency.csv'),
            ):
                relative = Path('results') / exp / filename
                with (ROOT / relative).open(newline='') as a, (checkout / relative).open(newline='') as b:
                    self.assertEqual(list(csv.DictReader(a)), list(csv.DictReader(b)))
            self.assertTrue((checkout / 'figures/ablation_sparse_size12m_cuda_500k/reward_comparison.png').is_file())
            self.assertTrue((checkout / 'figures/standard_size12m_scratch_cuda_500k/seed0_scratch_vs_continued.png').is_file())


if __name__ == '__main__':
    unittest.main()
