import unittest
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np

from audit_phase_domain_windows import audit, split_interval
from audit_live_domain_windows import count_window


class PhaseWindows(unittest.TestCase):
    def test_real_production_boundary_is_not_a_log_step(self):
        limits = [12207104, 174868480, 36620288]
        self.assertEqual(split_interval(182000*1024, 184000*1024, limits),
                         [(1, 174160896, 174868480), (2, 0, 1340416)])
        self.assertEqual(707584+1340416, 2000*1024)

    def test_exact_boundary_not_double_counted(self):
        self.assertEqual(split_interval(8, 16, [8, 8, 8]), [(1, 0, 8)])

    def test_all_phases_and_complete_label_conservation(self):
        pieces = split_interval(4, 28, [8, 16, 8])
        self.assertEqual(pieces, [(0, 4, 8), (1, 0, 16), (2, 0, 4)])
        self.assertEqual(sum(b-a for _, a, b in pieces), 24)

    def test_bad_intervals_and_bool_cursors_rejected(self):
        for begin, end, limits in [(False, 8, [8]), (0, 9, [8]), (1, 1, [8]),
                                   (-1, 8, [8]), (0, 8, [True, 8]), (0, 8, [0, 8])]:
            with self.subTest(begin=begin, end=end, limits=limits), self.assertRaises(ValueError):
                split_interval(begin, end, limits)

    def test_each_phase_uses_its_own_physical_offset(self):
        stable = np.array([[8, 0], [0, 8]], dtype=np.int64)
        anneal = np.array([[4, 4], [2, 6]], dtype=np.int64)
        a = count_window(stable, np.array([101, 100]), 1, 2, source_first_block=100)
        b = count_window(anneal, np.array([900, 901]), 0, 1, source_first_block=900)
        np.testing.assert_array_equal(a+b, [12, 4])
        with self.assertRaises(ValueError):
            count_window(anneal, np.array([900, 901]), 0, 1, source_first_block=100)

    def integration_fixture(self, root):
        def save(path, value):
            path = root/path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
            return hashlib.sha256(path.read_bytes()).hexdigest()
        runtime = {'identity_sha256': 'identity', 'dataset_id': 'dataset', 'snapshot_id': 'snapshot',
                   'streams': [], 'training_sample_order': {'population_stage_samples': [2048]*3,
                                                          'block_samples': 8, 'artifacts': []}}
        domains = ('web', 'code', 'math', 'chinese', 'academic', 'books', 'encyclopedia', 'qa', 'multilingual')
        for phase, name in enumerate(['warmup', 'stable', 'anneal']):
            matrix = np.zeros((256, 9), dtype='<i8')
            matrix[:, phase] = 32768
            cp, op = root/(name+'.npy'), root/(name+'.u32')
            np.save(cp, matrix)
            (np.arange(256, dtype='<u4')+phase*1000).astype('<u4').tofile(op)
            csha, osha = [hashlib.sha256(p.read_bytes()).hexdigest() for p in [cp, op]]
            meta_sha = save(Path(f'data/token_streams/pretrain-1t/{name}.meta.json'),
                            {'doc_lengths': {'sha256': name+'doc'}, 'order_sha256': name+'source'})
            runtime['streams'].append({'meta_sha256': meta_sha})
            runtime['training_sample_order']['artifacts'].append({'stage_index': phase, 'stage_sample_limit': 2048,
                'source_sample_offset': phase*8000, 'sha256': osha, 'file': str(op), 'bytes': op.stat().st_size})
            save(Path(f'data/health/{name}-training-block-permutation.json'),
                {'block_tokens': 32768, 'block_samples': 8, 'stage_sample_limit': 2048,
                 'source_sample_offset': phase*8000, 'permutation_sha256': osha, 'dataset_id': 'dataset',
                 'data_snapshot_id': 'snapshot', 'doc_lengths_sha256': name+'doc', 'source_order_sha256': name+'source',
                 'block_domain_tokens_file': cp.name, 'block_domain_tokens_sha256': csha,
                 'whole_domain_token_counts': {d: int(matrix[:, i].sum()) for i, d in enumerate(domains)}})
        save(Path('data/runs/pretrain-final-1t-8gpu/run_identity.json'), runtime)
        save(Path('data/runs/pretrain-final-1t-8gpu/current_attempt.json'),
             {'identity_sha256': 'identity', 'attempt_id': 'attempt'})
        save(Path('review.json'), {'attempt_id': 'attempt', 'phase': 'decay', 'reviewed_at': 'fixture', 'status': 'fixture',
             'data_cursor_phase': {'consumed_samples': 6144, 'latest_native_step': 6, 'phase_index': 2,
                                  'stream': 'anneal.tokens.bin', 'frozen_sample_limits': [2048]*3}})

    def test_full_auditor_counts_and_weights_each_phase(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.integration_fixture(root)
            q = audit(root, Path('review.json'), [1, 3, 5])
            self.assertEqual(q['phase_boundary_update_indices'], [2, 4, 6])
            for window, pair in zip(q['windows'], [('web', 'code'), ('code', 'math')]):
                self.assertEqual(window['training_labels'], 8388608)
                self.assertEqual(window['domain_weights'][pair[0]], .5)
                self.assertEqual(window['domain_weights'][pair[1]], .5)
                self.assertEqual([s['training_labels'] for s in window['segments']], [4194304]*2)
                self.assertEqual(set(window['difference_from_label_weighted_phase_reference_percentage_points'].values()), {0.0})

    def test_full_auditor_rejects_rebound_phase_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.integration_fixture(root)
            p = root/'data/runs/pretrain-final-1t-8gpu/run_identity.json'
            q = json.loads(p.read_text())
            q['streams'][2]['meta_sha256'] = q['streams'][1]['meta_sha256']
            p.write_text(json.dumps(q))
            with self.assertRaisesRegex(ValueError, 'phase count matrix'):
                audit(root, Path('review.json'), [3, 5])


if __name__ == '__main__':
    unittest.main()
