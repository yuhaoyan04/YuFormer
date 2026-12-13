"""Real reader/packer/tokenizer CLI integration on temporary synthetic files. NOT RUN."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
CANDIDATE = ROOT / 'sft/scripts/materialize_curated_packs.py'
from lineage_test_fixtures import (
    copy_full_materialize_closure, write_bound_status, make_audit_status,
)
PINS = {
    'release_blocker_selector_kind': 'source_byte_v1',
    'release_blocker_source_output_sha256': '1' * 64,
    'release_blocker_source_recipe_sha256': '2' * 64,
    'release_blocker_source_implementation_sha256': '3' * 64,
    'release_blocker_root_review_inventory_sha256': '4' * 64,
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def prepare_project(root):
    package = root / 'sft/src/yuformer_sft'
    scripts = root / 'sft/scripts'
    package.mkdir(parents=True)
    scripts.mkdir(parents=True)
    copy_full_materialize_closure(ROOT, root)
    shutil.copyfile(CANDIDATE, scripts / 'materialize_curated_packs.py')
    return root


def write_tokenizer(path):
    # Real Tokenizers JSON serialization. The EOS special token is fixed at ID 0.
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
    tokens = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<|think_start|>',
              '<|think_end|>', '<|tool_call_start|>', '<|tool_call_end|>']
    vocab = {tokens[0]: 0, '[UNK]': 1}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens([AddedToken(token, special=True, normalized=False) for token in tokens])
    tokenizer.save(str(path))
    return sha(path.read_bytes())


def write_corpus(corpus, tokenizer_sha, tokenizer_raw, repo_root, audit_path):
    messages = [{'role': 'user', 'content': 'synthetic question'},
                {'role': 'assistant', 'content': 'synthetic answer'}]
    record = {
        'schema_version': 'yuformer-posttrain-v1', 'sample_id': 'a' * 64,
        'source': 'synthetic/repo', 'source_revision': 'b' * 40,
        'license': 'MIT', 'split': 'train', 'messages': messages,
        'metadata': {
            'source_id': 'synthetic', 'use': 'sft_math', 'task': 'math', 'language': 'en',
            'source_asset_sha256': 'f' * 64,
            'quality': {'decision': 'candidate', 'reasons': []},
            'curation': {'shuffle_key': '0' * 64},
        },
    }
    rel = 'sft/8k/train/synthetic/part-00000.jsonl'
    raw = canonical(record) + b'\n'
    shard = corpus / rel
    shard.parent.mkdir(parents=True)
    shard.write_bytes(raw)
    status = {
        'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',
        'tokenizer_sha256': tokenizer_sha,
        'outputs': {rel: {'file': rel, 'rows': 1, 'bytes': len(raw), 'sha256': sha(raw)}},
    }
    candidate_inputs = {'synthetic_curation_shard': raw, 'tokenizer': tokenizer_raw}
    status, status_raw, _ = write_bound_status(
        corpus / 'curation_status.json', repo_root, status, 'curation', inputs=candidate_inputs)
    reservation_raw = b'{"synthetic_reservation":true}\n'
    reservation_path = corpus.parent / 'reservation' / 'reservation_status.json'
    reservation, reservation_bytes, _ = write_bound_status(
        reservation_path, repo_root,
        {'status': 'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
         'output': {'file': 'synthetic-roster.jsonl', 'sha256': sha(reservation_raw)}},
        'question_reservation', inputs={'synthetic_reservation_roster': reservation_raw})
    audit, audit_raw, _ = make_audit_status(
        repo_root, tokenizer_raw=tokenizer_raw, candidate_status=status,
        candidate_raw=status_raw, candidate_path='corpus/curation_status.json',
        reservation_status=reservation, reservation_raw=reservation_bytes,
        reservation_path='reservation/reservation_status.json', audit_path=audit_path,
        fixture_payload=raw)
    context = {'candidate_inputs': candidate_inputs, 'reservation_status': reservation,
               'reservation_raw': reservation_bytes,
               'reservation_path': 'reservation/reservation_status.json'}
    return status, context


def write_registry(path, schema):
    if schema == 1:
        registry = {'schema_version': 1, 'status': 'REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE',
                    'registry_id': 'synthetic-legacy', 'source_output_sha256': '6' * 64, 'records': []}
    else:
        registry = {
            'schema_version': 2, 'status': 'REVIEW_BLOCKER_ANNOTATIONS_NOT_TRAINING_RELEASE',
            'registry_id': 'synthetic-sourcebyte', 'source_output_sha256': PINS['release_blocker_source_output_sha256'],
            'selector_kind': 'source_byte_v1',
            'source_recipe_sha256': PINS['release_blocker_source_recipe_sha256'],
            'source_implementation_sha256': PINS['release_blocker_source_implementation_sha256'],
            'root_review_inventory_sha256': PINS['release_blocker_root_review_inventory_sha256'],
            'records': [],
        }
    raw = canonical(registry)
    path.write_bytes(raw)
    return sha(raw)


class RealMaterializerCliTests(unittest.TestCase):
    def run_case(self, temp, *, registry_schema=None, scoped_recipe=None, scoped_registry_schema=None):
        root = prepare_project(Path(temp) / 'repo')
        corpus = Path(temp) / 'corpus'; corpus.mkdir()
        tokenizer = Path(temp) / 'tokenizer.json'
        tokenizer_sha = write_tokenizer(tokenizer)
        tokenizer_raw = tokenizer.read_bytes()
        audit_path = Path(temp) / 'candidate-audit.json'
        status, fixture_context = write_corpus(corpus, tokenizer_sha, tokenizer_raw, root, audit_path)
        args = [sys.executable, str(root / 'sft/scripts/materialize_curated_packs.py'),
                '--corpus', str(corpus), '--tokenizer', str(tokenizer), '--stage', '8k',
                '--split', 'train', '--seq-len', '8192', '--alignment-packs', '1',
                '--candidate-audit-status', str(audit_path), '--candidate-lineage-stage', 'curation',
                '--out', str(Path(temp) / 'packs')]
        source_bound_sha = None
        if scoped_registry_schema is not None:
            source_registry = Path(temp) / 'source-bound-registry.json'
            source_bound_sha = write_registry(source_registry, scoped_registry_schema)
        cli_registry_sha = None
        if registry_schema is not None:
            registry = Path(temp) / 'registry.json'
            cli_registry_sha = write_registry(registry, registry_schema)
            args.extend(['--blocker-registry', str(registry), '--blocker-registry-sha256', cli_registry_sha])
        if scoped_recipe is not None:
            scoped_recipe = dict(scoped_recipe)
            if source_bound_sha is not None:
                scoped_recipe.setdefault('release_blocker_registry_sha256', source_bound_sha)
            elif cli_registry_sha is not None:
                scoped_recipe.setdefault('release_blocker_registry_sha256', cli_registry_sha)
            status['scoped_recipe'] = scoped_recipe
            status, status_raw, _ = write_bound_status(
                corpus / 'curation_status.json', root, status, 'curation',
                inputs=fixture_context['candidate_inputs'])
            audit, _, _ = make_audit_status(
                root, tokenizer_raw=tokenizer_raw, candidate_status=status,
                candidate_raw=status_raw, candidate_path='corpus/curation_status.json',
                reservation_status=fixture_context['reservation_status'],
                reservation_raw=fixture_context['reservation_raw'],
                reservation_path=fixture_context['reservation_path'], audit_path=audit_path,
                fixture_payload=fixture_context['candidate_inputs']['synthetic_curation_shard'])
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['HF_HUB_OFFLINE'] = '1'
        return subprocess.run(args, capture_output=True, text=True, timeout=90, env=env), Path(temp) / 'packs'

    def test_default_legacy_curation_cli_without_scoped_recipe_packs_with_real_reader_and_packer(self):
        with tempfile.TemporaryDirectory() as td:
            result, packs = self.run_case(td)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((packs / 'manifest.json').read_text())
            self.assertEqual(manifest['counts']['records'], 1)
            self.assertEqual(manifest['status'], 'PACKED_CANDIDATE_NOT_TRAINING_RELEASE')

    def test_schema1_legacy_registry_works_without_scoped_recipe(self):
        with tempfile.TemporaryDirectory() as td:
            result, packs = self.run_case(td, registry_schema=1)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((packs / 'manifest.json').read_text())
            self.assertEqual(manifest['input_identity']['release_blocker_registry_sha256'],
                             sha((Path(td) / 'registry.json').read_bytes()))
            self.assertEqual(manifest['release_blocker_registry']['schema_version'], 1)

    def test_schema2_without_scoped_pins_is_rejected_by_actual_packer(self):
        with tempfile.TemporaryDirectory() as td:
            result, packs = self.run_case(td, registry_schema=2)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('bind every source-byte blocker pin', result.stderr)
            self.assertFalse((packs / 'manifest.json').exists())

    def test_producer_v5_all_none_registry_sentinel_remains_unbound_without_cli_registry(self):
        with tempfile.TemporaryDirectory() as td:
            recipe = {
                'release_blocker_registry_sha256': None,
                'release_blocker_selector_kind': None,
                'release_blocker_source_output_sha256': None,
                'release_blocker_source_recipe_sha256': None,
                'release_blocker_source_implementation_sha256': None,
                'release_blocker_root_review_inventory_sha256': None,
            }
            result, packs = self.run_case(td, scoped_recipe=recipe)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((packs / 'manifest.json').read_text())
            self.assertIsNone(manifest['release_blocker_registry'])
            self.assertEqual(manifest['counts']['records'], 1)

    def test_partial_nonempty_source_recipe_cannot_fall_back_to_legacy_identity(self):
        with tempfile.TemporaryDirectory() as td:
            recipe = {'release_blocker_selector_kind': 'source_byte_v1'}
            result, packs = self.run_case(td, registry_schema=2, scoped_recipe=recipe)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('lacks complete valid pin', result.stderr)
            self.assertFalse((packs / 'manifest.json').exists())

    def test_complete_source_recipe_rejects_omitted_cli_registry(self):
        with tempfile.TemporaryDirectory() as td:
            recipe = dict(PINS, release_blocker_registry_sha256='8' * 64)
            result, packs = self.run_case(td, scoped_recipe=recipe)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('requires CLI registry path and SHA', result.stderr)
            self.assertFalse((packs / 'manifest.json').exists())

    def test_sourcebound_v3_sha_rejects_a_different_cli_schema1_registry(self):
        with tempfile.TemporaryDirectory() as td:
            result, packs = self.run_case(td, registry_schema=1, scoped_registry_schema=2,
                                          scoped_recipe=dict(PINS))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('differs from source-bound recipe', result.stderr)
            self.assertFalse((packs / 'manifest.json').exists())

    def test_schema2_complete_scoped_pins_flow_through_cli_into_actual_packer(self):
        with tempfile.TemporaryDirectory() as td:
            recipe = dict(PINS)
            result, packs = self.run_case(td, registry_schema=2, scoped_recipe=recipe)
            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((packs / 'manifest.json').read_text())
            for key, value in PINS.items():
                self.assertEqual(manifest['input_identity'][key], value)
            self.assertEqual(manifest['release_blocker_registry']['selector_kind'], 'source_byte_v1')
            self.assertEqual(manifest['counts']['records'], 1)

if __name__ == '__main__':
    unittest.main()
