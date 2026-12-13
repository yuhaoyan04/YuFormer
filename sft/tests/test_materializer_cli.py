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
SOURCE_FILES = {
    'curated_reader.py': (ROOT / 'sft/src/yuformer_sft/curated_reader.py', 'bef20b014b1433f93fb917be02dc5ef6e301a1ef7c750a4e28dbc499cae70cf4'),
    'packing.py': (ROOT / 'sft/src/yuformer_sft/packing.py', 'be7e0b77916b4de66ab132ff4f7b07aeb34d6039f471109dd0d44ef697835b0e'),
    'tool_context.py': (ROOT / 'sft/src/yuformer_sft/tool_context.py', '544a5444d3ad164e99440dd3649b10b97b3a64546eff2ab2ad5b97c99070ee49'),
    'offline_dataset.py': (ROOT / 'sft/src/yuformer_sft/offline_dataset.py', '56a229872cb7e8d4dfc13cd51fca3683f409e106d09dab6dfd4fe9ef62258f65'),
    'data_contract.py': (ROOT / 'sft/src/yuformer_sft/data_contract.py', '208edca65d2b75ad78bbfeab7c96f49e75f1fe73146c10dea89d40b58f40489e'),
    'missing_context.py': (ROOT / 'sft/src/yuformer_sft/missing_context.py', '102b81a33d8342be4e681eca72b3baf6478d754d6ab9b8a2dcf2c3675bf3b2ea'),
    'release_gate.py': (ROOT / 'sft/src/yuformer_sft/release_gate.py', '4d7dea9d2c3bb891afb0bf4b560ac6ef47b4bb2d3866397267cc4385adc8b82e'),
}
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
    (package / '__init__.py').write_text('"""Synthetic isolated package for CLI integration."""\n')
    for name, (source, expected) in SOURCE_FILES.items():
        raw = source.read_bytes()
        if sha(raw) != expected:
            raise AssertionError('approved source pin changed: ' + name)
        (package / name).write_bytes(raw)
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


def write_corpus(corpus, tokenizer_sha):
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
    status_raw = canonical(status) + b'\n'
    (corpus / 'curation_status.json').write_bytes(status_raw)
    return status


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
        status = write_corpus(corpus, tokenizer_sha)
        args = [sys.executable, str(root / 'sft/scripts/materialize_curated_packs.py'),
                '--corpus', str(corpus), '--tokenizer', str(tokenizer), '--stage', '8k',
                '--split', 'train', '--seq-len', '8192', '--alignment-packs', '1',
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
            (corpus / 'curation_status.json').write_bytes(canonical(status) + b'\n')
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
