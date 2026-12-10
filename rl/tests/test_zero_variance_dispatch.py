"""Schema-v3 dispatch and TT pre-step regressions.

These tests use tiny synthetic SQLite result bodies and masks only. They do not
qualify model weights, DCP, multi-node storage, or GPU transport.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'model/src'), str(ROOT / 'rl/src'),
                str(ROOT / 'pretrain/backends/torchtitan'),
                str(ROOT / 'sft/backends/torchtitan'),
                str(ROOT / 'rl/backends/torchtitan')]

from yuformer_rl.durable_rollouts import DispatchLimits, Limits, RolloutJournal, digest
from yuformer_rl.objectives import (
    GROUPED_ADVANTAGES_FILTER_CONTRACT,
    classify_reward_group,
)
from yuformer_rl.policy_queue import Rollout
from yuformer_rl_ext.native_distributed_update import ActionMicrobatch
from yuformer_rl_ext.trainer import (
    ActionUpdateWindow, RLActionTrainer, RLWindowContractError,
)

WEIGHT = 'a' * 64
SAMPLER = 'b' * 64
MODEL = 'c' * 64
REWARD = 'd' * 64
FILTER = digest(GROUPED_ADVANTAGES_FILTER_CONTRACT)
SMALL_LIMITS = Limits(group_size=2, max_response_tokens=2, vocab_size=64,
    max_live_groups=16, max_live_tokens=128, max_live_payload_bytes=1 << 20,
    max_blob_bytes=1 << 18, max_total_tasks=64, max_attempts=2)


def _dispatch_limits(**changes):
    values = dict(groups_per_window=1, max_scored_per_window=4,
        max_replacements_per_window=3, max_action_tokens_per_window=64,
        max_scored_groups_total=32, max_replacements_total=24,
        max_action_tokens_total=512, max_windows_total=8, max_dispatch_events=128)
    values.update(changes)
    return DispatchLimits(**values)


def _journal(path, *, dispatch_limits=None, dispatch=True, worker_sync_epoch=1):
    kwargs = dict(run_sha256='e' * 64, checkpoint_contract_sha256=digest({'tiny': 'not-a-checkpoint'}),
        workers=['w0'], base_version=1, base_weight_sha256=WEIGHT, limits=SMALL_LIMITS,
        coordinator=True, sampler_contract_sha256=SAMPLER, model_config_sha256=MODEL,
        trainer_incarnation='trainer-incarnation-0', reward_contract_sha256=REWARD)
    if dispatch:
        kwargs.update(dispatch_contract_sha256=FILTER,
            dispatch_limits=dispatch_limits or _dispatch_limits())
    store = RolloutJournal(path, **kwargs)
    if dispatch:
        store.register_sampler_worker('w0', incarnation='worker-incarnation-0', sync_epoch=worker_sync_epoch)
        head = store.sampler_policy_head()
        store.acknowledge_sampler_policy(head, {'w0': {
            'worker_id': 'w0', 'worker_incarnation': 'worker-incarnation-0',
            'sync_epoch': worker_sync_epoch, 'policy_head_sha256': head['policy_head_sha256'],
            'observed_weight_sha256': WEIGHT, 'sampler_contract_sha256': SAMPLER,
        }})
    else:
        raise AssertionError('V3 test helper requires structured sampler contracts')
    return store


def _complete_task(store, ordinal, rewards, *, dispatch_window_id=None):
    task_id = digest({'task': ordinal})
    prompt_id = f'prompt-{ordinal}'
    prompt_tokens_sha = hashlib.sha256(b'[1,2]').hexdigest()
    store.enqueue(task_id, prompt_id=prompt_id, prompt_token_sha256=prompt_tokens_sha,
        seed=1000 + ordinal, max_new_tokens=2, group_size=2,
        source_cursor_sha256=hashlib.sha256(f'cursor-{ordinal}'.encode()).hexdigest(),
        dispatch_window_id=dispatch_window_id)
    lease = store.claim('w0', version=1, weights=WEIGHT,
        worker_incarnation='worker-incarnation-0', worker_sync_epoch=1,
        policy_head_sha256=store.meta('policy_head_sha256'), sampler_contract_sha256=SAMPLER)
    rows = [Rollout(prompt_id, f'{task_id}:{member}', 1, WEIGHT, (1, 2), (-.2, -.3),
        reward, False) for member, reward in enumerate(rewards)]
    state = {
        'schema_version': 2, 'task_id': task_id, 'prompt_token_sha256': prompt_tokens_sha,
        'sampling_seed': 1000 + ordinal, 'group_size': 2, 'max_new_tokens': 2,
        'journal_epoch': store.meta('epoch'), 'policy_head_sha256': store.meta('policy_head_sha256'),
        'policy_version': 1, 'weight_sha256': WEIGHT, 'sampler_contract_sha256': SAMPLER,
        'model_config_sha256': MODEL, 'reward_contract_sha256': REWARD,
        'trainer_incarnation': 'trainer-incarnation-0',
        'member_action_counts': [2, 2], 'member_terminated': [False, False],
        'member_truncated': [True, True],
    }
    assert store.complete(lease, rows, sampler_state=state)
    return task_id


def test_float32_conversion_and_population_std_overflow_are_numeric_invalid():
    overflow = classify_reward_group((1e100, 1e100))
    assert overflow == {'status': 'NUMERIC_INVALID', 'reason': 'float32_reward_overflow'}
    # The pinned CPU std reduction remains finite for opposite extremes.
    extreme = classify_reward_group((3e38, -3e38))
    assert extreme['status'] == 'ELIGIBLE' and extreme['advantages_nonzero']
    # On the pinned CPU implementation equal extreme finite inputs overflow
    # the population-std calculation, despite zero mathematical variance.
    std_overflow = classify_reward_group((3e38, 3e38))
    assert std_overflow == {'status': 'NUMERIC_INVALID',
        'reason': 'float32_population_std_nonfinite'}
    zero = classify_reward_group((0.0, 0.0))
    assert zero['status'] == 'LOW_SPREAD'
    assert zero['exact_constant_python_reward'] is True
    tiny = classify_reward_group((0.0, 1e-9))
    assert tiny['status'] == 'LOW_SPREAD'
    assert tiny['exact_constant_python_reward'] is False
    accepted = classify_reward_group((0.0, 2.2e-8))
    assert accepted['status'] == 'ELIGIBLE'
    assert accepted['advantages_nonzero'] is True


def test_dispatch_schema_refuses_in_place_v1_v2_migration(tmp_path):
    path = tmp_path / 'v2-run'
    v2 = RolloutJournal(path, run_sha256='e' * 64,
        checkpoint_contract_sha256=digest({'tiny': 'not-a-checkpoint'}),
        workers=['w0'], base_version=1, base_weight_sha256=WEIGHT,
        limits=SMALL_LIMITS, coordinator=True, sampler_contract_sha256=SAMPLER,
        model_config_sha256=MODEL, trainer_incarnation='trainer-incarnation-0',
        reward_contract_sha256=REWARD)
    assert v2.schema_version == 2
    v2.close()
    with pytest.raises(ValueError, match='schema mismatch'):
        _journal(path)


def test_journal_classifies_ready_zero_then_reserves_new_positive_result(tmp_path):
    store = _journal(tmp_path / 'run')
    try:
        skipped_id = _complete_task(store, 1, (0.0, 0.0))
        accepted_id = _complete_task(store, 2, (0.0, 1.0))
        window_id = digest({'window': 0})
        store.begin_dispatch_window(0, window_id, filter_contract_sha256=FILTER)
        assert store.classify_next_ready_group(window_id)['status'] == 'FILTERED_LOW_SPREAD'
        ready = store.classify_next_ready_group(window_id)
        assert ready['status'] == 'READY_WINDOW'
        materialized = store.dispatch_window_results(window_id)
        assert materialized['task_ids'] == (accepted_id,)
        assert len(materialized['groups']) == 1
        assert materialized['manifest_sha256'] == ready['manifest_sha256']
        skipped = store.db.execute('SELECT state,payload,payload_sha FROM tasks WHERE id=?',
            (skipped_id,)).fetchone()
        assert skipped['state'] == 'FILTERED_LOW_SPREAD'
        assert skipped['payload'] is None and skipped['payload_sha']
        assert store.meta('dispatch_low_spread_total') == 1
        bucket = store.db.execute('SELECT reward_bucket FROM dispatch_groups WHERE task_id=?',
            (skipped_id,)).fetchone()['reward_bucket']
        assert bucket == 'constant_reward_zero'
        store.mark_dispatch_step_executed(window_id, update_index=0)
        with pytest.raises(ValueError, match='durable-head commit'):
            store.begin_dispatch_window(store.meta('dispatch_next_update'), digest({'window': 1}), filter_contract_sha256=FILTER)
    finally:
        store.close()


def test_owner_recovery_aborts_reserved_group_ledger_and_payload(tmp_path):
    path = tmp_path / 'recovery'
    store = _journal(path)
    task_id = _complete_task(store, 21, (0.0, 1.0))
    window_id = digest({'window': 'recover-reserved'})
    store.begin_dispatch_window(0, window_id, filter_contract_sha256=FILTER)
    assert store.classify_next_ready_group(window_id)['status'] == 'READY_WINDOW'
    assert store.db.execute('SELECT disposition FROM dispatch_groups WHERE task_id=?',
        (task_id,)).fetchone()['disposition'] == 'WINDOW_RESERVED'
    store.close()

    # Reopening as the exclusive coordinator fences the old window and must
    # update both the task record and its scalar dispatch ledger atomically.
    recovered = _journal(path, worker_sync_epoch=2)
    try:
        task = recovered.db.execute('SELECT state,payload FROM tasks WHERE id=?',
            (task_id,)).fetchone()
        group = recovered.db.execute('SELECT disposition FROM dispatch_groups WHERE task_id=?',
            (task_id,)).fetchone()
        window = recovered.db.execute('SELECT state,event_tickets FROM dispatch_windows WHERE window_id=?',
            (window_id,)).fetchone()
        assert task['state'] == 'DISCARDED' and task['payload'] is None
        assert group['disposition'] == 'WINDOW_ABORTED'
        assert window['state'] == 'ABORTED_RECOVERY' and window['event_tickets'] == 0
        assert recovered.meta('dispatch_events_reserved') == 0
    finally:
        recovered.close()


def test_refill_api_requires_new_seed_cursor_and_only_one_pending_task(tmp_path):
    store = _journal(tmp_path / 'run')
    try:
        _complete_task(store, 10, (0.0, 0.0))
        window_id = digest({'window': 'refill'})
        store.begin_dispatch_window(0, window_id, filter_contract_sha256=FILTER)
        assert store.classify_next_ready_group(window_id)['status'] == 'FILTERED_LOW_SPREAD'
        state = store.dispatch_candidate_state(window_id)
        assert state['can_enqueue'] and state['replacement_required']
        assert state['replacement_ordinal'] == 1
        refill_id = _complete_task(store, 11, (0.0, 1.0), dispatch_window_id=window_id)
        with pytest.raises(ValueError, match='one immutable refill task is already pending'):
            store.enqueue(digest({'duplicate': 1}), prompt_id='fresh',
                prompt_token_sha256=hashlib.sha256(b'fresh-prompt').hexdigest(),
                seed=2000, max_new_tokens=2, group_size=2,
                source_cursor_sha256=hashlib.sha256(b'fresh-cursor').hexdigest(),
                dispatch_window_id=window_id)
        with pytest.raises(ValueError, match='new run-wide seed and source cursor'):
            store.enqueue(digest({'duplicate': 2}), prompt_id='fresh',
                prompt_token_sha256=hashlib.sha256(b'other-prompt').hexdigest(),
                seed=1011, max_new_tokens=2, group_size=2,
                source_cursor_sha256=hashlib.sha256(b'other-cursor').hexdigest())
        result = store.classify_next_ready_group(window_id)
        assert result['status'] == 'READY_WINDOW'
        assert store.dispatch_window_results(window_id)['task_ids'] == (refill_id,)
    finally:
        store.close()


def test_numeric_invalid_ready_group_is_separate_and_not_rewritten_as_zero(tmp_path):
    store = _journal(tmp_path / 'run')
    try:
        task_id = _complete_task(store, 3, (1e100, 1e100))
        window_id = digest({'window': 'numeric'})
        store.begin_dispatch_window(0, window_id, filter_contract_sha256=FILTER)
        result = store.classify_next_ready_group(window_id)
        assert result['status'] == 'NUMERIC_INVALID'
        row = store.db.execute('SELECT state,payload,payload_sha FROM tasks WHERE id=?',
            (task_id,)).fetchone()
        assert row['state'] == 'NUMERIC_INVALID' and row['payload'] is None and row['payload_sha']
        dispatch = store.db.execute('SELECT disposition,numeric_reason,reward_bucket FROM dispatch_groups WHERE task_id=?',
            (task_id,)).fetchone()
        assert dispatch['disposition'] == 'NUMERIC_INVALID'
        assert dispatch['numeric_reason'] == 'float32_reward_overflow'
        assert dispatch['reward_bucket'] == 'numeric_invalid'
        assert store.meta('dispatch_numeric_invalid_total') == 1
        assert store.meta('dispatch_low_spread_total') == 0
    finally:
        store.close()


def test_zero_group_with_zero_refill_budget_never_seals_or_updates(tmp_path):
    store = _journal(tmp_path / 'run', dispatch_limits=_dispatch_limits(max_replacements_per_window=0))
    try:
        _complete_task(store, 4, (0.0, 0.0))
        _complete_task(store, 5, (0.0, 1.0))
        window_id = digest({'window': 'budget'})
        store.begin_dispatch_window(0, window_id, filter_contract_sha256=FILTER)
        assert store.classify_next_ready_group(window_id)['status'] == 'FILTERED_LOW_SPREAD'
        stop = store.classify_next_ready_group(window_id)
        assert stop == {'status': 'BUDGET_EXHAUSTED', 'reason': 'window_replacement_budget'}
        window = store.db.execute('SELECT state,accepted_tasks FROM dispatch_windows WHERE window_id=?',
            (window_id,)).fetchone()
        assert window['state'] == 'BUDGET_EXHAUSTED' and window['accepted_tasks'] == '[]'
        assert store.db.execute("SELECT state FROM tasks WHERE state='WINDOW_RESERVED'").fetchone() is None
        with pytest.raises(ValueError, match='budget was exhausted for this update'):
            store.begin_dispatch_window(0, digest({'window': 'retry'}),
                filter_contract_sha256=FILTER)
    finally:
        store.close()


class _PreStepSource:
    def __init__(self, window):
        self.window = window
        self.aborted = []
        self.started = []
        self.marked = []

    def prepare_window_before_step(self, update_index):
        assert update_index == 0
        return self.window

    def abort_prepared_window(self, window_id, *, reason):
        self.aborted.append((window_id, reason))

    def mark_window_step_started(self, window_id, *, update_index):
        self.started.append((window_id, update_index))

    def mark_window_step_executed(self, window_id, *, update_index):
        self.marked.append((window_id, update_index))


def _bare_pre_step_trainer(window):
    trainer = object.__new__(RLActionTrainer)
    trainer.config = SimpleNamespace(
        training=SimpleNamespace(steps=4), window_source_identity='f' * 64)
    trainer.step = 0
    trainer.device = torch.device('cpu')
    trainer.gradient_accumulation_steps = 1
    trainer._rl_terminal = False
    trainer._rl_action_tokens_seen_global = 0
    trainer._rl_prefetched_fetched = None
    trainer.dataloader = _PreStepSource(window)
    return trainer


def _window(response_mask, *, advantages=None):
    mask = torch.tensor([response_mask], dtype=torch.bool)
    microbatch = ActionMicrobatch(
        actor_inputs={'response_mask': mask},
        behavior_logp=torch.zeros(mask.shape),
        advantages=torch.tensor([1.0] if advantages is None else advantages))
    return ActionUpdateWindow(
        source_identity='f' * 64, update_index=0, microbatches=(microbatch,),
        dispatch_window_id='1' * 64, dispatch_manifest_sha256='2' * 64)


def test_trainer_pre_step_gate_admits_positive_window_without_incrementing_step():
    trainer = _bare_pre_step_trainer(_window([True, False]))
    assert trainer.should_continue_training() is True
    assert trainer.step == 0
    assert trainer._rl_prefetched_fetched.value.dispatch_manifest_sha256 == '2' * 64
    assert trainer.dataloader.aborted == []
    assert trainer.dataloader.started == [('1' * 64, 0)]
    assert trainer.dataloader.marked == []


def test_trainer_pre_step_gate_rejects_global_zero_before_outer_step():
    trainer = _bare_pre_step_trainer(_window([False, False]))
    with pytest.raises(RLWindowContractError, match='globally zero-target'):
        trainer.should_continue_training()
    assert trainer.step == 0
    assert trainer.dataloader.aborted == [
        ('1' * 64, 'invalid_or_global_zero_target')]
    assert trainer._rl_prefetched_fetched is None
    assert trainer.dataloader.started == []


def test_trainer_pre_step_gate_rejects_active_tokens_with_zero_advantage():
    trainer = _bare_pre_step_trainer(_window([True, True], advantages=[0.0]))
    with pytest.raises(RLWindowContractError, match='globally zero-target'):
        trainer.should_continue_training()
    assert trainer.step == 0
    assert trainer.dataloader.aborted == [
        ('1' * 64, 'invalid_or_global_zero_target')]


def test_ready_result_returned_after_deadline_is_aborted_before_admission(tmp_path, monkeypatch):
    from yuformer_rl_ext.journal_action_windows import JournalActionWindowDataLoader
    import yuformer_rl_ext.journal_action_windows as windows
    store = _journal(tmp_path / 'late-ready')
    try:
        task = _complete_task(store, 31, (0.0, 1.0))
        source = JournalActionWindowDataLoader(
            sampler_mode='legacy_callbacks',
            journal_factory=lambda **kwargs: store, window_builder=lambda **kwargs: (),
            candidate_provider=lambda **kwargs: None, window_source_identity='f' * 64,
            dp_rank=0, dp_world_size=1, groups_per_window=1,
            gradient_accumulation_steps=1, ready_timeout_seconds=1.0)
        source.journal = store
        clock = [0.0]
        monkeypatch.setattr(windows.time, 'monotonic', lambda: clock[0])
        original = store.classify_next_ready_group
        def delayed_result(window_id):
            result = original(window_id)
            assert result['status'] == 'READY_WINDOW'
            clock[0] = 2.0
            return result
        monkeypatch.setattr(store, 'classify_next_ready_group', delayed_result)
        assert source._coordinator_prepare(0) == {
            'status': 'EXHAUSTED', 'reason': 'ready_group_wait_timeout'}
        assert store.db.execute('SELECT state FROM dispatch_windows').fetchone()['state'] == 'ABORTED'
        row = store.db.execute('SELECT state,payload FROM tasks WHERE id=?', (task,)).fetchone()
        assert row['state'] == 'DISPATCH_ABORTED' and row['payload'] is None
        assert store.db.execute('SELECT disposition FROM dispatch_groups').fetchone()['disposition'] == 'WINDOW_ABORTED'
        assert store.meta('dispatch_next_update') == 0
    finally:
        store.close()
