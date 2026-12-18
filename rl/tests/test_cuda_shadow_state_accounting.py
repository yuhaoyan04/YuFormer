"""CPU metadata tests with FakeTensor; no physical CUDA qualification."""
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from yuformer_rl.schema4_shadow_dcp_installer import _cuda_state_bytes, _state_bytes


class State(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = values

    def state_dict(self):
        return self.values


def fake(device="cuda:0", dtype=torch.float32):
    with FakeTensorMode():
        return torch.empty((3, 5), device=device, dtype=dtype)


def test_cuda_counts_metadata_and_aliases_without_host_copy_or_cuda_init():
    with patch("torch.cuda._lazy_init", side_effect=AssertionError("no physical CUDA")), \
         patch.object(torch.Tensor, "cpu", side_effect=AssertionError("no host payload copy")), \
         patch.object(torch.Tensor, "numpy", side_effect=AssertionError("metadata only")):
        value = fake()
        assert _cuda_state_bytes(State({"a": value, "alias": value})) == 2 * 3 * 5 * 4


def test_cpu_accounting_stays_cpu_only():
    model = torch.nn.Linear(3, 5)
    assert _state_bytes(model) == (3 * 5 + 5) * 4
    with pytest.raises(ValueError, match="only accepts CPU"):
        _state_bytes(State({"a": fake()}))


def test_cuda_rejects_real_cpu_state():
    with pytest.raises(ValueError, match="visible cuda:0"):
        _cuda_state_bytes(torch.nn.Linear(3, 5))


def test_cuda_rejects_meta_state():
    with pytest.raises(ValueError, match="visible cuda:0"):
        _cuda_state_bytes(State({"a": torch.empty((3, 5), device="meta")}))


def test_cuda_rejects_other_visible_device():
    with pytest.raises(ValueError, match="visible cuda:0"):
        _cuda_state_bytes(State({"a": fake(device="cuda:1")}))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_rejects_non_master_dtype(dtype):
    with pytest.raises(ValueError, match="FP32"):
        _cuda_state_bytes(State({"a": fake(dtype=dtype)}))


def test_cuda_empty_or_non_tensor_state_rejected():
    for state in ({}, {"bad": 1}):
        with pytest.raises(TypeError, match="nonempty tensor mapping"):
            _cuda_state_bytes(State(state))
