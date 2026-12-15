"""Unrun real CPU/Gloo DTensor regression for the tiny digest helper."""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

REPO = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(REPO / "rl/backends/torchtitan"))
from yuformer_rl_ext.rl_gpu_tiny_canary import _sha_parameters


class _ParameterCollection:
    def __init__(self, parameter):
        self.parameter = parameter

    def parameters(self):
        yield self.parameter


class TinyDigestCpuDTensorTests(unittest.TestCase):
    def test_real_replicated_cpu_dtensor_hash_matches_full_local_tensor_bytes(self):
        self.assertFalse(dist.is_initialized(), "test requires an isolated process group")
        with tempfile.TemporaryDirectory(prefix="rl-dtensor-digest-") as td:
            store = Path(td) / "gloo-init"
            dist.init_process_group(
                backend="gloo", init_method=f"file://{store}", rank=0, world_size=1,
            )
            try:
                mesh = DeviceMesh("cpu", [0])
                base = torch.tensor([[1.0, -2.5], [3.25, 4.0]], dtype=torch.float32)
                parameter = distribute_tensor(base, mesh, [Replicate()])
                self.assertIsInstance(parameter, DTensor)
                local = parameter.to_local()
                self.assertEqual(tuple(local.shape), tuple(parameter.shape))

                expected = hashlib.sha256()
                expected.update((0).to_bytes(4, "big"))
                expected.update(base.contiguous().view(torch.uint8).numpy().tobytes())
                self.assertEqual(_sha_parameters(_ParameterCollection(parameter)), expected.hexdigest())
            finally:
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
